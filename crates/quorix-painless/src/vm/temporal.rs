//! `java.time` of extended scripts.
//!
//! All values are days, nanoseconds and offsets; the time zone database is the one of
//! [`ZoneId`], and patterns are read and printed by [`quorix_common::dates`].

use quorix_common::dates::{civil_from_days, days_from_civil, days_in_month, is_leap_year};

use super::ext::{Found, Native, illegal, java_error};
use super::time_methods::TimeValue;
use super::*;
use crate::stdlib_time::{self as stdlib, ZoneId};

pub(super) const DAY_NANOS: i64 = 86_400_000_000_000;
const SECOND: i64 = 1_000_000_000;

#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Temporal {
    Date(i64),
    Time(i64),
    DateTime(i64, i64),
    /// Local day and time at an offset.
    OffsetDateTime(i64, i64, i32),
    OffsetTime(i64, i32),
    Zoned(i64, i64, i32, ZoneId),
    Instant(i64, i32),
    Year(i32),
    YearMonth(i32, i32),
    MonthDay(i32, i32),
    Weekday(i32),
    Month(i32),
    Offset(i32),
    Zone(ZoneId),
    Duration(i64, i32),
    Period(i32, i32, i32),
    Field(Field),
    Unit(Unit),
    /// First day of the week and the days that the first week of a year has at least.
    WeekFields(i32, i32),
    /// Smallest minimum, largest minimum, smallest maximum and largest maximum.
    Range([i64; 4]),
    Clock(i64, i32, ZoneId),
    Query(&'static str),
    IsoChronology,
    /// Fields that a formatter read without a target class.
    Parsed(Option<i64>, Option<i64>, Option<ZoneId>),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Field {
    /// Position in [`CHRONO_FIELDS`].
    Chrono(usize),
    DayOfQuarter,
    QuarterOfYear,
    /// Position in [`JULIAN_FIELDS`].
    Julian(usize),
    /// A field of `WeekFields`, with the first day of the week and the minimal days.
    Week(WeekField, i32, i32),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum WeekField {
    DayOfWeek,
    OfMonth,
    OfYear,
    OfWeekBasedYear,
    BasedYear,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Unit {
    /// Position in [`UNITS`].
    Chrono(usize),
    Quarters,
    WeekBasedYears,
}

/// `TemporalAdjuster` of `TemporalAdjusters`.
#[derive(Clone, Copy)]
pub(crate) enum Adjuster {
    FirstOfMonth,
    LastOfMonth,
    FirstOfNextMonth,
    FirstOfYear,
    LastOfYear,
    FirstOfNextYear,
    InMonth(i32, i32),
    Next(i32),
    NextOrSame(i32),
    Previous(i32),
    PreviousOrSame(i32),
    /// Function from date to date.
    Custom(DefValue),
}

/// Name, text, seconds and nanoseconds of the units.
const UNITS: [(&str, &str, i64, i32); 16] = [
    ("NANOS", "Nanos", 0, 1),
    ("MICROS", "Micros", 0, 1_000),
    ("MILLIS", "Millis", 0, 1_000_000),
    ("SECONDS", "Seconds", 1, 0),
    ("MINUTES", "Minutes", 60, 0),
    ("HOURS", "Hours", 3_600, 0),
    ("HALF_DAYS", "HalfDays", 43_200, 0),
    ("DAYS", "Days", 86_400, 0),
    ("WEEKS", "Weeks", 604_800, 0),
    ("MONTHS", "Months", 2_629_746, 0),
    ("YEARS", "Years", 31_556_952, 0),
    ("DECADES", "Decades", 315_569_520, 0),
    ("CENTURIES", "Centuries", 3_155_695_200, 0),
    ("MILLENNIA", "Millennia", 31_556_952_000, 0),
    ("ERAS", "Eras", 31_556_952_000_000_000, 0),
    ("FOREVER", "Forever", i64::MAX, 999_999_999),
];
const DAYS: usize = 7;
const MONTHS: usize = 9;
const YEARS: usize = 10;
const ERAS: usize = 14;
const FOREVER: usize = 15;

const MAX_YEAR: i64 = 999_999_999;
const MIN_YEAR: i64 = -999_999_999;

/// Name, text, base unit, range unit, minimum, smallest maximum and maximum of the fields.
type FieldRow = (&'static str, &'static str, usize, usize, i64, i64, i64);
const CHRONO_FIELDS: [FieldRow; 30] = [
    (
        "NANO_OF_SECOND",
        "NanoOfSecond",
        0,
        3,
        0,
        999_999_999,
        999_999_999,
    ),
    (
        "NANO_OF_DAY",
        "NanoOfDay",
        0,
        7,
        0,
        DAY_NANOS - 1,
        DAY_NANOS - 1,
    ),
    (
        "MICRO_OF_SECOND",
        "MicroOfSecond",
        1,
        3,
        0,
        999_999,
        999_999,
    ),
    (
        "MICRO_OF_DAY",
        "MicroOfDay",
        1,
        7,
        0,
        86_399_999_999,
        86_399_999_999,
    ),
    ("MILLI_OF_SECOND", "MilliOfSecond", 2, 3, 0, 999, 999),
    (
        "MILLI_OF_DAY",
        "MilliOfDay",
        2,
        7,
        0,
        86_399_999,
        86_399_999,
    ),
    ("SECOND_OF_MINUTE", "SecondOfMinute", 3, 4, 0, 59, 59),
    ("SECOND_OF_DAY", "SecondOfDay", 3, 7, 0, 86_399, 86_399),
    ("MINUTE_OF_HOUR", "MinuteOfHour", 4, 5, 0, 59, 59),
    ("MINUTE_OF_DAY", "MinuteOfDay", 4, 7, 0, 1_439, 1_439),
    ("HOUR_OF_AMPM", "HourOfAmPm", 5, 6, 0, 11, 11),
    ("CLOCK_HOUR_OF_AMPM", "ClockHourOfAmPm", 5, 6, 1, 12, 12),
    ("HOUR_OF_DAY", "HourOfDay", 5, 7, 0, 23, 23),
    ("CLOCK_HOUR_OF_DAY", "ClockHourOfDay", 5, 7, 1, 24, 24),
    ("AMPM_OF_DAY", "AmPmOfDay", 6, 7, 0, 1, 1),
    ("DAY_OF_WEEK", "DayOfWeek", 7, 8, 1, 7, 7),
    (
        "ALIGNED_DAY_OF_WEEK_IN_MONTH",
        "AlignedDayOfWeekInMonth",
        7,
        8,
        1,
        7,
        7,
    ),
    (
        "ALIGNED_DAY_OF_WEEK_IN_YEAR",
        "AlignedDayOfWeekInYear",
        7,
        8,
        1,
        7,
        7,
    ),
    ("DAY_OF_MONTH", "DayOfMonth", 7, 9, 1, 28, 31),
    ("DAY_OF_YEAR", "DayOfYear", 7, 10, 1, 365, 366),
    (
        "EPOCH_DAY",
        "EpochDay",
        7,
        15,
        -365_243_219_162,
        365_241_780_471,
        365_241_780_471,
    ),
    ("ALIGNED_WEEK_OF_MONTH", "AlignedWeekOfMonth", 8, 9, 1, 4, 5),
    (
        "ALIGNED_WEEK_OF_YEAR",
        "AlignedWeekOfYear",
        8,
        10,
        1,
        53,
        53,
    ),
    ("MONTH_OF_YEAR", "MonthOfYear", 9, 10, 1, 12, 12),
    (
        "PROLEPTIC_MONTH",
        "ProlepticMonth",
        9,
        15,
        -11_999_999_988,
        11_999_999_999,
        11_999_999_999,
    ),
    (
        "YEAR_OF_ERA",
        "YearOfEra",
        10,
        15,
        1,
        MAX_YEAR,
        MAX_YEAR + 1,
    ),
    ("YEAR", "Year", 10, 15, MIN_YEAR, MAX_YEAR, MAX_YEAR),
    ("ERA", "Era", 14, 15, 0, 1, 1),
    (
        "INSTANT_SECONDS",
        "InstantSeconds",
        3,
        15,
        i64::MIN,
        i64::MAX,
        i64::MAX,
    ),
    (
        "OFFSET_SECONDS",
        "OffsetSeconds",
        3,
        15,
        -64_800,
        64_800,
        64_800,
    ),
];
const NANO_OF_DAY: usize = 1;
const DAY_OF_WEEK: usize = 15;
const DAY_OF_MONTH: usize = 18;
const DAY_OF_YEAR: usize = 19;
const EPOCH_DAY: usize = 20;
const MONTH_OF_YEAR: usize = 23;
const PROLEPTIC_MONTH: usize = 24;
const YEAR: usize = 26;
const INSTANT_SECONDS: usize = 28;
const OFFSET_SECONDS: usize = 29;

/// Name, text and distance to the epoch day.
const JULIAN_FIELDS: [(&str, &str, i64); 3] = [
    ("JULIAN_DAY", "JulianDay", 2_440_588),
    ("MODIFIED_JULIAN_DAY", "ModifiedJulianDay", 40_587),
    ("RATA_DIE", "RataDie", 719_163),
];

pub(super) const WEEKDAYS: [&str; 7] = [
    "MONDAY",
    "TUESDAY",
    "WEDNESDAY",
    "THURSDAY",
    "FRIDAY",
    "SATURDAY",
    "SUNDAY",
];
pub(super) const MONTH_NAMES: [&str; 12] = [
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
];

/// Constants of the enum classes that are only names.
const ENUMS: [(&str, &[&str]); 6] = [
    (
        "RoundingMode",
        &[
            "UP",
            "DOWN",
            "CEILING",
            "FLOOR",
            "HALF_UP",
            "HALF_DOWN",
            "HALF_EVEN",
            "UNNECESSARY",
        ],
    ),
    (
        "TextStyle",
        &[
            "FULL",
            "FULL_STANDALONE",
            "SHORT",
            "SHORT_STANDALONE",
            "NARROW",
            "NARROW_STANDALONE",
        ],
    ),
    ("FormatStyle", &["FULL", "LONG", "MEDIUM", "SHORT"]),
    ("ResolverStyle", &["STRICT", "SMART", "LENIENT"]),
    (
        "SignStyle",
        &["NORMAL", "ALWAYS", "NEVER", "NOT_NEGATIVE", "EXCEEDS_PAD"],
    ),
    ("IsoEra", &["BCE", "CE"]),
];

fn failure(message: impl Into<String>) -> ScriptError {
    java_error("date_time_exception", message)
}

fn overflow() -> ScriptError {
    java_error("arithmetic_exception", "long overflow")
}

fn unsupported_field(field: Field) -> ScriptError {
    java_error(
        "unsupported_temporal_type_exception",
        format!("Unsupported field: {}", field.text()),
    )
}

fn unsupported_unit(unit: Unit) -> ScriptError {
    java_error(
        "unsupported_temporal_type_exception",
        format!("Unsupported unit: {}", unit.text()),
    )
}

fn parse_failure(text: &str, rest: impl std::fmt::Display) -> ScriptError {
    java_error(
        "date_time_parse_exception",
        format!("Text '{text}' could not be parsed{rest}"),
    )
}

fn weekday_of(day: i64) -> i32 {
    (day + 3).rem_euclid(7) as i32 + 1
}

fn length_of_month(year: i64, month: i32) -> i32 {
    days_in_month(year, month as u32) as i32
}

fn length_of_year(year: i64) -> i64 {
    if is_leap_year(year) { 366 } else { 365 }
}

fn civil(day: i64) -> (i64, i32, i32) {
    let (year, month, day) = civil_from_days(day);
    (year, month as i32, day as i32)
}

fn check(field: usize, value: i64) -> Result<i64, ScriptError> {
    let row = &CHRONO_FIELDS[field];
    if value < row.4 || value > row.6 {
        let max = if row.5 == row.6 {
            row.6.to_string()
        } else {
            format!("{}/{}", row.5, row.6)
        };
        return Err(failure(format!(
            "Invalid value for {} (valid values {} - {max}): {value}",
            row.1, row.4
        )));
    }
    Ok(value)
}

fn title(name: &str) -> String {
    let mut text = name.to_lowercase();
    if let Some(first) = text.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    text
}

pub(super) fn date_of(year: i64, month: i64, day: i64) -> Result<i64, ScriptError> {
    check(YEAR, year)?;
    check(MONTH_OF_YEAR, month)?;
    check(DAY_OF_MONTH, day)?;
    if day > i64::from(length_of_month(year, month as i32)) {
        return Err(failure(if day == 29 {
            format!("Invalid date 'February 29' as '{year}' is not a leap year")
        } else {
            format!("Invalid date '{} {day}'", MONTH_NAMES[month as usize - 1])
        }));
    }
    Ok(days_from_civil(year, month as u32, day as u32))
}

fn year_day(year: i64, day: i64) -> Result<i64, ScriptError> {
    check(YEAR, year)?;
    check(DAY_OF_YEAR, day)?;
    if day > length_of_year(year) {
        return Err(failure(format!(
            "Invalid date 'DayOfYear 366' as '{year}' is not a leap year"
        )));
    }
    Ok(days_from_civil(year, 1, 1) + day - 1)
}

/// The day in another month, moved back to the last one when the month is shorter.
fn clamped(year: i64, month: i32, day: i32) -> Result<i64, ScriptError> {
    check(YEAR, year)?;
    let day = day.min(length_of_month(year, month));
    Ok(days_from_civil(year, month as u32, day as u32))
}

fn plus_months(day: i64, months: i64) -> Result<i64, ScriptError> {
    let (year, month, of_month) = civil(day);
    let total = (year * 12 + i64::from(month) - 1)
        .checked_add(months)
        .ok_or_else(overflow)?;
    clamped(
        total.div_euclid(12),
        total.rem_euclid(12) as i32 + 1,
        of_month,
    )
}

fn plus_days(day: i64, days: i64) -> Result<i64, ScriptError> {
    let day = day.checked_add(days).ok_or_else(overflow)?;
    let row = &CHRONO_FIELDS[EPOCH_DAY];
    if day < row.4 || day > row.6 {
        return Err(failure(format!(
            "Invalid value for Year (valid values {MIN_YEAR} - {MAX_YEAR}): {}",
            civil(day.clamp(-1_000_000_000_000, 1_000_000_000_000)).0
        )));
    }
    Ok(day)
}

/// Months that a date unit has, if it is one of months.
fn months_in(unit: Unit) -> Option<i64> {
    Some(match unit {
        Unit::Quarters => 3,
        Unit::WeekBasedYears => 12,
        Unit::Chrono(9) => 1,
        Unit::Chrono(10) => 12,
        Unit::Chrono(11) => 120,
        Unit::Chrono(12) => 1_200,
        Unit::Chrono(13) => 12_000,
        Unit::Chrono(_) => return None,
    })
}

/// Months between two days, counted like Java: whole ones only.
fn months_between(start: i64, end: i64) -> i64 {
    let packed = |day| {
        let (year, month, of_month) = civil(day);
        (year * 12 + i64::from(month) - 1) * 32 + i64::from(of_month)
    };
    (packed(end) - packed(start)) / 32
}

fn days_until(start: i64, end: i64, unit: Unit) -> Result<i64, ScriptError> {
    if let Some(months) = months_in(unit) {
        return Ok(months_between(start, end) / months);
    }
    match unit {
        Unit::Chrono(DAYS) => Ok(end - start),
        Unit::Chrono(8) => Ok((end - start) / 7),
        Unit::Chrono(ERAS) => Ok(i64::from(civil(end).0 > 0) - i64::from(civil(start).0 > 0)),
        _ => Err(unsupported_unit(unit)),
    }
}

fn day_plus(day: i64, amount: i64, unit: Unit) -> Result<i64, ScriptError> {
    if let Some(months) = months_in(unit) {
        return plus_months(day, amount.checked_mul(months).ok_or_else(overflow)?);
    }
    match unit {
        Unit::Chrono(DAYS) => plus_days(day, amount),
        Unit::Chrono(8) => plus_days(day, amount.checked_mul(7).ok_or_else(overflow)?),
        Unit::Chrono(ERAS) => {
            let era = i64::from(civil(day).0 > 0);
            date_with(
                day,
                Field::Chrono(27),
                era.checked_add(amount).ok_or_else(overflow)?,
            )
        }
        _ => Err(unsupported_unit(unit)),
    }
}

/// `WeekFields.startOfWeekOffset`.
fn week_offset(day: i64, weekday: i64, minimal: i64) -> i64 {
    let start = (day - weekday).rem_euclid(7);
    if start + 1 > minimal {
        7 - start
    } else {
        -start
    }
}

fn week_number(offset: i64, day: i64) -> i64 {
    (7 + offset + day - 1) / 7
}

fn date_get(day: i64, field: Field) -> Result<i64, ScriptError> {
    let (year, month, of_month) = civil(day);
    let of_month = i64::from(of_month);
    let of_year = day - days_from_civil(year, 1, 1) + 1;
    Ok(match field {
        Field::Chrono(DAY_OF_WEEK) => i64::from(weekday_of(day)),
        Field::Chrono(16) => (of_month - 1) % 7 + 1,
        Field::Chrono(17) => (of_year - 1) % 7 + 1,
        Field::Chrono(DAY_OF_MONTH) => of_month,
        Field::Chrono(DAY_OF_YEAR) => of_year,
        Field::Chrono(EPOCH_DAY) => day,
        Field::Chrono(21) => (of_month - 1) / 7 + 1,
        Field::Chrono(22) => (of_year - 1) / 7 + 1,
        Field::Chrono(MONTH_OF_YEAR) => i64::from(month),
        Field::Chrono(PROLEPTIC_MONTH) => year * 12 + i64::from(month) - 1,
        Field::Chrono(25) => {
            if year >= 1 {
                year
            } else {
                1 - year
            }
        }
        Field::Chrono(YEAR) => year,
        Field::Chrono(27) => i64::from(year >= 1),
        Field::DayOfQuarter => {
            let first = (month - 1) / 3 * 3 + 1;
            day - days_from_civil(year, first as u32, 1) + 1
        }
        Field::QuarterOfYear => i64::from((month - 1) / 3 + 1),
        Field::Julian(at) => day + JULIAN_FIELDS[at].2,
        Field::Week(kind, first, minimal) => {
            let minimal = i64::from(minimal);
            let weekday = i64::from((weekday_of(day) - first).rem_euclid(7) + 1);
            match kind {
                WeekField::DayOfWeek => weekday,
                WeekField::OfMonth => {
                    week_number(week_offset(of_month, weekday, minimal), of_month)
                }
                WeekField::OfYear => week_number(week_offset(of_year, weekday, minimal), of_year),
                WeekField::OfWeekBasedYear => {
                    let offset = week_offset(of_year, weekday, minimal);
                    let week = week_number(offset, of_year);
                    if week == 0 {
                        return date_get(day - of_year, field);
                    }
                    let next = week_number(offset, length_of_year(year) + minimal);
                    if week > 50 && week >= next {
                        week - next + 1
                    } else {
                        week
                    }
                }
                WeekField::BasedYear => {
                    let offset = week_offset(of_year, weekday, minimal);
                    let week = week_number(offset, of_year);
                    if week == 0 {
                        year - 1
                    } else {
                        year + i64::from(
                            week >= week_number(offset, length_of_year(year) + minimal),
                        )
                    }
                }
            }
        }
        Field::Chrono(_) => return Err(unsupported_field(field)),
    })
}

/// The day of a week-based year.
fn week_date(year: i64, week: i64, weekday: i64, first: i32, minimal: i32) -> i64 {
    let start = days_from_civil(year, 1, 1);
    let of_week = i64::from((weekday_of(start) - first).rem_euclid(7) + 1);
    let offset = week_offset(1, of_week, i64::from(minimal));
    let next = week_number(offset, length_of_year(year) + i64::from(minimal));
    start - offset + weekday - 1 + (week.min(next - 1) - 1) * 7
}

fn date_with(day: i64, field: Field, value: i64) -> Result<i64, ScriptError> {
    if let Field::Chrono(at) = field {
        check(at, value)?;
    } else {
        let range = date_range(day, field)?;
        if value < range[0] || value > range[3] {
            return Err(failure(format!(
                "Invalid value for {} (valid values {}): {value}",
                field.text(),
                range_text(&range)
            )));
        }
    }
    let (year, month, of_month) = civil(day);
    let moved = |days: i64| plus_days(day, days);
    match field {
        Field::Chrono(DAY_OF_WEEK | 16 | 17) | Field::DayOfQuarter => {
            moved(value - date_get(day, field)?)
        }
        Field::Chrono(DAY_OF_MONTH) => date_of(year, i64::from(month), value),
        Field::Chrono(DAY_OF_YEAR) => year_day(year, value),
        Field::Chrono(EPOCH_DAY) => Ok(value),
        Field::Chrono(21 | 22) => moved((value - date_get(day, field)?) * 7),
        Field::Chrono(MONTH_OF_YEAR) => clamped(year, value as i32, of_month),
        Field::Chrono(PROLEPTIC_MONTH) => plus_months(day, value - date_get(day, field)?),
        Field::Chrono(25) => clamped(if year >= 1 { value } else { 1 - value }, month, of_month),
        Field::Chrono(YEAR) => clamped(value, month, of_month),
        Field::Chrono(27) => {
            if value == date_get(day, field)? {
                Ok(day)
            } else {
                clamped(1 - year, month, of_month)
            }
        }
        Field::QuarterOfYear => plus_months(day, (value - date_get(day, field)?) * 3),
        Field::Julian(at) => Ok(value - JULIAN_FIELDS[at].2),
        Field::Week(kind, first, minimal) => match kind {
            WeekField::DayOfWeek => moved(value - date_get(day, field)?),
            WeekField::BasedYear => {
                let week = date_get(day, Field::Week(WeekField::OfWeekBasedYear, first, minimal))?;
                let weekday = date_get(day, Field::Week(WeekField::DayOfWeek, first, minimal))?;
                Ok(week_date(value, week, weekday, first, minimal))
            }
            _ => moved((value - date_get(day, field)?) * 7),
        },
        Field::Chrono(_) => Err(unsupported_field(field)),
    }
}

fn date_range(day: i64, field: Field) -> Result<[i64; 4], ScriptError> {
    let (year, month, _) = civil(day);
    let fixed = |max: i64| [1, 1, max, max];
    Ok(match field {
        Field::Chrono(DAY_OF_MONTH) => fixed(i64::from(length_of_month(year, month))),
        Field::Chrono(DAY_OF_YEAR) => fixed(length_of_year(year)),
        Field::Chrono(21) => fixed(if month == 2 && !is_leap_year(year) {
            4
        } else {
            5
        }),
        Field::Chrono(25) => fixed(if year <= 0 { MAX_YEAR + 1 } else { MAX_YEAR }),
        Field::DayOfQuarter => fixed(match (month - 1) / 3 {
            0 => 90 + i64::from(is_leap_year(year)),
            1 => 91,
            _ => 92,
        }),
        Field::Week(WeekField::OfWeekBasedYear, first, minimal) => {
            let based = date_get(day, Field::Week(WeekField::BasedYear, first, minimal))?;
            let start = |year| week_date(year, 1, 1, first, minimal);
            fixed((start(based + 1) - start(based)) / 7)
        }
        other => other.range(),
    })
}

fn time_get(nanos: i64, field: usize) -> Option<i64> {
    let hour = nanos / 3_600_000_000_000;
    Some(match field {
        0 => nanos % SECOND,
        NANO_OF_DAY => nanos,
        2 => nanos % SECOND / 1_000,
        3 => nanos / 1_000,
        4 => nanos % SECOND / 1_000_000,
        5 => nanos / 1_000_000,
        6 => nanos / SECOND % 60,
        7 => nanos / SECOND,
        8 => nanos / 60_000_000_000 % 60,
        9 => nanos / 60_000_000_000,
        10 => hour % 12,
        11 => (hour + 11) % 12 + 1,
        12 => hour,
        13 => (hour + 23) % 24 + 1,
        14 => hour / 12,
        _ => return None,
    })
}

fn time_with(nanos: i64, field: usize, value: i64) -> Result<i64, ScriptError> {
    check(field, value)?;
    let hour = nanos / 3_600_000_000_000;
    let at_hour = |to: i64| nanos + (to - hour) * 3_600_000_000_000;
    let second = nanos / SECOND * SECOND;
    Ok(match field {
        0 => second + value,
        NANO_OF_DAY => value,
        2 => second + value * 1_000,
        3 => value * 1_000,
        4 => second + value * 1_000_000,
        5 => value * 1_000_000,
        6 => nanos + (value - nanos / SECOND % 60) * SECOND,
        7 => nanos % SECOND + value * SECOND,
        8 => nanos + (value - nanos / 60_000_000_000 % 60) * 60_000_000_000,
        9 => nanos % 60_000_000_000 + value * 60_000_000_000,
        10 => at_hour(hour / 12 * 12 + value),
        11 => at_hour(hour / 12 * 12 + value % 12),
        12 => at_hour(value),
        13 => at_hour(value % 24),
        _ => at_hour(value * 12 + hour % 12),
    })
}

/// Nanoseconds of a unit of time, none for the ones of dates.
fn unit_nanos(unit: Unit) -> Option<i64> {
    match unit {
        Unit::Chrono(at) if at < DAYS => Some(UNITS[at].2 * SECOND + i64::from(UNITS[at].3)),
        _ => None,
    }
}

fn truncate(nanos: i64, unit: Unit) -> Result<i64, ScriptError> {
    if unit == Unit::Chrono(DAYS) {
        return Ok(0);
    }
    match unit_nanos(unit) {
        Some(step) => Ok(nanos / step * step),
        None => Err(java_error(
            "unsupported_temporal_type_exception",
            "Unit is too large to be used for truncation",
        )),
    }
}

/// Moves a local date and time by nanoseconds.
fn shift(day: i64, nanos: i64, by: i128) -> Result<(i64, i64), ScriptError> {
    let total = i128::from(nanos) + by;
    let days = i64::try_from(total.div_euclid(i128::from(DAY_NANOS))).map_err(|_| overflow())?;
    Ok((
        plus_days(day, days)?,
        total.rem_euclid(i128::from(DAY_NANOS)) as i64,
    ))
}

pub(super) fn is_offset(zone: &ZoneId) -> bool {
    zone.id() == "Z" || zone.id().starts_with(['+', '-'])
}

pub(super) fn zone_of_offset(seconds: i32) -> Result<ZoneId, ScriptError> {
    Ok(ZoneId::of_offset(stdlib::ZoneOffset::of_total_seconds(
        seconds,
    )?))
}

fn offset_text(seconds: i32) -> String {
    if seconds == 0 {
        return "Z".to_owned();
    }
    let sign = if seconds < 0 { '-' } else { '+' };
    let all = seconds.abs();
    let mut text = format!("{sign}{:02}:{:02}", all / 3_600, all / 60 % 60);
    if all % 60 != 0 {
        text.push_str(&format!(":{:02}", all % 60));
    }
    text
}

fn date_text(day: i64) -> String {
    let (year, month, day) = civil(day);
    format!("{}-{month:02}-{day:02}", year_text(year))
}

fn year_text(year: i64) -> String {
    if year < 0 {
        format!("-{:04}", -year)
    } else if year > 9_999 {
        format!("+{year}")
    } else {
        format!("{year:04}")
    }
}

/// `LocalTime.toString`, or with `full` the form of `ISO_LOCAL_TIME`.
fn time_text(nanos: i64, full: bool) -> String {
    let seconds = nanos / SECOND;
    let mut text = format!("{:02}:{:02}", seconds / 3_600, seconds / 60 % 60);
    let fraction = nanos % SECOND;
    if full || seconds % 60 != 0 || fraction != 0 {
        text.push_str(&format!(":{:02}", seconds % 60));
    }
    if fraction != 0 {
        let digits = format!("{fraction:09}");
        text.push('.');
        text.push_str(if full {
            digits.trim_end_matches('0')
        } else if fraction % 1_000_000 == 0 {
            &digits[..3]
        } else if fraction % 1_000 == 0 {
            &digits[..6]
        } else {
            &digits
        });
    }
    text
}

fn instant_text(seconds: i64, nanos: i32) -> String {
    let day = seconds.div_euclid(86_400);
    let of_day = seconds.rem_euclid(86_400) * SECOND + i64::from(nanos);
    let mut time = time_text(of_day, false);
    if of_day / SECOND % 60 == 0 && nanos == 0 {
        time.push_str(":00");
    }
    format!("{}T{time}Z", date_text(day))
}

fn duration_text(seconds: i64, nanos: i32) -> String {
    if seconds == 0 && nanos == 0 {
        return "PT0S".to_owned();
    }
    let mut effective = seconds;
    if seconds < 0 && nanos > 0 {
        effective += 1;
    }
    let (hours, minutes, rest) = (effective / 3_600, effective % 3_600 / 60, effective % 60);
    let mut text = "PT".to_owned();
    if hours != 0 {
        text.push_str(&format!("{hours}H"));
    }
    if minutes != 0 {
        text.push_str(&format!("{minutes}M"));
    }
    if rest == 0 && nanos == 0 && text.len() > 2 {
        return text;
    }
    if seconds < 0 && nanos > 0 && rest == 0 {
        text.push_str("-0");
    } else {
        text.push_str(&rest.to_string());
    }
    if nanos > 0 {
        let shown = if seconds < 0 {
            SECOND as i32 - nanos
        } else {
            nanos
        };
        text.push('.');
        text.push_str(format!("{shown:09}").trim_end_matches('0'));
    }
    text.push('S');
    text
}

fn period_text(years: i32, months: i32, days: i32) -> String {
    if years == 0 && months == 0 && days == 0 {
        return "P0D".to_owned();
    }
    let mut text = "P".to_owned();
    for (amount, letter) in [(years, 'Y'), (months, 'M'), (days, 'D')] {
        if amount != 0 {
            text.push_str(&format!("{amount}{letter}"));
        }
    }
    text
}

fn range_text(range: &[i64; 4]) -> String {
    let mut text = range[0].to_string();
    if range[0] != range[1] {
        text.push_str(&format!("/{}", range[1]));
    }
    text.push_str(&format!(" - {}", range[2]));
    if range[2] != range[3] {
        text.push_str(&format!("/{}", range[3]));
    }
    text
}

impl Field {
    pub(super) fn text(self) -> String {
        match self {
            Self::Chrono(at) => CHRONO_FIELDS[at].1.to_owned(),
            Self::DayOfQuarter => "DayOfQuarter".to_owned(),
            Self::QuarterOfYear => "QuarterOfYear".to_owned(),
            Self::Julian(at) => JULIAN_FIELDS[at].1.to_owned(),
            Self::Week(kind, first, minimal) => {
                let name = match kind {
                    WeekField::DayOfWeek => "DayOfWeek",
                    WeekField::OfMonth => "WeekOfMonth",
                    WeekField::OfYear => "WeekOfYear",
                    WeekField::OfWeekBasedYear => "WeekOfWeekBasedYear",
                    WeekField::BasedYear => "WeekBasedYear",
                };
                if (first, minimal) == (1, 4)
                    && matches!(kind, WeekField::OfWeekBasedYear | WeekField::BasedYear)
                {
                    name.to_owned()
                } else {
                    format!("{name}[{}]", week_fields_text(first, minimal))
                }
            }
        }
    }

    fn range(self) -> [i64; 4] {
        match self {
            Self::Chrono(at) => {
                let row = &CHRONO_FIELDS[at];
                [row.4, row.4, row.5, row.6]
            }
            Self::DayOfQuarter => [1, 1, 90, 92],
            Self::QuarterOfYear => [1, 1, 4, 4],
            Self::Julian(at) => {
                let row = &CHRONO_FIELDS[EPOCH_DAY];
                let by = JULIAN_FIELDS[at].2;
                [row.4 + by, row.4 + by, row.6 + by, row.6 + by]
            }
            Self::Week(kind, _, _) => match kind {
                WeekField::DayOfWeek => [1, 1, 7, 7],
                WeekField::OfMonth => [0, 1, 4, 6],
                WeekField::OfYear => [0, 1, 52, 54],
                WeekField::OfWeekBasedYear => [1, 1, 52, 53],
                WeekField::BasedYear => [MIN_YEAR, MIN_YEAR, MAX_YEAR, MAX_YEAR],
            },
        }
    }

    fn units(self) -> (Unit, Unit) {
        match self {
            Self::Chrono(at) => (
                Unit::Chrono(CHRONO_FIELDS[at].2),
                Unit::Chrono(CHRONO_FIELDS[at].3),
            ),
            Self::DayOfQuarter => (Unit::Chrono(DAYS), Unit::Quarters),
            Self::QuarterOfYear => (Unit::Quarters, Unit::Chrono(YEARS)),
            Self::Julian(_) => (Unit::Chrono(DAYS), Unit::Chrono(FOREVER)),
            Self::Week(kind, _, _) => match kind {
                WeekField::DayOfWeek => (Unit::Chrono(DAYS), Unit::Chrono(8)),
                WeekField::OfMonth => (Unit::Chrono(8), Unit::Chrono(MONTHS)),
                WeekField::OfYear => (Unit::Chrono(8), Unit::Chrono(YEARS)),
                WeekField::OfWeekBasedYear => (Unit::Chrono(8), Unit::WeekBasedYears),
                WeekField::BasedYear => (Unit::WeekBasedYears, Unit::Chrono(FOREVER)),
            },
        }
    }

    fn is_date(self) -> bool {
        !matches!(self, Self::Chrono(at) if !(DAY_OF_WEEK..INSTANT_SECONDS).contains(&at))
    }
}

fn week_fields_text(first: i32, minimal: i32) -> String {
    format!("WeekFields[{},{minimal}]", WEEKDAYS[first as usize - 1])
}

impl Unit {
    fn text(self) -> &'static str {
        match self {
            Self::Chrono(at) => UNITS[at].1,
            Self::Quarters => "Quarters",
            Self::WeekBasedYears => "WeekBasedYears",
        }
    }

    fn duration(self) -> (i64, i32) {
        match self {
            Self::Chrono(at) => (UNITS[at].2, UNITS[at].3),
            Self::Quarters => (31_556_952 / 4, 0),
            Self::WeekBasedYears => (31_556_952, 0),
        }
    }
}

impl std::fmt::Display for Temporal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::Date(day) => date_text(*day),
            Self::Time(nanos) => time_text(*nanos, false),
            Self::DateTime(day, nanos) => {
                format!("{}T{}", date_text(*day), time_text(*nanos, false))
            }
            Self::OffsetDateTime(day, nanos, offset) => format!(
                "{}T{}{}",
                date_text(*day),
                time_text(*nanos, false),
                offset_text(*offset)
            ),
            Self::OffsetTime(nanos, offset) => {
                format!("{}{}", time_text(*nanos, false), offset_text(*offset))
            }
            Self::Zoned(day, nanos, offset, zone) => {
                write!(
                    f,
                    "{}T{}{}",
                    date_text(*day),
                    time_text(*nanos, false),
                    offset_text(*offset)
                )?;
                if is_offset(zone) {
                    return Ok(());
                }
                format!("[{}]", zone.id())
            }
            Self::Instant(seconds, nanos) => instant_text(*seconds, *nanos),
            Self::Year(year) => year.to_string(),
            Self::YearMonth(year, month) => {
                format!("{}-{month:02}", year_text(i64::from(*year)))
            }
            Self::MonthDay(month, day) => format!("--{month:02}-{day:02}"),
            Self::Weekday(day) => WEEKDAYS[*day as usize - 1].to_owned(),
            Self::Month(month) => MONTH_NAMES[*month as usize - 1].to_owned(),
            Self::Offset(offset) => offset_text(*offset),
            Self::Zone(zone) => zone.id().to_owned(),
            Self::Duration(seconds, nanos) => duration_text(*seconds, *nanos),
            Self::Period(years, months, days) => period_text(*years, *months, *days),
            Self::Field(field) => field.text(),
            Self::Unit(unit) => unit.text().to_owned(),
            Self::WeekFields(first, minimal) => week_fields_text(*first, *minimal),
            Self::Range(range) => range_text(range),
            Self::Clock(seconds, nanos, zone) => format!(
                "FixedClock[{},{}]",
                instant_text(*seconds, *nanos),
                zone.id()
            ),
            Self::Query(name) => (*name).to_owned(),
            Self::IsoChronology => "ISO".to_owned(),
            Self::Parsed(day, nanos, zone) => {
                let mut text = "{},ISO".to_owned();
                if let Some(zone) = zone {
                    text.push_str(&format!(",{}", zone.id()));
                }
                if day.is_some() || nanos.is_some() {
                    text.push_str(" resolved to ");
                }
                if let Some(day) = day {
                    text.push_str(&date_text(*day));
                }
                if let Some(nanos) = nanos {
                    if day.is_some() {
                        text.push('T');
                    }
                    text.push_str(&time_text(*nanos, false));
                }
                text
            }
        };
        f.write_str(&text)
    }
}

/// `ZoneId.SHORT_IDS`.
pub(super) const SHORT_IDS: [(&str, &str); 28] = [
    ("ACT", "Australia/Darwin"),
    ("AET", "Australia/Sydney"),
    ("AGT", "America/Argentina/Buenos_Aires"),
    ("ART", "Africa/Cairo"),
    ("AST", "America/Anchorage"),
    ("BET", "America/Sao_Paulo"),
    ("BST", "Asia/Dhaka"),
    ("CAT", "Africa/Harare"),
    ("CNT", "America/St_Johns"),
    ("CST", "America/Chicago"),
    ("CTT", "Asia/Shanghai"),
    ("EAT", "Africa/Addis_Ababa"),
    ("ECT", "Europe/Paris"),
    ("EST", "-05:00"),
    ("HST", "-10:00"),
    ("IET", "America/Indiana/Indianapolis"),
    ("IST", "Asia/Kolkata"),
    ("JST", "Asia/Tokyo"),
    ("MIT", "Pacific/Apia"),
    ("MST", "-07:00"),
    ("NET", "Asia/Yerevan"),
    ("NST", "Pacific/Auckland"),
    ("PLT", "Asia/Karachi"),
    ("PNT", "America/Phoenix"),
    ("PRT", "America/Puerto_Rico"),
    ("PST", "America/Los_Angeles"),
    ("SST", "Pacific/Guadalcanal"),
    ("VST", "Asia/Ho_Chi_Minh"),
];

impl Temporal {
    /// `hashCode`.
    pub(super) fn hash_code(&self) -> i32 {
        let long = |value: i64| (value ^ ((value as u64) >> 32) as i64) as i32;
        let date = |day: i64| {
            let (year, month, of_month) = civil(day);
            let year = year as i32;
            (year & 0xFFFF_F800_u32 as i32)
                ^ year
                    .wrapping_shl(11)
                    .wrapping_add(month << 6)
                    .wrapping_add(of_month)
        };
        let zone_hash = |zone: &ZoneId| match zone.fixed_offset() {
            Some(offset) if is_offset(zone) => offset.get_total_seconds(),
            _ => super::ext::java_text_hash(zone.id()),
        };
        match self {
            Self::Date(day) => date(*day),
            Self::Time(nanos) => long(*nanos),
            Self::DateTime(day, nanos) => date(*day) ^ long(*nanos),
            Self::OffsetDateTime(day, nanos, offset) => date(*day) ^ long(*nanos) ^ offset,
            Self::OffsetTime(nanos, offset) => long(*nanos) ^ offset,
            Self::Zoned(day, nanos, offset, zone) => {
                date(*day) ^ long(*nanos) ^ offset ^ zone_hash(zone).rotate_left(3)
            }
            Self::Instant(seconds, nanos) | Self::Duration(seconds, nanos) => {
                long(*seconds).wrapping_add(nanos.wrapping_mul(51))
            }
            Self::Period(years, months, days) => years
                .wrapping_add(months.rotate_left(8))
                .wrapping_add(days.rotate_left(16)),
            Self::Year(year) => *year,
            Self::YearMonth(year, month) => year ^ (month << 27),
            Self::MonthDay(month, day) => (month << 6) + day,
            Self::Offset(offset) => *offset,
            Self::Zone(zone) => zone_hash(zone),
            other => super::ext::java_text_hash(&other.to_string()),
        }
    }

    /// The form in a response; `None` when a response cannot hold the value.
    pub(super) fn shown(&self) -> Option<String> {
        let clock = |nanos: i64| {
            let digits = format!("{:09}", nanos % SECOND);
            let digits = digits.trim_end_matches('0');
            let seconds = nanos / SECOND;
            format!(
                "{:02}:{:02}:{:02}.{digits:0<3}",
                seconds / 3_600,
                seconds / 60 % 60,
                seconds % 60
            )
        };
        Some(match self {
            Self::Time(nanos) => clock(*nanos),
            Self::DateTime(day, nanos) => format!("{}T{}Z", date_text(*day), clock(*nanos)),
            Self::OffsetDateTime(day, nanos, offset) | Self::Zoned(day, nanos, offset, _) => {
                format!(
                    "{}T{}{}",
                    date_text(*day),
                    clock(*nanos),
                    offset_text(*offset)
                )
            }
            Self::Instant(seconds, nanos) => format!(
                "{}T{}Z",
                date_text(seconds.div_euclid(86_400)),
                clock(seconds.rem_euclid(86_400) * SECOND + i64::from(*nanos))
            ),
            Self::Zone(_)
            | Self::Offset(_)
            | Self::YearMonth(..)
            | Self::MonthDay(..)
            | Self::OffsetTime(..)
            | Self::WeekFields(..)
            | Self::Range(_)
            | Self::Clock(..)
            | Self::Query(_)
            | Self::IsoChronology
            | Self::Parsed(..) => return None,
            other => other.to_string(),
        })
    }

    pub(super) fn class_name(&self) -> &'static str {
        match self {
            Self::Date(_) => "LocalDate",
            Self::Time(_) => "LocalTime",
            Self::DateTime(..) => "LocalDateTime",
            Self::OffsetDateTime(..) => "OffsetDateTime",
            Self::OffsetTime(..) => "OffsetTime",
            Self::Zoned(..) => "ZonedDateTime",
            Self::Instant(..) => "Instant",
            Self::Year(_) => "Year",
            Self::YearMonth(..) => "YearMonth",
            Self::MonthDay(..) => "MonthDay",
            Self::Weekday(_) => "DayOfWeek",
            Self::Month(_) => "Month",
            Self::Offset(_) => "ZoneOffset",
            Self::Zone(_) => "ZoneId",
            Self::Duration(..) => "Duration",
            Self::Period(..) => "Period",
            Self::Field(Field::Chrono(_)) => "ChronoField",
            Self::Field(_) => "TemporalField",
            Self::Unit(Unit::Chrono(_)) => "ChronoUnit",
            Self::Unit(_) => "TemporalUnit",
            Self::WeekFields(..) => "WeekFields",
            Self::Range(_) => "ValueRange",
            Self::Clock(..) => "Clock",
            Self::Query(_) => "TemporalQuery",
            Self::IsoChronology => "IsoChronology",
            Self::Parsed(..) => "TemporalAccessor",
        }
    }

    /// The same value of the types that all scripts have.
    pub(super) fn from_time(time: &TimeValue) -> Option<Self> {
        let nanos = |value: &stdlib::LocalTime| {
            i64::from(value.get_hour() * 3_600 + value.get_minute() * 60 + value.get_second())
                * SECOND
                + i64::from(value.get_nano())
        };
        Some(match time {
            TimeValue::Instant(value) => Self::Instant(value.get_epoch_second(), value.get_nano()),
            TimeValue::LocalDate(value) => Self::Date(value.to_epoch_day()),
            TimeValue::LocalTime(value) => Self::Time(nanos(value)),
            TimeValue::LocalDateTime(value) => Self::DateTime(
                value.to_local_date().to_epoch_day(),
                nanos(&value.to_local_time()),
            ),
            TimeValue::ZonedDateTime(value) => Self::Zoned(
                value.to_local_date().to_epoch_day(),
                nanos(&value.to_local_time()),
                value.get_offset().get_total_seconds(),
                value.get_zone(),
            ),
            TimeValue::Duration(value) => Self::Duration(value.get_seconds(), value.get_nano()),
            TimeValue::Period(value) => {
                Self::Period(value.get_years(), value.get_months(), value.get_days())
            }
            TimeValue::ZoneId(value) => Self::Zone(value.clone()),
            TimeValue::ZoneOffset(value) => Self::Offset(value.get_total_seconds()),
            TimeValue::Month(value) => Self::Month(value.value()),
            TimeValue::DayOfWeek(value) => Self::Weekday(value.value()),
            TimeValue::Formatter(_) | TimeValue::ChronoUnit(_) => return None,
        })
    }

    /// The value in the types that all scripts have, if there is one.
    pub(super) fn to_time(&self) -> Option<TimeValue> {
        let date = |day| stdlib::LocalDate::of_epoch_day(day).ok();
        let time = |nanos: i64| {
            stdlib::LocalTime::new(
                (nanos / 3_600_000_000_000) as i32,
                (nanos / 60_000_000_000 % 60) as i32,
                (nanos / SECOND % 60) as i32,
                (nanos % SECOND) as i32,
            )
            .ok()
        };
        Some(match self {
            Self::Instant(seconds, nanos) => TimeValue::Instant(
                stdlib::Instant::of_epoch_second_nano(*seconds, i64::from(*nanos)).ok()?,
            ),
            Self::Date(day) => TimeValue::LocalDate(date(*day)?),
            Self::Time(nanos) => TimeValue::LocalTime(time(*nanos)?),
            Self::DateTime(day, nanos) => {
                let (date, time) = (date(*day)?, time(*nanos)?);
                TimeValue::LocalDateTime(
                    stdlib::LocalDateTime::new(
                        date.get_year(),
                        date.get_month_value(),
                        date.get_day_of_month(),
                        time.get_hour(),
                        time.get_minute(),
                        time.get_second(),
                        time.get_nano(),
                    )
                    .ok()?,
                )
            }
            Self::Zoned(.., zone) => {
                let (seconds, nanos) = self.epoch()?;
                let instant =
                    stdlib::Instant::of_epoch_second_nano(seconds, i64::from(nanos)).ok()?;
                TimeValue::ZonedDateTime(instant.at_zone(zone))
            }
            _ => return None,
        })
    }

    fn day(&self) -> Option<i64> {
        match self {
            Self::Date(day)
            | Self::DateTime(day, _)
            | Self::OffsetDateTime(day, _, _)
            | Self::Zoned(day, ..) => Some(*day),
            Self::Parsed(day, ..) => *day,
            _ => None,
        }
    }

    fn nanos(&self) -> Option<i64> {
        match self {
            Self::Time(nanos)
            | Self::DateTime(_, nanos)
            | Self::OffsetDateTime(_, nanos, _)
            | Self::OffsetTime(nanos, _)
            | Self::Zoned(_, nanos, ..) => Some(*nanos),
            Self::Parsed(_, nanos, _) => *nanos,
            _ => None,
        }
    }

    fn offset(&self) -> Option<i32> {
        match self {
            Self::OffsetDateTime(.., offset)
            | Self::OffsetTime(_, offset)
            | Self::Zoned(_, _, offset, _)
            | Self::Offset(offset) => Some(*offset),
            Self::Parsed(_, _, Some(zone)) if is_offset(zone) => {
                zone.fixed_offset().map(|offset| offset.get_total_seconds())
            }
            _ => None,
        }
    }

    pub(super) fn zone(&self) -> Option<ZoneId> {
        match self {
            Self::Zoned(.., zone) | Self::Zone(zone) | Self::Parsed(_, _, Some(zone)) => {
                Some(zone.clone())
            }
            Self::OffsetDateTime(.., offset)
            | Self::OffsetTime(_, offset)
            | Self::Offset(offset) => zone_of_offset(*offset).ok(),
            _ => None,
        }
    }

    /// Seconds and nanoseconds since the epoch.
    pub(super) fn epoch(&self) -> Option<(i64, i32)> {
        if let Self::Instant(seconds, nanos) = self {
            return Some((*seconds, *nanos));
        }
        let (day, nanos) = (self.day()?, self.nanos()?);
        let offset = match self {
            Self::Parsed(_, _, Some(zone)) => match at_zone(day, nanos, zone, None).ok()? {
                Self::Zoned(_, _, offset, _) => offset,
                _ => return None,
            },
            _ => self.offset()?,
        };
        Some((
            day * 86_400 + nanos / SECOND - i64::from(offset),
            (nanos % SECOND) as i32,
        ))
    }

    /// The value of the same type with another local date and time.
    fn at_local(&self, day: i64, nanos: i64) -> Result<Self, ScriptError> {
        Ok(match self {
            Self::Date(_) => Self::Date(day),
            Self::Time(_) => Self::Time(nanos),
            Self::DateTime(..) => Self::DateTime(day, nanos),
            Self::OffsetDateTime(.., offset) => Self::OffsetDateTime(day, nanos, *offset),
            Self::OffsetTime(_, offset) => Self::OffsetTime(nanos, *offset),
            Self::Zoned(_, _, offset, zone) => at_zone(day, nanos, zone, Some(*offset))?,
            _ => return Err(ScriptError::TypeError),
        })
    }

    pub(super) fn get(&self, field: Field) -> Result<i64, ScriptError> {
        if let Field::Chrono(at) = field {
            if let Some(nanos) = self.nanos()
                && let Some(value) = time_get(nanos, at)
            {
                return Ok(value);
            }
            if at == OFFSET_SECONDS
                && let Some(offset) = self.offset()
            {
                return Ok(i64::from(offset));
            }
            if at == INSTANT_SECONDS
                && !matches!(self, Self::OffsetTime(..))
                && let Some((seconds, _)) = self.epoch()
            {
                return Ok(seconds);
            }
            let known = match (self, at) {
                (Self::Instant(_, nanos), 0) => Some(i64::from(*nanos)),
                (Self::Instant(_, nanos), 2) => Some(i64::from(*nanos) / 1_000),
                (Self::Instant(_, nanos), 4) => Some(i64::from(*nanos) / 1_000_000),
                (Self::Year(year) | Self::YearMonth(year, _), YEAR) => Some(i64::from(*year)),
                (Self::Year(year) | Self::YearMonth(year, _), 25) => {
                    Some(i64::from(if *year >= 1 { *year } else { 1 - *year }))
                }
                (Self::Year(year) | Self::YearMonth(year, _), 27) => Some(i64::from(*year >= 1)),
                (Self::YearMonth(year, month), PROLEPTIC_MONTH) => {
                    Some(i64::from(*year) * 12 + i64::from(*month) - 1)
                }
                (
                    Self::YearMonth(_, month) | Self::MonthDay(month, _) | Self::Month(month),
                    MONTH_OF_YEAR,
                ) => Some(i64::from(*month)),
                (Self::MonthDay(_, day), DAY_OF_MONTH) => Some(i64::from(*day)),
                (Self::Weekday(day), DAY_OF_WEEK) => Some(i64::from(*day)),
                _ => None,
            };
            if let Some(value) = known {
                return Ok(value);
            }
        }
        match self.day() {
            Some(day) => date_get(day, field),
            None => Err(unsupported_field(field)),
        }
    }

    fn range(&self, field: Field) -> Result<[i64; 4], ScriptError> {
        self.get(field)?;
        if let Some(day) = self.day()
            && field.is_date()
        {
            return date_range(day, field);
        }
        if let (Self::MonthDay(month, _), Field::Chrono(DAY_OF_MONTH)) = (self, field) {
            let least = i64::from(length_of_month(2_001, *month));
            return Ok([1, 1, least, i64::from(length_of_month(2_000, *month))]);
        }
        Ok(field.range())
    }

    pub(super) fn with(&self, field: Field, value: i64) -> Result<Self, ScriptError> {
        if let Field::Chrono(at) = field {
            if at < DAY_OF_WEEK
                && let Some(nanos) = self.nanos()
            {
                return self.at_local(self.day().unwrap_or(0), time_with(nanos, at, value)?);
            }
            match (self, at) {
                (Self::OffsetDateTime(day, nanos, _), OFFSET_SECONDS) => {
                    check(at, value)?;
                    return Ok(Self::OffsetDateTime(*day, *nanos, value as i32));
                }
                (Self::OffsetTime(nanos, _), OFFSET_SECONDS) => {
                    check(at, value)?;
                    return Ok(Self::OffsetTime(*nanos, value as i32));
                }
                (Self::Zoned(day, nanos, _, zone), OFFSET_SECONDS) => {
                    check(at, value)?;
                    return at_zone(*day, *nanos, zone, Some(value as i32));
                }
                (Self::Zoned(..) | Self::OffsetDateTime(..), INSTANT_SECONDS) => {
                    let nanos = self.nanos().unwrap_or(0) % SECOND;
                    let zone = self.zone().ok_or(ScriptError::TypeError)?;
                    return self.at_instant(value, nanos as i32, &zone);
                }
                (Self::Instant(_, nanos), INSTANT_SECONDS) => return instant(value, *nanos),
                (Self::Instant(seconds, _), 0 | 2 | 4) => {
                    let nanos = time_with(0, at, value)?;
                    return instant(*seconds, nanos as i32);
                }
                (Self::Year(_), YEAR) => return Ok(Self::Year(check(at, value)? as i32)),
                (Self::Year(year), 25) => {
                    check(at, value)?;
                    let value = value as i32;
                    return Ok(Self::Year(if *year < 1 { 1 - value } else { value }));
                }
                (Self::Year(year), 27) => {
                    check(at, value)?;
                    let same = i64::from(*year >= 1) == value;
                    return Ok(Self::Year(if same { *year } else { 1 - *year }));
                }
                (Self::YearMonth(..), _) if (MONTH_OF_YEAR..=27).contains(&at) => {
                    let Self::YearMonth(year, month) = self else {
                        return Err(ScriptError::TypeError);
                    };
                    let day = days_from_civil(i64::from(*year), *month as u32, 1);
                    let (year, month, _) = civil(date_with(day, field, value)?);
                    return Ok(Self::YearMonth(year as i32, month));
                }
                (Self::MonthDay(_, day), MONTH_OF_YEAR) => {
                    let month = check(at, value)? as i32;
                    return Ok(Self::MonthDay(
                        month,
                        (*day).min(length_of_month(2_000, month)),
                    ));
                }
                (Self::MonthDay(month, _), DAY_OF_MONTH) => return month_day(*month, value as i32),
                _ => {}
            }
        }
        match self.day() {
            Some(day) if field.is_date() => {
                self.at_local(date_with(day, field, value)?, self.nanos().unwrap_or(0))
            }
            _ => Err(unsupported_field(field)),
        }
    }

    fn at_instant(&self, seconds: i64, nanos: i32, zone: &ZoneId) -> Result<Self, ScriptError> {
        let found = at_instant(seconds, nanos, zone)?;
        let Self::Zoned(day, of_day, offset, _) = found else {
            return Err(ScriptError::TypeError);
        };
        Ok(match self {
            Self::Zoned(..) => found,
            _ => Self::OffsetDateTime(day, of_day, offset),
        })
    }

    pub(super) fn plus(&self, amount: i64, unit: Unit) -> Result<Self, ScriptError> {
        if let Some(step) = unit_nanos(unit) {
            let by = i128::from(amount) * i128::from(step);
            return match self {
                Self::Time(nanos) => Ok(Self::Time(wrap(*nanos, by))),
                Self::OffsetTime(nanos, offset) => Ok(Self::OffsetTime(wrap(*nanos, by), *offset)),
                Self::DateTime(day, nanos) => {
                    let (day, nanos) = shift(*day, *nanos, by)?;
                    Ok(Self::DateTime(day, nanos))
                }
                Self::OffsetDateTime(day, nanos, offset) => {
                    let (day, nanos) = shift(*day, *nanos, by)?;
                    Ok(Self::OffsetDateTime(day, nanos, *offset))
                }
                Self::Zoned(day, nanos, offset, zone) => {
                    let (day, nanos) =
                        shift(*day, *nanos, by - i128::from(*offset) * i128::from(SECOND))?;
                    at_instant(day * 86_400 + nanos / SECOND, (nanos % SECOND) as i32, zone)
                }
                Self::Instant(seconds, nanos) => {
                    let total = i128::from(*seconds) * i128::from(SECOND) + i128::from(*nanos) + by;
                    instant_of(total)
                }
                _ => Err(unsupported_unit(unit)),
            };
        }
        match self {
            Self::Instant(seconds, nanos) if unit == Unit::Chrono(DAYS) => instant(
                amount
                    .checked_mul(86_400)
                    .and_then(|by| seconds.checked_add(by))
                    .ok_or_else(overflow)?,
                *nanos,
            ),
            Self::Year(year) if matches!(unit, Unit::Chrono(10..=13)) => {
                let years = months_in(unit).unwrap_or(12) / 12;
                let by = amount.checked_mul(years).ok_or_else(overflow)?;
                let year = i64::from(*year).checked_add(by).ok_or_else(overflow)?;
                Ok(Self::Year(check(YEAR, year)? as i32))
            }
            Self::Year(year) if unit == Unit::Chrono(ERAS) => self.with(
                Field::Chrono(27),
                i64::from(*year >= 1)
                    .checked_add(amount)
                    .ok_or_else(overflow)?,
            ),
            Self::YearMonth(year, month)
                if matches!(unit, Unit::Chrono(MONTHS..=ERAS)) || unit == Unit::Quarters =>
            {
                let day = days_from_civil(i64::from(*year), *month as u32, 1);
                let (year, month, _) = civil(day_plus(day, amount, unit)?);
                Ok(Self::YearMonth(year as i32, month))
            }
            _ => match self.day() {
                Some(day) => self.at_local(day_plus(day, amount, unit)?, self.nanos().unwrap_or(0)),
                None => Err(unsupported_unit(unit)),
            },
        }
    }

    fn until(&self, end: &Self, unit: Unit) -> Result<i64, ScriptError> {
        let far = || overflow();
        let between = |start: i128, end: i128, step: i64| {
            i64::try_from((end - start) / i128::from(step)).map_err(|_| far())
        };
        let step = unit_nanos(unit);
        let mismatch = || {
            failure(format!(
                "Unable to obtain {} from TemporalAccessor: {end} of type {}",
                self.class_name(),
                super::ext::java_class_name(end.class_name())
            ))
        };
        match self {
            Self::Date(start) => {
                let end = end.day().ok_or_else(mismatch)?;
                days_until(*start, end, unit)
            }
            Self::Time(start) => {
                let end = end.nanos().ok_or_else(mismatch)?;
                let step = step.ok_or_else(|| unsupported_unit(unit))?;
                between(i128::from(*start), i128::from(end), step)
            }
            Self::OffsetTime(start, offset) => {
                let (Some(nanos), Some(other)) = (end.nanos(), end.offset()) else {
                    return Err(mismatch());
                };
                let step = step.ok_or_else(|| unsupported_unit(unit))?;
                let start = i128::from(*start) - i128::from(*offset) * i128::from(SECOND);
                let end = i128::from(nanos) - i128::from(other) * i128::from(SECOND);
                between(start, end, step)
            }
            Self::DateTime(day, nanos) => {
                let (Some(end_day), Some(end_nanos)) = (end.day(), end.nanos()) else {
                    return Err(mismatch());
                };
                if let Some(step) = step {
                    let start = i128::from(*day) * i128::from(DAY_NANOS) + i128::from(*nanos);
                    let end = i128::from(end_day) * i128::from(DAY_NANOS) + i128::from(end_nanos);
                    return between(start, end, step);
                }
                let mut last = end_day;
                if last > *day && end_nanos < *nanos {
                    last -= 1;
                } else if last < *day && end_nanos > *nanos {
                    last += 1;
                }
                days_until(*day, last, unit)
            }
            Self::Zoned(..) | Self::OffsetDateTime(..) | Self::Instant(..) => {
                let (Some(start), Some(other)) = (self.epoch(), end.epoch()) else {
                    return Err(mismatch());
                };
                let total = |(seconds, nanos): (i64, i32)| {
                    i128::from(seconds) * i128::from(SECOND) + i128::from(nanos)
                };
                if let Some(step) = step {
                    return between(total(start), total(other), step);
                }
                match self {
                    Self::Instant(..) if unit == Unit::Chrono(DAYS) => {
                        between(total(start), total(other), DAY_NANOS)
                    }
                    Self::Instant(..) => Err(unsupported_unit(unit)),
                    _ => {
                        let zone = self.zone().ok_or(ScriptError::TypeError)?;
                        let local = at_instant(other.0, other.1, &zone)?;
                        let (Some(day), Some(nanos)) = (self.day(), self.nanos()) else {
                            return Err(mismatch());
                        };
                        Self::DateTime(day, nanos).until(&local, unit)
                    }
                }
            }
            Self::Year(start) => {
                let years = match unit {
                    Unit::Chrono(10..=13) => months_in(unit).unwrap_or(12) / 12,
                    Unit::Chrono(ERAS) => {
                        return Ok(end.get(Field::Chrono(27))? - self.get(Field::Chrono(27))?);
                    }
                    _ => return Err(unsupported_unit(unit)),
                };
                Ok((end.get(Field::Chrono(YEAR))? - i64::from(*start)) / years)
            }
            Self::YearMonth(..) => {
                let field = Field::Chrono(PROLEPTIC_MONTH);
                match months_in(unit) {
                    Some(months) if unit != Unit::WeekBasedYears => {
                        Ok((end.get(field)? - self.get(field)?) / months)
                    }
                    _ => Err(unsupported_unit(unit)),
                }
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    fn truncated(&self, unit: Unit) -> Result<Self, ScriptError> {
        if let Self::Instant(seconds, nanos) = self {
            let of_day = seconds.rem_euclid(86_400) * SECOND + i64::from(*nanos);
            let start = seconds.div_euclid(86_400) * 86_400;
            let kept = truncate(of_day, unit)?;
            return instant(start + kept / SECOND, (kept % SECOND) as i32);
        }
        let nanos = self.nanos().ok_or(ScriptError::TypeError)?;
        self.at_local(self.day().unwrap_or(0), truncate(nanos, unit)?)
    }

    /// `compareTo` with a value of the same type.
    pub(super) fn compare(&self, other: &Self) -> Option<i32> {
        fn days(left: i64, right: i64) -> i32 {
            let (a, b) = (civil(left), civil(right));
            if a.0 != b.0 {
                (a.0 - b.0) as i32
            } else if a.1 != b.1 {
                a.1 - b.1
            } else {
                a.2 - b.2
            }
        }
        fn locals(left: (i64, i64), right: (i64, i64)) -> i32 {
            match days(left.0, right.0) {
                0 => left.1.cmp(&right.1) as i32,
                found => found,
            }
        }
        fn moments(left: (i64, i32), right: (i64, i32)) -> i32 {
            match left.0.cmp(&right.0) as i32 {
                0 => left.1 - right.1,
                found => found,
            }
        }
        Some(match (self, other) {
            (Self::Date(a), Self::Date(b)) => days(*a, *b),
            (Self::Time(a), Self::Time(b)) => a.cmp(b) as i32,
            (Self::DateTime(a, b), Self::DateTime(c, d)) => locals((*a, *b), (*c, *d)),
            (Self::OffsetDateTime(a, b, x), Self::OffsetDateTime(c, d, y)) => {
                let local = locals((*a, *b), (*c, *d));
                if x == y {
                    return Some(local);
                }
                match moments(self.epoch()?, other.epoch()?) {
                    0 => local,
                    found => found,
                }
            }
            (Self::Zoned(a, b, _, x), Self::Zoned(c, d, _, y)) => {
                match moments(self.epoch()?, other.epoch()?) {
                    0 => match locals((*a, *b), (*c, *d)) {
                        0 => x.id().cmp(y.id()) as i32,
                        found => found,
                    },
                    found => found,
                }
            }
            (Self::OffsetTime(a, x), Self::OffsetTime(b, y)) => {
                let (left, right) = (a - i64::from(*x) * SECOND, b - i64::from(*y) * SECOND);
                match left.cmp(&right) as i32 {
                    0 => a.cmp(b) as i32,
                    found => found,
                }
            }
            (Self::Instant(a, b), Self::Instant(c, d))
            | (Self::Duration(a, b), Self::Duration(c, d)) => moments((*a, *b), (*c, *d)),
            (Self::Year(a), Self::Year(b))
            | (Self::Weekday(a), Self::Weekday(b))
            | (Self::Month(a), Self::Month(b))
            | (Self::Offset(b), Self::Offset(a)) => a - b,
            (Self::YearMonth(a, b), Self::YearMonth(c, d))
            | (Self::MonthDay(a, b), Self::MonthDay(c, d)) => {
                if a == c {
                    b - d
                } else {
                    a - c
                }
            }
            (Self::Field(Field::Chrono(a)), Self::Field(Field::Chrono(b)))
            | (Self::Unit(Unit::Chrono(a)), Self::Unit(Unit::Chrono(b))) => *a as i32 - *b as i32,
            _ => return None,
        })
    }
}

fn wrap(nanos: i64, by: i128) -> i64 {
    (i128::from(nanos) + by).rem_euclid(i128::from(DAY_NANOS)) as i64
}

fn instant(seconds: i64, nanos: i32) -> Result<Temporal, ScriptError> {
    if !(-31_557_014_167_219_200..=31_556_889_864_403_199).contains(&seconds) {
        return Err(failure("Instant exceeds minimum or maximum instant"));
    }
    Ok(Temporal::Instant(seconds, nanos))
}

fn instant_of(total: i128) -> Result<Temporal, ScriptError> {
    let seconds = i64::try_from(total.div_euclid(i128::from(SECOND))).map_err(|_| overflow())?;
    instant(seconds, total.rem_euclid(i128::from(SECOND)) as i32)
}

fn duration_of(total: i128) -> Result<Temporal, ScriptError> {
    let seconds = i64::try_from(total.div_euclid(i128::from(SECOND))).map_err(|_| overflow())?;
    Ok(Temporal::Duration(
        seconds,
        total.rem_euclid(i128::from(SECOND)) as i32,
    ))
}

fn duration_nanos(seconds: i64, nanos: i32) -> i128 {
    i128::from(seconds) * i128::from(SECOND) + i128::from(nanos)
}

/// The local date and time in a zone, moved over a gap; an overlap takes `preferred` if it fits,
/// else the earlier offset.
pub(super) fn at_zone(
    day: i64,
    nanos: i64,
    zone: &ZoneId,
    preferred: Option<i32>,
) -> Result<Temporal, ScriptError> {
    let (offset, gap) = zone.offset_of_local(day, nanos / SECOND, preferred)?;
    let (day, nanos) = shift(day, nanos, i128::from(gap) * i128::from(SECOND))?;
    Ok(Temporal::Zoned(day, nanos, offset, zone.clone()))
}

pub(super) fn at_instant(seconds: i64, nanos: i32, zone: &ZoneId) -> Result<Temporal, ScriptError> {
    let moment = stdlib::Instant::of_epoch_second_nano(seconds, i64::from(nanos))?;
    let offset = zone.offset_at(&moment)?.get_total_seconds();
    let local = seconds + i64::from(offset);
    Ok(Temporal::Zoned(
        local.div_euclid(86_400),
        local.rem_euclid(86_400) * SECOND + i64::from(nanos),
        offset,
        zone.clone(),
    ))
}

fn month_day(month: i32, day: i32) -> Result<Temporal, ScriptError> {
    check(MONTH_OF_YEAR, i64::from(month))?;
    check(DAY_OF_MONTH, i64::from(day))?;
    if day > length_of_month(2_000, month) {
        return Err(failure(format!(
            "Illegal value for DayOfMonth field, value {day} is not valid for month {}",
            MONTH_NAMES[month as usize - 1]
        )));
    }
    Ok(Temporal::MonthDay(month, day))
}

fn time_of(hour: i64, minute: i64, second: i64, nano: i64) -> Result<i64, ScriptError> {
    check(12, hour)?;
    check(8, minute)?;
    check(6, second)?;
    check(0, nano)?;
    Ok((hour * 3_600 + minute * 60 + second) * SECOND + nano)
}

fn adjusted(adjuster: Adjuster, day: i64) -> Result<i64, ScriptError> {
    let (year, month, _) = civil(day);
    let first = days_from_civil(year, month as u32, 1);
    let length = i64::from(length_of_month(year, month));
    let weekday = i64::from(weekday_of(day));
    Ok(match adjuster {
        Adjuster::FirstOfMonth => first,
        Adjuster::LastOfMonth => first + length - 1,
        Adjuster::FirstOfNextMonth => first + length,
        Adjuster::FirstOfYear => days_from_civil(year, 1, 1),
        Adjuster::LastOfYear => days_from_civil(year, 12, 31),
        Adjuster::FirstOfNextYear => days_from_civil(year + 1, 1, 1),
        Adjuster::InMonth(ordinal, target) => {
            let (ordinal, target) = (i64::from(ordinal), i64::from(target));
            if ordinal >= 0 {
                let by = (target - i64::from(weekday_of(first)) + 7) % 7 + (ordinal - 1) * 7;
                plus_days(first, by)?
            } else {
                let last = first + length - 1;
                let mut by = target - i64::from(weekday_of(last));
                if by > 0 {
                    by -= 7;
                }
                plus_days(last, by - (-ordinal - 1) * 7)?
            }
        }
        Adjuster::Next(target) => {
            let by = weekday - i64::from(target);
            day + if by >= 0 { 7 - by } else { -by }
        }
        Adjuster::NextOrSame(target) => {
            let by = weekday - i64::from(target);
            day + if by > 0 { 7 - by } else { -by }
        }
        Adjuster::Previous(target) => {
            let by = i64::from(target) - weekday;
            day - if by >= 0 { 7 - by } else { -by }
        }
        Adjuster::PreviousOrSame(target) => {
            let by = i64::from(target) - weekday;
            day - if by > 0 { 7 - by } else { -by }
        }
        Adjuster::Custom(_) => day,
    })
}

fn enum_names(class: &str) -> Option<&'static [&'static str]> {
    ENUMS
        .iter()
        .find(|(name, _)| *name == class)
        .map(|(_, names)| *names)
}

/// The constant `name` of an enum class.
fn enum_constant(class: &str, name: &str) -> Option<Native> {
    let at = |names: &[&str]| names.iter().position(|one| *one == name);
    if let Some((class, names)) = ENUMS.iter().find(|(own, _)| *own == class) {
        return at(names).map(|at| Native::Constant(class, names[at]));
    }
    Some(Native::Temporal(match class {
        "DayOfWeek" => Temporal::Weekday(at(&WEEKDAYS)? as i32 + 1),
        "Month" => Temporal::Month(at(&MONTH_NAMES)? as i32 + 1),
        "ChronoUnit" => Temporal::Unit(Unit::Chrono(UNITS.iter().position(|u| u.0 == name)?)),
        "ChronoField" => Temporal::Field(Field::Chrono(
            CHRONO_FIELDS.iter().position(|field| field.0 == name)?,
        )),
        _ => return None,
    }))
}

fn enum_values(class: &str) -> Vec<Native> {
    let names: Vec<&str> = match class {
        "DayOfWeek" => WEEKDAYS.to_vec(),
        "Month" => MONTH_NAMES.to_vec(),
        "ChronoUnit" => UNITS.iter().map(|unit| unit.0).collect(),
        "ChronoField" => CHRONO_FIELDS.iter().map(|field| field.0).collect(),
        _ => enum_names(class).map(<[&str]>::to_vec).unwrap_or_default(),
    };
    names
        .into_iter()
        .filter_map(|name| enum_constant(class, name))
        .collect()
}

pub(super) fn constant(owner: &str, field: &str) -> Option<Native> {
    if let Some(found) = enum_constant(owner, field) {
        return Some(found);
    }
    if owner == "DateTimeFormatter" {
        return Formatter::iso(field).map(Native::Formatter);
    }
    let (first, last) = (CHRONO_FIELDS[EPOCH_DAY].4, CHRONO_FIELDS[EPOCH_DAY].6);
    let end = DAY_NANOS - 1;
    let max = 18 * 3_600;
    Some(Native::Temporal(match (owner, field) {
        ("LocalDate", "MIN") => Temporal::Date(first),
        ("LocalDate", "MAX") => Temporal::Date(last),
        ("LocalTime", "MIN" | "MIDNIGHT") => Temporal::Time(0),
        ("LocalTime", "MAX") => Temporal::Time(end),
        ("LocalTime", "NOON") => Temporal::Time(DAY_NANOS / 2),
        ("LocalDateTime", "MIN") => Temporal::DateTime(first, 0),
        ("LocalDateTime", "MAX") => Temporal::DateTime(last, end),
        ("OffsetDateTime", "MIN") => Temporal::OffsetDateTime(first, 0, max),
        ("OffsetDateTime", "MAX") => Temporal::OffsetDateTime(last, end, -max),
        ("OffsetTime", "MIN") => Temporal::OffsetTime(0, max),
        ("OffsetTime", "MAX") => Temporal::OffsetTime(end, -max),
        ("Instant", "EPOCH") => Temporal::Instant(0, 0),
        ("Instant", "MIN") => Temporal::Instant(-31_557_014_167_219_200, 0),
        ("Instant", "MAX") => Temporal::Instant(31_556_889_864_403_199, 999_999_999),
        ("Duration", "ZERO") => Temporal::Duration(0, 0),
        ("Period", "ZERO") => Temporal::Period(0, 0, 0),
        ("ZoneOffset", "UTC") => Temporal::Offset(0),
        ("ZoneOffset", "MIN") => Temporal::Offset(-max),
        ("ZoneOffset", "MAX") => Temporal::Offset(max),
        ("IsoFields", "DAY_OF_QUARTER") => Temporal::Field(Field::DayOfQuarter),
        ("IsoFields", "QUARTER_OF_YEAR") => Temporal::Field(Field::QuarterOfYear),
        ("IsoFields", "WEEK_OF_WEEK_BASED_YEAR") => {
            Temporal::Field(Field::Week(WeekField::OfWeekBasedYear, 1, 4))
        }
        ("IsoFields", "WEEK_BASED_YEAR") => {
            Temporal::Field(Field::Week(WeekField::BasedYear, 1, 4))
        }
        ("IsoFields", "QUARTER_YEARS") => Temporal::Unit(Unit::Quarters),
        ("IsoFields" | "WeekFields", "WEEK_BASED_YEARS") => Temporal::Unit(Unit::WeekBasedYears),
        ("WeekFields", "ISO") => Temporal::WeekFields(1, 4),
        ("WeekFields", "SUNDAY_START") => Temporal::WeekFields(7, 1),
        ("IsoChronology", "INSTANCE") => Temporal::IsoChronology,
        ("JulianFields", _) => Temporal::Field(Field::Julian(
            JULIAN_FIELDS.iter().position(|one| one.0 == field)?,
        )),
        _ => return None,
    }))
}

pub(super) fn constant_text(_class: &str, name: &str) -> String {
    name.to_owned()
}

/// `DateTimeFormatter`: a pattern, or one of the `ISO_*` constants.
#[derive(Clone, PartialEq)]
pub(crate) struct Formatter {
    pattern: Arc<str>,
    /// Name of the constant.
    constant: Option<&'static str>,
    zone: Option<ZoneId>,
    strict: bool,
}

const ISO: [(&str, &str); 15] = [
    ("BASIC_ISO_DATE", "uuuuMMdd[XX]"),
    ("ISO_DATE", "uuuu-MM-dd[XXX]"),
    ("ISO_DATE_TIME", "uuuu-MM-dd'T'~[XXX['['VV']']]"),
    ("ISO_INSTANT", "uuuu-MM-dd'T'~XXX"),
    ("ISO_LOCAL_DATE", "uuuu-MM-dd"),
    ("ISO_LOCAL_DATE_TIME", "uuuu-MM-dd'T'~"),
    ("ISO_LOCAL_TIME", "~"),
    ("ISO_OFFSET_DATE", "uuuu-MM-ddXXX"),
    ("ISO_OFFSET_DATE_TIME", "uuuu-MM-dd'T'~XXX"),
    ("ISO_OFFSET_TIME", "~XXX"),
    ("ISO_ORDINAL_DATE", "uuuu-DDD[XXX]"),
    ("ISO_TIME", "~[XXX]"),
    ("ISO_WEEK_DATE", "YYYY-'W'ww-e[XXX]"),
    ("ISO_ZONED_DATE_TIME", "uuuu-MM-dd'T'~XXX['['VV']']"),
    ("RFC_1123_DATE_TIME", "EEE, d MMM uuuu HH:mm:ss XX"),
];

impl std::fmt::Display for Formatter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.pattern)
    }
}

impl Formatter {
    fn iso(name: &str) -> Option<Self> {
        let (constant, pattern) = ISO.iter().find(|(own, _)| *own == name)?;
        Some(Self {
            pattern: Arc::from(*pattern),
            constant: Some(constant),
            zone: None,
            strict: true,
        })
    }

    pub(super) fn of_pattern(pattern: &str) -> Result<Self, ScriptError> {
        if let Some(letter) = quorix_common::dates::unknown_date_pattern_letter(pattern) {
            return Err(illegal(format!("Unknown pattern letter: {letter}")));
        }
        Ok(Self {
            pattern: Arc::from(pattern),
            constant: None,
            zone: None,
            strict: false,
        })
    }

    pub(super) fn print(&self, value: &Temporal) -> Result<String, ScriptError> {
        let moved;
        let mut value = value;
        if let Some(zone) = &self.zone
            && let Some((seconds, nanos)) = value.epoch()
        {
            moved = at_instant(seconds, nanos, zone)?;
            value = &moved;
        }
        if self.constant == Some("ISO_INSTANT") {
            let (seconds, nanos) = value
                .epoch()
                .ok_or_else(|| unsupported_field(Field::Chrono(INSTANT_SECONDS)))?;
            return Ok(instant_text(seconds, nanos));
        }
        let shown = shown_fields(value);
        let mut pattern = self.pattern.to_string();
        if self.constant.is_some() {
            // The time of the constants has as many digits as it needs.
            pattern = match value.nanos() {
                Some(nanos) => {
                    let time = time_text(nanos, true);
                    pattern
                        .replace("'~", &format!("{time}'"))
                        .replace('~', &format!("'{time}'"))
                }
                None => pattern.replace('~', "HH"),
            };
        }
        // The weeks of this one start on Monday, those of the letters on Sunday.
        if self.constant == Some("ISO_WEEK_DATE")
            && let Some(day) = value.day()
        {
            let get = |field| date_get(day, Field::Week(field, 1, 4));
            let (year, week) = (get(WeekField::BasedYear)?, get(WeekField::OfWeekBasedYear)?);
            pattern = pattern.replace(
                "YYYY-'W'ww-e",
                &format!("'{}-W{week:02}-{}'", year_text(year), weekday_of(day)),
            );
        }
        if matches!(value, Temporal::OffsetDateTime(..))
            || value.zone().is_some_and(|zone| is_offset(&zone))
        {
            pattern = pattern.replace("['['VV']']", "");
        }
        if self.constant == Some("RFC_1123_DATE_TIME") {
            pattern = pattern.replace(
                "XX",
                if value.offset() == Some(0) {
                    "'GMT'"
                } else {
                    "XX"
                },
            );
        }
        quorix_common::dates::print_date_pattern(&shown, &pattern).map_err(|field| {
            if field == "ZoneId" {
                failure(format!("Unable to extract ZoneId from temporal {value}"))
            } else {
                java_error(
                    "unsupported_temporal_type_exception",
                    format!("Unsupported field: {field}"),
                )
            }
        })
    }

    /// Day, time of day and zone that the text gives.
    pub(super) fn read(&self, text: &str) -> Result<ReadText, ScriptError> {
        let pattern = self.pattern.replace('~', "HH:mm[:ss[.\u{1}]]");
        let pattern = if self.constant == Some("RFC_1123_DATE_TIME") {
            pattern.replace("XX", if text.ends_with("GMT") { "'GMT'" } else { "XX" })
        } else {
            pattern
        };
        let fields =
            quorix_common::dates::read_date_pattern(text, &pattern).map_err(|at| match at {
                quorix_common::dates::Unread::At(at) => {
                    parse_failure(text, format!(" at index {at}"))
                }
                quorix_common::dates::Unread::Rest(at) => {
                    parse_failure(text, format!(", unparsed text found at index {at}"))
                }
            })?;
        let wrapped = |error: ScriptError| match error {
            ScriptError::Java { message, .. } => parse_failure(text, format!(": {message}")),
            other => other,
        };
        let year = fields.year;
        let month = fields.month.map(i64::from);
        let of_month = fields.day.map(i64::from);
        let mut day = None;
        if let (Some(year), Some(month), Some(of_month)) = (year, month, of_month) {
            check(MONTH_OF_YEAR, month).map_err(wrapped)?;
            check(DAY_OF_MONTH, of_month).map_err(wrapped)?;
            let of_month = if self.strict {
                of_month
            } else {
                of_month.min(i64::from(length_of_month(year, month as i32)))
            };
            day = Some(date_of(year, month, of_month).map_err(wrapped)?);
        } else if let (Some(year), Some(of_year)) = (year, fields.day_of_year) {
            day = Some(year_day(year, i64::from(of_year)).map_err(wrapped)?);
        } else if let (Some(year), Some(week), Some(weekday)) =
            (fields.week_year, fields.week, fields.weekday)
        {
            day = Some(week_date(year, i64::from(week), i64::from(weekday), 1, 4));
        }
        let mut nanos = None;
        if let Some(hour) = fields.hour {
            nanos = Some(
                time_of(
                    i64::from(hour),
                    i64::from(fields.minute.unwrap_or(0)),
                    i64::from(fields.second.unwrap_or(0)),
                    i64::from(fields.nanos.unwrap_or(0)),
                )
                .map_err(wrapped)?,
            );
        }
        let zone = match (&fields.region, fields.offset_seconds) {
            (Some(region), _) => Some(ZoneId::of(region)?),
            (None, Some(offset)) => Some(zone_of_offset(offset)?),
            (None, None) => None,
        };
        Ok(ReadText {
            day,
            nanos,
            zone,
            year,
            month: month.map(|month| month as i32),
            of_month: of_month.map(|day| day as i32),
        })
    }
}

/// What a formatter read.
pub(super) struct ReadText {
    pub(super) day: Option<i64>,
    pub(super) nanos: Option<i64>,
    pub(super) zone: Option<ZoneId>,
    year: Option<i64>,
    month: Option<i32>,
    of_month: Option<i32>,
}

impl ReadText {
    fn parsed(&self) -> Temporal {
        Temporal::Parsed(self.day, self.nanos, self.zone.clone())
    }

    fn into_class(self, class: &str, text: &str) -> Result<Temporal, ScriptError> {
        let found = match class {
            "Year" => self.year.map(|year| Temporal::Year(year as i32)),
            "YearMonth" => match (self.year, self.month) {
                (Some(year), Some(month)) => Some(Temporal::YearMonth(year as i32, month)),
                _ => None,
            },
            "MonthDay" => match (self.month, self.of_month) {
                (Some(month), Some(day)) => Some(month_day(month, day)?),
                _ => None,
            },
            _ => None,
        };
        match found {
            Some(found) => Ok(found),
            None => convert(&self.parsed(), class).map_err(|error| match error {
                ScriptError::Java { message, .. } => parse_failure(text, format!(": {message}")),
                other => other,
            }),
        }
    }
}

pub(super) fn shown_fields(value: &Temporal) -> quorix_common::dates::PatternValue {
    let mut shown = quorix_common::dates::PatternValue {
        ns_of_day: value.nanos(),
        offset_seconds: value.offset(),
        ..Default::default()
    };
    if let Some(day) = value.day() {
        let (year, month, of_month) = civil(day);
        shown.year = Some(year);
        shown.month = Some(month as u32);
        shown.day = Some(of_month as u32);
    }
    match value {
        Temporal::Year(year) => shown.year = Some(i64::from(*year)),
        Temporal::YearMonth(year, month) => {
            shown.year = Some(i64::from(*year));
            shown.month = Some(*month as u32);
        }
        Temporal::MonthDay(month, day) => {
            shown.month = Some(*month as u32);
            shown.day = Some(*day as u32);
        }
        Temporal::Month(month) => shown.month = Some(*month as u32),
        Temporal::Weekday(day) => shown.weekday = Some(*day as u32),
        Temporal::Instant(..) => shown.ns_of_second = value.epoch().map(|(_, nanos)| nanos),
        _ => {}
    }
    if let Some(zone) = value.zone() {
        shown.zone_id = Some(zone.id().to_owned());
        if let (Some((seconds, nanos)), false) = (value.epoch(), is_offset(&zone)) {
            shown.zone_name = zone.short_name(seconds, nanos);
        }
    }
    shown
}

/// `X.from(TemporalAccessor)`.
pub(super) fn convert(value: &Temporal, class: &str) -> Result<Temporal, ScriptError> {
    let (day, nanos) = (value.day(), value.nanos());
    let field = |field: usize| {
        value
            .get(Field::Chrono(field))
            .ok()
            .map(|value| value as i32)
    };
    let found = match class {
        "LocalDate" => day.map(Temporal::Date),
        "LocalTime" => nanos.map(Temporal::Time),
        "LocalDateTime" => day
            .zip(nanos)
            .map(|(day, nanos)| Temporal::DateTime(day, nanos)),
        "OffsetDateTime" => match (day, nanos, value.offset()) {
            (Some(day), Some(nanos), Some(offset)) => {
                Some(Temporal::OffsetDateTime(day, nanos, offset))
            }
            _ => None,
        },
        "OffsetTime" => nanos
            .zip(value.offset())
            .map(|(nanos, offset)| Temporal::OffsetTime(nanos, offset)),
        "ZonedDateTime" => match (day, nanos, value.zone()) {
            (Some(day), Some(nanos), Some(zone)) => {
                Some(at_zone(day, nanos, &zone, value.offset())?)
            }
            _ => None,
        },
        "Instant" => value
            .epoch()
            .map(|(seconds, nanos)| Temporal::Instant(seconds, nanos)),
        "Year" => field(YEAR).map(Temporal::Year),
        "YearMonth" => field(YEAR)
            .zip(field(MONTH_OF_YEAR))
            .map(|(year, month)| Temporal::YearMonth(year, month)),
        "MonthDay" => field(MONTH_OF_YEAR)
            .zip(field(DAY_OF_MONTH))
            .map(|(month, day)| Temporal::MonthDay(month, day)),
        "DayOfWeek" => field(DAY_OF_WEEK).map(Temporal::Weekday),
        "Month" => field(MONTH_OF_YEAR).map(Temporal::Month),
        "ZoneOffset" => value.offset().map(Temporal::Offset),
        "ZoneId" => value.zone().map(Temporal::Zone),
        "Duration" => match value {
            Temporal::Duration(..) => Some(value.clone()),
            _ => None,
        },
        "Period" => match value {
            Temporal::Period(..) => Some(value.clone()),
            _ => None,
        },
        "Chronology" => Some(Temporal::IsoChronology),
        _ => None,
    };
    found.ok_or_else(|| {
        failure(format!(
            "Unable to obtain {class} from TemporalAccessor: {value} of type {}",
            super::ext::java_class_name(value.class_name())
        ))
    })
}

impl Executor<'_, '_> {
    fn moment(&mut self, value: Temporal) -> Found {
        self.native(Native::Temporal(value)).map(Some)
    }

    /// The argument as a value of `java.time`.
    pub(super) fn temporal_arg(
        &self,
        args: &[RegValue],
        at: usize,
    ) -> Result<Temporal, ScriptError> {
        let value = arg_at(args, at)?;
        if value.is_null() {
            return Err(ScriptError::NullPointer);
        }
        self.temporal_in(value).ok_or(ScriptError::TypeError)
    }

    pub(super) fn temporal_in(&self, value: &RegValue) -> Option<Temporal> {
        match value {
            RegValue::Time(time) => Temporal::from_time(time),
            _ => match self.native_of(value)? {
                Native::Temporal(value) => Some(value.clone()),
                Native::Boxed(RegValue::Time(time)) => Temporal::from_time(time),
                Native::TimeZone(zone) => Some(Temporal::Zone(zone.clone())),
                _ => None,
            },
        }
    }

    pub(super) fn zone_arg(&self, args: &[RegValue], at: usize) -> Result<ZoneId, ScriptError> {
        self.temporal_arg(args, at)?
            .zone()
            .ok_or(ScriptError::TypeError)
    }

    fn unit_arg(&self, args: &[RegValue], at: usize) -> Result<Unit, ScriptError> {
        match self.temporal_arg(args, at)? {
            Temporal::Unit(unit) => Ok(unit),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn field_arg(&self, args: &[RegValue], at: usize) -> Result<Field, ScriptError> {
        match self.temporal_arg(args, at)? {
            Temporal::Field(field) => Ok(field),
            _ => Err(ScriptError::TypeError),
        }
    }

    /// A number, or the number of the `Month` or `DayOfWeek` given instead.
    fn ordinal_arg(&self, args: &[RegValue], at: usize) -> Result<i32, ScriptError> {
        match self.temporal_in(arg_at(args, at)?) {
            Some(Temporal::Month(value) | Temporal::Weekday(value)) => Ok(value),
            Some(_) => Err(ScriptError::TypeError),
            None => self.int_arg(args, at),
        }
    }

    pub(super) fn formatter_arg(
        &self,
        args: &[RegValue],
        at: usize,
    ) -> Result<Formatter, ScriptError> {
        match self.native_of(arg_at(args, at)?) {
            Some(Native::Formatter(formatter)) => Ok(formatter.clone()),
            _ => Formatter::of_pattern(&self.text_arg(args, at)?),
        }
    }

    /// Serves a static call of a time class that the common code refused: with the wider engine,
    /// or with the message that Java has for it.
    pub(super) fn refused_time_static(
        &mut self,
        owner: &str,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        if (owner, method) == ("ZoneOffset", "of") {
            let text = self.text_arg(args, 0)?;
            let hours: String = text
                .trim_start_matches(['+', '-'])
                .chars()
                .take_while(char::is_ascii_digit)
                .take(2)
                .collect();
            return Err(failure(match hours.parse::<i32>() {
                Ok(hours) if hours > 18 && text.starts_with(['+', '-']) => {
                    let hours = if text.starts_with('-') { -hours } else { hours };
                    format!(
                        "Zone offset hours not in valid range: value {hours} is not in the range -18 to 18"
                    )
                }
                _ => format!("Invalid ID for ZoneOffset, invalid format: {text}"),
            }));
        }
        if (owner, method) == ("Duration", "parse") {
            return Err(java_error(
                "date_time_parse_exception",
                "Text cannot be parsed to a Duration",
            ));
        }
        self.temporal_static(owner, method, args)
    }

    /// Methods of the time values that all scripts have.
    pub(super) fn temporal_of_time(
        &mut self,
        site: &CallSite,
        receiver: &RegValue,
        args: &[RegValue],
    ) -> Found {
        match self.temporal_in(receiver) {
            Some(value) => self.known_method(&value, &site.method, args),
            None => Ok(None),
        }
    }

    pub(super) fn temporal_method(
        &mut self,
        value: &Temporal,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        if let Some(found) = self.known_method(value, method, args)? {
            return Ok(Some(found));
        }
        match value.to_time() {
            Some(time) => self
                .invoke_time_method(&RegValue::Time(time), method, args)
                .map(Some),
            None => Ok(None),
        }
    }

    fn add_amount(
        &mut self,
        value: &Temporal,
        amount: &Temporal,
        sign: i64,
    ) -> Result<Temporal, ScriptError> {
        match (value, amount) {
            (Temporal::Duration(a, b), Temporal::Duration(c, d)) => {
                duration_of(duration_nanos(*a, *b) + i128::from(sign) * duration_nanos(*c, *d))
            }
            (Temporal::Period(a, b, c), Temporal::Period(x, y, z)) => {
                let sum = |own: i32, other: i32| {
                    i32::try_from(i64::from(own) + sign * i64::from(other))
                        .map_err(|_| java_error("arithmetic_exception", "integer overflow"))
                };
                Ok(Temporal::Period(sum(*a, *x)?, sum(*b, *y)?, sum(*c, *z)?))
            }
            (_, Temporal::Duration(seconds, nanos)) => {
                let mut value = value.clone();
                if *seconds != 0 {
                    value = value.plus(sign * seconds, Unit::Chrono(3))?;
                }
                if *nanos != 0 {
                    value = value.plus(sign * i64::from(*nanos), Unit::Chrono(0))?;
                }
                Ok(value)
            }
            (_, Temporal::Period(years, months, days)) => {
                let months = i64::from(*years) * 12 + i64::from(*months);
                let mut value = value.clone();
                if months != 0 {
                    value = value.plus(sign * months, Unit::Chrono(MONTHS))?;
                }
                if *days != 0 {
                    value = value.plus(sign * i64::from(*days), Unit::Chrono(DAYS))?;
                }
                Ok(value)
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    pub(super) fn adjust(
        &mut self,
        adjuster: Adjuster,
        value: &RegValue,
    ) -> Result<RegValue, ScriptError> {
        let value = self.temporal_in(value).ok_or(ScriptError::TypeError)?;
        let adjusted = self.adjusted_by(adjuster, &value)?;
        self.native(Native::Temporal(adjusted))
    }

    fn adjusted_by(
        &mut self,
        adjuster: Adjuster,
        value: &Temporal,
    ) -> Result<Temporal, ScriptError> {
        let day = value
            .day()
            .ok_or_else(|| unsupported_field(Field::Chrono(EPOCH_DAY)))?;
        let day = if let Adjuster::Custom(function) = adjuster {
            let date = self.native(Native::Temporal(Temporal::Date(day)))?;
            let moved = self.invoke_closure(function, &[date])?;
            self.temporal_in(&moved)
                .and_then(|moved| moved.day())
                .ok_or(ScriptError::TypeError)?
        } else {
            adjusted(adjuster, day)?
        };
        value.with(Field::Chrono(EPOCH_DAY), day)
    }

    /// `value.with(adjuster)`.
    fn with_adjuster(
        &mut self,
        value: &Temporal,
        adjuster: &RegValue,
    ) -> Result<Temporal, ScriptError> {
        if let Some(Native::Adjuster(adjuster)) = self.native_of(adjuster) {
            let adjuster = *adjuster;
            return self.adjusted_by(adjuster, value);
        }
        let Some(by) = self.temporal_in(adjuster) else {
            // A lambda from temporal to temporal.
            let receiver = self.native(Native::Temporal(value.clone()))?;
            let result = self.call(adjuster, &[receiver])?;
            return self.temporal_in(&result).ok_or(ScriptError::TypeError);
        };
        let set = |value: &Temporal, field: usize, to: i64| value.with(Field::Chrono(field), to);
        match &by {
            Temporal::Weekday(day) => set(value, DAY_OF_WEEK, i64::from(*day)),
            Temporal::Month(month) => set(value, MONTH_OF_YEAR, i64::from(*month)),
            Temporal::Year(year) => set(value, YEAR, i64::from(*year)),
            Temporal::YearMonth(year, month) => set(
                value,
                PROLEPTIC_MONTH,
                i64::from(*year) * 12 + i64::from(*month) - 1,
            ),
            Temporal::MonthDay(month, day) => {
                let value = set(value, MONTH_OF_YEAR, i64::from(*month))?;
                let most = value.range(Field::Chrono(DAY_OF_MONTH))?[3];
                set(&value, DAY_OF_MONTH, i64::from(*day).min(most))
            }
            Temporal::Offset(offset) => set(value, OFFSET_SECONDS, i64::from(*offset)),
            Temporal::Instant(seconds, nanos) => {
                let value = set(value, INSTANT_SECONDS, *seconds)?;
                set(&value, 0, i64::from(*nanos))
            }
            _ => {
                let mut value = value.clone();
                if let Some(day) = by.day() {
                    value = set(&value, EPOCH_DAY, day)?;
                }
                if let Some(nanos) = by.nanos() {
                    value = set(&value, NANO_OF_DAY, nanos)?;
                }
                if let Some(offset) = by.offset() {
                    value = set(&value, OFFSET_SECONDS, i64::from(offset))?;
                }
                Ok(value)
            }
        }
    }

    fn query(&mut self, query: &RegValue, value: &Temporal) -> Found {
        let Some(Temporal::Query(name)) = self.temporal_in(query) else {
            let receiver = self.native(Native::Temporal(value.clone()))?;
            return self.call(query, &[receiver]).map(Some);
        };
        let found = match name {
            "Chronology" => Some(Temporal::IsoChronology),
            "LocalDate" => value.day().map(Temporal::Date),
            "LocalTime" => value.nanos().map(Temporal::Time),
            "ZoneOffset" => value.offset().map(Temporal::Offset),
            "ZoneId" => match value {
                Temporal::Zoned(.., zone) | Temporal::Zone(zone) => {
                    Some(Temporal::Zone(zone.clone()))
                }
                _ => None,
            },
            "Zone" => value.zone().map(Temporal::Zone),
            _ => match value {
                Temporal::Date(_) => Some(Temporal::Unit(Unit::Chrono(DAYS))),
                Temporal::Year(_) => Some(Temporal::Unit(Unit::Chrono(YEARS))),
                Temporal::YearMonth(..) | Temporal::Month(_) => {
                    Some(Temporal::Unit(Unit::Chrono(MONTHS)))
                }
                Temporal::Weekday(_) => Some(Temporal::Unit(Unit::Chrono(DAYS))),
                _ if value.nanos().is_some() || matches!(value, Temporal::Instant(..)) => {
                    Some(Temporal::Unit(Unit::Chrono(0)))
                }
                _ => None,
            },
        };
        match found {
            Some(found) => self.moment(found),
            None => Ok(Some(RegValue::Null)),
        }
    }

    fn known_method(&mut self, value: &Temporal, method: &str, args: &[RegValue]) -> Found {
        let count = args.len();
        // What all of them have.
        match (method, count) {
            ("toString", 0) => return self.alloc_str_value(&value.to_string()).map(Some),
            ("equals", 1) => {
                let same = self
                    .temporal_in(&args[0])
                    .is_some_and(|other| other == *value);
                return Ok(Some(RegValue::Bool(same)));
            }
            ("compareTo", 1) => {
                let other = self.temporal_arg(args, 0)?;
                return match value.compare(&other) {
                    Some(order) => Ok(Some(RegValue::I32(order))),
                    None => Err(ScriptError::TypeError),
                };
            }
            ("isBefore" | "isAfter" | "isEqual", 1) => {
                let other = self.temporal_arg(args, 0)?;
                let order = match (value, &other) {
                    (Temporal::Zoned(..) | Temporal::OffsetDateTime(..), _) => {
                        match (value.epoch(), other.epoch()) {
                            (Some(own), Some(other)) => own.cmp(&other) as i32,
                            _ => return Err(ScriptError::TypeError),
                        }
                    }
                    (Temporal::OffsetTime(a, x), Temporal::OffsetTime(b, y)) => {
                        (a - i64::from(*x) * SECOND).cmp(&(b - i64::from(*y) * SECOND)) as i32
                    }
                    _ => value.compare(&other).ok_or(ScriptError::TypeError)?,
                };
                return Ok(Some(RegValue::Bool(match method {
                    "isBefore" => order < 0,
                    "isAfter" => order > 0,
                    _ => order == 0,
                })));
            }
            _ => {}
        }
        match value {
            Temporal::Duration(seconds, nanos) => {
                self.duration_method(value, *seconds, *nanos, method, args)
            }
            Temporal::Period(years, months, days) => {
                self.period_method(value, (*years, *months, *days), method, args)
            }
            Temporal::Field(field) => self.field_method(value, *field, method, args),
            Temporal::Unit(unit) => self.unit_method(value, *unit, method, args),
            Temporal::WeekFields(first, minimal) => {
                let kind = match method {
                    "getFirstDayOfWeek" => return self.moment(Temporal::Weekday(*first)),
                    "getMinimalDaysInFirstWeek" => return Ok(Some(RegValue::I32(*minimal))),
                    "dayOfWeek" => WeekField::DayOfWeek,
                    "weekOfMonth" => WeekField::OfMonth,
                    "weekOfYear" => WeekField::OfYear,
                    "weekOfWeekBasedYear" => WeekField::OfWeekBasedYear,
                    "weekBasedYear" => WeekField::BasedYear,
                    _ => return Ok(None),
                };
                self.moment(Temporal::Field(Field::Week(kind, *first, *minimal)))
            }
            Temporal::Range(range) => self.range_method(range, method, args),
            Temporal::Clock(seconds, nanos, zone) => match method {
                "getZone" => self.moment(Temporal::Zone(zone.clone())),
                "instant" => self.moment(Temporal::Instant(*seconds, *nanos)),
                "millis" => Ok(Some(RegValue::I64(
                    seconds * 1_000 + i64::from(*nanos) / 1_000_000,
                ))),
                _ => Ok(None),
            },
            Temporal::Query(_) => match method {
                "queryFrom" => {
                    let from = self.temporal_arg(args, 0)?;
                    let query = self.native(Native::Temporal(value.clone()))?;
                    self.query(&query, &from)
                }
                _ => Ok(None),
            },
            Temporal::IsoChronology => self.chronology_method(method, args),
            Temporal::Zone(_) | Temporal::Offset(_) => match (method, count) {
                ("getId", 0) => self.alloc_str_value(&value.to_string()).map(Some),
                ("normalized", 0) => {
                    let zone = value.zone().ok_or(ScriptError::TypeError)?;
                    match zone.fixed_offset() {
                        Some(offset) => self.moment(Temporal::Offset(offset.get_total_seconds())),
                        None => self.moment(Temporal::Zone(zone)),
                    }
                }
                ("getTotalSeconds", 0) => Ok(value.offset().map(RegValue::I32)),
                ("getDisplayName", 2) => self.alloc_str_value(&value.to_string()).map(Some),
                _ => self.accessor_method(value, method, args),
            },
            Temporal::Weekday(_) | Temporal::Month(_) => self.name_method(value, method, args),
            _ => {
                if let Some(found) = self.date_time_method(value, method, args)? {
                    return Ok(Some(found));
                }
                self.accessor_method(value, method, args)
            }
        }
    }

    /// Methods of `DayOfWeek` and `Month`.
    fn name_method(&mut self, value: &Temporal, method: &str, args: &[RegValue]) -> Found {
        let (number, count, names): (i32, i32, &[&str]) = match value {
            Temporal::Weekday(day) => (*day, 7, &WEEKDAYS),
            Temporal::Month(month) => (*month, 12, &MONTH_NAMES),
            _ => return Ok(None),
        };
        let name = names[number as usize - 1];
        let month = matches!(value, Temporal::Month(_));
        Ok(Some(match (method, args.len()) {
            ("getValue", 0) => RegValue::I32(number),
            ("ordinal", 0) => RegValue::I32(number - 1),
            ("name", 0) => self.alloc_str_value(name)?,
            ("getDisplayName", 2) => {
                let style = self.constant_arg(args, 0)?;
                let full = title(name);
                let text = match style {
                    "FULL" | "FULL_STANDALONE" => full,
                    "SHORT" | "SHORT_STANDALONE" => full[..3].to_owned(),
                    _ => full[..1].to_owned(),
                };
                self.alloc_str_value(&text)?
            }
            ("plus" | "minus", 1) => {
                let by = self.long_arg(args, 0)?.rem_euclid(i64::from(count)) as i32;
                let by = if method == "plus" { by } else { -by };
                let moved = (number - 1 + by).rem_euclid(count) + 1;
                return self.moment(if month {
                    Temporal::Month(moved)
                } else {
                    Temporal::Weekday(moved)
                });
            }
            ("length", 1) if month => {
                let leap = self.to_bool(&args[0])?;
                RegValue::I32(length_of_month(if leap { 2_000 } else { 2_001 }, number))
            }
            ("maxLength", 0) if month => RegValue::I32(length_of_month(2_000, number)),
            ("minLength", 0) if month => RegValue::I32(length_of_month(2_001, number)),
            ("firstDayOfYear", 1) if month => {
                let year = if self.to_bool(&args[0])? {
                    2_000
                } else {
                    2_001
                };
                let day = days_from_civil(year, number as u32, 1) - days_from_civil(year, 1, 1);
                RegValue::I32(day as i32 + 1)
            }
            ("firstMonthOfQuarter", 0) if month => {
                return self.moment(Temporal::Month((number - 1) / 3 * 3 + 1));
            }
            ("adjustInto", 1) => {
                let target = self.temporal_arg(args, 0)?;
                let own = self.native(Native::Temporal(value.clone()))?;
                let adjusted = self.with_adjuster(&target, &own)?;
                return self.moment(adjusted);
            }
            _ => return self.accessor_method(value, method, args),
        }))
    }

    /// The name of the enum constant in an argument.
    pub(super) fn constant_arg(
        &self,
        args: &[RegValue],
        at: usize,
    ) -> Result<&'static str, ScriptError> {
        match self.native_of(arg_at(args, at)?) {
            Some(Native::Constant(_, name)) => Ok(name),
            _ => Err(ScriptError::TypeError),
        }
    }

    /// Methods of `TemporalAccessor`.
    fn accessor_method(&mut self, value: &Temporal, method: &str, args: &[RegValue]) -> Found {
        Ok(Some(match (method, args.len()) {
            ("get", 1) => {
                let field = self.field_arg(args, 0)?;
                let found = value.get(field)?;
                RegValue::I32(i32::try_from(found).map_err(|_| {
                    java_error(
                        "unsupported_temporal_type_exception",
                        format!(
                            "Invalid field '{}' for get() method, use getLong() instead",
                            field.text()
                        ),
                    )
                })?)
            }
            ("getLong", 1) => RegValue::I64(value.get(self.field_arg(args, 0)?)?),
            ("isSupported", 1) => RegValue::Bool(match self.temporal_arg(args, 0)? {
                Temporal::Field(field) => value.get(field).is_ok(),
                Temporal::Unit(unit) => value.plus(0, unit).is_ok(),
                _ => return Err(ScriptError::TypeError),
            }),
            ("range", 1) => {
                let range = value.range(self.field_arg(args, 0)?)?;
                return self.moment(Temporal::Range(range));
            }
            ("query", 1) => return self.query(&args[0], value),
            _ => return Ok(None),
        }))
    }

    /// Methods of the classes that are a point in time or a part of one.
    fn date_time_method(&mut self, value: &Temporal, method: &str, args: &[RegValue]) -> Found {
        let count = args.len();
        let read = |field: usize| value.get(Field::Chrono(field));
        // `getX()` of one field.
        let getter = match method {
            "getYear" => Some(YEAR),
            "getMonthValue" => Some(MONTH_OF_YEAR),
            "getDayOfMonth" => Some(DAY_OF_MONTH),
            "getDayOfYear" => Some(DAY_OF_YEAR),
            "getHour" => Some(12),
            "getMinute" => Some(8),
            "getSecond" => Some(6),
            "getNano" => Some(0),
            _ => None,
        };
        if let (Some(field), 0) = (getter, count) {
            return Ok(Some(RegValue::I32(read(field)? as i32)));
        }
        let setter = match method {
            "withYear" => Some(YEAR),
            "withMonth" => Some(MONTH_OF_YEAR),
            "withDayOfMonth" => Some(DAY_OF_MONTH),
            "withDayOfYear" => Some(DAY_OF_YEAR),
            "withHour" => Some(12),
            "withMinute" => Some(8),
            "withSecond" => Some(6),
            "withNano" => Some(0),
            _ => None,
        };
        if let (Some(field), 1) = (setter, count) {
            let to = i64::from(self.ordinal_arg(args, 0)?);
            return self.moment(value.with(Field::Chrono(field), to)?);
        }
        if count == 1 {
            let (sign, unit) = match method.strip_prefix("plus") {
                Some(unit) => (1, unit),
                None => (-1, method.strip_prefix("minus").unwrap_or("-")),
            };
            if unit.is_empty() {
                let amount = self.temporal_arg(args, 0)?;
                let sum = self.add_amount(value, &amount, sign)?;
                return self.moment(sum);
            }
            if let Some(unit) = UNITS.iter().position(|row| row.1 == unit) {
                let amount = self.long_arg(args, 0)?;
                return self.moment(value.plus(sign * amount, Unit::Chrono(unit))?);
            }
        }
        let day = value.day();
        let nanos = value.nanos();
        Ok(Some(match (method, count) {
            ("plus" | "minus", 2) => {
                let amount = self.long_arg(args, 0)?;
                let amount = if method == "plus" {
                    amount
                } else {
                    amount.checked_neg().ok_or_else(overflow)?
                };
                let unit = self.unit_arg(args, 1)?;
                return self.moment(value.plus(amount, unit)?);
            }
            ("with", 1) => {
                let adjusted = self.with_adjuster(value, &args[0])?;
                return self.moment(adjusted);
            }
            ("with", 2) => {
                let field = self.field_arg(args, 0)?;
                let to = self.long_arg(args, 1)?;
                return self.moment(value.with(field, to)?);
            }
            ("until", 2) => {
                let end = self.temporal_arg(args, 0)?;
                RegValue::I64(value.until(&end, self.unit_arg(args, 1)?)?)
            }
            ("until", 1) => {
                let end = self.temporal_arg(args, 0)?;
                let (Some(start), Some(end)) = (day, end.day()) else {
                    return Err(ScriptError::TypeError);
                };
                return self.moment(period_between(start, end)?);
            }
            ("truncatedTo", 1) => return self.moment(value.truncated(self.unit_arg(args, 0)?)?),
            ("adjustInto", 1) => {
                let target = self.temporal_arg(args, 0)?;
                let own = self.native(Native::Temporal(value.clone()))?;
                let adjusted = self.with_adjuster(&target, &own)?;
                return self.moment(adjusted);
            }
            ("format", 1) => {
                let formatter = self.formatter_arg(args, 0)?;
                let text = formatter.print(value)?;
                self.alloc_str_value(&text)?
            }
            ("getMonth", 0) => return self.moment(Temporal::Month(read(MONTH_OF_YEAR)? as i32)),
            ("getDayOfWeek", 0) if !matches!(value, Temporal::Zoned(..)) => {
                return self.moment(Temporal::Weekday(read(DAY_OF_WEEK)? as i32));
            }
            ("getChronology", 0) => return self.moment(Temporal::IsoChronology),
            ("getEra", 0) => {
                let name = if read(27)? == 1 { "CE" } else { "BCE" };
                return self.native(Native::Constant("IsoEra", name)).map(Some);
            }
            ("isLeapYear", 0) => RegValue::Bool(is_leap_year(read(YEAR)?)),
            ("lengthOfMonth", 0) => {
                RegValue::I32(length_of_month(read(YEAR)?, read(MONTH_OF_YEAR)? as i32))
            }
            ("lengthOfYear", 0) => RegValue::I32(length_of_year(read(YEAR)?) as i32),
            ("toEpochDay", 0) if day.is_some() => RegValue::I64(read(EPOCH_DAY)?),
            ("toEpochMilli", 0) => {
                let (seconds, nanos) = value.epoch().ok_or(ScriptError::TypeError)?;
                let millis = i128::from(seconds) * 1_000 + i128::from(nanos / 1_000_000);
                RegValue::I64(i64::try_from(millis).map_err(|_| overflow())?)
            }
            ("getEpochSecond", 0) | ("toEpochSecond", 0) => {
                RegValue::I64(value.epoch().ok_or(ScriptError::TypeError)?.0)
            }
            ("toEpochSecond", 1) | ("toInstant", 1) => {
                let offset = self
                    .temporal_arg(args, 0)?
                    .offset()
                    .ok_or(ScriptError::TypeError)?;
                let (Some(day), Some(nanos)) = (day, nanos) else {
                    return Err(ScriptError::TypeError);
                };
                let seconds = day * 86_400 + nanos / SECOND - i64::from(offset);
                if method == "toInstant" {
                    return self.moment(Temporal::Instant(seconds, (nanos % SECOND) as i32));
                }
                RegValue::I64(seconds)
            }
            ("toInstant", 0) => {
                let (seconds, nanos) = value.epoch().ok_or(ScriptError::TypeError)?;
                return self.moment(Temporal::Instant(seconds, nanos));
            }
            ("toNanoOfDay", 0) => RegValue::I64(nanos.ok_or(ScriptError::TypeError)?),
            ("toSecondOfDay", 0) => RegValue::I32(read(7)? as i32),
            ("toLocalDate", 0) => return self.moment(convert(value, "LocalDate")?),
            ("toLocalTime", 0) => return self.moment(convert(value, "LocalTime")?),
            ("toLocalDateTime", 0) => return self.moment(convert(value, "LocalDateTime")?),
            ("toOffsetDateTime", 0) => return self.moment(convert(value, "OffsetDateTime")?),
            ("toOffsetTime", 0) => return self.moment(convert(value, "OffsetTime")?),
            ("toZonedDateTime", 0) => return self.moment(convert(value, "ZonedDateTime")?),
            ("getOffset", 0) => {
                return self.moment(Temporal::Offset(
                    value.offset().ok_or(ScriptError::TypeError)?,
                ));
            }
            ("getZone", 0) => {
                return self.moment(Temporal::Zone(value.zone().ok_or(ScriptError::TypeError)?));
            }
            ("atStartOfDay", 0) => {
                return self.moment(Temporal::DateTime(day.ok_or(ScriptError::TypeError)?, 0));
            }
            ("atStartOfDay", 1) => {
                let zone = self.zone_arg(args, 0)?;
                return self.moment(at_zone(day.ok_or(ScriptError::TypeError)?, 0, &zone, None)?);
            }
            ("atTime", 1) => {
                let time = self.temporal_arg(args, 0)?;
                let (Some(day), Some(nanos)) = (day, time.nanos()) else {
                    return Err(ScriptError::TypeError);
                };
                return self.moment(match time.offset() {
                    Some(offset) => Temporal::OffsetDateTime(day, nanos, offset),
                    None => Temporal::DateTime(day, nanos),
                });
            }
            ("atTime", 2..=4) => {
                let nanos = self.time_args(args)?;
                return self.moment(Temporal::DateTime(
                    day.ok_or(ScriptError::TypeError)?,
                    nanos,
                ));
            }
            ("atDate", 1) => {
                let date = self.temporal_arg(args, 0)?;
                let (Some(day), Some(nanos)) = (date.day(), nanos) else {
                    return Err(ScriptError::TypeError);
                };
                return self.moment(match value.offset() {
                    Some(offset) => Temporal::OffsetDateTime(day, nanos, offset),
                    None => Temporal::DateTime(day, nanos),
                });
            }
            ("atOffset", 1) => {
                let offset = self
                    .temporal_arg(args, 0)?
                    .offset()
                    .ok_or(ScriptError::TypeError)?;
                return self.moment(match value {
                    Temporal::Time(nanos) => Temporal::OffsetTime(*nanos, offset),
                    Temporal::DateTime(day, nanos) => {
                        Temporal::OffsetDateTime(*day, *nanos, offset)
                    }
                    Temporal::Instant(seconds, nanos) => convert(
                        &at_instant(*seconds, *nanos, &zone_of_offset(offset)?)?,
                        "OffsetDateTime",
                    )?,
                    _ => return Ok(None),
                });
            }
            ("atZone", 1) => {
                let zone = self.zone_arg(args, 0)?;
                return self.moment(match value {
                    Temporal::Instant(seconds, nanos) => at_instant(*seconds, *nanos, &zone)?,
                    Temporal::DateTime(day, nanos) => at_zone(*day, *nanos, &zone, None)?,
                    _ => return Ok(None),
                });
            }
            ("atZoneSameInstant" | "withZoneSameInstant", 1) => {
                let (seconds, nanos) = value.epoch().ok_or(ScriptError::TypeError)?;
                let zone = self.zone_arg(args, 0)?;
                return self.moment(at_instant(seconds, nanos, &zone)?);
            }
            ("atZoneSimilarLocal" | "withZoneSameLocal", 1) => {
                let zone = self.zone_arg(args, 0)?;
                let (Some(day), Some(nanos)) = (day, nanos) else {
                    return Err(ScriptError::TypeError);
                };
                return self.moment(at_zone(day, nanos, &zone, value.offset())?);
            }
            ("withOffsetSameLocal" | "withOffsetSameInstant", 1) => {
                let offset = self
                    .temporal_arg(args, 0)?
                    .offset()
                    .ok_or(ScriptError::TypeError)?;
                let own = value.offset().ok_or(ScriptError::TypeError)?;
                let by = if method == "withOffsetSameInstant" {
                    i128::from(offset - own) * i128::from(SECOND)
                } else {
                    0
                };
                return self.moment(match value {
                    Temporal::OffsetDateTime(day, nanos, _) => {
                        let (day, nanos) = shift(*day, *nanos, by)?;
                        Temporal::OffsetDateTime(day, nanos, offset)
                    }
                    Temporal::OffsetTime(nanos, _) => {
                        Temporal::OffsetTime(wrap(*nanos, by), offset)
                    }
                    _ => return Ok(None),
                });
            }
            ("withFixedOffsetZone", 0) => {
                let (Some(day), Some(nanos), Some(offset)) = (day, nanos, value.offset()) else {
                    return Err(ScriptError::TypeError);
                };
                let zone = zone_of_offset(offset)?;
                return self.moment(Temporal::Zoned(day, nanos, offset, zone));
            }
            ("withEarlierOffsetAtOverlap" | "withLaterOffsetAtOverlap", 0) => {
                let Temporal::Zoned(day, nanos, _, zone) = value else {
                    return Ok(None);
                };
                let offsets = zone.offsets_of_local(*day, nanos / SECOND)?;
                let offset = if method == "withEarlierOffsetAtOverlap" {
                    offsets.0
                } else {
                    offsets.1
                };
                return self.moment(Temporal::Zoned(*day, *nanos, offset, zone.clone()));
            }
            _ => return self.year_method(value, method, args),
        }))
    }

    /// Methods of `Year`, `YearMonth` and `MonthDay`.
    fn year_method(&mut self, value: &Temporal, method: &str, args: &[RegValue]) -> Found {
        let count = args.len();
        let found = match value {
            Temporal::Year(year) => {
                let long = i64::from(*year);
                match (method, count) {
                    ("getValue", 0) => return Ok(Some(RegValue::I32(*year))),
                    ("isLeap", 0) => return Ok(Some(RegValue::Bool(is_leap_year(long)))),
                    ("length", 0) => {
                        return Ok(Some(RegValue::I32(length_of_year(long) as i32)));
                    }
                    ("isValidMonthDay", 1) => match self.temporal_arg(args, 0)? {
                        Temporal::MonthDay(month, day) => {
                            let valid = day <= length_of_month(long, month);
                            return Ok(Some(RegValue::Bool(valid)));
                        }
                        _ => return Err(ScriptError::TypeError),
                    },
                    ("atDay", 1) => {
                        Temporal::Date(year_day(long, i64::from(self.int_arg(args, 0)?))?)
                    }
                    ("atMonth", 1) => {
                        let month = self.ordinal_arg(args, 0)?;
                        check(MONTH_OF_YEAR, i64::from(month))?;
                        Temporal::YearMonth(*year, month)
                    }
                    ("atMonthDay", 1) => match self.temporal_arg(args, 0)? {
                        Temporal::MonthDay(month, day) => {
                            Temporal::Date(clamped(long, month, day)?)
                        }
                        _ => return Err(ScriptError::TypeError),
                    },
                    _ => return Ok(None),
                }
            }
            Temporal::YearMonth(year, month) => {
                let long = i64::from(*year);
                match (method, count) {
                    ("isValidDay", 1) => {
                        let day = self.int_arg(args, 0)?;
                        let valid = day >= 1 && day <= length_of_month(long, *month);
                        return Ok(Some(RegValue::Bool(valid)));
                    }
                    ("atDay", 1) => Temporal::Date(date_of(
                        long,
                        i64::from(*month),
                        i64::from(self.int_arg(args, 0)?),
                    )?),
                    ("atEndOfMonth", 0) => Temporal::Date(clamped(long, *month, 31)?),
                    _ => return Ok(None),
                }
            }
            Temporal::MonthDay(month, day) => match (method, count) {
                ("isValidYear", 1) => {
                    let year = i64::from(self.int_arg(args, 0)?);
                    let valid = *day <= length_of_month(year, *month);
                    return Ok(Some(RegValue::Bool(valid)));
                }
                ("atYear", 1) => {
                    let year = i64::from(self.int_arg(args, 0)?);
                    Temporal::Date(clamped(year, *month, *day)?)
                }
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        self.moment(found)
    }

    /// Hour, minute and the optional second and nanosecond.
    fn time_args(&self, args: &[RegValue]) -> Result<i64, ScriptError> {
        let part = |at: usize| {
            if at < args.len() {
                self.int_arg(args, at).map(i64::from)
            } else {
                Ok(0)
            }
        };
        time_of(part(0)?, part(1)?, part(2)?, part(3)?)
    }

    fn duration_method(
        &mut self,
        value: &Temporal,
        seconds: i64,
        nanos: i32,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let total = duration_nanos(seconds, nanos);
        let whole = |by: i128| -> Result<RegValue, ScriptError> {
            i64::try_from(total / by)
                .map(RegValue::I64)
                .map_err(|_| overflow())
        };
        let made = match (method, args.len()) {
            ("getSeconds", 0) => return Ok(Some(RegValue::I64(seconds))),
            ("getNano", 0) => return Ok(Some(RegValue::I32(nanos))),
            ("isZero", 0) => return Ok(Some(RegValue::Bool(total == 0))),
            ("isNegative", 0) => return Ok(Some(RegValue::Bool(total < 0))),
            ("toDays", 0) => return Ok(Some(RegValue::I64(seconds / 86_400))),
            ("toHours", 0) => return Ok(Some(RegValue::I64(seconds / 3_600))),
            ("toMinutes", 0) => return Ok(Some(RegValue::I64(seconds / 60))),
            ("toSeconds", 0) => return Ok(Some(RegValue::I64(seconds))),
            ("toMillis", 0) => return whole(1_000_000).map(Some),
            ("toNanos", 0) => return whole(1).map(Some),
            ("abs", 0) => duration_of(total.abs())?,
            ("negated", 0) => duration_of(-total)?,
            ("multipliedBy", 1) => {
                let by = i128::from(self.long_arg(args, 0)?);
                duration_of(total.checked_mul(by).ok_or_else(overflow)?)?
            }
            ("dividedBy", 1) => {
                let by = i128::from(self.long_arg(args, 0)?);
                if by == 0 {
                    return Err(java_error("arithmetic_exception", "Cannot divide by zero"));
                }
                duration_of(total / by)?
            }
            ("withSeconds", 1) => Temporal::Duration(self.long_arg(args, 0)?, nanos),
            ("withNanos", 1) => {
                let to = check(0, i64::from(self.int_arg(args, 0)?))?;
                Temporal::Duration(seconds, to as i32)
            }
            ("plus" | "minus", 1) => {
                let amount = self.temporal_arg(args, 0)?;
                let sign = if method == "plus" { 1 } else { -1 };
                self.add_amount(value, &amount, sign)?
            }
            ("plus" | "minus", 2) => {
                let by = duration_in(self.long_arg(args, 0)?, self.unit_arg(args, 1)?)?;
                duration_of(if method == "plus" {
                    total + by
                } else {
                    total - by
                })?
            }
            ("addTo" | "subtractFrom", 1) => {
                let target = self.temporal_arg(args, 0)?;
                let sign = if method == "addTo" { 1 } else { -1 };
                self.add_amount(&target, value, sign)?
            }
            ("get", 1) => {
                return match self.unit_arg(args, 0)? {
                    Unit::Chrono(3) => Ok(Some(RegValue::I64(seconds))),
                    Unit::Chrono(0) => Ok(Some(RegValue::I64(i64::from(nanos)))),
                    unit => Err(unsupported_unit(unit)),
                };
            }
            ("getUnits", 0) => return self.unit_list(&[3, 0]),
            (_, 1) => {
                let (sign, unit) = match method.strip_prefix("plus") {
                    Some(unit) => (1, unit),
                    None => (-1, method.strip_prefix("minus").unwrap_or("-")),
                };
                let Some(unit) = UNITS.iter().position(|row| row.1 == unit) else {
                    return Ok(None);
                };
                let by = duration_in(self.long_arg(args, 0)?, Unit::Chrono(unit))?;
                duration_of(total + sign * by)?
            }
            _ => return Ok(None),
        };
        self.moment(made)
    }

    fn unit_list(&mut self, units: &[usize]) -> Found {
        let mut items = Vec::with_capacity(units.len());
        for unit in units {
            let value = self.native(Native::Temporal(Temporal::Unit(Unit::Chrono(*unit))))?;
            items.push(self.boxed(value)?);
        }
        self.list_from_items(items).map(Some)
    }

    fn period_method(
        &mut self,
        value: &Temporal,
        (years, months, days): (i32, i32, i32),
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let int = |value: i64| {
            i32::try_from(value).map_err(|_| java_error("arithmetic_exception", "integer overflow"))
        };
        let made = match (method, args.len()) {
            ("getYears", 0) => return Ok(Some(RegValue::I32(years))),
            ("getMonths", 0) => return Ok(Some(RegValue::I32(months))),
            ("getDays", 0) => return Ok(Some(RegValue::I32(days))),
            ("getChronology", 0) => Temporal::IsoChronology,
            ("isZero", 0) => {
                let zero = (years, months, days) == (0, 0, 0);
                return Ok(Some(RegValue::Bool(zero)));
            }
            ("isNegative", 0) => {
                return Ok(Some(RegValue::Bool(years < 0 || months < 0 || days < 0)));
            }
            ("toTotalMonths", 0) => {
                return Ok(Some(RegValue::I64(
                    i64::from(years) * 12 + i64::from(months),
                )));
            }
            ("normalized", 0) => {
                let total = i64::from(years) * 12 + i64::from(months);
                Temporal::Period(int(total / 12)?, (total % 12) as i32, days)
            }
            ("multipliedBy" | "negated", _) => {
                let by = if method == "negated" {
                    -1
                } else {
                    i64::from(self.int_arg(args, 0)?)
                };
                Temporal::Period(
                    int(i64::from(years) * by)?,
                    int(i64::from(months) * by)?,
                    int(i64::from(days) * by)?,
                )
            }
            ("withYears", 1) => Temporal::Period(self.int_arg(args, 0)?, months, days),
            ("withMonths", 1) => Temporal::Period(years, self.int_arg(args, 0)?, days),
            ("withDays", 1) => Temporal::Period(years, months, self.int_arg(args, 0)?),
            ("plus" | "minus", 1) => {
                let amount = self.temporal_arg(args, 0)?;
                if !matches!(amount, Temporal::Period(..)) {
                    return Err(failure(
                        "Unit must be Years, Months or Days, but was Seconds",
                    ));
                }
                self.add_amount(value, &amount, if method == "plus" { 1 } else { -1 })?
            }
            (
                "plusYears" | "plusMonths" | "plusDays" | "minusYears" | "minusMonths"
                | "minusDays",
                1,
            ) => {
                let mut by = self.long_arg(args, 0)?;
                if method.starts_with("minus") {
                    by = -by;
                }
                let mut parts = [years, months, days];
                let at = match method
                    .trim_start_matches("plus")
                    .trim_start_matches("minus")
                {
                    "Years" => 0,
                    "Months" => 1,
                    _ => 2,
                };
                parts[at] = int(i64::from(parts[at]).checked_add(by).ok_or_else(overflow)?)?;
                Temporal::Period(parts[0], parts[1], parts[2])
            }
            ("addTo" | "subtractFrom", 1) => {
                let target = self.temporal_arg(args, 0)?;
                self.add_amount(&target, value, if method == "addTo" { 1 } else { -1 })?
            }
            ("get", 1) => {
                return match self.unit_arg(args, 0)? {
                    Unit::Chrono(YEARS) => Ok(Some(RegValue::I64(i64::from(years)))),
                    Unit::Chrono(MONTHS) => Ok(Some(RegValue::I64(i64::from(months)))),
                    Unit::Chrono(DAYS) => Ok(Some(RegValue::I64(i64::from(days)))),
                    unit => Err(unsupported_unit(unit)),
                };
            }
            ("getUnits", 0) => return self.unit_list(&[YEARS, MONTHS, DAYS]),
            _ => return Ok(None),
        };
        self.moment(made)
    }

    fn field_method(
        &mut self,
        value: &Temporal,
        field: Field,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let (base, range) = field.units();
        Ok(Some(match (method, args.len()) {
            ("name" | "ordinal", 0) => {
                let Field::Chrono(at) = field else {
                    return Ok(None);
                };
                if method == "ordinal" {
                    RegValue::I32(at as i32)
                } else {
                    self.alloc_str_value(CHRONO_FIELDS[at].0)?
                }
            }
            ("getDisplayName", 1) => self.alloc_str_value(&value.to_string())?,
            ("getBaseUnit", 0) => return self.moment(Temporal::Unit(base)),
            ("getRangeUnit", 0) => return self.moment(Temporal::Unit(range)),
            ("isDateBased", 0) => RegValue::Bool(field.is_date()),
            ("isTimeBased", 0) => {
                RegValue::Bool(matches!(field, Field::Chrono(at) if at < DAY_OF_WEEK))
            }
            ("range", 0) => return self.moment(Temporal::Range(field.range())),
            ("rangeRefinedBy", 1) => {
                let range = self.temporal_arg(args, 0)?.range(field)?;
                return self.moment(Temporal::Range(range));
            }
            ("getFrom", 1) => RegValue::I64(self.temporal_arg(args, 0)?.get(field)?),
            ("isSupportedBy", 1) => RegValue::Bool(self.temporal_arg(args, 0)?.get(field).is_ok()),
            ("adjustInto", 2) => {
                let target = self.temporal_arg(args, 0)?;
                let to = self.long_arg(args, 1)?;
                return self.moment(target.with(field, to)?);
            }
            ("checkValidValue" | "checkValidIntValue", 1) => {
                let Field::Chrono(at) = field else {
                    return Ok(None);
                };
                let checked = check(at, self.long_arg(args, 0)?)?;
                if method == "checkValidValue" {
                    RegValue::I64(checked)
                } else {
                    RegValue::I32(checked as i32)
                }
            }
            _ => return Ok(None),
        }))
    }

    fn unit_method(
        &mut self,
        value: &Temporal,
        unit: Unit,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let date = !matches!(unit, Unit::Chrono(at) if at < DAYS || at == FOREVER);
        Ok(Some(match (method, args.len()) {
            ("name" | "ordinal", 0) => {
                let Unit::Chrono(at) = unit else {
                    return Ok(None);
                };
                if method == "ordinal" {
                    RegValue::I32(at as i32)
                } else {
                    self.alloc_str_value(UNITS[at].0)?
                }
            }
            ("getDuration", 0) => {
                let (seconds, nanos) = unit.duration();
                return self.moment(Temporal::Duration(seconds, nanos));
            }
            ("isDateBased", 0) => RegValue::Bool(date),
            ("isTimeBased", 0) => RegValue::Bool(matches!(unit, Unit::Chrono(at) if at < DAYS)),
            ("isDurationEstimated", 0) => {
                RegValue::Bool(!matches!(unit, Unit::Chrono(at) if at < DAYS))
            }
            ("isSupportedBy", 1) => {
                RegValue::Bool(self.temporal_arg(args, 0)?.plus(0, unit).is_ok())
            }
            ("between", 2) => {
                let start = self.temporal_arg(args, 0)?;
                let end = self.temporal_arg(args, 1)?;
                RegValue::I64(start.until(&end, unit)?)
            }
            ("addTo", 2) => {
                let target = self.temporal_arg(args, 0)?;
                let amount = self.long_arg(args, 1)?;
                return self.moment(target.plus(amount, unit)?);
            }
            _ => {
                let _ = value;
                return Ok(None);
            }
        }))
    }

    fn range_method(&mut self, range: &[i64; 4], method: &str, args: &[RegValue]) -> Found {
        let int = range[0] >= i64::from(i32::MIN) && range[3] <= i64::from(i32::MAX);
        Ok(Some(match (method, args.len()) {
            ("getMinimum", 0) => RegValue::I64(range[0]),
            ("getLargestMinimum", 0) => RegValue::I64(range[1]),
            ("getSmallestMaximum", 0) => RegValue::I64(range[2]),
            ("getMaximum", 0) => RegValue::I64(range[3]),
            ("isFixed", 0) => RegValue::Bool(range[0] == range[1] && range[2] == range[3]),
            ("isIntValue", 0) => RegValue::Bool(int),
            ("isValidValue" | "isValidIntValue", 1) => {
                let value = self.long_arg(args, 0)?;
                RegValue::Bool(
                    value >= range[0] && value <= range[3] && (method == "isValidValue" || int),
                )
            }
            ("checkValidValue" | "checkValidIntValue", 2) => {
                let value = self.long_arg(args, 0)?;
                if value < range[0] || value > range[3] {
                    let field = self.field_arg(args, 1)?;
                    return Err(failure(format!(
                        "Invalid value for {} (valid values {}): {value}",
                        field.text(),
                        range_text(range)
                    )));
                }
                if method == "checkValidValue" {
                    RegValue::I64(value)
                } else {
                    RegValue::I32(value as i32)
                }
            }
            _ => return Ok(None),
        }))
    }

    fn chronology_method(&mut self, method: &str, args: &[RegValue]) -> Found {
        // An era in front makes the year one of that era.
        let era = match args.first() {
            Some(first) => match self.native_of(first) {
                Some(Native::Constant("IsoEra", name)) => Some(*name),
                _ => None,
            },
            None => None,
        };
        let rest = if era.is_some() { &args[1..] } else { args };
        let year_at = |own: &Self, at: usize| -> Result<i64, ScriptError> {
            let year = i64::from(own.int_arg(rest, at)?);
            Ok(if era == Some("BCE") { 1 - year } else { year })
        };
        let made = match (method, rest.len()) {
            ("getId", 0) => return self.alloc_str_value("ISO").map(Some),
            ("getCalendarType", 0) => return self.alloc_str_value("iso8601").map(Some),
            ("getDisplayName", 2) => return self.alloc_str_value("ISO").map(Some),
            ("isLeapYear", 1) => {
                return Ok(Some(RegValue::Bool(is_leap_year(self.long_arg(args, 0)?))));
            }
            ("prolepticYear", 1) => return Ok(Some(RegValue::I32(year_at(self, 0)? as i32))),
            ("eraOf", 1) => {
                let name = match self.int_arg(args, 0)? {
                    0 => "BCE",
                    1 => "CE",
                    other => return Err(failure(format!("Invalid era: {other}"))),
                };
                return self.native(Native::Constant("IsoEra", name)).map(Some);
            }
            ("eras", 0) => {
                let mut items = Vec::new();
                for native in enum_values("IsoEra") {
                    let value = self.native(native)?;
                    items.push(self.boxed(value)?);
                }
                return self.list_from_items(items).map(Some);
            }
            ("range", 1) => Temporal::Range(self.field_arg(args, 0)?.range()),
            ("date", 1) => convert(&self.temporal_arg(args, 0)?, "LocalDate")?,
            ("date", 3) => Temporal::Date(date_of(
                year_at(self, 0)?,
                i64::from(self.int_arg(rest, 1)?),
                i64::from(self.int_arg(rest, 2)?),
            )?),
            ("dateYearDay", 2) => Temporal::Date(year_day(
                year_at(self, 0)?,
                i64::from(self.int_arg(rest, 1)?),
            )?),
            ("dateEpochDay", 1) => Temporal::Date(plus_days(0, self.long_arg(args, 0)?)?),
            ("localDateTime", 1) => convert(&self.temporal_arg(args, 0)?, "LocalDateTime")?,
            ("zonedDateTime", 1) => convert(&self.temporal_arg(args, 0)?, "ZonedDateTime")?,
            ("zonedDateTime", 2) => {
                let (seconds, nanos) = self
                    .temporal_arg(args, 0)?
                    .epoch()
                    .ok_or(ScriptError::TypeError)?;
                at_instant(seconds, nanos, &self.zone_arg(args, 1)?)?
            }
            ("period", 3) => Temporal::Period(
                self.int_arg(args, 0)?,
                self.int_arg(args, 1)?,
                self.int_arg(args, 2)?,
            ),
            _ => return Ok(None),
        };
        self.moment(made)
    }

    pub(super) fn formatter_method(
        &mut self,
        formatter: &Formatter,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        Ok(Some(match (method, args.len()) {
            ("format", 1) => {
                let value = self.temporal_arg(args, 0)?;
                let text = formatter.print(&value)?;
                self.alloc_str_value(&text)?
            }
            ("parse", 1) => {
                let text = self.text_arg(args, 0)?;
                let parsed = formatter.read(&text)?.parsed();
                return self.moment(parsed);
            }
            ("parse", 2) => {
                let text = self.text_arg(args, 0)?;
                let parsed = formatter.read(&text)?.parsed();
                return self.query(&args[1], &parsed);
            }
            ("getZone", 0) => match &formatter.zone {
                Some(zone) => return self.moment(Temporal::Zone(zone.clone())),
                None => RegValue::Null,
            },
            ("getChronology", 0) => {
                if formatter.constant.is_some() {
                    return self.moment(Temporal::IsoChronology);
                }
                RegValue::Null
            }
            ("getResolverStyle", 0) => {
                let name = if formatter.strict { "STRICT" } else { "SMART" };
                return self
                    .native(Native::Constant("ResolverStyle", name))
                    .map(Some);
            }
            ("withZone", 1) => {
                let mut made = formatter.clone();
                made.zone = Some(self.zone_arg(args, 0)?);
                return self.native(Native::Formatter(made)).map(Some);
            }
            ("withResolverStyle", 1) => {
                let mut made = formatter.clone();
                made.strict = self.constant_arg(args, 0)? == "STRICT";
                return self.native(Native::Formatter(made)).map(Some);
            }
            ("withLocale" | "withChronology", 1) => {
                return self.native(Native::Formatter(formatter.clone())).map(Some);
            }
            _ => return Ok(None),
        }))
    }

    pub(super) fn temporal_static(
        &mut self,
        owner: &str,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let count = args.len();
        let is_enum = matches!(owner, "DayOfWeek" | "Month" | "ChronoUnit" | "ChronoField")
            || enum_names(owner).is_some();
        if is_enum {
            match (method, count) {
                ("valueOf", 1) => {
                    let name = self.text_arg(args, 0)?;
                    let native = enum_constant(owner, &name).ok_or_else(|| {
                        illegal(format!(
                            "No enum constant {}.{name}",
                            super::ext::java_class_name(owner)
                        ))
                    })?;
                    return self.native(native).map(Some);
                }
                ("values", 0) => {
                    let mut items = Vec::new();
                    for native in enum_values(owner) {
                        let value = self.native(native)?;
                        items.push(self.boxed(value)?);
                    }
                    return self.list_from_items(items).map(Some);
                }
                ("of", 1) if matches!(owner, "DayOfWeek" | "Month" | "IsoEra") => {
                    let number = self.int_arg(args, 0)?;
                    let least = i32::from(owner != "IsoEra");
                    let mut all = enum_values(owner);
                    let at = usize::try_from(number - least).unwrap_or(usize::MAX);
                    if at >= all.len() {
                        return Err(failure(format!("Invalid value for {owner}: {number}")));
                    }
                    let native = all.swap_remove(at);
                    return self.native(native).map(Some);
                }
                _ => {}
            }
        }
        if (method, count) == ("from", 1)
            && matches!(
                owner,
                "LocalDate"
                    | "LocalTime"
                    | "LocalDateTime"
                    | "OffsetDateTime"
                    | "OffsetTime"
                    | "ZonedDateTime"
                    | "Instant"
                    | "Year"
                    | "YearMonth"
                    | "MonthDay"
                    | "DayOfWeek"
                    | "Month"
                    | "ZoneId"
                    | "ZoneOffset"
                    | "Duration"
                    | "Period"
                    | "Chronology"
                    | "ChronoLocalDate"
                    | "ChronoLocalDateTime"
                    | "ChronoZonedDateTime"
            )
        {
            let class = match owner {
                "ChronoLocalDate" => "LocalDate",
                "ChronoLocalDateTime" => "LocalDateTime",
                "ChronoZonedDateTime" => "ZonedDateTime",
                other => other,
            };
            let from = self.temporal_arg(args, 0)?;
            return self.moment(convert(&from, class)?);
        }
        if (method, count) == ("parse", 2) {
            let text = self.text_arg(args, 0)?;
            let formatter = self.formatter_arg(args, 1)?;
            let read = formatter.read(&text)?;
            return self.moment(read.into_class(owner, &text)?);
        }
        let iso = match (owner, method, count) {
            ("LocalDate", "parse", 1) => Some("ISO_LOCAL_DATE"),
            ("LocalTime", "parse", 1) => Some("ISO_LOCAL_TIME"),
            ("LocalDateTime", "parse", 1) => Some("ISO_LOCAL_DATE_TIME"),
            ("ZonedDateTime", "parse", 1) => Some("ISO_ZONED_DATE_TIME"),
            ("Instant", "parse", 1) => Some("ISO_INSTANT"),
            _ => None,
        };
        if let Some(name) = iso {
            let text = self.text_arg(args, 0)?;
            let formatter = Formatter::iso(name).ok_or(ScriptError::IllegalState)?;
            return self.moment(formatter.read(&text)?.into_class(owner, &text)?);
        }
        if (method, count) == ("timeLineOrder", 0) {
            return Ok(Some(RegValue::Comparator(Box::new(
                ComparatorState::Natural,
            ))));
        }
        let int = |own: &Self, at: usize| own.int_arg(args, at).map(i64::from);
        let made = match (owner, method, count) {
            ("LocalDate", "of", 3) => {
                let month = i64::from(self.ordinal_arg(args, 1)?);
                Temporal::Date(date_of(int(self, 0)?, month, int(self, 2)?)?)
            }
            ("LocalDate", "ofYearDay", 2) => {
                Temporal::Date(year_day(int(self, 0)?, int(self, 1)?)?)
            }
            ("LocalDate", "ofEpochDay", 1) => {
                Temporal::Date(check(EPOCH_DAY, self.long_arg(args, 0)?)?)
            }
            ("LocalTime", "of", 2..=4) => Temporal::Time(self.time_args(args)?),
            ("LocalTime", "ofNanoOfDay", 1) => {
                Temporal::Time(check(NANO_OF_DAY, self.long_arg(args, 0)?)?)
            }
            ("LocalTime", "ofSecondOfDay", 1) => {
                Temporal::Time(check(7, self.long_arg(args, 0)?)? * SECOND)
            }
            ("LocalDateTime", "of", 2) => {
                let (date, time) = (self.temporal_arg(args, 0)?, self.temporal_arg(args, 1)?);
                match (date.day(), time.nanos()) {
                    (Some(day), Some(nanos)) => Temporal::DateTime(day, nanos),
                    _ => return Err(ScriptError::TypeError),
                }
            }
            ("LocalDateTime", "of", 5..=7) => {
                let month = i64::from(self.ordinal_arg(args, 1)?);
                let day = date_of(int(self, 0)?, month, int(self, 2)?)?;
                Temporal::DateTime(day, self.time_args(&args[3..])?)
            }
            ("LocalDateTime", "ofEpochSecond", 3) => {
                let seconds = self.long_arg(args, 0)?;
                let nanos = check(0, int(self, 1)?)?;
                let offset = self
                    .temporal_arg(args, 2)?
                    .offset()
                    .ok_or(ScriptError::TypeError)?;
                let local = seconds
                    .checked_add(i64::from(offset))
                    .ok_or_else(overflow)?;
                Temporal::DateTime(
                    plus_days(local.div_euclid(86_400), 0)?,
                    local.rem_euclid(86_400) * SECOND + nanos,
                )
            }
            (
                "LocalDateTime" | "OffsetDateTime" | "OffsetTime" | "ZonedDateTime",
                "ofInstant",
                2,
            ) => {
                let (seconds, nanos) = self
                    .temporal_arg(args, 0)?
                    .epoch()
                    .ok_or(ScriptError::TypeError)?;
                let zone = self.zone_arg(args, 1)?;
                convert(&at_instant(seconds, nanos, &zone)?, owner)?
            }
            ("OffsetDateTime", "of", 2) => {
                let local = self.temporal_arg(args, 0)?;
                let offset = self.temporal_arg(args, 1)?.offset();
                match (local.day(), local.nanos(), offset) {
                    (Some(day), Some(nanos), Some(offset)) => {
                        Temporal::OffsetDateTime(day, nanos, offset)
                    }
                    _ => return Err(ScriptError::TypeError),
                }
            }
            ("OffsetDateTime" | "ZonedDateTime", "of", 3 | 8) => {
                let (day, nanos) = if count == 3 {
                    match (
                        self.temporal_arg(args, 0)?.day(),
                        self.temporal_arg(args, 1)?.nanos(),
                    ) {
                        (Some(day), Some(nanos)) => (day, nanos),
                        _ => return Err(ScriptError::TypeError),
                    }
                } else {
                    let month = i64::from(self.ordinal_arg(args, 1)?);
                    (
                        date_of(int(self, 0)?, month, int(self, 2)?)?,
                        self.time_args(&args[3..7])?,
                    )
                };
                let zone = self.temporal_arg(args, count - 1)?;
                if owner == "OffsetDateTime" {
                    let offset = zone.offset().ok_or(ScriptError::TypeError)?;
                    Temporal::OffsetDateTime(day, nanos, offset)
                } else {
                    at_zone(
                        day,
                        nanos,
                        &zone.zone().ok_or(ScriptError::TypeError)?,
                        None,
                    )?
                }
            }
            ("ZonedDateTime", "of", 2) | ("ZonedDateTime", "ofLocal", 3) => {
                let local = self.temporal_arg(args, 0)?;
                let zone = self.zone_arg(args, 1)?;
                let preferred = match args.get(2) {
                    Some(value) if !value.is_null() => self.temporal_arg(args, 2)?.offset(),
                    _ => None,
                };
                match (local.day(), local.nanos()) {
                    (Some(day), Some(nanos)) => at_zone(day, nanos, &zone, preferred)?,
                    _ => return Err(ScriptError::TypeError),
                }
            }
            ("ZonedDateTime", "ofInstant" | "ofStrict", 3) => {
                let local = self.temporal_arg(args, 0)?;
                let offset = self.temporal_arg(args, 1)?.offset();
                let zone = self.zone_arg(args, 2)?;
                let (Some(day), Some(nanos), Some(offset)) = (local.day(), local.nanos(), offset)
                else {
                    return Err(ScriptError::TypeError);
                };
                let seconds = day * 86_400 + nanos / SECOND - i64::from(offset);
                let found = at_instant(seconds, (nanos % SECOND) as i32, &zone)?;
                if method == "ofStrict" && found.offset() != Some(offset) {
                    return Err(failure(format!(
                        "ZoneOffset '{}' is not valid for LocalDateTime '{local}' in zone '{}'",
                        offset_text(offset),
                        zone.id()
                    )));
                }
                found
            }
            ("OffsetTime", "of", 2) => {
                let time = self.temporal_arg(args, 0)?.nanos();
                let offset = self.temporal_arg(args, 1)?.offset();
                match (time, offset) {
                    (Some(nanos), Some(offset)) => Temporal::OffsetTime(nanos, offset),
                    _ => return Err(ScriptError::TypeError),
                }
            }
            ("OffsetTime", "of", 5) => {
                let nanos = self.time_args(&args[..4])?;
                let offset = self.temporal_arg(args, 4)?.offset();
                Temporal::OffsetTime(nanos, offset.ok_or(ScriptError::TypeError)?)
            }
            ("OffsetDateTime" | "OffsetTime", "parse", 1) => {
                let text = self.text_arg(args, 0)?;
                let name = if owner == "OffsetTime" {
                    "ISO_OFFSET_TIME"
                } else {
                    "ISO_OFFSET_DATE_TIME"
                };
                let formatter = Formatter::iso(name).ok_or(ScriptError::IllegalState)?;
                formatter.read(&text)?.into_class(owner, &text)?
            }
            ("Year" | "YearMonth" | "MonthDay", "parse", 1) => {
                let text = self.text_arg(args, 0)?;
                let pattern = match owner {
                    "Year" => "uuuu",
                    "YearMonth" => "uuuu-MM",
                    _ => "--MM-dd",
                };
                Formatter::of_pattern(pattern)?
                    .read(&text)?
                    .into_class(owner, &text)?
            }
            ("Year", "of", 1) => Temporal::Year(check(YEAR, int(self, 0)?)? as i32),
            ("Year", "isLeap", 1) => {
                return Ok(Some(RegValue::Bool(is_leap_year(self.long_arg(args, 0)?))));
            }
            ("YearMonth", "of", 2) => {
                let year = check(YEAR, int(self, 0)?)?;
                let month = check(MONTH_OF_YEAR, i64::from(self.ordinal_arg(args, 1)?))?;
                Temporal::YearMonth(year as i32, month as i32)
            }
            ("MonthDay", "of", 2) => month_day(self.ordinal_arg(args, 0)?, self.int_arg(args, 1)?)?,
            ("ZoneOffset", "of", 1) => {
                let text = self.text_arg(args, 0)?;
                Temporal::Offset(stdlib::ZoneOffset::of(&text)?.get_total_seconds())
            }
            ("ZoneOffset", "ofHours" | "ofHoursMinutes" | "ofHoursMinutesSeconds", _) => {
                let (hours, minutes, seconds) = (
                    int(self, 0)?,
                    if count > 1 { int(self, 1)? } else { 0 },
                    if count > 2 { int(self, 2)? } else { 0 },
                );
                if hours.abs() > 18 {
                    return Err(failure(format!(
                        "Zone offset hours not in valid range: value {hours} is not in the range -18 to 18"
                    )));
                }
                let mixed = (hours > 0 && (minutes < 0 || seconds < 0))
                    || (hours < 0 && (minutes > 0 || seconds > 0));
                if mixed {
                    return Err(failure(
                        "Zone offset minutes and seconds must be negative because hours is negative",
                    ));
                }
                zone_offset(hours * 3_600 + minutes * 60 + seconds)?
            }
            ("ZoneOffset", "ofTotalSeconds", 1) => zone_offset(int(self, 0)?)?,
            ("ZoneId", "of", 1 | 2) => {
                let mut id = self.text_arg(args, 0)?;
                if count == 2 {
                    let key = self.boxed(args[0].clone())?;
                    if let RegValue::Def(map) = &args[1]
                        && let Some(handle) = map.as_chunk_ref()
                        && let Some(value) = self.arena.map_get(handle, &key)
                    {
                        id = self.stringify_def(value)?;
                    }
                }
                let zone = ZoneId::of(&id)?;
                if is_offset(&zone) {
                    let offset = zone.fixed_offset().ok_or(ScriptError::IllegalState)?;
                    Temporal::Offset(offset.get_total_seconds())
                } else {
                    Temporal::Zone(zone)
                }
            }
            ("ZoneId", "ofOffset", 2) => {
                let prefix = self.text_arg(args, 0)?;
                let offset = self
                    .temporal_arg(args, 1)?
                    .offset()
                    .ok_or(ScriptError::TypeError)?;
                if prefix.is_empty() {
                    Temporal::Offset(offset)
                } else if offset == 0 {
                    Temporal::Zone(ZoneId::of(&prefix)?)
                } else {
                    Temporal::Zone(ZoneId::of(&format!("{prefix}{}", offset_text(offset)))?)
                }
            }
            ("Instant", "ofEpochSecond", 1) => instant(self.long_arg(args, 0)?, 0)?,
            ("Instant", "ofEpochSecond", 2) => instant_of(
                i128::from(self.long_arg(args, 0)?) * i128::from(SECOND)
                    + i128::from(self.long_arg(args, 1)?),
            )?,
            ("Duration", "between", 2) => {
                let (start, end) = (self.temporal_arg(args, 0)?, self.temporal_arg(args, 1)?);
                let nanos = start.until(&end, Unit::Chrono(0));
                match nanos {
                    Ok(nanos) => duration_of(i128::from(nanos))?,
                    Err(ScriptError::Java { message, .. }) if message == "long overflow" => {
                        let seconds = start.until(&end, Unit::Chrono(3))?;
                        Temporal::Duration(seconds, 0)
                    }
                    Err(error) => return Err(error),
                }
            }
            ("Duration", "of", 2) => duration_of(duration_in(
                self.long_arg(args, 0)?,
                self.unit_arg(args, 1)?,
            )?)?,
            ("Duration", "ofSeconds", 2) => duration_of(
                i128::from(self.long_arg(args, 0)?) * i128::from(SECOND)
                    + i128::from(self.long_arg(args, 1)?),
            )?,
            ("Duration", _, 1) if method.starts_with("of") => {
                let Some(unit) = UNITS.iter().position(|row| row.1 == &method[2..]) else {
                    return Ok(None);
                };
                duration_of(duration_in(self.long_arg(args, 0)?, Unit::Chrono(unit))?)?
            }
            ("Period" | "ChronoPeriod", "between", 2) => {
                let (start, end) = (self.temporal_arg(args, 0)?, self.temporal_arg(args, 1)?);
                match (start.day(), end.day()) {
                    (Some(start), Some(end)) => period_between(start, end)?,
                    _ => return Err(ScriptError::TypeError),
                }
            }
            ("Period", "of", 3) => Temporal::Period(
                self.int_arg(args, 0)?,
                self.int_arg(args, 1)?,
                self.int_arg(args, 2)?,
            ),
            ("Period", "ofYears", 1) => Temporal::Period(self.int_arg(args, 0)?, 0, 0),
            ("Period", "ofMonths", 1) => Temporal::Period(0, self.int_arg(args, 0)?, 0),
            ("Period", "ofDays", 1) => Temporal::Period(0, 0, self.int_arg(args, 0)?),
            ("Period", "ofWeeks", 1) => Temporal::Period(
                0,
                0,
                self.int_arg(args, 0)?
                    .checked_mul(7)
                    .ok_or_else(|| java_error("arithmetic_exception", "integer overflow"))?,
            ),
            ("Period", "parse", 1) => {
                let text = self.text_arg(args, 0)?;
                let value = stdlib::Period::parse(&text)?;
                Temporal::Period(value.get_years(), value.get_months(), value.get_days())
            }
            ("ValueRange", "of", 2..=4) => {
                let mut parts = Vec::with_capacity(count);
                for at in 0..count {
                    parts.push(self.long_arg(args, at)?);
                }
                let range = match parts[..] {
                    [least, most] => [least, least, most, most],
                    [least, small, most] => [least, least, small, most],
                    _ => [parts[0], parts[1], parts[2], parts[3]],
                };
                if range[0] > range[1] {
                    return Err(illegal(
                        "Smallest minimum value must be less than largest minimum value",
                    ));
                }
                if range[2] > range[3] {
                    return Err(illegal(
                        "Smallest maximum value must be less than largest maximum value",
                    ));
                }
                if range[1] > range[3] {
                    return Err(illegal("Minimum value must be less than maximum value"));
                }
                Temporal::Range(range)
            }
            ("WeekFields", "of", 2) => {
                let first = self.ordinal_arg(args, 0)?;
                let minimal = self.int_arg(args, 1)?;
                if !(1..=7).contains(&minimal) {
                    return Err(illegal("Minimal number of days is invalid"));
                }
                Temporal::WeekFields(first, minimal)
            }
            ("WeekFields", "of", 1) => match self.native_of(&args[0]) {
                Some(Native::Locale(locale)) => {
                    let (first, minimal) = locale.week();
                    Temporal::WeekFields(first, minimal)
                }
                _ => return Err(ScriptError::TypeError),
            },
            ("Clock", "fixed", 2) => {
                let (seconds, nanos) = self
                    .temporal_arg(args, 0)?
                    .epoch()
                    .ok_or(ScriptError::TypeError)?;
                Temporal::Clock(seconds, nanos, self.zone_arg(args, 1)?)
            }
            ("Clock", "offset" | "tick", 2) => {
                let (Temporal::Clock(seconds, nanos, zone), Temporal::Duration(by, rest)) =
                    (self.temporal_arg(args, 0)?, self.temporal_arg(args, 1)?)
                else {
                    return Err(ScriptError::TypeError);
                };
                let total = duration_nanos(seconds, nanos);
                let step = duration_nanos(by, rest);
                let moved = if method == "offset" {
                    total + step
                } else if step < 0 {
                    return Err(illegal("Tick duration must not be negative"));
                } else if step == 0 {
                    total
                } else {
                    total - total.rem_euclid(step)
                };
                match instant_of(moved)? {
                    Temporal::Instant(seconds, nanos) => Temporal::Clock(seconds, nanos, zone),
                    _ => return Err(ScriptError::IllegalState),
                }
            }
            ("Chronology", "of" | "ofLocale", 1) => Temporal::IsoChronology,
            ("TemporalQueries", _, 0) => Temporal::Query(match method {
                "chronology" => "Chronology",
                "localDate" => "LocalDate",
                "localTime" => "LocalTime",
                "offset" => "ZoneOffset",
                "precision" => "Precision",
                "zone" => "Zone",
                "zoneId" => "ZoneId",
                _ => return Ok(None),
            }),
            ("DateTimeFormatter", "ofPattern", 1 | 2) => {
                let pattern = self.text_arg(args, 0)?;
                let formatter = Formatter::of_pattern(&pattern)?;
                return self.native(Native::Formatter(formatter)).map(Some);
            }
            ("TemporalAdjusters", _, _) => {
                let adjuster = match (method, count) {
                    ("firstDayOfMonth", 0) => Adjuster::FirstOfMonth,
                    ("lastDayOfMonth", 0) => Adjuster::LastOfMonth,
                    ("firstDayOfNextMonth", 0) => Adjuster::FirstOfNextMonth,
                    ("firstDayOfYear", 0) => Adjuster::FirstOfYear,
                    ("lastDayOfYear", 0) => Adjuster::LastOfYear,
                    ("firstDayOfNextYear", 0) => Adjuster::FirstOfNextYear,
                    ("firstInMonth", 1) => Adjuster::InMonth(1, self.ordinal_arg(args, 0)?),
                    ("lastInMonth", 1) => Adjuster::InMonth(-1, self.ordinal_arg(args, 0)?),
                    ("dayOfWeekInMonth", 2) => {
                        Adjuster::InMonth(self.int_arg(args, 0)?, self.ordinal_arg(args, 1)?)
                    }
                    ("next", 1) => Adjuster::Next(self.ordinal_arg(args, 0)?),
                    ("nextOrSame", 1) => Adjuster::NextOrSame(self.ordinal_arg(args, 0)?),
                    ("previous", 1) => Adjuster::Previous(self.ordinal_arg(args, 0)?),
                    ("previousOrSame", 1) => Adjuster::PreviousOrSame(self.ordinal_arg(args, 0)?),
                    ("ofDateAdjuster", 1) => Adjuster::Custom(self.boxed(args[0].clone())?),
                    _ => return Ok(None),
                };
                return self.native(Native::Adjuster(adjuster)).map(Some);
            }
            _ => return Ok(None),
        };
        self.moment(made)
    }

    /// Methods of the constants of the plain enum classes.
    pub(super) fn constant_method(
        &mut self,
        class: &str,
        name: &str,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let names = enum_names(class).unwrap_or_default();
        let ordinal = names.iter().position(|one| *one == name).unwrap_or(0) as i32;
        let constant = |name: &str| enum_constant(class, name).ok_or(ScriptError::IllegalState);
        Ok(Some(match (method, args.len()) {
            ("name" | "toString", 0) => self.alloc_str_value(name)?,
            ("ordinal" | "getValue", 0) => RegValue::I32(ordinal),
            ("compareTo", 1) => {
                let other = self.constant_arg(args, 0)?;
                let other = names.iter().position(|one| *one == other).unwrap_or(0) as i32;
                RegValue::I32(ordinal - other)
            }
            ("equals", 1) => {
                let same = matches!(
                    self.native_of(&args[0]),
                    Some(Native::Constant(other, value)) if *other == class && *value == name
                );
                RegValue::Bool(same)
            }
            ("isStandalone", 0) => RegValue::Bool(name.ends_with("_STANDALONE")),
            ("asStandalone", 0) => {
                let base = name.trim_end_matches("_STANDALONE");
                let native = constant(&format!("{base}_STANDALONE"))?;
                return self.native(native).map(Some);
            }
            ("asNormal", 0) => {
                let native = constant(name.trim_end_matches("_STANDALONE"))?;
                return self.native(native).map(Some);
            }
            ("getDisplayName", 2) if class == "IsoEra" => {
                let full = matches!(self.constant_arg(args, 0)?, "FULL" | "FULL_STANDALONE");
                let text = match (name, full) {
                    ("CE", true) => "Anno Domini",
                    ("CE", false) => "AD",
                    (_, true) => "Before Christ",
                    _ => "BC",
                };
                self.alloc_str_value(text)?
            }
            ("get" | "getLong", 1) if class == "IsoEra" => {
                let field = self.field_arg(args, 0)?;
                if field != Field::Chrono(27) {
                    return Err(unsupported_field(field));
                }
                if method == "get" {
                    RegValue::I32(ordinal)
                } else {
                    RegValue::I64(i64::from(ordinal))
                }
            }
            _ => return Ok(None),
        }))
    }
}

fn zone_offset(seconds: i64) -> Result<Temporal, ScriptError> {
    if seconds.abs() > 64_800 {
        return Err(failure("Zone offset not in valid range: -18:00 to +18:00"));
    }
    Ok(Temporal::Offset(seconds as i32))
}

/// Nanoseconds of `amount` units of a fixed length.
fn duration_in(amount: i64, unit: Unit) -> Result<i128, ScriptError> {
    if !matches!(unit, Unit::Chrono(at) if at <= DAYS) {
        return Err(java_error(
            "unsupported_temporal_type_exception",
            "Unit must not have an estimated duration",
        ));
    }
    let (seconds, nanos) = unit.duration();
    Ok(duration_nanos(seconds, nanos) * i128::from(amount))
}

fn period_between(start: i64, end: i64) -> Result<Temporal, ScriptError> {
    let packed = |day| {
        let (year, month, _) = civil(day);
        year * 12 + i64::from(month) - 1
    };
    let mut months = packed(end) - packed(start);
    let mut days = i64::from(civil(end).2 - civil(start).2);
    if months > 0 && days < 0 {
        months -= 1;
        days = end - plus_months(start, months)?;
    } else if months < 0 && days > 0 {
        months += 1;
        days -= i64::from(length_of_month(civil(end).0, civil(end).1));
    }
    Ok(Temporal::Period(
        (months / 12) as i32,
        (months % 12) as i32,
        days as i32,
    ))
}
