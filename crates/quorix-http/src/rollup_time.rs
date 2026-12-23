//! Rounding of times to the buckets of a date histogram, for the windows of continuous rollups.

#![deny(unsafe_code)]

use jiff::{Span, Timestamp, tz::TimeZone};
use quorix_plugins::RollupDimension;

/// How a date histogram cuts time.
#[derive(Debug, Clone)]
pub(crate) struct Rounding {
    zone: TimeZone,
    unit: Unit,
}

#[derive(Debug, Clone)]
enum Unit {
    Fixed(i64),
    Minute,
    Hour,
    Day,
    Week,
    Month,
    Quarter,
    Year,
}

impl Rounding {
    /// The rounding of the date histogram of a rollup dimension.
    pub(crate) fn of(dimension: &RollupDimension) -> Option<Self> {
        let RollupDimension::DateHistogram {
            fixed_interval_ms,
            calendar_interval,
            timezone,
            ..
        } = dimension
        else {
            return None;
        };
        Self::new(
            *fixed_interval_ms,
            calendar_interval.as_deref(),
            timezone.as_deref(),
        )
    }

    /// The rounding of a date histogram with the given interval and time zone.
    pub(crate) fn new(
        fixed_interval_ms: u64,
        calendar_interval: Option<&str>,
        timezone: Option<&str>,
    ) -> Option<Self> {
        let zone = TimeZone::get(timezone.unwrap_or("UTC")).ok()?;
        let unit = match calendar_interval {
            None => Unit::Fixed(i64::try_from(fixed_interval_ms).ok()?.max(1)),
            Some("1m" | "minute") => Unit::Minute,
            Some("1h" | "hour") => Unit::Hour,
            Some("1d" | "day") => Unit::Day,
            Some("1w" | "week") => Unit::Week,
            Some("1M" | "month") => Unit::Month,
            Some("1q" | "quarter") => Unit::Quarter,
            Some("1y" | "year") => Unit::Year,
            Some(_) => return None,
        };
        Some(Self { zone, unit })
    }

    fn offset_ms(&self, at_ms: i64) -> i64 {
        Timestamp::from_millisecond(at_ms)
            .map(|ts| i64::from(self.zone.to_offset(ts).seconds()) * 1000)
            .unwrap_or(0)
    }

    /// The start of the bucket that holds `at_ms`.
    pub(crate) fn round(&self, at_ms: i64) -> i64 {
        match &self.unit {
            Unit::Fixed(step) => self.round_local(at_ms, *step),
            Unit::Minute => self.round_local(at_ms, 60_000),
            Unit::Hour => self.round_local(at_ms, 3_600_000),
            _ => self.round_calendar(at_ms).unwrap_or(at_ms),
        }
    }

    /// The start of the bucket after the one that holds `at_ms`.
    pub(crate) fn next(&self, at_ms: i64) -> i64 {
        let start = self.round(at_ms);
        match &self.unit {
            Unit::Fixed(step) => start.saturating_add(*step),
            Unit::Minute => start.saturating_add(60_000),
            Unit::Hour => start.saturating_add(3_600_000),
            _ => self
                .advance_calendar(start)
                .unwrap_or(start.saturating_add(86_400_000)),
        }
    }

    fn round_local(&self, at_ms: i64, step: i64) -> i64 {
        let offset = self.offset_ms(at_ms);
        (at_ms + offset).div_euclid(step) * step - offset
    }

    fn zoned(&self, at_ms: i64) -> Option<jiff::ZonedDateTime> {
        Some(
            Timestamp::from_millisecond(at_ms)
                .ok()?
                .to_zoned_datetime(self.zone.clone()),
        )
    }

    fn round_calendar(&self, at_ms: i64) -> Option<i64> {
        let local = self.zoned(at_ms)?;
        let day = local.start_of_day().ok()?;
        let start = match &self.unit {
            Unit::Day => day,
            Unit::Week => {
                let back = i64::from(local.weekday() as i8) - 1;
                day.checked_sub(Span::new().days(back)).ok()?
            }
            Unit::Month => local.first_of_month().ok()?.start_of_day().ok()?,
            Unit::Quarter => {
                let month = i64::from(local.month());
                let back = (month - 1) % 3;
                local
                    .first_of_month()
                    .ok()?
                    .start_of_day()
                    .ok()?
                    .checked_sub(Span::new().months(back))
                    .ok()?
            }
            Unit::Year => local.first_of_year().ok()?.start_of_day().ok()?,
            _ => return None,
        };
        Some(start.timestamp().as_millisecond())
    }

    fn advance_calendar(&self, start_ms: i64) -> Option<i64> {
        let local = self.zoned(start_ms)?;
        let span = match &self.unit {
            Unit::Day => Span::new().days(1),
            Unit::Week => Span::new().days(7),
            Unit::Month => Span::new().months(1),
            Unit::Quarter => Span::new().months(3),
            Unit::Year => Span::new().years(1),
            _ => return None,
        };
        let next = local.checked_add(span).ok()?.start_of_day().ok()?;
        Some(next.timestamp().as_millisecond())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rounding(unit: Unit, zone: &str) -> Rounding {
        Rounding {
            zone: TimeZone::get(zone).expect("zone"),
            unit,
        }
    }

    #[test]
    fn fixed_and_calendar_buckets_follow_the_zone() {
        let hour = rounding(Unit::Fixed(3_600_000), "UTC");
        assert_eq!(hour.round(1_704_070_900_000), 1_704_070_800_000);
        assert_eq!(hour.next(1_704_070_900_000), 1_704_074_400_000);
        let day = rounding(Unit::Day, "Europe/Istanbul");
        // 2024-01-01T00:00+03:00 is 2023-12-31T21:00Z.
        assert_eq!(day.round(1_704_070_800_000), 1_704_056_400_000);
        assert_eq!(day.next(1_704_070_800_000), 1_704_142_800_000);
        let month = rounding(Unit::Month, "UTC");
        assert_eq!(month.round(1_706_000_000_000), 1_704_067_200_000);
        assert_eq!(month.next(1_706_000_000_000), 1_706_745_600_000);
    }
}
