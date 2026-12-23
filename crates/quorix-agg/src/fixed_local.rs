//! Rounding to a fixed interval in the local time of a time zone, the way OpenSearch rounds
//! `fixed_interval` buckets: the local clock is cut into pieces of the interval, so a bucket
//! starts at local midnight for `1d`, and a day with a daylight saving change is a shorter or
//! longer bucket.

use jiff::Timestamp;
use jiff::civil::DateTime;
use jiff::tz::{AmbiguousOffset, TimeZone};
use quorix_common::{QuorixError, QuorixResult};

/// How many transitions a rounding may walk back over.
const MAX_BACK_STEPS: u32 = 8;

fn range_err(detail: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("date out of range for the fixed interval rounding: {detail}"),
    }
}

fn timestamp(ms: i64) -> QuorixResult<Timestamp> {
    Timestamp::from_millisecond(ms).map_err(range_err)
}

fn offset_ms(tz: &TimeZone, at: Timestamp) -> i64 {
    i64::from(tz.to_offset(at).seconds()) * 1000
}

/// Latest start of an interval bucket that is not after `ms`, in epoch milliseconds.
pub(crate) fn floor_fixed_local_ms(ms: i64, interval: i64, tz: &TimeZone) -> QuorixResult<i64> {
    floor_inner(ms, interval, tz, MAX_BACK_STEPS)
}

fn floor_inner(ms: i64, interval: i64, tz: &TimeZone, back: u32) -> QuorixResult<i64> {
    let utc = timestamp(ms)?;
    let local = ms.saturating_add(offset_ms(tz, utc));
    let rounded_local = local.div_euclid(interval).saturating_mul(interval);
    let civil: DateTime = timestamp(rounded_local)?
        .to_zoned_datetime(TimeZone::UTC)
        .datetime();
    let ambiguous = tz.to_ambiguous_timestamp(civil);
    let candidates: Vec<i64> = match ambiguous.offset() {
        AmbiguousOffset::Unambiguous { offset } => vec![i64::from(offset.seconds()) * 1000],
        AmbiguousOffset::Fold { before, after } => vec![
            i64::from(before.seconds()) * 1000,
            i64::from(after.seconds()) * 1000,
        ],
        AmbiguousOffset::Gap { before, .. } => {
            // The rounded time does not exist: the bucket starts where the gap starts.
            let guess = rounded_local.saturating_sub(i64::from(before.seconds()) * 1000);
            let at = timestamp(guess.saturating_add(1))?;
            return Ok(tz
                .preceding(at)
                .next()
                .map_or(guess, |t| t.timestamp().as_millisecond()));
        }
    };
    let previous = tz
        .preceding(timestamp(ms.saturating_add(1))?)
        .next()
        .map(|t| t.timestamp().as_millisecond());
    for candidate in candidates.iter().rev() {
        let instant = rounded_local.saturating_sub(*candidate);
        if let Some(transition) = previous
            && instant < transition
            && back > 0
        {
            // Rounding down across a transition: round what lies before the transition.
            return floor_inner(transition - 1, interval, tz, back - 1);
        }
        if ms >= instant {
            return Ok(instant);
        }
    }
    let first = candidates.first().copied().unwrap_or(0);
    Ok(rounded_local.saturating_sub(first))
}

/// Start of the bucket after the one that begins at `key_ms`.
pub(crate) fn next_fixed_local_ms(key_ms: i64, interval: i64, tz: &TimeZone) -> QuorixResult<i64> {
    let previous = floor_fixed_local_ms(key_ms, interval, tz)?;
    let mut increment = interval;
    let mut from = previous;
    for _ in 0..100 {
        from = from.saturating_add(increment);
        let rounded = floor_fixed_local_ms(from, interval, tz)?;
        if rounded <= previous {
            if increment < 0 {
                increment = -increment / 2;
            }
            continue;
        }
        let below = floor_fixed_local_ms(rounded - 1, interval, tz)?;
        if below > previous {
            if increment > 0 {
                increment = -increment / 2;
            }
            continue;
        }
        return Ok(rounded);
    }
    Ok(previous.saturating_add(interval))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ny() -> TimeZone {
        TimeZone::get("America/New_York").unwrap()
    }

    fn ms(text: &str) -> i64 {
        text.parse::<Timestamp>().unwrap().as_millisecond()
    }

    #[test]
    fn day_buckets_start_at_local_midnight() {
        let key = floor_fixed_local_ms(ms("2024-03-09T12:00:00Z"), 86_400_000, &ny()).unwrap();
        assert_eq!(key, ms("2024-03-09T05:00:00Z"));
    }

    #[test]
    fn the_day_of_a_spring_change_is_one_hour_shorter() {
        let day = 86_400_000;
        let start = ms("2024-03-10T05:00:00Z");
        assert_eq!(floor_fixed_local_ms(start + 1, day, &ny()).unwrap(), start);
        let next = next_fixed_local_ms(start, day, &ny()).unwrap();
        assert_eq!(next, ms("2024-03-11T04:00:00Z"));
    }

    #[test]
    fn a_fixed_offset_shifts_the_buckets() {
        let tz = TimeZone::fixed(jiff::tz::Offset::constant(5));
        let key = floor_fixed_local_ms(ms("2024-01-01T01:00:00Z"), 86_400_000, &tz).unwrap();
        assert_eq!(key, ms("2023-12-31T19:00:00Z"));
    }
}
