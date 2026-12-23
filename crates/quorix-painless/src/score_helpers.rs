//! Geo and date decay helpers and the random score of the `score` script context.

use crate::runtime_error::ScriptError;
use crate::stdlib_time::{Instant, LocalDate, ZonedDateTime};

/// Shape of a decay curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayShape {
    /// Linear drop to zero.
    Linear,
    /// Exponential drop.
    Exp,
    /// Gaussian drop.
    Gauss,
}

fn illegal(message: String) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message)
}

/// Splits `text` into its number and its unit suffix.
fn split_number(text: &str) -> Option<(f64, &str)> {
    let text = text.trim();
    let end = text
        .char_indices()
        .find(|&(_, c)| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .map_or(text.len(), |(i, _)| i);
    // An `e` that starts a unit such as `ft` is not part of the number.
    let (number, unit) = text.split_at(end);
    number.parse::<f64>().ok().map(|n| (n, unit.trim()))
}

/// Parses a distance such as `200km` into meters. A bare number is meters.
pub fn parse_distance_meters(text: &str) -> Result<f64, ScriptError> {
    let (number, unit) = split_number(text)
        .ok_or_else(|| illegal(format!("failed to parse [{text}] as a distance")))?;
    let factor = match unit {
        "" | "m" | "meters" | "meter" => 1.0,
        "km" | "kilometers" | "kilometer" => 1000.0,
        "mi" | "miles" | "mile" => 1609.344,
        "yd" | "yards" | "yard" => 0.9144,
        "ft" | "feet" | "foot" => 0.3048,
        "in" | "inch" | "inches" => 0.0254,
        "cm" | "centimeters" | "centimeter" => 0.01,
        "mm" | "millimeters" | "millimeter" => 0.001,
        "NM" | "nmi" | "nauticalmiles" | "nauticalmile" => 1852.0,
        other => return Err(illegal(format!("distance unit [{other}] not supported"))),
    };
    Ok(number * factor)
}

/// Parses a time span such as `1h` into milliseconds. A bare `0` or `-1` is accepted.
pub fn parse_time_millis(text: &str) -> Result<f64, ScriptError> {
    let trimmed = text.trim();
    if trimmed == "0" || trimmed == "-1" {
        return Ok(trimmed.parse::<f64>().unwrap_or(0.0));
    }
    let (number, unit) = split_number(trimmed)
        .ok_or_else(|| illegal(format!("failed to parse [{text}] as a time value")))?;
    let factor = match unit {
        "nanos" => 1e-6,
        "micros" => 1e-3,
        "ms" => 1.0,
        "s" => 1000.0,
        "m" => 60_000.0,
        "h" => 3_600_000.0,
        "d" => 86_400_000.0,
        _ => {
            return Err(illegal(format!(
                "failed to parse [{text}], fractional time values are not supported or the unit is unknown"
            )));
        }
    };
    Ok((number * factor).trunc())
}

/// Parses `lat, lon` into degrees.
pub fn parse_geo_point(text: &str) -> Result<(f64, f64), ScriptError> {
    let Some((lat, lon)) = text.split_once(',') else {
        return Err(illegal(format!("failed to parse geo point [{text}]")));
    };
    match (lat.trim().parse::<f64>(), lon.trim().parse::<f64>()) {
        (Ok(lat), Ok(lon)) if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) => {
            Ok((lat, lon))
        }
        _ => Err(illegal(format!("failed to parse geo point [{text}]"))),
    }
}

/// Parses an ISO date or date-time into epoch milliseconds (UTC when no zone is given).
pub fn parse_date_millis(text: &str) -> Result<i64, ScriptError> {
    let text = text.trim();
    if let Ok(instant) = Instant::parse(text) {
        return Ok(instant.to_epoch_milli());
    }
    if let Ok(zoned) = ZonedDateTime::parse(text) {
        return Ok(zoned.to_epoch_milli());
    }
    if let Ok(date) = LocalDate::parse(text) {
        return Ok(date.to_epoch_day() * 86_400_000);
    }
    Err(illegal(format!("failed to parse date field [{text}]")))
}

/// The curve of a decay function: `distance` is already reduced by the offset.
#[must_use]
pub fn decay_value(shape: DecayShape, scale: f64, decay: f64, distance: f64) -> f64 {
    match shape {
        DecayShape::Linear => {
            let scaling = scale / (1.0 - decay);
            ((scaling - distance) / scaling).max(0.0)
        }
        DecayShape::Exp => (decay.ln() / scale * distance).exp(),
        DecayShape::Gauss => {
            let scaling = 0.5 * scale.powi(2) / decay.ln();
            (0.5 * distance.powi(2) / scaling).exp()
        }
    }
}

/// Java `String.hashCode`.
#[must_use]
pub fn java_string_hash(text: &str) -> i32 {
    text.encode_utf16().fold(0i32, |h, unit| {
        h.wrapping_mul(31).wrapping_add(i32::from(unit))
    })
}

/// The `randomScore` of OpenSearch: a value in `[0, 1)` from the seed, the index and the
/// text of the seed value.
#[must_use]
pub fn random_score(index_name: &str, shard: i32, seed: i32, seed_value: &str) -> f64 {
    let salt = (java_string_hash(index_name) << 10) | shard;
    let mut h = (salt ^ seed) as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    let hash = quorix_common::murmurhash3_x86_32(seed_value.as_bytes(), h);
    f64::from((hash & 0x00FF_FFFF) as f32 / (1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_and_times_parse() {
        assert_eq!(parse_distance_meters("200km").unwrap(), 200_000.0);
        assert_eq!(parse_distance_meters("0km").unwrap(), 0.0);
        assert_eq!(parse_time_millis("1h").unwrap(), 3_600_000.0);
        assert_eq!(parse_time_millis("0").unwrap(), 0.0);
        assert!(parse_distance_meters("5 parsecs").is_err());
    }

    #[test]
    fn geo_point_text_parses() {
        assert_eq!(parse_geo_point("40, -70").unwrap(), (40.0, -70.0));
        assert!(parse_geo_point("95, 0").is_err());
    }

    #[test]
    fn decay_is_one_at_zero_distance_and_falls() {
        for shape in [DecayShape::Linear, DecayShape::Exp, DecayShape::Gauss] {
            assert!((decay_value(shape, 10.0, 0.5, 0.0) - 1.0).abs() < 1e-12);
            assert!(
                (decay_value(shape, 10.0, 0.5, 10.0) - 0.5).abs() < 1e-9
                    || shape == DecayShape::Linear
            );
            assert!(decay_value(shape, 10.0, 0.5, 20.0) < decay_value(shape, 10.0, 0.5, 5.0));
        }
    }

    #[test]
    fn random_score_is_stable_and_in_range() {
        let a = random_score("idx", 0, 100, "7");
        assert_eq!(a, random_score("idx", 0, 100, "7"));
        assert!((0.0..1.0).contains(&a));
        assert_ne!(a, random_score("idx", 0, 101, "7"));
    }
}
