//! `completion` field support: context definitions, the encoding of one completion input
//! (text, weight and contexts) into a single indexed term, and geohash helpers.
//!
//! Every input of a completion field that carries a weight or contexts is indexed as one keyword
//! term, so segments need no extra structure: the suggester reads the term dictionary and the
//! postings of the field, which already respect deletes and document-level security.

#![deny(unsafe_code)]

use quorix_common::FieldMapping;
use serde::{Deserialize, Serialize};

/// Reserved meta key holding the JSON list of `contexts` of a completion field.
pub const FIELD_META_COMPLETION_CONTEXTS: &str = "__quorix_completion_contexts";
/// Reserved meta key for `preserve_separators` (only stored when `false`).
pub const FIELD_META_PRESERVE_SEPARATORS: &str = "__quorix_preserve_separators";
/// Reserved meta key for `preserve_position_increments` (only stored when `false`).
pub const FIELD_META_PRESERVE_POSITION_INCREMENTS: &str = "__quorix_preserve_position_increments";
/// Reserved meta key for `max_input_length` (only stored when not the default).
pub const FIELD_META_MAX_INPUT_LENGTH: &str = "__quorix_max_input_length";

/// Default `max_input_length` of a completion field.
pub const DEFAULT_MAX_INPUT_LENGTH: usize = 50;
/// Default geo context precision (geohash length).
pub const DEFAULT_GEO_CONTEXT_PRECISION: u8 = 6;

const PART_SEP: char = '\u{1}';
const NAME_SEP: char = '\u{2}';

/// Type of a completion context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompletionContextKind {
    /// Plain string categories.
    Category,
    /// Geohash cells.
    Geo,
}

/// One entry of the `contexts` mapping parameter of a completion field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionContextDef {
    /// Context name.
    pub name: String,
    /// Context type.
    #[serde(rename = "type")]
    pub kind: CompletionContextKind,
    /// Document field the context values are taken from (`path`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Geohash length of a geo context (unused for categories).
    #[serde(default)]
    pub precision: u8,
}

/// Returns the context definitions of a completion field (empty when it has none).
#[must_use]
pub fn completion_contexts(field: &FieldMapping) -> Vec<CompletionContextDef> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_COMPLETION_CONTEXTS))
        .and_then(|json| serde_json::from_str(json).ok())
        .unwrap_or_default()
}

/// Whether the analyzed form of a completion field keeps a separator between tokens.
#[must_use]
pub fn completion_preserve_separators(field: &FieldMapping) -> bool {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_PRESERVE_SEPARATORS))
        .is_none_or(|v| v != "false")
}

/// Whether position gaps of a completion field keep a separator.
#[must_use]
pub fn completion_preserve_position_increments(field: &FieldMapping) -> bool {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_PRESERVE_POSITION_INCREMENTS))
        .is_none_or(|v| v != "false")
}

/// Returns the `max_input_length` of a completion field.
#[must_use]
pub fn completion_max_input_length(field: &FieldMapping) -> usize {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_MAX_INPUT_LENGTH))
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_INPUT_LENGTH)
}

/// Encodes one completion input with its weight and `(context name, value)` pairs into a term.
/// An input with weight `1` and no contexts is stored as the plain text.
#[must_use]
pub fn encode_completion_term(input: &str, weight: u32, contexts: &[(String, String)]) -> String {
    if weight == 1 && contexts.is_empty() {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len() + 16);
    out.push_str(input);
    out.push(PART_SEP);
    out.push_str(&weight.to_string());
    for (name, value) in contexts {
        out.push(PART_SEP);
        out.push_str(name);
        out.push(NAME_SEP);
        out.push_str(value);
    }
    out
}

/// Decoded form of a completion term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionTerm<'a> {
    /// Input text.
    pub input: &'a str,
    /// Weight (`1` for plain terms).
    pub weight: u32,
    /// `(context name, value)` pairs.
    pub contexts: Vec<(&'a str, &'a str)>,
}

/// Decodes a term written by [`encode_completion_term`]; plain terms decode to weight `1`.
#[must_use]
pub fn decode_completion_term(term: &str) -> CompletionTerm<'_> {
    let mut parts = term.split(PART_SEP);
    let input = parts.next().unwrap_or("");
    let Some(weight) = parts.next() else {
        return CompletionTerm {
            input,
            weight: 1,
            contexts: Vec::new(),
        };
    };
    CompletionTerm {
        input,
        weight: weight.parse().unwrap_or(1),
        contexts: parts.filter_map(|p| p.split_once(NAME_SEP)).collect(),
    }
}

/// Length of the input part of a (possibly encoded) completion term.
#[must_use]
pub fn completion_term_input(term: &str) -> &str {
    term.split(PART_SEP).next().unwrap_or(term)
}

const BASE32: &[u8; 32] = b"0123456789bcdefghjkmnpqrstuvwxyz";

/// Encodes a point as a geohash of `precision` characters (`1..=12`).
#[must_use]
pub fn geohash_encode(lat: f64, lon: f64, precision: usize) -> String {
    let (mut lat_lo, mut lat_hi) = (-90.0_f64, 90.0_f64);
    let (mut lon_lo, mut lon_hi) = (-180.0_f64, 180.0_f64);
    let mut out = String::with_capacity(precision);
    let (mut bits, mut idx, mut even) = (0u8, 0usize, true);
    while out.len() < precision {
        if even {
            let mid = (lon_lo + lon_hi) / 2.0;
            if lon >= mid {
                idx = idx * 2 + 1;
                lon_lo = mid;
            } else {
                idx *= 2;
                lon_hi = mid;
            }
        } else {
            let mid = (lat_lo + lat_hi) / 2.0;
            if lat >= mid {
                idx = idx * 2 + 1;
                lat_lo = mid;
            } else {
                idx *= 2;
                lat_hi = mid;
            }
        }
        even = !even;
        bits += 1;
        if bits == 5 {
            out.push(char::from(BASE32[idx]));
            bits = 0;
            idx = 0;
        }
    }
    out
}

/// Returns `(lat_lo, lat_hi, lon_lo, lon_hi)` of a geohash cell, `None` for invalid characters.
#[must_use]
pub fn geohash_bounds(hash: &str) -> Option<(f64, f64, f64, f64)> {
    let (mut lat_lo, mut lat_hi) = (-90.0_f64, 90.0_f64);
    let (mut lon_lo, mut lon_hi) = (-180.0_f64, 180.0_f64);
    let mut even = true;
    for c in hash.bytes() {
        let value = BASE32.iter().position(|b| *b == c.to_ascii_lowercase())?;
        for shift in (0..5).rev() {
            let bit = (value >> shift) & 1 == 1;
            if even {
                let mid = (lon_lo + lon_hi) / 2.0;
                if bit {
                    lon_lo = mid;
                } else {
                    lon_hi = mid;
                }
            } else {
                let mid = (lat_lo + lat_hi) / 2.0;
                if bit {
                    lat_lo = mid;
                } else {
                    lat_hi = mid;
                }
            }
            even = !even;
        }
    }
    Some((lat_lo, lat_hi, lon_lo, lon_hi))
}

/// Center `(lat, lon)` of a geohash cell.
#[must_use]
pub fn geohash_center(hash: &str) -> Option<(f64, f64)> {
    let (la, lb, oa, ob) = geohash_bounds(hash)?;
    Some(((la + lb) / 2.0, (oa + ob) / 2.0))
}

/// The up to eight cells around a geohash cell, at the same length.
#[must_use]
pub fn geohash_neighbors(hash: &str) -> Vec<String> {
    let Some((lat_lo, lat_hi, lon_lo, lon_hi)) = geohash_bounds(hash) else {
        return Vec::new();
    };
    let (height, width) = (lat_hi - lat_lo, lon_hi - lon_lo);
    let (lat, lon) = ((lat_lo + lat_hi) / 2.0, (lon_lo + lon_hi) / 2.0);
    let mut out = Vec::with_capacity(8);
    for dlat in [-1.0, 0.0, 1.0] {
        for dlon in [-1.0, 0.0, 1.0] {
            if dlat == 0.0 && dlon == 0.0 {
                continue;
            }
            let nlat = lat + dlat * height;
            if !(-90.0..=90.0).contains(&nlat) {
                continue;
            }
            let mut nlon = lon + dlon * width;
            if nlon > 180.0 {
                nlon -= 360.0;
            } else if nlon < -180.0 {
                nlon += 360.0;
            }
            let cell = geohash_encode(nlat, nlon, hash.len());
            if cell != hash && !out.contains(&cell) {
                out.push(cell);
            }
        }
    }
    out
}

/// Parses a distance such as `5km` or `100` (meters) into meters.
#[must_use]
pub fn parse_distance_meters(text: &str) -> Option<f64> {
    let text = text.trim();
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(text.len());
    let value: f64 = text[..split].parse().ok()?;
    let factor = match text[split..].trim() {
        "" | "m" | "meters" => 1.0,
        "km" | "kilometers" => 1000.0,
        "mi" | "miles" => 1609.344,
        "yd" | "yards" => 0.9144,
        "ft" | "feet" => 0.3048,
        "in" | "inch" => 0.0254,
        "cm" | "centimeters" => 0.01,
        "mm" | "millimeters" => 0.001,
        "NM" | "nmi" | "nauticalmiles" => 1852.0,
        _ => return None,
    };
    Some(value * factor)
}

/// Geohash length whose cells are about `meters` wide.
#[must_use]
pub fn geohash_levels_for_meters(meters: f64) -> u8 {
    const EARTH_EQUATOR: f64 = 40_075_016.685_578_49;
    const EARTH_POLAR_DISTANCE: f64 = 19_970_326.371_123_2;
    if meters <= 0.0 {
        return 12;
    }
    let ratio = 1.0 + EARTH_POLAR_DISTANCE / EARTH_EQUATOR;
    let width = meters / ratio;
    let part = (EARTH_EQUATOR / width).ln() / 32.0_f64.ln();
    part.ceil().clamp(1.0, 12.0) as u8
}

/// Parses a `lat,lon` pair.
#[must_use]
pub fn parse_lat_lon(text: &str) -> Option<(f64, f64)> {
    let (lat, lon) = text.split_once(',')?;
    Some((lat.trim().parse().ok()?, lon.trim().parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_round_trip() {
        let t = encode_completion_term("fox 1", 7, &[("p".into(), "a".into())]);
        let d = decode_completion_term(&t);
        assert_eq!(d.input, "fox 1");
        assert_eq!(d.weight, 7);
        assert_eq!(d.contexts, vec![("p", "a")]);
        assert_eq!(encode_completion_term("x", 1, &[]), "x");
        assert_eq!(decode_completion_term("x").weight, 1);
    }

    #[test]
    fn geohash_known_values() {
        assert_eq!(geohash_encode(57.64911, 10.40744, 11), "u4pruydqqvj");
        let (lat, lon) = geohash_center("u4pruydqqvj").expect("center");
        assert!((lat - 57.64911).abs() < 1e-4 && (lon - 10.40744).abs() < 1e-4);
        assert_eq!(geohash_neighbors("u4pr").len(), 8);
    }

    #[test]
    fn distance_levels() {
        assert_eq!(geohash_levels_for_meters(0.0), 12);
        assert!(geohash_levels_for_meters(5000.0) <= 6);
        assert_eq!(parse_distance_meters("5km"), Some(5000.0));
    }
}
