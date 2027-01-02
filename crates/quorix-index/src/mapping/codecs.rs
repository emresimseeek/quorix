//! Specialized field codecs, validators, and alias resolution helpers.
//!
//! Covers:
//! - `wildcard` 3-gram n-gram extraction
//! - `search_as_you_type` `_2gram`, `_3gram`, and `_index_prefix` token generation
//! - `scaled_float` fixed-point `round(val * scaling_factor) as i64` encoding
//! - `date_nanos` ISO-8601 / integer nanosecond parsing
//! - `integer_range` / `float_range` / `long_range` / `double_range` / `date_range` / `ip_range`
//!   bound parsing and validation
//! - `binary` strict RFC 4648 Base64 validation & decoding
//! - `version` SemVer `MAJOR.MINOR.PATCH[-prerelease]` order-preserving sortable encoding
//! - `alias` transparent field resolution (`resolve_field_alias`)
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::net::IpAddr;

use quorix_common::{FieldMapping, FieldType, IndexMapping, QuorixError, QuorixResult};

use crate::bkd::encode_ip_key;
use crate::mapping::date::days_from_civil;

/// Parsed SemVer 2.0 version (`MAJOR.MINOR.PATCH[-prerelease]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    /// Major version component.
    pub major: u64,
    /// Minor version component.
    pub minor: u64,
    /// Patch version component.
    pub patch: u64,
    /// Optional dot-separated prerelease identifiers (e.g., `["alpha", "1"]`).
    pub prerelease: Vec<String>,
}

/// Parses a SemVer string (`MAJOR.MINOR.PATCH[-prerelease]`).
pub fn parse_semver(raw: &str) -> Option<SemVer> {
    if raw.is_empty() {
        return None;
    }
    let (core, pre_opt) = match raw.split_once('-') {
        Some((c, p)) => {
            if p.is_empty() {
                return None;
            }
            (c, Some(p))
        }
        None => (raw, None),
    };
    let mut parts = core.split('.');
    let major_s = parts.next()?;
    let minor_s = parts.next()?;
    let patch_s = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let parse_num = |s: &str| -> Option<u64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<u64>().ok()
    };
    let major = parse_num(major_s)?;
    let minor = parse_num(minor_s)?;
    let patch = parse_num(patch_s)?;

    let mut prerelease = Vec::new();
    if let Some(pre) = pre_opt {
        for ident in pre.split('.') {
            if ident.is_empty()
                || !ident
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return None;
            }
            prerelease.push(ident.to_owned());
        }
    }

    Some(SemVer {
        major,
        minor,
        patch,
        prerelease,
    })
}

/// Encodes a SemVer string into a canonical order-preserving sortable string.
///
/// Lexicographical byte order strictly satisfies:
/// - `1.9.0 < 1.10.0`
/// - `1.0.0-alpha < 1.0.0-alpha.1 < 1.0.0-beta < 1.0.0`
pub fn encode_version_sortable(raw: &str) -> Option<String> {
    let v = parse_semver(raw)?;
    let mut out = format!("{:020}.{:020}.{:020}", v.major, v.minor, v.patch);
    if v.prerelease.is_empty() {
        out.push_str(".1");
    } else {
        out.push_str(".0");
        for ident in &v.prerelease {
            out.push('.');
            if ident.bytes().all(|b| b.is_ascii_digit()) {
                let n = ident.parse::<u64>().ok()?;
                // Numeric identifiers always sort before non-numeric identifiers in SemVer.
                out.push_str(&format!("0:{n:020}"));
            } else {
                out.push_str("1:");
                out.push_str(ident);
            }
        }
    }
    Some(out)
}

/// Compares two SemVer strings according to SemVer 2.0 precedence.
#[must_use]
pub fn compare_semver(a: &str, b: &str) -> Option<std::cmp::Ordering> {
    let ea = encode_version_sortable(a)?;
    let eb = encode_version_sortable(b)?;
    Some(ea.cmp(&eb))
}

/// Strictly validates an RFC 4648 standard Base64 string.
pub fn validate_base64_rfc4648(input: &str) -> bool {
    if input.is_empty() {
        return true;
    }
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return false;
    }
    let decode_char = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };

    let n = bytes.len();
    for &chunk in bytes.as_chunks::<4>().0.iter().take(n / 4 - 1) {
        for b in chunk {
            if decode_char(b).is_none() {
                return false;
            }
        }
    }

    let last = &bytes[n - 4..];
    match (last[2], last[3]) {
        (b'=', b'=') => {
            let Some(v0) = decode_char(last[0]) else {
                return false;
            };
            let Some(v1) = decode_char(last[1]) else {
                return false;
            };
            let _ = v0;
            // Lower 4 bits must be zero.
            (v1 & 0x0f) == 0
        }
        (c2, b'=') => {
            let Some(_v0) = decode_char(last[0]) else {
                return false;
            };
            let Some(_v1) = decode_char(last[1]) else {
                return false;
            };
            let Some(v2) = decode_char(c2) else {
                return false;
            };
            // Lower 2 bits must be zero.
            (v2 & 0x03) == 0
        }
        (c2, c3) => {
            decode_char(last[0]).is_some()
                && decode_char(last[1]).is_some()
                && decode_char(c2).is_some()
                && decode_char(c3).is_some()
        }
    }
}

/// Decodes a strictly valid RFC 4648 Base64 string into raw bytes.
pub fn decode_base64_rfc4648(input: &str) -> Option<Vec<u8>> {
    if !validate_base64_rfc4648(input) {
        return None;
    }
    if input.is_empty() {
        return Some(Vec::new());
    }
    let val = |b: u8| -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0]);
        let b = val(chunk[1]);
        let c = val(chunk[2]);
        let d = val(chunk[3]);
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            out.push((b << 4) | (c >> 2));
        }
        if chunk[3] != b'=' {
            out.push((c << 6) | d);
        }
    }
    Some(out)
}

/// Extracts deduplicated UTF-8 character 3-grams for `wildcard` field acceleration.
///
/// Strings with fewer than 3 Unicode scalar values emit the full string as a single gram.
#[must_use]
pub fn extract_wildcard_trigrams(value: &str) -> Vec<String> {
    if value.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = value.chars().collect();
    if chars.len() < 3 {
        return vec![value.to_owned()];
    }
    let mut grams = Vec::with_capacity(chars.len() - 2);
    for window in chars.windows(3) {
        let mut s = String::with_capacity(12);
        for &c in window {
            s.push(c);
        }
        if !grams.contains(&s) {
            grams.push(s);
        }
    }
    grams
}

/// Longest edge n-gram of the `_index_prefix` sub-field.
const SAYT_MAX_PREFIX_CHARS: usize = 20;

/// Generated sub-field tokens for a `search_as_you_type` field.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchAsYouTypeTokens {
    /// Shingles of `_2gram` up to `_<max_shingle_size>gram`: entry `i` holds the shingles of
    /// `i + 2` words.
    pub shingles: Vec<Vec<String>>,
    /// Edge n-grams of the shingles of the longest size, and of the shorter shingles at the end
    /// of the text (`_index_prefix`).
    pub index_prefixes: Vec<String>,
}

/// Generates the `_<n>gram` and `_index_prefix` tokens of `text` for a field with the given
/// `max_shingle_size` using the legacy (pre-1.3.1) whitespace/non-alphanumeric splitter.
#[must_use]
pub fn generate_search_as_you_type_tokens(
    text: &str,
    max_shingle_size: usize,
) -> SearchAsYouTypeTokens {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    generate_search_as_you_type_tokens_from_words(&refs, max_shingle_size)
}

/// Generates the `_<n>gram` and `_index_prefix` tokens from already-analyzed `words`.
#[must_use]
pub fn generate_search_as_you_type_tokens_from_words(
    words: &[&str],
    max_shingle_size: usize,
) -> SearchAsYouTypeTokens {
    generate_search_as_you_type_tokens_from_words_opt(words, max_shingle_size, true)
}

/// Generates the `_<n>gram` and `_index_prefix` tokens from already-analyzed `words`,
/// optionally preserving duplicate prefixes across shingles (analysis v2+).
#[must_use]
pub fn generate_search_as_you_type_tokens_from_words_opt(
    words: &[&str],
    max_shingle_size: usize,
    dedup_prefixes: bool,
) -> SearchAsYouTypeTokens {
    let max = max_shingle_size.clamp(2, 4);
    let mut out = SearchAsYouTypeTokens::default();
    for size in 2..=max {
        out.shingles
            .push(words.windows(size).map(|w| w.join(" ")).collect());
    }
    let mut prefixes: Vec<String> = Vec::new();
    for start in 0..words.len() {
        let end = (start + max).min(words.len());
        let shingle = words[start..end].join(" ");
        let mut gram = String::new();
        for (count, ch) in shingle.chars().enumerate() {
            if count >= SAYT_MAX_PREFIX_CHARS {
                break;
            }
            gram.push(ch);
            prefixes.push(gram.clone());
        }
    }
    if dedup_prefixes {
        prefixes.sort_unstable();
        prefixes.dedup();
    }
    out.index_prefixes = prefixes;
    out
}

/// Java `Math.round(double)`: ties round toward positive infinity, NaN maps to 0 and values
/// outside the `i64` range saturate to `i64::MIN` / `i64::MAX`.
#[must_use]
pub fn java_round_to_i64(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    let floor = x.floor();
    let rounded = if x - floor >= 0.5 { floor + 1.0 } else { floor };
    // `as` saturates for out-of-range doubles.
    rounded as i64
}

/// Encodes a `scaled_float` value as Java `Math.round(value * scaling_factor)`; a scaled value
/// beyond the `i64` range saturates. Returns `None` only for a non-finite `value` or an invalid
/// scaling factor.
pub fn encode_scaled_float(value: f64, scaling_factor: f64) -> Option<i64> {
    if !value.is_finite() || !scaling_factor.is_finite() || scaling_factor <= 0.0 {
        return None;
    }
    Some(java_round_to_i64(value * scaling_factor))
}

/// Decodes a stored `scaled_float` long into the double OpenSearch renders and sorts by:
/// `scaled * (1.0 / scaling_factor)`.
#[must_use]
pub fn decode_scaled_float(scaled: i64, scaling_factor: f64) -> f64 {
    (scaled as f64) * (1.0 / scaling_factor)
}

/// Maps a double `search_after` value on a `scaled_float` sort onto the stored long domain.
///
/// Returns the long cursor such that "strictly after the cursor" in long space selects exactly
/// the documents whose decoded double is strictly after `cursor` in the requested direction.
#[must_use]
pub fn scaled_float_cursor_long(cursor: f64, scaling_factor: f64, descending: bool) -> Option<i64> {
    let base = encode_scaled_float(cursor, scaling_factor)?;
    let decoded = |l: i64| decode_scaled_float(l, scaling_factor);
    let mut l = base;
    if !descending {
        // Largest long whose decoded value is <= cursor.
        while decoded(l) > cursor {
            l = l.checked_sub(1)?;
        }
        while decoded(l.checked_add(1)?) <= cursor {
            l = l.checked_add(1)?;
        }
        Some(l)
    } else {
        // Smallest long whose decoded value is >= cursor.
        while decoded(l) < cursor {
            l = l.checked_add(1)?;
        }
        while decoded(l.checked_sub(1)?) >= cursor {
            l = l.checked_sub(1)?;
        }
        Some(l)
    }
}

/// Rounds an `f32` to the nearest IEEE-754 binary16 value (ties to even) and widens it back,
/// which is the precision a `half_float` field stores. Values beyond the binary16 range become
/// infinite, mirroring `Float.floatToFloat16`.
#[must_use]
pub fn quantize_half_float(value: f32) -> f32 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let magnitude = value.abs();
    // binary16 keeps 10 fraction bits; subnormals share the 2^-14 exponent.
    let exp = (((magnitude.to_bits() >> 23) & 0xff) as i32 - 127).max(-14);
    let quantum = f32::from_bits(((exp - 10 + 127) as u32) << 23);
    let rounded = (magnitude / quantum).round_ties_even() * quantum;
    let rounded = if rounded > 65504.0 {
        f32::INFINITY
    } else {
        rounded
    };
    rounded.copysign(value)
}

/// Parses an ISO-8601 date/datetime string (up to nanosecond fractional precision) or integer
/// Unix epoch nanoseconds into `i64` nanoseconds since `1970-01-01T00:00:00Z`.
pub fn parse_date_nanos(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    // Plain integer epoch nanos?
    if let Ok(ns) = s.parse::<i64>() {
        return Some(ns);
    }
    let (date_part, rest) = if let Some(pair) = s.split_once('T') {
        pair
    } else if let Some(pair) = s.split_once(' ') {
        pair
    } else {
        (s, "")
    };
    let mut dp = date_part.split('-');
    let year: i64 = dp.next()?.parse().ok()?;
    let month: u32 = dp.next()?.parse().ok()?;
    let day: u32 = dp.next()?.parse().ok()?;
    if dp.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let mut total_secs = days.checked_mul(86_400)?;
    let mut nanos: i64 = 0;

    if !rest.is_empty() {
        let time_str = rest.strip_suffix('Z').unwrap_or(rest);
        let (hms_part, frac_part) = match time_str.split_once('.') {
            Some((h, f)) => (h, Some(f)),
            None => (time_str, None),
        };
        let mut tp = hms_part.split(':');
        let hour: i64 = tp.next()?.parse().ok()?;
        let min: i64 = tp.next()?.parse().ok()?;
        let sec: i64 = tp.next().unwrap_or("0").parse().ok()?;
        if tp.next().is_some()
            || !(0..24).contains(&hour)
            || !(0..60).contains(&min)
            || !(0..60).contains(&sec)
        {
            return None;
        }
        total_secs = total_secs.checked_add(hour * 3600 + min * 60 + sec)?;
        if let Some(frac) = frac_part {
            if frac.is_empty() || frac.len() > 9 || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut val: i64 = 0;
            for &b in frac.as_bytes() {
                val = val * 10 + i64::from(b - b'0');
            }
            for _ in frac.len()..9 {
                val *= 10;
            }
            nanos = val;
        }
    }

    total_secs.checked_mul(1_000_000_000)?.checked_add(nanos)
}

/// Inclusive or exclusive bound for a parsed range field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeBoundsSpec {
    /// Raw lower bound string (if specified).
    pub lower: Option<String>,
    /// Whether the lower bound is inclusive (`gte`).
    pub lower_inclusive: bool,
    /// Raw upper bound string (if specified).
    pub upper: Option<String>,
    /// Whether the upper bound is inclusive (`lte`).
    pub upper_inclusive: bool,
}

/// ISO-8601 text of epoch milliseconds, the form in which `date_range` bounds are stored.
fn iso_from_millis(ms: i64) -> String {
    let (days, in_day) = (ms.div_euclid(86_400_000), ms.rem_euclid(86_400_000));
    let (y, m, d) = crate::star_tree::format::civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        in_day / 3_600_000,
        in_day / 60_000 % 60,
        in_day / 1000 % 60,
        in_day % 1000
    )
}

impl RangeBoundsSpec {
    /// Reads the bounds of a `date_range` value with the `format` of its field and writes them
    /// back as ISO-8601 text, which every later reader understands.
    fn with_dates_read_by(&self, format: &str) -> QuorixResult<Self> {
        let read = |raw: &Option<String>, upper: bool| -> QuorixResult<Option<String>> {
            let Some(text) = raw else { return Ok(None) };
            let (lo, hi) = crate::mapping::date_pattern::parse_date_format_bounds(text, format)
                .ok_or_else(|| QuorixError::MapperParsing {
                    reason: format!("failed to parse date field [{text}] with format [{format}]"),
                    index: None,
                    caused_by: None,
                })?;
            let ms = (if upper { hi } else { lo }).div_euclid(1_000_000);
            Ok(Some(iso_from_millis(i64::try_from(ms).unwrap_or(0))))
        };
        Ok(Self {
            lower: read(&self.lower, false)?,
            upper: read(&self.upper, true)?,
            ..self.clone()
        })
    }

    /// Validates the bounds against `field_type` and returns a canonical summary string.
    /// `format` is the explicit date format of a `date_range` field.
    pub fn validate_and_encode(
        &self,
        field_type: FieldType,
        format: Option<&str>,
    ) -> QuorixResult<String> {
        if field_type == FieldType::DateRange
            && let Some(format) = format
        {
            return self
                .with_dates_read_by(format)?
                .validate_and_encode(field_type, None);
        }
        let lower_ord = self
            .lower
            .as_deref()
            .map(|v| parse_bound_key(field_type, v));
        let upper_ord = self
            .upper
            .as_deref()
            .map(|v| parse_bound_key(field_type, v));

        let l_key = match lower_ord {
            Some(Ok(k)) => Some(k),
            Some(Err(msg)) => {
                return Err(QuorixError::MapperParsing {
                    reason: msg,
                    index: None,
                    caused_by: None,
                });
            }
            None => None,
        };
        let u_key = match upper_ord {
            Some(Ok(k)) => Some(k),
            Some(Err(msg)) => {
                return Err(QuorixError::MapperParsing {
                    reason: msg,
                    index: None,
                    caused_by: None,
                });
            }
            None => None,
        };

        if let (Some(l), Some(u)) = (&l_key, &u_key) {
            let invalid = if self.lower_inclusive && self.upper_inclusive {
                l > u
            } else {
                l >= u
            };
            if invalid {
                return Err(QuorixError::MapperParsing {
                    reason: format!(
                        "lower bound [{:?}] must not exceed upper bound [{:?}] for [{field_type}]",
                        self.lower, self.upper
                    ),
                    index: None,
                    caused_by: None,
                });
            }
        }

        let lb = if self.lower_inclusive { "[" } else { "(" };
        let ub = if self.upper_inclusive { "]" } else { ")" };
        let lo = self.lower.as_deref().unwrap_or("*");
        let hi = self.upper.as_deref().unwrap_or("*");
        Ok(format!("{lb}{lo},{hi}{ub}"))
    }
}

fn parse_bound_key(field_type: FieldType, raw: &str) -> Result<Vec<u8>, String> {
    match field_type {
        FieldType::IntegerRange => {
            let v: i32 = raw
                .parse()
                .map_err(|_| format!("invalid integer_range bound [{raw}]"))?;
            let ordered = (i64::from(v) as u64) ^ (1u64 << 63);
            Ok(ordered.to_be_bytes().to_vec())
        }
        FieldType::LongRange => {
            let v: i64 = raw
                .parse()
                .map_err(|_| format!("invalid long_range bound [{raw}]"))?;
            let ordered = (v as u64) ^ (1u64 << 63);
            Ok(ordered.to_be_bytes().to_vec())
        }
        FieldType::FloatRange => {
            let v: f32 = raw
                .parse()
                .ok()
                .filter(|x: &f32| x.is_finite())
                .ok_or_else(|| format!("invalid float_range bound [{raw}]"))?;
            Ok(f64_ordered_key(f64::from(v)).to_be_bytes().to_vec())
        }
        FieldType::DoubleRange => {
            let v: f64 = raw
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite())
                .ok_or_else(|| format!("invalid double_range bound [{raw}]"))?;
            Ok(f64_ordered_key(v).to_be_bytes().to_vec())
        }
        FieldType::DateRange => {
            let ns =
                parse_date_nanos(raw).ok_or_else(|| format!("invalid date_range bound [{raw}]"))?;
            let ordered = (ns as u64) ^ (1u64 << 63);
            Ok(ordered.to_be_bytes().to_vec())
        }
        FieldType::IpRange => {
            let ip: IpAddr = raw
                .parse()
                .map_err(|_| format!("invalid ip_range bound [{raw}]"))?;
            Ok(encode_ip_key(ip).to_vec())
        }
        other => Err(format!("not a range field type: [{other}]")),
    }
}

fn f64_ordered_key(v: f64) -> u64 {
    let bits = if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    };
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

/// Resolves an `alias` field transparently to its concrete target field path.
///
/// - If `field_name` is a concrete (non-alias) field or not mapped at all, returns `field_name`.
/// - If `field_name` is an `alias`, returns the target `path` after verifying the target exists
///   and is not itself an `alias`.
pub fn resolve_field_alias<'a>(
    mapping: &'a IndexMapping,
    field_name: &'a str,
) -> QuorixResult<&'a str> {
    let Some(field) = mapping.get_field_path(field_name) else {
        return Ok(field_name);
    };
    if field.field_type != FieldType::Alias {
        return Ok(field_name);
    }
    let Some(target) = field.alias_path.as_deref() else {
        return Err(QuorixError::MapperParsing {
            reason: format!("alias field [{field_name}] is missing required [path] parameter"),
            index: None,
            caused_by: None,
        });
    };
    let Some(target_field) = mapping.get_field_path(target) else {
        return Err(QuorixError::MapperParsing {
            reason: format!("alias field [{field_name}] targets unknown field [{target}]"),
            index: None,
            caused_by: None,
        });
    };
    if target_field.field_type == FieldType::Alias {
        return Err(QuorixError::MapperParsing {
            reason: format!("alias field [{field_name}] cannot point to another alias [{target}]"),
            index: None,
            caused_by: None,
        });
    }
    Ok(target)
}

/// Returns `true` if `field` is one of the 6 OpenSearch range field types.
#[must_use]
pub const fn is_range_field_type(ft: FieldType) -> bool {
    matches!(
        ft,
        FieldType::IntegerRange
            | FieldType::FloatRange
            | FieldType::LongRange
            | FieldType::DoubleRange
            | FieldType::DateRange
            | FieldType::IpRange
    )
}

/// Helper to look up a field mapping by dotted path.
#[must_use]
pub fn is_flat_object_ancestor<'a>(
    mapping: &'a IndexMapping,
    dotted_path: &str,
) -> Option<&'a FieldMapping> {
    let mut cur = dotted_path;
    while let Some((prefix, _)) = cur.rsplit_once('.') {
        if let Some(f) = mapping.get_field_path(prefix)
            && f.field_type == FieldType::FlatObject
        {
            return Some(f);
        }
        cur = prefix;
    }
    None
}
