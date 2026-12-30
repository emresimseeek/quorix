//! Processors of the OpenSearch ingest-common module that are not part of the basic set, and
//! the date, dissect and hash helpers they and the basic processors share.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use jiff::tz::TimeZone;
use quorix_common::{QuorixError, QuorixResult, wildcard_match};

use crate::ingest::doc::{IngestDoc, IngestValue};
use crate::ingest::hash::{md5, sha1, sha256};
use crate::xcontent::base64::encode_base64;

type Params = BTreeMap<String, IngestValue>;

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn opt_str<'a>(p: &'a Params, key: &str) -> Option<&'a str> {
    p.get(key).and_then(IngestValue::as_str)
}

fn opt_bool(p: &Params, key: &str, default: bool) -> bool {
    match p.get(key) {
        Some(IngestValue::Bool(b)) => *b,
        _ => default,
    }
}

fn str_list(val: Option<&IngestValue>) -> Vec<String> {
    match val {
        Some(IngestValue::Str(s)) => vec![s.clone()],
        Some(IngestValue::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

/// Java type name of a value as OpenSearch prints it in cast errors.
fn java_name(val: &IngestValue) -> &'static str {
    crate::ingest::config::java_type_name(val)
}

/// The Rust form of a Java regular expression (the dialects agree on what ingest uses).
#[must_use]
pub fn java_regex_to_rust(pattern: &str) -> String {
    pattern.to_owned()
}

/// Error of a missing source field: empty paths, then missing fields.
pub fn missing_field(path: &str) -> QuorixError {
    if path.is_empty() {
        illegal("field path cannot be null nor empty")
    } else {
        illegal(format!(
            "field [{path}] not present as part of path [{path}]"
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Hashes
// ---------------------------------------------------------------------------------------------

/// The canonical name of a fingerprint hash method, `None` for unknown ones.
#[must_use]
pub fn hash_method_name(method: &str) -> Option<&'static str> {
    match method.to_ascii_uppercase().as_str() {
        "MD5@2.16.0" => Some("MD5@2.16.0"),
        "SHA-1@2.16.0" => Some("SHA-1@2.16.0"),
        "SHA-256@2.16.0" => Some("SHA-256@2.16.0"),
        "SHA3-256@2.16.0" => Some("SHA3-256@2.16.0"),
        _ => None,
    }
}

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];
const KECCAK_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

fn keccak_f(state: &mut [u64; 25]) {
    for rc in KECCAK_RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        let mut last = state[1];
        for i in 0..24 {
            let j = KECCAK_PI[i];
            let tmp = state[j];
            state[j] = last.rotate_left(KECCAK_ROT[i]);
            last = tmp;
        }
        for y in 0..5 {
            let row = [
                state[5 * y],
                state[5 * y + 1],
                state[5 * y + 2],
                state[5 * y + 3],
                state[5 * y + 4],
            ];
            for x in 0..5 {
                state[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        state[0] ^= rc;
    }
}

/// SHA3-256 of `data`.
#[must_use]
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    const RATE: usize = 136;
    let mut state = [0u64; 25];
    let absorb = |block: &[u8], state: &mut [u64; 25]| {
        let (lanes, _) = block.as_chunks::<8>();
        for (i, lane) in lanes.iter().enumerate() {
            state[i] ^= u64::from_le_bytes(*lane);
        }
        keccak_f(state);
    };
    let (full, rest) = data.as_chunks::<RATE>();
    for block in full {
        absorb(block, &mut state);
    }
    let mut last = [0u8; RATE];
    last[..rest.len()].copy_from_slice(rest);
    last[rest.len()] ^= 0x06;
    last[RATE - 1] ^= 0x80;
    absorb(&last, &mut state);
    let mut out = [0u8; 32];
    let (lanes, _) = out.as_chunks_mut::<8>();
    for (chunk, lane) in lanes.iter_mut().zip(state) {
        *chunk = lane.to_le_bytes();
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------------------

/// A time zone of a processor: the printing zone and the reader of wall clock times.
pub struct Zone {
    tz: TimeZone,
    local: quorix_index::LocalZone,
}

impl Zone {
    fn utc() -> Self {
        Self::parse("UTC").unwrap_or_else(|_| unreachable!("UTC is a zone"))
    }

    /// Wall clock epoch milliseconds (as if UTC) of the instant `ms`.
    fn to_local(&self, ms: i64) -> i64 {
        let offset = jiff::Timestamp::from_millisecond(ms)
            .map_or(0, |ts| self.tz.to_offset_info(ts).offset().seconds());
        ms + i64::from(offset) * 1000
    }

    /// Reads a zone name; offsets like `+01:00` and region ids are both accepted.
    pub fn parse(id: &str) -> QuorixResult<Self> {
        let tz = quorix_index::java_zone_id(id)
            .ok_or_else(|| illegal(format!("Unknown time-zone ID: {id}")))?;
        let local = quorix_index::LocalZone::parse(id)
            .ok_or_else(|| illegal(format!("Unknown time-zone ID: {id}")))?;
        Ok(Self { tz, local })
    }
}

/// Days since 1970-01-01 to (year, month, day).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn iso_has_offset(text: &str) -> bool {
    let Some(time) = text.split_once('T').map(|(_, t)| t) else {
        return false;
    };
    time.ends_with('Z') || time.contains('+') || time.rfind('-').is_some_and(|i| i > 0)
}

/// Epoch milliseconds of a date `value` read with the ingest `format` (`ISO8601`, `UNIX`,
/// `UNIX_MS`, `TAI64N` or a Java pattern); wall clock times belong to `zone`.
pub fn parse_ingest_date(value: &str, format: &str, zone: &Zone) -> QuorixResult<i64> {
    let bad = || illegal(format!("could not parse [{value}] with format [{format}]"));
    let to_ms = |ns: i128| i64::try_from(ns.div_euclid(1_000_000)).map_err(|_| bad());
    match format {
        "UNIX" => {
            let secs: f64 = value.trim().parse().map_err(|_| bad())?;
            Ok((secs * 1000.0) as i64)
        }
        "UNIX_MS" => value.trim().parse::<i64>().map_err(|_| bad()),
        "TAI64N" => {
            let v = value.strip_prefix('@').unwrap_or(value);
            let base = i64::from_str_radix(v.get(1..16).ok_or_else(bad)?, 16).map_err(|_| bad())?;
            let rest =
                i64::from_str_radix(v.get(16..24).ok_or_else(bad)?, 16).map_err(|_| bad())?;
            Ok(base * 1000 - 10000 + rest / 1_000_000)
        }
        "ISO8601" => {
            let (lo, _) = quorix_index::parse_date_format_bounds(
                value,
                "strict_date_optional_time||date_optional_time",
            )
            .ok_or_else(bad)?;
            let ms = to_ms(lo)?;
            Ok(if iso_has_offset(value) {
                ms
            } else {
                zone.local.local_to_utc_millis(ms)
            })
        }
        pattern => {
            let (lo, _) = quorix_index::parse_date_format_bounds(value, pattern).ok_or_else(bad)?;
            let ms = to_ms(lo)?;
            Ok(zone.local.local_to_utc_millis(ms))
        }
    }
}

/// Prints `ms` in `tz` with the Java date `format`.
pub fn format_ingest_date(ms: i64, zone: &Zone, format: &str) -> QuorixResult<String> {
    quorix_index::format_epoch_millis_in_zone(ms, &zone.tz, format)
        .ok_or_else(|| illegal(format!("invalid output format [{format}]")))
}

/// The `date` processor.
pub fn proc_date(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = opt_str(p, "field").unwrap_or_default();
    let target = opt_str(p, "target_field").unwrap_or("@timestamp");
    let tz = match opt_str(p, "timezone") {
        Some(t) => Zone::parse(&doc.render_template(t))?,
        None => Zone::utc(),
    };
    let output = opt_str(p, "output_format").unwrap_or("yyyy-MM-dd'T'HH:mm:ss.SSSXXX");
    if quorix_index::unknown_date_pattern_letter(output).is_some() {
        return Err(illegal(format!("invalid output format [{output}]")));
    }
    let value = match doc.get_field_owned(field) {
        Some(IngestValue::Null) | None => return Err(missing_field(field)),
        Some(v) => v.to_string_value(),
    };
    let formats = str_list(p.get("formats"));
    let mut parsed = None;
    let mut last_error: Option<quorix_common::CausedBy> = None;
    for format in &formats {
        match parse_ingest_date(&value, format, &tz) {
            Ok(ms) => {
                parsed = Some(ms);
            }
            Err(_) => {
                let shown = if format == "ISO8601" {
                    "iso8601"
                } else {
                    format.as_str()
                };
                let mut cause = quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    format!("failed to parse date field [{value}] with format [{shown}]"),
                );
                let idx = date_parse_error_index(&value, format);
                cause.caused_by = Some(Box::new(quorix_common::CausedBy::new(
                    "date_time_parse_exception",
                    format!("Text '{value}' could not be parsed at index {idx}"),
                )));
                last_error = Some(cause);
            }
        }
        if parsed.is_some() {
            break;
        }
    }
    let Some(ms) = parsed else {
        return Err(QuorixError::Typed {
            status: 400,
            error_type: "illegal_argument_exception".to_owned(),
            reason: format!("unable to parse date [{value}]"),
            caused_by: last_error.map(Box::new),
        });
    };
    let text = format_ingest_date(ms, &tz, output)?;
    doc.set_field(target, IngestValue::Str(text))
}

/// The `date_index_name` processor: the document goes to the index of its date.
pub fn proc_date_index_name(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = opt_str(p, "field").unwrap_or_default();
    let tz = match opt_str(p, "timezone") {
        Some(t) => Zone::parse(t)?,
        None => Zone::utc(),
    };
    let formats = {
        let list = str_list(p.get("date_formats"));
        if list.is_empty() {
            vec!["yyyy-MM-dd'T'HH:mm:ss.SSSXX".to_owned()]
        } else {
            list
        }
    };
    let value = match doc.get_field_owned(field) {
        Some(IngestValue::Null) | None => None,
        Some(v) => Some(v.to_string_value()),
    };
    let mut parsed = None;
    let mut last_error: Option<quorix_common::CausedBy> = None;
    for format in &formats {
        if let Some(v) = value.as_deref() {
            if let Ok(ms) = parse_ingest_date(v, format, &tz) {
                parsed = Some(ms);
            } else {
                let shown_fmt = if format == "ISO8601" {
                    "iso8601"
                } else {
                    format.as_str()
                };
                let mut cause = quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    format!("failed to parse date field [{v}] with format [{shown_fmt}]"),
                );
                let idx = date_parse_error_index(v, format);
                cause.caused_by = Some(Box::new(quorix_common::CausedBy::new(
                    "date_time_parse_exception",
                    format!("Text '{v}' could not be parsed at index {idx}"),
                )));
                last_error = Some(cause);
            }
        }
    }
    let Some(ms) = parsed else {
        let shown = value.unwrap_or_else(|| "null".to_owned());
        return Err(QuorixError::Typed {
            status: 400,
            error_type: "illegal_argument_exception".to_owned(),
            reason: format!("unable to parse date [{shown}]"),
            caused_by: last_error.map(Box::new),
        });
    };
    let prefix = doc.render_template(opt_str(p, "index_name_prefix").unwrap_or(""));
    let name_format = doc.render_template(opt_str(p, "index_name_format").unwrap_or("yyyy-MM-dd"));
    let rounding = doc.render_template(opt_str(p, "date_rounding").unwrap_or("d"));
    let rounded = round_date(ms, &tz, &rounding)?;
    let name = format_ingest_date(rounded, &tz, &name_format)?;
    let tz_label = opt_str(p, "timezone").unwrap_or("UTC");
    doc.index = format!("<{prefix}{{{name}||/{rounding}{{{name_format}|{tz_label}}}}}>");
    Ok(())
}

/// First character offset where `value` fails to match Java date `format`, matching
/// `DateTimeParseException` wording (`Text '<value>' could not be parsed at index <i>`).
fn date_parse_error_index(value: &str, format: &str) -> usize {
    if format == "ISO8601" {
        return iso_parse_error_index(value);
    }
    let bytes = value.as_bytes();
    let pat = format.as_bytes();
    let mut vi = 0usize;
    let mut pi = 0usize;
    while pi < pat.len() {
        if pat[pi] == b'\'' {
            pi += 1;
            if pi < pat.len() && pat[pi] == b'\'' {
                if bytes.get(vi) != Some(&b'\'') {
                    return vi;
                }
                vi += 1;
                pi += 1;
                continue;
            }
            while pi < pat.len() && pat[pi] != b'\'' {
                if bytes.get(vi) != Some(&pat[pi]) {
                    return vi;
                }
                vi += 1;
                pi += 1;
            }
            if pi < pat.len() {
                pi += 1;
            }
            continue;
        }
        let ch = pat[pi];
        let mut run = 0usize;
        while pi + run < pat.len() && pat[pi + run] == ch {
            run += 1;
        }
        pi += run;
        match ch {
            b'y' | b'u' | b'M' | b'd' | b'H' | b'h' | b'm' | b's' | b'S' | b'D' | b'k' | b'K' => {
                for _ in 0..run {
                    if !bytes.get(vi).is_some_and(u8::is_ascii_digit) {
                        return vi;
                    }
                    vi += 1;
                }
            }
            b'X' | b'x' | b'Z' => {
                if bytes.get(vi) == Some(&b'Z') {
                    vi += 1;
                } else if matches!(bytes.get(vi), Some(b'+' | b'-')) {
                    let rest = &bytes[vi + 1..];
                    let digits = rest
                        .iter()
                        .take_while(|b| b.is_ascii_digit() || **b == b':')
                        .count();
                    if digits < 2 {
                        return vi;
                    }
                    vi += 1 + digits;
                } else {
                    return vi;
                }
            }
            _ => {
                for _ in 0..run {
                    if bytes.get(vi) != Some(&ch) {
                        return vi;
                    }
                    vi += 1;
                }
            }
        }
    }
    vi
}

fn iso_parse_error_index(value: &str) -> usize {
    let bytes = value.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return 0;
    }
    let mut i = 0usize;
    while i < bytes.len()
        && (bytes[i].is_ascii_digit()
            || matches!(bytes[i], b'-' | b'T' | b':' | b'.' | b'+' | b'Z'))
    {
        i += 1;
    }
    i
}

fn round_date(ms: i64, zone: &Zone, unit: &str) -> QuorixResult<i64> {
    let local = zone.to_local(ms);
    let day_ms = 86_400_000i64;
    let days = local.div_euclid(day_ms);
    let floor_local = match unit {
        "y" => {
            let (y, _, _) = civil_from_days(days);
            quorix_index::days_from_civil(y, 1, 1) * day_ms
        }
        "M" => {
            let (y, m, _) = civil_from_days(days);
            quorix_index::days_from_civil(y, u32::try_from(m).unwrap_or(1), 1) * day_ms
        }
        "w" => (days - (days + 3).rem_euclid(7)) * day_ms,
        "d" => days * day_ms,
        "h" | "H" => local.div_euclid(3_600_000) * 3_600_000,
        "m" => local.div_euclid(60_000) * 60_000,
        "s" => local.div_euclid(1000) * 1000,
        other => {
            return Err(illegal(format!(
                "failed to parse date field [{other}]: unknown rounding unit"
            )));
        }
    };
    Ok(zone.local.local_to_utc_millis(floor_local))
}

// ---------------------------------------------------------------------------------------------
// Simple field processors
// ---------------------------------------------------------------------------------------------

/// The `copy` processor.
pub fn proc_copy(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let source = doc.render_template(opt_str(p, "source_field").unwrap_or_default());
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    if source.is_empty() || !doc.has_field(&source) {
        if ignore_missing {
            return Ok(());
        }
        return Err(if source.is_empty() {
            illegal("source field path cannot be null nor empty")
        } else {
            illegal(format!("source field [{source}] doesn't exist"))
        });
    }
    let target = doc.render_template(opt_str(p, "target_field").unwrap_or_default());
    if target.is_empty() {
        return Err(illegal("target field path cannot be null nor empty"));
    }
    if source == target {
        return Err(illegal(
            "source field path and target field path cannot be same",
        ));
    }
    let existing = doc.get_field_owned(&target);
    if opt_bool(p, "override_target", false) || matches!(existing, None | Some(IngestValue::Null)) {
        let value = doc.get_field_owned(&source).unwrap_or(IngestValue::Null);
        doc.set_field(&target, value)?;
    } else {
        return Err(illegal(format!("target field [{target}] already exists")));
    }
    if opt_bool(p, "remove_source", false) {
        doc.remove_field(&source);
    }
    Ok(())
}

/// The `remove_by_pattern` processor.
pub fn proc_remove_by_pattern(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let include = p.contains_key("field_pattern")
        && !matches!(p.get("field_pattern"), Some(IngestValue::Null));
    let patterns = if include {
        str_list(p.get("field_pattern"))
    } else {
        str_list(p.get("exclude_field_pattern"))
    };
    let keys: Vec<String> = doc.source.keys().cloned().collect();
    for key in keys {
        let matched = patterns.iter().any(|pat| wildcard_match(pat, &key));
        if matched == include {
            doc.source.remove(&key);
        }
    }
    Ok(())
}

fn compare_values(a: &IngestValue, b: &IngestValue) -> std::cmp::Ordering {
    match (a, b) {
        (IngestValue::Str(x), IngestValue::Str(y)) => x.cmp(y),
        (IngestValue::Bool(x), IngestValue::Bool(y)) => x.cmp(y),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            _ => a.to_string_value().cmp(&b.to_string_value()),
        },
    }
}

/// The `sort` processor.
pub fn proc_sort(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = opt_str(p, "field").unwrap_or_default();
    let target = opt_str(p, "target_field").unwrap_or(field);
    let desc = opt_str(p, "order") == Some("desc");
    match doc.get_field_owned(field) {
        None => Err(illegal(format!(
            "field [{field}] not present as part of path [{field}]"
        ))),
        Some(IngestValue::Null) => Err(illegal(format!("field [{field}] is null, cannot sort."))),
        Some(IngestValue::Array(mut items)) => {
            items.sort_by(compare_values);
            if desc {
                items.reverse();
            }
            doc.set_field(target, IngestValue::Array(items))
        }
        Some(other) => Err(illegal(format!(
            "field [{field}] of type [{}] cannot be cast to [java.util.List]",
            java_name(&other)
        ))),
    }
}

/// Reads a string source field the way the string processors do; `Ok(None)` for ignored
/// missing fields.
pub(crate) fn string_source(
    p: &Params,
    doc: &IngestDoc,
) -> QuorixResult<Option<(String, String, String)>> {
    let field = doc.render_template(opt_str(p, "field").unwrap_or_default());
    let target = opt_str(p, "target_field")
        .map(|t| doc.render_template(t))
        .unwrap_or_else(|| field.clone());
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    match doc.get_field_owned(&field) {
        None if ignore_missing => Ok(None),
        None => Err(missing_field(&field)),
        Some(IngestValue::Null) if ignore_missing => Ok(None),
        Some(IngestValue::Null) => Err(illegal(format!(
            "field [{field}] is null, cannot process it."
        ))),
        Some(IngestValue::Str(s)) => Ok(Some((field, target, s))),
        Some(other) => Err(illegal(format!(
            "field [{field}] of type [{}] cannot be cast to [java.lang.String]",
            java_name(&other)
        ))),
    }
}

/// Parses a byte size like `1kb` or `1.5mb`.
pub fn parse_byte_size(text: &str) -> QuorixResult<i64> {
    let fail = |why: &str| {
        illegal(format!(
            "failed to parse setting [Ingest Field] with value [{text}] as a size in bytes: {why}"
        ))
    };
    let lower = text.trim().to_ascii_lowercase();
    if lower == "0" || lower == "-1" {
        return Ok(lower.parse().unwrap_or(0));
    }
    let units: [(&str, u32); 11] = [
        ("pb", 5),
        ("tb", 4),
        ("gb", 3),
        ("mb", 2),
        ("kb", 1),
        ("p", 5),
        ("t", 4),
        ("g", 3),
        ("m", 2),
        ("k", 1),
        ("b", 0),
    ];
    for (unit, power) in units {
        if let Some(num) = lower.strip_suffix(unit) {
            let num = num.trim();
            return match num.parse::<i64>() {
                Ok(n) => n
                    .checked_mul(1024_i64.pow(power))
                    .ok_or_else(|| fail("size overflows")),
                Err(_) if num.parse::<f64>().is_ok() => Err(QuorixError::ParseException {
                    reason: format!(
                        "Failed to parse bytes value [{text}]. Fractional bytes values have been deprecated since Legacy 6.2. Use non-fractional bytes values instead: found for setting [Ingest Field]"
                    ),
                    caused_by: Some(Box::new(quorix_common::CausedBy::new(
                        "number_format_exception",
                        format!("For input string: \"{num}\""),
                    ))),
                }),
                Err(_) => Err(fail("unit is missing or unrecognized")),
            };
        }
    }
    Err(fail("unit is missing or unrecognized"))
}

/// The `bytes` processor.
/// Formats a value the way Java's `Object.toString()` does for ingest error messages and `join`.
pub(crate) fn java_display(v: &IngestValue) -> String {
    match v {
        IngestValue::Null => "null".to_owned(),
        IngestValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(java_display).collect();
            format!("[{}]", parts.join(", "))
        }
        IngestValue::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{k}={}", java_display(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => other.to_string_value(),
    }
}

/// Applies a text processor to a scalar string or every element of a string list.
pub(crate) fn apply_string_processor(
    p: &Params,
    doc: &mut IngestDoc,
    mut transform: impl FnMut(&str) -> QuorixResult<IngestValue>,
) -> QuorixResult<()> {
    let field = opt_str(p, "field").unwrap_or_default();
    let field = doc.render_template(field);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    match doc.get_field_owned(&field) {
        Some(IngestValue::Null) | None if ignore_missing => Ok(()),
        None => Err(missing_field(&field)),
        Some(IngestValue::Null) => Err(illegal(format!(
            "field [{field}] is null, cannot process it."
        ))),
        Some(IngestValue::Str(s)) => {
            let out = transform(&s)?;
            doc.set_field(&target, out)
        }
        Some(IngestValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    IngestValue::Str(s) => out.push(transform(&s)?),
                    IngestValue::Null => {
                        return Err(illegal(format!(
                            "value [null] in list field [{field}] is null"
                        )));
                    }
                    other => {
                        return Err(illegal(format!(
                            "value [{}] of type [{}] in list field [{field}] cannot be cast to [java.lang.String]",
                            java_display(&other),
                            java_name(&other)
                        )));
                    }
                }
            }
            doc.set_field(&target, IngestValue::Array(out))
        }
        Some(other) => Err(illegal(format!(
            "field [{field}] of type [{}] cannot be cast to [java.lang.String]",
            java_name(&other)
        ))),
    }
}

pub fn proc_bytes(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    apply_string_processor(p, doc, |s| {
        let n = parse_byte_size(s).map_err(|e| match e {
            QuorixError::IllegalArgument { reason } => QuorixError::ParseException {
                reason,
                caused_by: None,
            },
            other => other,
        })?;
        Ok(IngestValue::Int(n))
    })
}

const INLINE_TAGS: [&str; 30] = [
    "a", "abbr", "acronym", "b", "basefont", "bdo", "big", "cite", "code", "dfn", "em", "font",
    "i", "img", "input", "kbd", "label", "q", "s", "samp", "select", "small", "span", "strike",
    "strong", "sub", "sup", "textarea", "tt", "u",
];

/// Text of `html` without markup: block tags become a newline, inline tags vanish, scripts,
/// styles and comments are dropped and the common entities are read.
#[must_use]
pub fn strip_html(html: &str) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut i = 0;
    let mut skip_until: Option<&'static str> = None;
    while i < bytes.len() {
        let rest = &html[i..];
        if let Some(close) = skip_until {
            let lower = rest.to_ascii_lowercase();
            match lower.find(close) {
                Some(at) => {
                    i += at + close.len();
                    skip_until = None;
                    if let Some(end) = html[i..].find('>') {
                        i += end + 1;
                    }
                }
                None => break,
            }
            continue;
        }
        if rest.starts_with("<!--") {
            match rest.find("-->") {
                Some(end) => i += end + 3,
                None => break,
            }
            continue;
        }
        if bytes[i] == b'<'
            && rest
                .as_bytes()
                .get(1)
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'/' || *c == b'!' || *c == b'?')
            && let Some(end) = rest.find('>')
        {
            let inner = rest[1..end].trim_start_matches('/');
            let name: String = inner
                .chars()
                .take_while(char::is_ascii_alphanumeric)
                .collect::<String>()
                .to_ascii_lowercase();
            let closing = rest[1..].starts_with('/');
            if !closing && name == "script" {
                skip_until = Some("</script");
            } else if !closing && name == "style" {
                skip_until = Some("</style");
            }
            if !INLINE_TAGS.contains(&name.as_str()) {
                out.push('\n');
            }
            i += end + 1;
            continue;
        }
        if bytes[i] == b'&'
            && let Some(end) = rest[..rest.len().min(12)].find(';')
        {
            let ent = &rest[1..end];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => ent
                    .strip_prefix('#')
                    .and_then(|n| {
                        n.strip_prefix(['x', 'X'])
                            .map_or_else(|| n.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
                    })
                    .and_then(char::from_u32),
            };
            if let Some(ch) = decoded {
                out.push(ch);
                i += end + 1;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The `html_strip` processor.
pub fn proc_html_strip(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    apply_string_processor(p, doc, |s| {
        let out = if s.contains('<') && s.contains('>') {
            strip_html(s)
        } else {
            s.to_owned()
        };
        Ok(IngestValue::Str(out))
    })
}

/// The `csv` processor.
pub fn proc_csv(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let headers = str_list(p.get("target_fields"));
    if headers.is_empty() {
        return Ok(());
    }
    let field = opt_str(p, "field").unwrap_or_default();
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let line = match doc.get_field_owned(field) {
        Some(IngestValue::Str(s)) => s,
        Some(IngestValue::Null) | None if ignore_missing => return Ok(()),
        None => return Err(missing_field(field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "field [{field}] is null, cannot process it."
            )));
        }
        Some(other) => {
            return Err(illegal(format!(
                "field [{field}] of type [{}] cannot be cast to [java.lang.String]",
                java_name(&other)
            )));
        }
    };
    let quote = opt_str(p, "quote")
        .and_then(|q| q.chars().next())
        .unwrap_or('"');
    let sep = opt_str(p, "separator")
        .and_then(|q| q.chars().next())
        .unwrap_or(',');
    let trim = opt_bool(p, "trim", false);
    let empty_value = p
        .get("empty_value")
        .filter(|v| !matches!(v, IngestValue::Null));
    let values = parse_csv_line(&line, quote, sep, trim)?;
    for (header, value) in headers.iter().zip(values) {
        if !value.is_empty() {
            doc.set_field(header, IngestValue::Str(value))?;
        } else if let Some(empty) = empty_value {
            doc.set_field(header, empty.clone())?;
        }
    }
    Ok(())
}

fn parse_csv_line(line: &str, quote: char, sep: char, trim: bool) -> QuorixResult<Vec<String>> {
    let chars: Vec<char> = line.chars().collect();
    let ws = |c: char| c == ' ' || c == '\t';
    let mut out = Vec::new();
    let mut i = 0;
    loop {
        // start of a field
        let mut value = String::new();
        while i < chars.len() && ws(chars[i]) && trim {
            i += 1;
        }
        if i < chars.len() && chars[i] == quote {
            i += 1;
            loop {
                match chars.get(i) {
                    None => return Err(illegal("Unmatched quote")),
                    Some(&c) if c == quote => {
                        if chars.get(i + 1) == Some(&quote) {
                            value.push(quote);
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    Some(&c) => {
                        value.push(c);
                        i += 1;
                    }
                }
            }
            while i < chars.len() && ws(chars[i]) {
                i += 1;
            }
            if i < chars.len() && chars[i] != sep {
                return Err(illegal(format!(
                    "character '{}' after quoted field at {}",
                    chars[i], i
                )));
            }
        } else {
            let start = i;
            while i < chars.len() && chars[i] != sep {
                if chars[i] == '\n' || chars[i] == '\r' || chars[i] == quote {
                    return Err(illegal(format!(
                        "Illegal character inside unquoted field at {i}"
                    )));
                }
                i += 1;
            }
            value = chars[start..i].iter().collect();
            if trim {
                value = value.trim_matches([' ', '\t']).to_owned();
            }
        }
        out.push(value);
        if i < chars.len() && chars[i] == sep {
            i += 1;
            if i == chars.len() {
                out.push(String::new());
                break;
            }
        } else {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Fingerprint
// ---------------------------------------------------------------------------------------------

fn flatten(prefix: &str, map: &BTreeMap<String, IngestValue>, out: &mut BTreeMap<String, String>) {
    for (k, v) in map {
        let key = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        match v {
            IngestValue::Object(inner) => flatten(&key, inner, out),
            other => {
                out.insert(key, java_to_string(other));
            }
        }
    }
}

fn java_to_string(v: &IngestValue) -> String {
    match v {
        IngestValue::Null => "null".to_owned(),
        IngestValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(java_to_string).collect();
            format!("[{}]", parts.join(", "))
        }
        other => other.to_string_value(),
    }
}

/// The `fingerprint` processor.
pub fn proc_fingerprint(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let fields = str_list(p.get("fields"));
    let exclude = str_list(p.get("exclude_fields"));
    let target = opt_str(p, "target_field").unwrap_or("fingerprint");
    let method =
        hash_method_name(opt_str(p, "hash_method").unwrap_or("SHA-1@2.16.0")).ok_or_else(|| {
            illegal(
                "hash method must be MD5@2.16.0, SHA-1@2.16.0, SHA-256@2.16.0 or SHA3-256@2.16.0",
            )
        })?;
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let mut sorted: Vec<String> = if !fields.is_empty() {
        let mut f = fields;
        f.sort();
        f.dedup();
        f
    } else {
        doc.source
            .keys()
            .filter(|k| !exclude.contains(k))
            .cloned()
            .collect()
    };
    sorted.sort();
    let mut payload = String::new();
    for field in &sorted {
        let Some(value) = doc.get_field_dotted(field).cloned() else {
            if ignore_missing {
                continue;
            }
            return Err(illegal(format!("field [{field}] doesn't exist")));
        };
        let mut push = |name: &str, text: &str| {
            payload.push('|');
            payload.push_str(name);
            payload.push('|');
            payload.push_str(&text.chars().map(char::len_utf16).sum::<usize>().to_string());
            payload.push(':');
            payload.push_str(text);
        };
        if let IngestValue::Object(map) = &value {
            let mut flat = BTreeMap::new();
            flatten("", map, &mut flat);
            for (k, v) in flat {
                push(&format!("{field}.{k}"), &v);
            }
        } else {
            push(field, &java_to_string(&value));
        }
    }
    if payload.is_empty() {
        return Ok(());
    }
    payload.push('|');
    let digest: Vec<u8> = match method {
        "MD5@2.16.0" => md5(payload.as_bytes()).to_vec(),
        "SHA-1@2.16.0" => sha1(payload.as_bytes()).to_vec(),
        "SHA-256@2.16.0" => sha256(payload.as_bytes()).to_vec(),
        _ => sha3_256(payload.as_bytes()).to_vec(),
    };
    doc.set_field(
        target,
        IngestValue::Str(format!("{method}:{}", encode_base64(&digest))),
    )
}

// ---------------------------------------------------------------------------------------------
// Community ID
// ---------------------------------------------------------------------------------------------

fn parse_ip(text: &str) -> Option<Vec<u8>> {
    text.parse::<std::net::IpAddr>().ok().map(|ip| match ip {
        std::net::IpAddr::V4(v4) => v4.octets().to_vec(),
        std::net::IpAddr::V6(v6) => v6.octets().to_vec(),
    })
}

fn int_field(doc: &IngestDoc, path: &str) -> Option<i64> {
    match doc.get_field_owned(path) {
        Some(IngestValue::Int(i)) => Some(i),
        Some(IngestValue::Float(f)) if f.fract() == 0.0 => Some(f as i64),
        Some(IngestValue::Str(s)) => s.trim().parse().ok(),
        _ => None,
    }
}

fn icmp_equivalent(proto: u8, ty: i64) -> Option<u8> {
    let v4: [(u8, u8); 10] = [
        (0, 8),
        (8, 0),
        (9, 10),
        (10, 9),
        (13, 14),
        (14, 13),
        (15, 16),
        (16, 15),
        (17, 18),
        (18, 17),
    ];
    let v6: [(u8, u8); 11] = [
        (128, 129),
        (129, 128),
        (130, 131),
        (131, 130),
        (133, 134),
        (134, 133),
        (135, 136),
        (136, 135),
        (139, 140),
        (140, 139),
        (144, 145),
        // 145 answers 144
    ];
    let key = u8::try_from(ty & 0xff).ok()?;
    let table: &[(u8, u8)] = if proto == 1 { &v4 } else { &v6 };
    if proto != 1 && key == 145 {
        return Some(144);
    }
    table.iter().find(|(t, _)| *t == key).map(|(_, c)| *c)
}

/// The `community_id` processor.
#[allow(clippy::too_many_lines)]
pub fn proc_community_id(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let s = |k: &str| opt_str(p, k).filter(|v| !v.is_empty()).map(str::to_owned);
    // protocol
    let iana = s("iana_protocol_number_field").and_then(|f| int_field(doc, &f));
    let name = s("protocol_field").and_then(|f| match doc.get_field_owned(&f) {
        Some(IngestValue::Str(v)) => Some(v),
        _ => None,
    });
    let proto: u8 = if let Some(n) = iana {
        match n {
            1 | 6 | 17 | 58 | 132 => n as u8,
            _ => return Err(illegal(format!("unsupported iana protocol number [{n}]"))),
        }
    } else if let Some(name) = name {
        match name.to_ascii_uppercase().as_str() {
            "ICMP" => 1,
            "TCP" => 6,
            "UDP" => 17,
            "ICMP_V6" | "IPV6-ICMP" => 58,
            "SCTP" => 132,
            _ => return Err(illegal(format!("unsupported protocol [{name}]"))),
        }
    } else if ignore_missing {
        return Ok(());
    } else {
        return Err(illegal(format!(
            "cannot resolve protocol by neither iana protocol number field [{}] nor protocol name field [{}]",
            s("iana_protocol_number_field").unwrap_or_default(),
            s("protocol_field").unwrap_or_default()
        )));
    };
    let resolve_ip = |key: &str| -> QuorixResult<Option<Vec<u8>>> {
        let Some(path) = s(key) else {
            return if ignore_missing {
                Ok(None)
            } else {
                Err(illegal(
                    "both source ip field path and destination ip field path cannot be null nor empty",
                ))
            };
        };
        let text = match doc.get_field_owned(&path) {
            Some(IngestValue::Str(t)) if !t.is_empty() => t,
            _ if ignore_missing => return Ok(None),
            _ => {
                return Err(illegal(format!(
                    "ip address in the field [{path}] is null or empty"
                )));
            }
        };
        parse_ip(&text).map(Some).ok_or_else(|| {
            illegal(format!(
                "ip address [{text}] in the field [{path}] is not a valid ipv4/ipv6 address"
            ))
        })
    };
    let Some(mut src) = resolve_ip("source_ip_field")? else {
        return Ok(());
    };
    let Some(mut dst) = resolve_ip("destination_ip_field")? else {
        return Ok(());
    };
    if src.len() != dst.len() {
        return Err(illegal(
            "source ip and destination ip must have same format",
        ));
    }
    let transport = matches!(proto, 6 | 17 | 132);
    let resolve_port = |key: &str| -> QuorixResult<Option<i64>> {
        let Some(path) = s(key) else {
            return if ignore_missing {
                Ok(None)
            } else {
                Err(illegal(
                    "both source port and destination port field path cannot be null nor empty",
                ))
            };
        };
        match int_field(doc, &path) {
            None if ignore_missing => Ok(None),
            None => Err(illegal(format!(
                "both source port and destination port cannot be null, but port in the field path [{path}] is null"
            ))),
            Some(port) if !(0..=63335).contains(&port) => Err(illegal(format!(
                "both source port and destination port must be between 0 and 65535, but port in the field path [{path}] is [{port}]"
            ))),
            Some(port) => Ok(Some(port)),
        }
    };
    let (mut sp, mut dp) = (0i64, 0i64);
    if transport {
        let Some(a) = resolve_port("source_port_field")? else {
            return Ok(());
        };
        let Some(b) = resolve_port("destination_port_field")? else {
            return Ok(());
        };
        sp = a;
        dp = b;
    }
    let mut one_way = true;
    let icmp = proto == 1 || proto == 58;
    if icmp {
        let resolve_icmp = |key: &str, what: &str| -> QuorixResult<Option<i64>> {
            let Some(path) = s(key) else {
                return if ignore_missing {
                    Ok(None)
                } else {
                    Err(illegal(format!(
                        "icmp message {what} field path cannot be null nor empty"
                    )))
                };
            };
            match int_field(doc, &path) {
                None if ignore_missing => Ok(None),
                None => Err(illegal(format!("icmp message {what} cannot be null"))),
                Some(v) if !(0..=255).contains(&v) => {
                    Err(illegal(format!("invalid icmp message {what} [{v}]")))
                }
                Some(v) => Ok(Some(v)),
            }
        };
        let Some(ty) = resolve_icmp("icmp_type_field", "type")? else {
            return Ok(());
        };
        sp = ty;
        if let Some(code) = icmp_equivalent(proto, ty) {
            one_way = false;
            dp = i64::from(code);
        } else {
            let Some(code) = resolve_icmp("icmp_code_field", "code")? else {
                return Ok(());
            };
            dp = code;
        }
    }
    let less = match src.cmp(&dst) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Equal => sp < dp,
        std::cmp::Ordering::Greater => false,
    };
    if !less && (!icmp || !one_way) {
        std::mem::swap(&mut src, &mut dst);
        std::mem::swap(&mut sp, &mut dp);
    }
    let seed = match p.get("seed") {
        Some(IngestValue::Int(i)) => *i,
        _ => 0,
    };
    let two = |v: i64| [((v >> 8) & 0xff) as u8, (v & 0xff) as u8];
    let mut buf = Vec::with_capacity(40);
    buf.extend_from_slice(&two(seed));
    buf.extend_from_slice(&src);
    buf.extend_from_slice(&dst);
    buf.push(proto);
    buf.push(0);
    buf.extend_from_slice(&two(sp));
    buf.extend_from_slice(&two(dp));
    let target = opt_str(p, "target_field").unwrap_or("community_id");
    doc.set_field(
        target,
        IngestValue::Str(format!("1:{}", encode_base64(&sha1(&buf)))),
    )
}

// ---------------------------------------------------------------------------------------------
// Dissect
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyKind {
    Normal,
    Append(usize),
    Skip,
    RefKey,
    RefValue,
}

#[derive(Debug, Clone)]
struct DissectKey {
    name: String,
    kind: KeyKind,
    pad: bool,
    delimiter: String,
}

/// A compiled dissect pattern.
#[derive(Debug, Clone)]
pub struct Dissect {
    lead: String,
    keys: Vec<DissectKey>,
    source: String,
}

impl Dissect {
    /// Reads `pattern`; an error message when it holds no keys or a bad key.
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let bad = || format!("Unable to parse pattern: {pattern}");
        let mut keys: Vec<DissectKey> = Vec::new();
        let mut lead = String::new();
        let mut rest = pattern;
        while let Some(start) = rest.find("%{") {
            let literal = &rest[..start];
            match keys.last_mut() {
                Some(last) => last.delimiter.push_str(literal),
                None => lead.push_str(literal),
            }
            let after = &rest[start + 2..];
            let end = after.find('}').ok_or_else(bad)?;
            let raw = &after[..end];
            let pad = raw.ends_with("->");
            let raw = raw.strip_suffix("->").unwrap_or(raw);
            let (kind, name) = if raw.is_empty() {
                (KeyKind::Skip, "")
            } else if let Some(n) = raw.strip_prefix('+') {
                match n.split_once('/') {
                    Some((name, order)) => {
                        (KeyKind::Append(order.parse().map_err(|_| bad())?), name)
                    }
                    None => (KeyKind::Append(0), n),
                }
            } else if let Some(n) = raw.strip_prefix('?') {
                (KeyKind::Skip, n)
            } else if let Some(n) = raw.strip_prefix('*') {
                (KeyKind::RefKey, n)
            } else if let Some(n) = raw.strip_prefix('&') {
                (KeyKind::RefValue, n)
            } else {
                (KeyKind::Normal, raw)
            };
            keys.push(DissectKey {
                name: name.to_owned(),
                kind,
                pad,
                delimiter: String::new(),
            });
            rest = &after[end + 1..];
        }
        match keys.last_mut() {
            Some(last) => last.delimiter.push_str(rest),
            None => return Err(bad()),
        }
        for key in &keys {
            if matches!(key.kind, KeyKind::Normal | KeyKind::Append(_))
                && key.name.contains(['%', '{'])
            {
                return Err(bad());
            }
        }
        Ok(Self {
            lead,
            keys,
            source: pattern.to_owned(),
        })
    }

    /// The fields of `input`, `None` when it does not match.
    #[must_use]
    pub fn matches(&self, input: &str, append_separator: &str) -> Option<Vec<(String, String)>> {
        let mut pos = 0;
        if !input.starts_with(&self.lead) {
            return None;
        }
        pos += self.lead.len();
        let mut found: Vec<(&DissectKey, String)> = Vec::new();
        for key in &self.keys {
            let value;
            if key.delimiter.is_empty() {
                value = &input[pos..];
                pos = input.len();
            } else {
                let at = input[pos..].find(&key.delimiter)?;
                value = &input[pos..pos + at];
                pos += at + key.delimiter.len();
                if key.pad {
                    while input[pos..].starts_with(&key.delimiter) {
                        pos += key.delimiter.len();
                    }
                }
            }
            found.push((key, value.to_owned()));
        }
        let mut out: Vec<(String, String)> = Vec::new();
        let mut appends: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        let mut refs: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
        for (key, value) in found {
            match key.kind {
                KeyKind::Normal => out.push((key.name.clone(), value)),
                KeyKind::Skip => {}
                KeyKind::Append(order) => appends
                    .entry(key.name.clone())
                    .or_default()
                    .push((order, value)),
                KeyKind::RefKey => refs.entry(key.name.clone()).or_default().0 = Some(value),
                KeyKind::RefValue => refs.entry(key.name.clone()).or_default().1 = Some(value),
            }
        }
        for (name, mut parts) in appends {
            parts.sort_by_key(|(o, _)| *o);
            let joined = parts
                .into_iter()
                .map(|(_, v)| v)
                .collect::<Vec<_>>()
                .join(append_separator);
            if let Some(slot) = out.iter_mut().find(|(n, _)| *n == name) {
                slot.1 = format!("{}{append_separator}{joined}", slot.1);
            } else {
                out.push((name, joined));
            }
        }
        for (_, (k, v)) in refs {
            if let (Some(k), Some(v)) = (k, v) {
                out.push((k, v));
            }
        }
        Some(out)
    }
}

/// Checks that a dissect pattern can be read, as the processor factory does.
pub fn check_dissect_pattern(pattern: &str) -> Result<(), String> {
    Dissect::compile(pattern).map(|_| ())
}

/// The `dissect` processor.
pub fn proc_dissect(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(opt_str(p, "field").unwrap_or_default());
    let pattern = opt_str(p, "pattern").unwrap_or_default();
    let append_separator = opt_str(p, "append_separator").unwrap_or("");
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let input = match doc.get_field_owned(&field) {
        Some(IngestValue::Str(s)) => s,
        None | Some(IngestValue::Null) if ignore_missing => return Ok(()),
        None => return Err(missing_field(&field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "field [{field}] is null, cannot process it."
            )));
        }
        Some(other) => {
            return Err(illegal(format!(
                "field [{field}] of type [{}] cannot be cast to [java.lang.String]",
                java_name(&other)
            )));
        }
    };
    let dissect = Dissect::compile(pattern).map_err(illegal)?;
    let fields = dissect
        .matches(&input, append_separator)
        .ok_or_else(|| QuorixError::Typed {
            status: 400,
            error_type: "find_match".to_owned(),
            reason: format!(
                "Unable to find match for dissect pattern: {} against source: {input}",
                dissect.source
            ),
            caused_by: None,
        })?;
    for (name, value) in fields {
        doc.set_field(&name, IngestValue::Str(value))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Routing processors
// ---------------------------------------------------------------------------------------------

/// MurmurHash3 x64 128 bit of `data` with seed 0, as `(h1, h2)`.
#[must_use]
pub fn murmur3_x64_128(data: &[u8]) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        k ^ (k >> 33)
    };
    let (mut h1, mut h2) = (0u64, 0u64);
    let (blocks, tail) = data.as_chunks::<16>();
    for block in blocks {
        let mut k1 = u64::from_le_bytes(block[..8].try_into().unwrap_or([0; 8]));
        let mut k2 = u64::from_le_bytes(block[8..].try_into().unwrap_or([0; 8]));
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1
            .rotate_left(27)
            .wrapping_add(h2)
            .wrapping_mul(5)
            .wrapping_add(0x52dc_e729);
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2
            .rotate_left(31)
            .wrapping_add(h1)
            .wrapping_mul(5)
            .wrapping_add(0x3849_5ab5);
    }
    let (mut k1, mut k2) = (0u64, 0u64);
    for (i, b) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(*b) << (8 * i);
        } else {
            k2 |= u64::from(*b) << (8 * (i - 8));
        }
    }
    if tail.len() > 8 {
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
    }
    if !tail.is_empty() {
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
    }
    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

fn positive_hash(text: &str) -> String {
    let h1 = murmur3_x64_128(text.as_bytes()).0 as i64;
    let v = if h1 == i64::MIN { 0 } else { h1.abs() };
    v.to_string()
}

fn routing_present(p: &Params, doc: &IngestDoc, key: &str) -> bool {
    !opt_bool(p, key, true) && doc.routing.is_some()
}

fn routing_value(
    doc: &IngestDoc,
    path: &str,
    ignore_missing: bool,
) -> QuorixResult<Option<String>> {
    match doc.get_field_owned(path) {
        None | Some(IngestValue::Null) if ignore_missing => Ok(None),
        None | Some(IngestValue::Null) => Err(illegal(format!(
            "field [{path}] not present as part of path [{path}]"
        ))),
        Some(v) => Ok(Some(v.to_string_value())),
    }
}

/// The `hierarchical_routing` processor: routes by the first segments of a path.
pub fn proc_hierarchical_routing(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    if routing_present(p, doc, "override_existing") {
        return Ok(());
    }
    let field = opt_str(p, "path_field").unwrap_or_default();
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(path) = routing_value(doc, field, ignore_missing)? else {
        return Ok(());
    };
    if path.is_empty() {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] is null or empty")));
    }
    let sep = opt_str(p, "path_separator").unwrap_or("/");
    let depth = match p.get("anchor_depth") {
        Some(IngestValue::Int(d)) => usize::try_from(*d).unwrap_or(2),
        _ => 2,
    };
    let mut normalized = path.trim();
    while let Some(rest) = normalized.strip_prefix(sep) {
        normalized = rest;
    }
    while let Some(rest) = normalized.strip_suffix(sep) {
        normalized = rest;
    }
    let mut collapsed = normalized.to_owned();
    let double = format!("{sep}{sep}");
    while collapsed.contains(&double) {
        collapsed = collapsed.replace(&double, sep);
    }
    let segments: Vec<&str> = collapsed.split(sep).collect();
    let anchor = segments
        .iter()
        .take(depth.min(segments.len()))
        .filter(|s| !s.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join(sep);
    doc.routing = Some(positive_hash(&anchor));
    Ok(())
}

/// The `acl_routing` processor: routes by the hash of an ACL value.
pub fn proc_acl_routing(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = opt_str(p, "acl_field").unwrap_or_default();
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(acl) = routing_value(doc, field, ignore_missing)? else {
        return Ok(());
    };
    let target = opt_str(p, "target_field").unwrap_or("_routing");
    if !opt_bool(p, "override_existing", true) && doc.has_field(target) {
        return Ok(());
    }
    let (h1, h2) = murmur3_x64_128(acl.as_bytes());
    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&h1.to_be_bytes());
    bytes.extend_from_slice(&h2.to_be_bytes());
    doc.set_field(target, IngestValue::Str(encode_base64(&bytes)))
}

/// The `temporal_routing` processor: routes by the time bucket of a timestamp.
pub fn proc_temporal_routing(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    if routing_present(p, doc, "override_existing") {
        return Ok(());
    }
    let field = opt_str(p, "timestamp_field").unwrap_or_default();
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(raw) = routing_value(doc, field, ignore_missing)? else {
        return Ok(());
    };
    let format = opt_str(p, "format").unwrap_or("strict_date_optional_time");
    let format = if format == "strict_date_optional_time" {
        "ISO8601"
    } else {
        format
    };
    let ms = parse_ingest_date(&raw, format, &Zone::utc())?;
    let granularity = opt_str(p, "granularity")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let unit = match granularity.as_str() {
        "hour" => "h",
        "day" => "d",
        "week" => "w",
        "month" => "M",
        other => {
            return Err(illegal(format!(
                "Invalid granularity: {other}. Supported values are: hour, day, week, month"
            )));
        }
    };
    let start = round_date(ms, &Zone::utc(), unit)?;
    let key = match unit {
        "h" => format_ingest_date(start, &Zone::utc(), "yyyy-MM-dd'T'HH")?,
        "d" => format_ingest_date(start, &Zone::utc(), "yyyy-MM-dd")?,
        "w" => format_ingest_date(start, &Zone::utc(), "YYYY-'W'ww")?,
        _ => format_ingest_date(start, &Zone::utc(), "yyyy-MM")?,
    };
    doc.routing = Some(if opt_bool(p, "hash_bucket", false) {
        positive_hash(&key)
    } else {
        key
    });
    Ok(())
}

/// The `split_to_fields` processor.
pub fn proc_split_to_fields(p: &Params, doc: &mut IngestDoc) -> QuorixResult<()> {
    let Some((_, _, s)) = string_source(p, doc)? else {
        return Ok(());
    };
    let sep = opt_str(p, "separator").unwrap_or_default();
    let re = regex::Regex::new(&java_regex_to_rust(sep)).map_err(|e| illegal(e.to_string()))?;
    let mut parts: Vec<&str> = re.split(&s).collect();
    if !opt_bool(p, "preserve_trailing", false) {
        while parts.last().is_some_and(|l| l.is_empty()) {
            parts.pop();
        }
    }
    for (target, value) in str_list(p.get("target_fields")).iter().zip(parts) {
        doc.set_field(target, IngestValue::Str(value.to_owned()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha3_256_matches_the_reference_vectors() {
        assert_eq!(
            hex(&sha3_256(b"")),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            hex(&sha3_256(b"abc")),
            "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
        );
    }

    #[test]
    fn murmur3_of_empty_input_is_zero() {
        assert_eq!(murmur3_x64_128(b""), (0, 0));
    }

    #[test]
    fn byte_sizes_use_binary_units() {
        assert_eq!(parse_byte_size("1kb").unwrap(), 1024);
        assert_eq!(parse_byte_size("2MB").unwrap(), 2 * 1024 * 1024);
        assert!(parse_byte_size("12").is_err());
        assert_eq!(parse_byte_size("3k").unwrap(), 3 * 1024);
        assert!(
            parse_byte_size("1.5kb")
                .unwrap_err()
                .to_string()
                .contains("Fractional bytes values")
        );
    }

    #[test]
    fn csv_lines_keep_quoted_separators() {
        let fields = parse_csv_line("a,\"b,c\",d", '"', ',', false).unwrap();
        assert_eq!(fields, ["a", "b,c", "d"]);
    }

    #[test]
    fn array_elements_are_addressed_by_index() {
        let mut doc = IngestDoc::from_json_source(
            "i",
            None,
            None,
            br#"{"foo":{"bar":[{"item":"A"},{"item":"B"}]}}"#,
        )
        .unwrap();
        assert_eq!(
            doc.get_field_owned("foo.bar.1.item"),
            Some(IngestValue::Str("B".to_owned()))
        );
        doc.set_field("foo.bar.0.item", IngestValue::Str("Z".to_owned()))
            .unwrap();
        assert_eq!(
            doc.get_field_owned("foo.bar.0.item"),
            Some(IngestValue::Str("Z".to_owned()))
        );
        assert!(doc.get_field_owned("foo.bar.5.item").is_none());
    }

    #[test]
    fn ingest_behavior_fixes_table() {
        // missing_field text matches OpenSearch
        let err = missing_field("nope");
        assert!(
            err.to_string()
                .contains("field [nope] not present as part of path [nope]")
        );

        // dissect skips empty %{} and ?skip
        let d = Dissect::compile("%{ip} %{} %{?skip} %{+ip} %{dur}").unwrap();
        let got = d
            .matches("55.3.244.1 GET /index.html 15824 0.043", "-")
            .unwrap();
        assert!(
            got.iter()
                .any(|(k, v)| k == "ip" && v == "55.3.244.1-15824")
        );
        assert!(got.iter().any(|(k, v)| k == "dur" && v == "0.043"));
        assert!(!got.iter().any(|(k, _)| k.is_empty() || k == "skip"));

        // csv trim removes leading and trailing whitespace
        let row = parse_csv_line(" Hello World ", '"', ';', true).unwrap();
        assert_eq!(row, vec!["Hello World".to_owned()]);

        // date timezone keeps wall-clock time for non-ISO8601 patterns
        let tz = Zone::parse("Europe/Istanbul").unwrap();
        let ms = parse_ingest_date("2024-02-03T04:05:06Z", "yyyy-MM-dd'T'HH:mm:ssX", &tz).unwrap();
        assert_eq!(
            format_ingest_date(ms, &tz, "yyyy-MM-dd'T'HH:mm:ss.SSSXXX").unwrap(),
            "2024-02-03T04:05:06.000+03:00"
        );

        let bytes_env = parse_byte_size("1.5kb").unwrap_err().to_envelope();
        assert_eq!(
            bytes_env
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("number_format_exception")
        );

        let mut d_doc =
            IngestDoc::from_json_source("i", Some("1".to_owned()), None, br#"{"d":"ABC"}"#)
                .unwrap();
        let mut dp = Params::new();
        dp.insert("field".to_owned(), IngestValue::Str("d".to_owned()));
        dp.insert(
            "formats".to_owned(),
            IngestValue::Array(vec![IngestValue::Str("ISO8601".to_owned())]),
        );
        let date_env = proc_date(&dp, &mut d_doc).unwrap_err().to_envelope();
        assert_eq!(
            date_env
                .error
                .caused_by
                .as_deref()
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "illegal_argument_exception",
                "failed to parse date field [ABC] with format [iso8601]",
            ))
        );

        let mut dis_doc =
            IngestDoc::from_json_source("i", Some("1".to_owned()), None, br#"{"log":"no_comma"}"#)
                .unwrap();
        let mut disp = Params::new();
        disp.insert("field".to_owned(), IngestValue::Str("log".to_owned()));
        disp.insert(
            "pattern".to_owned(),
            IngestValue::Str("%{a},%{b}".to_owned()),
        );
        assert_eq!(
            proc_dissect(&disp, &mut dis_doc)
                .unwrap_err()
                .to_envelope()
                .error
                .error_type,
            "find_match"
        );
    }

    #[test]
    fn date_and_date_index_name_include_date_time_parse_exception_cause() {
        let mut doc = IngestDoc::from_json_source(
            "i",
            Some("1".to_owned()),
            None,
            br#"{"date":"2024-02-03T04:05:06Z","u":"ABC"}"#,
        )
        .unwrap();
        let mut p = Params::new();
        p.insert("field".to_owned(), IngestValue::Str("date".to_owned()));
        p.insert(
            "formats".to_owned(),
            IngestValue::Array(vec![IngestValue::Str("dd/MM".to_owned())]),
        );
        let err = proc_date(&p, &mut doc).unwrap_err().to_envelope().error;
        assert_eq!(
            err.caused_by
                .as_deref()
                .and_then(|c| c.caused_by.as_deref())
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "date_time_parse_exception",
                "Text '2024-02-03T04:05:06Z' could not be parsed at index 2"
            ))
        );

        let mut p2 = Params::new();
        p2.insert("field".to_owned(), IngestValue::Str("date".to_owned()));
        p2.insert("date_rounding".to_owned(), IngestValue::Str("M".to_owned()));
        let err2 = proc_date_index_name(&p2, &mut doc)
            .unwrap_err()
            .to_envelope()
            .error;
        assert_eq!(
            err2.caused_by
                .as_deref()
                .and_then(|c| c.caused_by.as_deref())
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "date_time_parse_exception",
                "Text '2024-02-03T04:05:06Z' could not be parsed at index 19"
            ))
        );
    }
}
