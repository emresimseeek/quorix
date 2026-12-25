//! Allocation-light JSON writers shared by the Core handler, `SingleNodeEngine`, and
//! `_search` response formatting.
//!
//! Never builds a JSON DOM: values are streamed straight into a `Vec<u8>` buffer. Arena
//! documents parsed through [`crate::sax`] are re-encoded canonically (last-key-wins already
//! applied) via [`write_arena_value`] / [`write_dedup_object`].

use quorix_common::{OpenSearchErrorEnvelope, QuorixError};

use crate::sax::{ArenaValue, DedupObject};

/// Appends `s` as a quoted, escaped JSON string.
pub fn write_json_str(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0x08 => Some(b"\\b"),
            0x0C => Some(b"\\f"),
            0x00..=0x1F => None,
            _ => continue,
        };
        out.extend_from_slice(&bytes[start..i]);
        match esc {
            Some(e) => out.extend_from_slice(e),
            None => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(b"\\u00");
                out.push(HEX[usize::from(b >> 4)]);
                out.push(HEX[usize::from(b & 0x0F)]);
            }
        }
        start = i + 1;
    }
    out.extend_from_slice(&bytes[start..]);
    out.push(b'"');
}

/// Appends `"key":` (escaped key followed by a colon).
pub fn write_key(out: &mut Vec<u8>, key: &str) {
    write_json_str(out, key);
    out.push(b':');
}

/// Appends an unsigned integer in decimal.
pub fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(v.to_string().as_bytes());
}

/// Appends a signed integer in decimal.
pub fn write_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(v.to_string().as_bytes());
}

/// Appends an `f32` as a JSON number (`null` when not finite).
///
/// The text is the one of Java's `Float.toString`: always a fraction (`1.0`), and an exponent
/// below `0.001` and from ten million on.
pub fn write_f32(out: &mut Vec<u8>, v: f32) {
    if !v.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    let abs = v.abs();
    if abs == 0.0 || (1e-3..1e7).contains(&abs) {
        let start = out.len();
        out.extend_from_slice(format!("{v:?}").as_bytes());
        even_last_digit(&mut out[start..], v);
        return;
    }
    let text = format!("{v:e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    out.extend_from_slice(mantissa.as_bytes());
    if !mantissa.contains('.') {
        out.extend_from_slice(b".0");
    }
    out.push(b'E');
    out.extend_from_slice(exponent.as_bytes());
}

/// Two decimals of the shortest length can be equally near to a float: Java then takes the even
/// one, while the formatter of the standard library rounds up.
fn even_last_digit(text: &mut [u8], v: f32) {
    let Some(point) = text.iter().position(|b| *b == b'.') else {
        return;
    };
    let digits = i32::try_from(text.len() - point - 1).unwrap_or(i32::MAX);
    // Up to here the product below is exact.
    if digits > 12 || text.last().is_none_or(|b| b % 2 == 0) {
        return;
    }
    if (f64::from(v) * 10_f64.powi(digits)).fract().abs() == 0.5
        && let Some(last) = text.last_mut()
    {
        *last -= 1;
    }
}

/// Appends an `f64` as a JSON number (`null` when not finite).
pub fn write_f64(out: &mut Vec<u8>, v: f64) {
    if v.is_finite() {
        out.extend_from_slice(v.to_string().as_bytes());
    } else {
        out.extend_from_slice(b"null");
    }
}

/// Appends a JSON boolean.
pub fn write_bool(out: &mut Vec<u8>, v: bool) {
    out.extend_from_slice(if v { b"true" } else { b"false" });
}

/// Streams a deduplicated arena object as compact canonical JSON.
pub fn write_dedup_object(out: &mut Vec<u8>, obj: &DedupObject<'_>) {
    out.push(b'{');
    for (i, field) in obj.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, field.key);
        write_arena_value(out, &field.value);
    }
    out.push(b'}');
}

/// Streams an arena value as compact canonical JSON (numbers keep their lexical form).
pub fn write_arena_value(out: &mut Vec<u8>, value: &ArenaValue<'_>) {
    match value {
        ArenaValue::Null => out.extend_from_slice(b"null"),
        ArenaValue::Bool(b) => write_bool(out, *b),
        ArenaValue::Number(n) => out.extend_from_slice(n.as_raw_str().as_bytes()),
        ArenaValue::Str(s) => write_json_str(out, s),
        ArenaValue::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_arena_value(out, item);
            }
            out.push(b']');
        }
        ArenaValue::Object(obj) => write_dedup_object(out, obj),
    }
}

/// Appends an OpenSearch per-item error object (`{"type","reason",...}`) without `root_cause`.
pub fn write_item_error(out: &mut Vec<u8>, envelope: &OpenSearchErrorEnvelope) {
    let body = &envelope.error;
    out.push(b'{');
    write_key(out, "type");
    write_json_str(out, &body.error_type);
    out.push(b',');
    write_key(out, "reason");
    write_json_str(out, &body.reason);
    if let Some(v) = &body.resource_id {
        out.push(b',');
        write_key(out, "resource.id");
        write_json_str(out, v);
    }
    if let Some(v) = &body.resource_type {
        out.push(b',');
        write_key(out, "resource.type");
        write_json_str(out, v);
    }
    if let Some(v) = &body.index_uuid {
        out.push(b',');
        write_key(out, "index_uuid");
        write_json_str(out, v);
    }
    if let Some(v) = &body.shard {
        out.push(b',');
        write_key(out, "shard");
        write_json_str(out, v);
    }
    if let Some(v) = &body.index
        && body.error_type != "mapper_parsing_exception"
    {
        out.push(b',');
        write_key(out, "index");
        write_json_str(out, v);
    }
    if let Some(cause) = &body.caused_by
        && let Ok(bytes) = serde_json::to_vec(cause)
    {
        out.push(b',');
        write_key(out, "caused_by");
        out.extend_from_slice(&bytes);
    }
    out.push(b'}');
}

/// Appends an item error derived from `err` (`{"type","reason",...}`) and returns its HTTP status.
pub fn write_quorix_error(out: &mut Vec<u8>, err: &QuorixError) -> u16 {
    let envelope = crate::server::err_to_http_envelope(err);
    write_item_error(out, &envelope);
    envelope.status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_between_two_decimals_take_the_even_digit_like_java() {
        for (value, text) in [
            (5.0_f32 + 49.0 / 256.0, "5.1914062"),
            (-7.0 - 53.0 / 256.0, "-7.2070312"),
            (2.0 + 137.0 / 256.0, "2.5351562"),
            (0.5, "0.5"),
            (1.1, "1.1"),
            (3.0, "3.0"),
        ] {
            let mut out = Vec::new();
            write_f32(&mut out, value);
            assert_eq!(String::from_utf8_lossy(&out), text);
            assert_eq!(text.parse::<f32>().expect("float"), value);
        }
    }

    #[test]
    fn escapes_control_and_quote_characters() {
        let mut out = Vec::new();
        write_json_str(&mut out, "a\"b\\c\n\u{1}é");
        assert_eq!(out, b"\"a\\\"b\\\\c\\n\\u0001\xc3\xa9\"");
    }

    #[test]
    fn numbers_and_bools_render_plainly() {
        let mut out = Vec::new();
        write_u64(&mut out, 7);
        out.push(b',');
        write_i64(&mut out, -2);
        out.push(b',');
        write_f32(&mut out, f32::NAN);
        out.push(b',');
        write_bool(&mut out, true);
        assert_eq!(out, b"7,-2,null,true");
    }

    #[test]
    fn floats_look_like_java_floats() {
        for (value, text) in [
            (1.0_f32, "1.0"),
            (0.0, "0.0"),
            (-2.5, "-2.5"),
            (0.287_682_1, "0.2876821"),
            (0.001, "0.001"),
            (0.000_25, "2.5E-4"),
            (9_999_999.0, "9999999.0"),
            (1e7, "1.0E7"),
            (3.402_823_5e38, "3.4028235E38"),
        ] {
            let mut out = Vec::new();
            write_f32(&mut out, value);
            assert_eq!(String::from_utf8(out).unwrap(), text);
        }
    }
}
