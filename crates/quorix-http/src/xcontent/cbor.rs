//! CBOR (`application/cbor`) codec backed by `ciborium`.
//!
//! - Decodes CBOR -> canonical UTF-8 JSON bytes using `ciborium::de::from_reader_with_recursion_limit`
//!   (no `sonic_rs::Value` DOM allocation).
//! - Base64-encodes CBOR byte strings (`major type 2`) into canonical JSON strings.
//! - Rejects non-finite IEEE-754 floats (`NaN`, `Infinity`, `-Infinity`) with
//!   [`QuorixError::Parsing`] per OpenSearch XContent rules.
//! - Enforces hard nesting depth (`MAX_XCONTENT_DEPTH`) and expanded JSON output size
//!   (`MAX_XCONTENT_OUTPUT_BYTES`) limits.
//! - Encodes canonical JSON responses -> CBOR bytes via streaming `json_stream` -> `ciborium`.

use std::io::Cursor;

use ciborium::value::Value as CborValue;
use quorix_common::{QuorixError, QuorixResult};

use super::base64::write_base64_json_str;
use super::json_stream::{JsonEventSink, JsonScalar, walk_json};
use super::{MAX_XCONTENT_DEPTH, MAX_XCONTENT_OUTPUT_BYTES};
use crate::json_out::{write_bool, write_f64, write_i64, write_json_str, write_u64};

/// Decodes a single CBOR item into canonical UTF-8 JSON bytes.
pub fn decode_cbor_to_json(input: &[u8]) -> QuorixResult<Vec<u8>> {
    if input.is_empty() {
        return Err(cbor_err("empty CBOR payload"));
    }
    let mut cursor = Cursor::new(input);
    let value: CborValue =
        ciborium::de::from_reader_with_recursion_limit(&mut cursor, MAX_XCONTENT_DEPTH)
            .map_err(|err| cbor_err(format!("failed to decode CBOR: {err}")))?;

    let pos = usize::try_from(cursor.position()).unwrap_or(input.len());
    if pos < input.len() {
        return Err(cbor_err("trailing bytes after CBOR value"));
    }

    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(64 * 1024));
    write_cbor_value_as_json(&value, &mut out, 0)?;
    Ok(out)
}

/// Decodes a concatenated stream of CBOR values into NDJSON lines (trailing `\n` per item).
pub fn decode_cbor_stream_to_ndjson(input: &[u8]) -> QuorixResult<Vec<u8>> {
    if input.is_empty() {
        return Err(cbor_err("empty CBOR payload"));
    }
    let mut cursor = Cursor::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(64 * 1024));
    while usize::try_from(cursor.position()).unwrap_or(input.len()) < input.len() {
        let value: CborValue =
            ciborium::de::from_reader_with_recursion_limit(&mut cursor, MAX_XCONTENT_DEPTH)
                .map_err(|err| cbor_err(format!("failed to decode CBOR stream: {err}")))?;
        write_cbor_value_as_json(&value, &mut out, 0)?;
        out.push(b'\n');
        if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
            return Err(cbor_err(format!(
                "CBOR decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
            )));
        }
    }
    Ok(out)
}

/// Encodes canonical UTF-8 JSON bytes into CBOR bytes using `ciborium::ser::into_writer`.
pub fn encode_json_to_cbor(json: &[u8]) -> QuorixResult<Vec<u8>> {
    let mut builder = CborBuilder::default();
    walk_json(json, &mut builder)?;
    let value = builder
        .finish()
        .ok_or_else(|| cbor_err("JSON input produced no CBOR value"))?;
    let mut out = Vec::with_capacity(json.len().min(64 * 1024));
    ciborium::ser::into_writer(&value, &mut out)
        .map_err(|err| cbor_err(format!("failed to encode CBOR: {err}")))?;
    Ok(out)
}

fn write_cbor_value_as_json(
    value: &CborValue,
    out: &mut Vec<u8>,
    depth: usize,
) -> QuorixResult<()> {
    if depth > MAX_XCONTENT_DEPTH {
        return Err(cbor_err(format!(
            "CBOR nesting depth exceeded maximum ({MAX_XCONTENT_DEPTH})"
        )));
    }
    if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
        return Err(cbor_err(format!(
            "CBOR decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
        )));
    }

    match value {
        CborValue::Null => out.extend_from_slice(b"null"),
        CborValue::Bool(b) => write_bool(out, *b),
        CborValue::Integer(int) => {
            let n = i128::from(*int);
            if let Ok(u) = u64::try_from(n) {
                write_u64(out, u);
            } else if let Ok(i) = i64::try_from(n) {
                write_i64(out, i);
            } else {
                out.extend_from_slice(n.to_string().as_bytes());
            }
        }
        CborValue::Float(f) => {
            if !f.is_finite() {
                return Err(cbor_err(format!(
                    "non-finite IEEE-754 float [{f}] is not allowed in XContent JSON"
                )));
            }
            write_f64(out, *f);
        }
        CborValue::Bytes(bytes) => {
            write_base64_json_str(out, bytes);
        }
        CborValue::Text(s) => {
            write_json_str(out, s);
        }
        CborValue::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_cbor_value_as_json(item, out, depth + 1)?;
            }
            out.push(b']');
        }
        CborValue::Map(entries) => {
            out.push(b'{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                match k {
                    CborValue::Text(key) => write_json_str(out, key),
                    CborValue::Integer(int) => {
                        let s = i128::from(*int).to_string();
                        write_json_str(out, &s);
                    }
                    CborValue::Bool(b) => {
                        write_json_str(out, if *b { "true" } else { "false" });
                    }
                    _ => {
                        return Err(cbor_err("CBOR map key must be a text string"));
                    }
                }
                out.push(b':');
                write_cbor_value_as_json(v, out, depth + 1)?;
            }
            out.push(b'}');
        }
        CborValue::Tag(_tag, inner) => {
            write_cbor_value_as_json(inner, out, depth + 1)?;
        }
        _ => {
            return Err(cbor_err("unsupported CBOR value variant"));
        }
    }

    if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
        return Err(cbor_err(format!(
            "CBOR decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
        )));
    }
    Ok(())
}

enum CborFrame {
    Object {
        entries: Vec<(CborValue, CborValue)>,
        pending_key: Option<String>,
    },
    Array(Vec<CborValue>),
}

#[derive(Default)]
struct CborBuilder {
    stack: Vec<CborFrame>,
    root: Option<CborValue>,
}

impl CborBuilder {
    fn push_value(&mut self, value: CborValue) -> QuorixResult<()> {
        match self.stack.last_mut() {
            Some(CborFrame::Object {
                entries,
                pending_key,
            }) => {
                let key = pending_key
                    .take()
                    .ok_or_else(|| cbor_err("missing object key while encoding CBOR"))?;
                entries.push((CborValue::Text(key), value));
            }
            Some(CborFrame::Array(items)) => {
                items.push(value);
            }
            None => {
                self.root = Some(value);
            }
        }
        Ok(())
    }

    fn finish(self) -> Option<CborValue> {
        self.root
    }
}

impl JsonEventSink for CborBuilder {
    fn begin_object(&mut self) -> QuorixResult<()> {
        self.stack.push(CborFrame::Object {
            entries: Vec::new(),
            pending_key: None,
        });
        Ok(())
    }

    fn object_key(&mut self, key: &str) -> QuorixResult<()> {
        match self.stack.last_mut() {
            Some(CborFrame::Object { pending_key, .. }) => {
                *pending_key = Some(key.to_owned());
                Ok(())
            }
            _ => Err(cbor_err("object key outside object while encoding CBOR")),
        }
    }

    fn end_object(&mut self) -> QuorixResult<()> {
        match self.stack.pop() {
            Some(CborFrame::Object { entries, .. }) => self.push_value(CborValue::Map(entries)),
            _ => Err(cbor_err("unexpected end of object while encoding CBOR")),
        }
    }

    fn begin_array(&mut self) -> QuorixResult<()> {
        self.stack.push(CborFrame::Array(Vec::new()));
        Ok(())
    }

    fn end_array(&mut self) -> QuorixResult<()> {
        match self.stack.pop() {
            Some(CborFrame::Array(items)) => self.push_value(CborValue::Array(items)),
            _ => Err(cbor_err("unexpected end of array while encoding CBOR")),
        }
    }

    fn scalar(&mut self, scalar: JsonScalar<'_>) -> QuorixResult<()> {
        let value = match scalar {
            JsonScalar::Null => CborValue::Null,
            JsonScalar::Bool(b) => CborValue::Bool(b),
            JsonScalar::Str(s) => CborValue::Text(s.to_owned()),
            JsonScalar::Number(raw) => {
                if !raw.contains(['.', 'e', 'E']) {
                    if let Ok(u) = raw.parse::<u64>() {
                        CborValue::Integer(u.into())
                    } else if let Ok(i) = raw.parse::<i64>() {
                        CborValue::Integer(i.into())
                    } else {
                        let f = raw
                            .parse::<f64>()
                            .map_err(|_| cbor_err(format!("invalid number [{raw}]")))?;
                        if !f.is_finite() {
                            return Err(cbor_err(format!("non-finite number [{raw}]")));
                        }
                        CborValue::Float(f)
                    }
                } else {
                    let f = raw
                        .parse::<f64>()
                        .map_err(|_| cbor_err(format!("invalid number [{raw}]")))?;
                    if !f.is_finite() {
                        return Err(cbor_err(format!("non-finite number [{raw}]")));
                    }
                    CborValue::Float(f)
                }
            }
        };
        self.push_value(value)
    }
}

fn cbor_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}
