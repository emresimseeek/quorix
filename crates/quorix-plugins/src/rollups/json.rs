//! Minimal dependency-free JSON value, parser, and serializer for rollup/transform payloads.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// JSON value with deterministically ordered object keys.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64` preserves integers up to 2^53 exactly).
    Number(f64),
    /// JSON floating-point number that always serializes with a decimal point (e.g. `1.0`).
    Float(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with sorted keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Creates an empty JSON object.
    #[must_use]
    pub fn object() -> Self {
        Self::Object(BTreeMap::new())
    }

    /// Creates a JSON object from an iterator of key/value pairs.
    #[must_use]
    pub fn from_pairs<I, K>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, JsonValue)>,
        K: Into<String>,
    {
        let mut map = BTreeMap::new();
        for (k, v) in pairs {
            map.insert(k.into(), v);
        }
        Self::Object(map)
    }

    /// Creates a JSON string value.
    #[must_use]
    pub fn string(value: impl Into<String>) -> Self {
        Self::String(value.into())
    }

    /// Creates an integer JSON number value.
    #[must_use]
    pub fn u64(value: u64) -> Self {
        Self::Number(value as f64)
    }

    /// Creates an integer JSON number value.
    #[must_use]
    pub fn i64(value: i64) -> Self {
        Self::Number(value as f64)
    }

    /// Inserts a key/value pair when this value is an object.
    pub fn insert(&mut self, key: impl Into<String>, value: JsonValue) {
        if let Self::Object(map) = self {
            map.insert(key.into(), value);
        }
    }

    /// Returns an object entry.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Returns a string entry or value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns a boolean value.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns an i64 value when the number is integral.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(n) | Self::Float(n) if n.is_finite() && n.fract() == 0.0 => {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    /// Returns a u64 value when the number is a non-negative integer.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) | Self::Float(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    /// Returns an f64 value.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) | Self::Float(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns an array slice.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Returns an object map.
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns a string field from an object.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Self::as_str)
    }

    /// Returns a bool field from an object.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Self::as_bool)
    }

    /// Returns an integer field from an object.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Self::as_u64)
    }

    /// Returns a floating-point field from an object.
    #[must_use]
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Self::as_f64)
    }

    /// Serializes this value into compact JSON text.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(n) => {
                if n.is_finite() && n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    let _ = write!(out, "{}", *n as i64);
                } else if n.is_finite() {
                    let _ = write!(out, "{n}");
                } else {
                    out.push_str("null");
                }
            }
            Self::Float(n) => {
                if n.is_finite() && n.fract() == 0.0 {
                    let _ = write!(out, "{n:.1}");
                } else if n.is_finite() {
                    let _ = write!(out, "{n}");
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_json_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_DEPTH: usize = 64;

/// Parses JSON text into a [`JsonValue`].
///
/// # Errors
///
/// Returns a human-readable parser error when the input is not valid JSON.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing characters at byte {}", parser.pos));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal("null", JsonValue::Null),
            Some(b't') => self.parse_literal("true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(format!(
                "unexpected byte `{}` at byte {}",
                other as char, self.pos
            )),
            None => Err("unexpected end of JSON input".to_owned()),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: JsonValue) -> Result<JsonValue, String> {
        let end = self.pos + literal.len();
        if self.bytes.get(self.pos..end) == Some(literal.as_bytes()) {
            self.pos = end;
            Ok(value)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected string at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape sequence".to_owned())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err("invalid low surrogate".to_owned());
                                    }
                                    let combined = 0x10000
                                        + ((u32::from(code) - 0xD800) << 10)
                                        + (u32::from(low) - 0xDC00);
                                    let ch = char::from_u32(combined)
                                        .ok_or_else(|| "invalid unicode scalar".to_owned())?;
                                    out.push(ch);
                                } else {
                                    return Err("unpaired high surrogate".to_owned());
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("unpaired low surrogate".to_owned());
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid unicode scalar".to_owned())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!(
                                "invalid escape `\\{}` at byte {}",
                                other as char, self.pos
                            ));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("unescaped control character at byte {}", self.pos));
                }
                _ => {
                    self.pos -= 1;
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_owned())?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| "unexpected end of string".to_owned())?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated unicode escape".to_owned())?;
        let text = std::str::from_utf8(slice).map_err(|_| "invalid unicode escape".to_owned())?;
        let value = u16::from_str_radix(text, 16)
            .map_err(|_| format!("invalid unicode escape `{text}`"))?;
        self.pos += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number".to_owned())?;
        let number = text
            .parse::<f64>()
            .map_err(|_| format!("invalid number `{text}`"))?;
        Ok(JsonValue::Number(number))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {MAX_DEPTH}"
            ));
        }
        self.depth += 1;
        self.pos += 1;
        let mut values = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(values));
        }
        let res = loop {
            match self.parse_value() {
                Ok(v) => values.push(v),
                Err(e) => break Err(e),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break Ok(JsonValue::Array(values));
                }
                _ => break Err(format!("expected `,` or `]` at byte {}", self.pos)),
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {MAX_DEPTH}"
            ));
        }
        self.depth += 1;
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        let res = loop {
            self.skip_ws();
            let key = match self.parse_string() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                break Err(format!("expected `:` at byte {}", self.pos));
            }
            self.pos += 1;
            let value = match self.parse_value() {
                Ok(v) => v,
                Err(e) => break Err(e),
            };
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break Ok(JsonValue::Object(map));
                }
                _ => break Err(format!("expected `,` or `}}` at byte {}", self.pos)),
            }
        };
        self.depth -= 1;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_json() {
        let value = parse_json(r#"{"a":1,"b":[true,"x\ny"],"c":{"d":null}}"#).expect("parse");
        assert_eq!(value.get_u64("a"), Some(1));
        assert_eq!(value.get_str("b"), None);
        let text = value.to_json_string();
        let reparsed = parse_json(&text).expect("reparse");
        assert_eq!(value, reparsed);
    }

    #[test]
    fn rejects_deeply_nested_json() {
        let nested_arrays = format!("{}1{}", "[".repeat(512), "]".repeat(512));
        let err = parse_json(&nested_arrays).expect_err("deep array must fail");
        assert!(err.contains("depth"), "unexpected error: {err}");

        let nested_objects = format!("{}1{}", r#"{"a":"#.repeat(512), "}".repeat(512));
        let err = parse_json(&nested_objects).expect_err("deep object must fail");
        assert!(err.contains("depth"), "unexpected error: {err}");
    }
}
