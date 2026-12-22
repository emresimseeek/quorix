//! Minimal self-contained JSON value, parser, and serializer for the Flow Framework plugin.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Owned JSON value used across Flow Framework store definitions, model configs, and REST payloads.
#[derive(Debug, Clone, PartialEq)]
pub enum FlowJson {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<FlowJson>),
    Object(BTreeMap<String, FlowJson>),
}

impl FlowJson {
    /// Creates an empty JSON object.
    #[must_use]
    pub fn object() -> Self {
        Self::Object(BTreeMap::new())
    }

    /// Creates a JSON string value.
    #[must_use]
    pub fn string(s: impl Into<String>) -> Self {
        Self::String(s.into())
    }

    /// Creates a JSON number from `u64`.
    #[must_use]
    pub fn u64(v: u64) -> Self {
        Self::Number(v as f64)
    }

    /// Creates a JSON number from `f64`.
    #[must_use]
    pub fn f64(v: f64) -> Self {
        Self::Number(v)
    }

    /// Inserts a key/value pair if `self` is an object.
    pub fn insert(&mut self, key: impl Into<String>, value: FlowJson) {
        if let Self::Object(map) = self {
            map.insert(key.into(), value);
        }
    }

    /// Looks up a key if `self` is an object.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&FlowJson> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Looks up a string field if `self` is an object.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Self::as_str)
    }

    /// Looks up a boolean field if `self` is an object.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Self::as_bool)
    }

    /// Looks up an integer field if `self` is an object.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Self::as_u64)
    }

    /// Looks up a floating-point field if `self` is an object.
    #[must_use]
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Self::as_f64)
    }

    /// Looks up an array field if `self` is an object.
    #[must_use]
    pub fn get_array(&self, key: &str) -> Option<&[FlowJson]> {
        self.get(key).and_then(Self::as_array)
    }

    /// Looks up an object field if `self` is an object.
    #[must_use]
    pub fn get_object(&self, key: &str) -> Option<&BTreeMap<String, FlowJson>> {
        self.get(key).and_then(Self::as_object)
    }

    /// Returns this value as a string slice if it is `String`.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns this value as `bool` if it is `Bool`.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns this value as `f64` if it is `Number`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns this value as `u64` if it is a non-negative integer-like `Number`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    /// Returns this value as `i64` if it is a finite `Number`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n as i64),
            _ => None,
        }
    }

    /// Returns this value as a slice if it is `Array`.
    #[must_use]
    pub fn as_array(&self) -> Option<&[FlowJson]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Returns this value as a map if it is `Object`.
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, FlowJson>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Serializes this value into a compact JSON string.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    /// Serializes this value into UTF-8 JSON bytes.
    #[must_use]
    pub fn to_json_bytes(&self) -> Vec<u8> {
        self.to_json_string().into_bytes()
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if *n == 0.0 {
                    out.push('0');
                } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    let _ = write!(out, "{}", *n as i64);
                } else {
                    let _ = write!(out, "{n}");
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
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
                    write_escaped_str(out, k);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Escapes a JSON string literal with surrounding double quotes.
pub fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses a UTF-8 JSON body; an empty/whitespace-only slice returns an empty object.
pub fn parse_json_body(bytes: &[u8]) -> Result<FlowJson, String> {
    let s = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 body: {e}"))?;
    if s.trim().is_empty() {
        return Ok(FlowJson::object());
    }
    parse_json(s)
}

const MAX_DEPTH: usize = 64;

/// Parses a JSON string into [`FlowJson`].
pub fn parse_json(input: &str) -> Result<FlowJson, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing characters at byte {}", parser.pos));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<FlowJson, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(FlowJson::String),
            Some(b't') => self.expect_literal(b"true", FlowJson::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", FlowJson::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", FlowJson::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!(
                "unexpected byte '{}' at offset {}",
                c as char, self.pos
            )),
            None => Err("unexpected end of JSON input".to_owned()),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: FlowJson) -> Result<FlowJson, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<FlowJson, String> {
        if self.depth >= MAX_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {MAX_DEPTH}"
            ));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(FlowJson::Object(map));
        }
        let res = loop {
            self.skip_ws();
            let key = match self.parse_string() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                break Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = match self.parse_value() {
                Ok(v) => v,
                Err(e) => break Err(e),
            };
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break Ok(FlowJson::Object(map));
                }
                _ => break Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_array(&mut self) -> Result<FlowJson, String> {
        if self.depth >= MAX_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {MAX_DEPTH}"
            ));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(FlowJson::Array(arr));
        }
        let res = loop {
            match self.parse_value() {
                Ok(v) => arr.push(v),
                Err(e) => break Err(e),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break Ok(FlowJson::Array(arr));
                }
                _ => break Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| format!("invalid UTF-8 string: {e}"))?;
                out.push_str(chunk);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| format!("invalid UTF-8 string: {e}"))?;
                out.push_str(chunk);
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "unterminated escape sequence".to_owned())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes[self.pos..].starts_with(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined = 0x10000
                                        + (((code - 0xD800) as u32) << 10)
                                        + ((low - 0xDC00) as u32);
                                    char::from_u32(combined).unwrap_or(char::REPLACEMENT_CHARACTER)
                                } else {
                                    char::REPLACEMENT_CHARACTER
                                }
                            } else {
                                char::REPLACEMENT_CHARACTER
                            }
                        } else {
                            char::from_u32(code as u32).unwrap_or(char::REPLACEMENT_CHARACTER)
                        };
                        out.push(ch);
                    }
                    other => return Err(format!("invalid escape '\\{}'", other as char)),
                }
                start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".to_owned());
        }
        let slice = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid \\uXXXX escape".to_owned())?;
        self.pos += 4;
        u16::from_str_radix(slice, 16).map_err(|_| "invalid hex in \\uXXXX escape".to_owned())
    }

    fn parse_number(&mut self) -> Result<FlowJson, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut digits = 0usize;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err(format!("invalid number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut frac = 0usize;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                frac += 1;
            }
            if frac == 0 {
                return Err(format!("invalid fractional number at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut exp = 0usize;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                exp += 1;
            }
            if exp == 0 {
                return Err(format!("invalid exponent at offset {start}"));
            }
        }
        let num_str = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number UTF-8".to_owned())?;
        let val: f64 = num_str
            .parse()
            .map_err(|e| format!("failed to parse number '{num_str}': {e}"))?;
        Ok(FlowJson::Number(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
