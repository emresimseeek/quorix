//! `Processors` helpers of the ingest script context: byte sizes, case changes, URL decoding
//! and JSON parsing into arena values.

#![deny(unsafe_code)]

use crate::arena::ScriptArena;
use crate::runtime_error::ScriptError;
use crate::value::DefValue;

const MAX_JSON_DEPTH: usize = 64;

fn bad(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message.into())
}

/// Parses `1kb`, `2.5mb` and similar into bytes.
pub(crate) fn parse_bytes(text: &str) -> Result<i64, ScriptError> {
    let lower = text.trim().to_ascii_lowercase();
    let (number, unit): (&str, u64) = [
        ("pb", 1u64 << 50),
        ("tb", 1 << 40),
        ("gb", 1 << 30),
        ("mb", 1 << 20),
        ("kb", 1 << 10),
        ("b", 1),
    ]
    .iter()
    .find_map(|(suffix, mult)| lower.strip_suffix(suffix).map(|n| (n, *mult)))
    .ok_or_else(|| {
        bad(format!(
            "failed to parse setting [Processors.bytes] with value [{text}] as a size in bytes: unit is missing or unrecognized"
        ))
    })?;
    let value: f64 = number.trim().parse().map_err(|_| {
        bad(format!(
            "failed to parse [{number}] as a number in the size value [{text}]"
        ))
    })?;
    if !value.is_finite() || value < 0.0 {
        return Err(bad(format!("size value [{text}] is out of range")));
    }
    let bytes = value * unit as f64;
    if bytes >= i64::MAX as f64 {
        return Err(bad(format!("size value [{text}] is out of range")));
    }
    Ok(bytes as i64)
}

/// Percent-decodes `text` (`+` stays a plus sign in paths, becomes a space like `URLDecoder`).
pub(crate) fn url_decode(text: &str) -> Result<String, ScriptError> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                let hex = bytes
                    .get(i + 1..i + 3)
                    .and_then(|h| std::str::from_utf8(h).ok())
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
                    .ok_or_else(|| {
                        bad("URLDecoder: Illegal hex characters in escape (%) pattern")
                    })?;
                out.push(hex);
                i += 3;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| bad("URLDecoder: incomplete trailing escape (%) pattern"))
}

/// Parses `text` as JSON into an arena value.
pub(crate) fn json_to_def(arena: &mut ScriptArena, text: &str) -> Result<DefValue, ScriptError> {
    let mut parser = Json {
        bytes: text.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.value(arena, 0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(bad("unexpected trailing content after the JSON value"));
    }
    Ok(value)
}

struct Json<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Json<'_> {
    fn skip_ws(&mut self) {
        while self
            .bytes
            .get(self.pos)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.pos += 1;
        }
    }

    fn eat(&mut self, b: u8) -> bool {
        if self.bytes.get(self.pos) == Some(&b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn literal(&mut self, word: &str) -> bool {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            true
        } else {
            false
        }
    }

    fn string(&mut self) -> Result<String, ScriptError> {
        let mut out = String::new();
        loop {
            let Some(&b) = self.bytes.get(self.pos) else {
                return Err(bad("unterminated JSON string"));
            };
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&e) = self.bytes.get(self.pos) else {
                        return Err(bad("unterminated JSON escape"));
                    };
                    self.pos += 1;
                    match e {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let code = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .and_then(|h| std::str::from_utf8(h).ok())
                                .and_then(|h| u32::from_str_radix(h, 16).ok())
                                .ok_or_else(|| bad("invalid JSON unicode escape"))?;
                            self.pos += 4;
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        other => out.push(char::from(other)),
                    }
                }
                _ => {
                    // Copy the whole UTF-8 sequence starting at this byte.
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while self.bytes.get(end).is_some_and(|c| (c & 0xC0) == 0x80) {
                        end += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.bytes[start..end])
                            .map_err(|_| bad("invalid UTF-8 in JSON string"))?,
                    );
                    self.pos = end;
                }
            }
        }
    }

    fn value(&mut self, arena: &mut ScriptArena, depth: usize) -> Result<DefValue, ScriptError> {
        if depth > MAX_JSON_DEPTH {
            return Err(bad("JSON nesting is too deep"));
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(bad("unexpected end of JSON input"));
        };
        match b {
            b'{' => {
                self.pos += 1;
                let map = arena.alloc_map()?;
                let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                self.skip_ws();
                if self.eat(b'}') {
                    return Ok(map);
                }
                loop {
                    self.skip_ws();
                    if !self.eat(b'"') {
                        return Err(bad("expected a JSON object key"));
                    }
                    let key = self.string()?;
                    self.skip_ws();
                    if !self.eat(b':') {
                        return Err(bad("expected ':' in a JSON object"));
                    }
                    let val = self.value(arena, depth + 1)?;
                    let key_dv = arena.alloc_str(&key)?;
                    arena.map_insert(handle, key_dv, val)?;
                    self.skip_ws();
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b'}') {
                        return Ok(map);
                    }
                    return Err(bad("expected ',' or '}' in a JSON object"));
                }
            }
            b'[' => {
                self.pos += 1;
                let list = arena.alloc_list()?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                self.skip_ws();
                if self.eat(b']') {
                    return Ok(list);
                }
                loop {
                    let val = self.value(arena, depth + 1)?;
                    arena.list_push(handle, val)?;
                    self.skip_ws();
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b']') {
                        return Ok(list);
                    }
                    return Err(bad("expected ',' or ']' in a JSON array"));
                }
            }
            b'"' => {
                self.pos += 1;
                let s = self.string()?;
                arena.alloc_str(&s)
            }
            b't' if self.literal("true") => Ok(DefValue::from_bool(true)),
            b'f' if self.literal("false") => Ok(DefValue::from_bool(false)),
            b'n' if self.literal("null") => Ok(DefValue::null()),
            _ => {
                let start = self.pos;
                while self
                    .bytes
                    .get(self.pos)
                    .is_some_and(|c| matches!(c, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'))
                {
                    self.pos += 1;
                }
                let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| bad("invalid JSON number"))?;
                if raw.is_empty() {
                    return Err(bad("unexpected character in JSON input"));
                }
                if !raw.contains(['.', 'e', 'E']) {
                    if let Ok(i) = raw.parse::<i32>() {
                        return Ok(DefValue::from_i32(i));
                    }
                    if let Ok(i) = raw.parse::<i64>() {
                        return Ok(DefValue::from_i64(i));
                    }
                }
                raw.parse::<f64>()
                    .map(DefValue::from_f64)
                    .map_err(|_| bad("invalid JSON number"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_sizes_are_parsed_with_binary_units() {
        assert_eq!(parse_bytes("1kb").unwrap(), 1024);
        assert_eq!(parse_bytes("1.5KB").unwrap(), 1536);
        assert!(parse_bytes("1").is_err());
    }

    #[test]
    fn url_decoding_handles_escapes_and_rejects_bad_ones() {
        assert_eq!(url_decode("a%20b+c").unwrap(), "a b c");
        assert!(url_decode("%zz").is_err());
    }
}
