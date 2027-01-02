//! Pure safe Rust Jackson Smile 1.0 (`application/smile`) binary codec.
//!
//! Supports:
//! - Smile header `3A 29 0A <flags>` with version validation.
//! - Shared property-name ring buffer (max 1024 entries, reset when full per Smile 1.0 spec).
//! - Shared string-value ring buffer (max 1024 entries, reset when full per Smile 1.0 spec).
//! - Small ints, 32/64-bit ZigZag VInts, `BigInteger`, `BigDecimal`, 7-bit `f32`/`f64`.
//! - 7-bit safe binary (`0xE8`) and raw binary (`0xFD`) Base64-encoded into canonical JSON.
//! - Strict bounds checks on all back-references, nesting depth, and decoded output size.
//! - Zero `unsafe`, zero panics, zero `sonic_rs::Value` DOM allocation.

use quorix_common::{QuorixError, QuorixResult};

use super::base64::write_base64_json_str;
use super::json_stream::{JsonEventSink, JsonScalar, walk_json};
use super::{MAX_XCONTENT_DEPTH, MAX_XCONTENT_OUTPUT_BYTES};
use crate::json_out::{write_bool, write_f32, write_f64, write_i64, write_json_str};

/// Smile 1.0 magic header prefix (`":)\n"`).
pub const SMILE_HEADER_PREFIX: [u8; 3] = [0x3A, 0x29, 0x0A];

/// Flag bit 0: shared property names enabled.
pub const FLAG_SHARED_PROPERTY_NAMES: u8 = 0x01;
/// Flag bit 1: shared string values enabled.
pub const FLAG_SHARED_STRING_VALUES: u8 = 0x02;
/// Flag bit 2: raw unescaped binary (`0xFD`) enabled.
pub const FLAG_RAW_BINARY: u8 = 0x04;

/// Maximum entries in Smile shared name or value ring buffer.
pub const SMILE_MAX_SHARED_STRINGS: usize = 1024;
/// Maximum UTF-8 byte length eligible for Smile shared string tables.
const SMILE_MAX_SHARED_STRING_LEN: usize = 64;
/// Maximum decoded binary or BigInteger byte length per token.
const SMILE_MAX_BINARY_LEN: usize = MAX_XCONTENT_OUTPUT_BYTES;

const TOKEN_END_MARKER: u8 = 0xFF;
const TOKEN_EMPTY_STRING: u8 = 0x20;
const TOKEN_NULL: u8 = 0x21;
const TOKEN_FALSE: u8 = 0x22;
const TOKEN_TRUE: u8 = 0x23;
const TOKEN_INT32: u8 = 0x24;
const TOKEN_INT64: u8 = 0x25;
const TOKEN_BIG_INT: u8 = 0x26;
const TOKEN_FLOAT32: u8 = 0x28;
const TOKEN_FLOAT64: u8 = 0x29;
const TOKEN_BIG_DECIMAL: u8 = 0x2A;
const TOKEN_LONG_KEY_UNICODE: u8 = 0x34;
const TOKEN_LONG_ASCII: u8 = 0xE0;
const TOKEN_LONG_UNICODE: u8 = 0xE4;
const TOKEN_BINARY_7BIT: u8 = 0xE8;
const TOKEN_START_ARRAY: u8 = 0xF8;
const TOKEN_END_ARRAY: u8 = 0xF9;
const TOKEN_START_OBJECT: u8 = 0xFA;
const TOKEN_END_OBJECT: u8 = 0xFB;
const TOKEN_STRING_TERMINATOR: u8 = 0xFC;
const TOKEN_BINARY_RAW: u8 = 0xFD;

/// Shared string table implementing Smile 1.0's 1024-entry ring/reset semantics.
#[derive(Debug, Default)]
struct SharedStringTable {
    entries: Vec<String>,
}

impl SharedStringTable {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(64),
        }
    }

    fn get(&self, index: usize) -> Option<&str> {
        self.entries.get(index).map(String::as_str)
    }

    fn find(&self, s: &str) -> Option<usize> {
        self.entries.iter().position(|existing| existing == s)
    }

    fn add(&mut self, s: &str) {
        if s.is_empty() || s.len() > SMILE_MAX_SHARED_STRING_LEN {
            return;
        }
        if self.entries.len() >= SMILE_MAX_SHARED_STRINGS {
            self.entries.clear();
        }
        self.entries.push(s.to_owned());
    }
}

/// Decodes a single Smile 1.0 frame into canonical UTF-8 JSON bytes.
pub fn decode_smile_to_json(input: &[u8]) -> QuorixResult<Vec<u8>> {
    let mut decoder = SmileDecoder::new(input)?;
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(64 * 1024));
    decoder.decode_value(&mut out, 0)?;
    // Allow optional trailing 0xFF end-of-content marker(s).
    while decoder.peek() == Some(TOKEN_END_MARKER) {
        let _ = decoder.next_byte();
    }
    if decoder.pos < decoder.input.len() {
        return Err(smile_err("trailing bytes after Smile frame"));
    }
    Ok(out)
}

/// Decodes a concatenated stream of Smile 1.0 frames into NDJSON lines (trailing `\n` per item).
pub fn decode_smile_stream_to_ndjson(input: &[u8]) -> QuorixResult<Vec<u8>> {
    if input.is_empty() {
        return Err(smile_err("empty Smile payload"));
    }
    let mut offset = 0usize;
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(64 * 1024));
    while offset < input.len() {
        while input.get(offset) == Some(&TOKEN_END_MARKER) {
            offset += 1;
        }
        if offset >= input.len() {
            break;
        }
        let mut decoder = SmileDecoder::new(&input[offset..])?;
        decoder.decode_value(&mut out, 0)?;
        out.push(b'\n');
        if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
            return Err(smile_err(format!(
                "Smile decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
            )));
        }
        while decoder.peek() == Some(TOKEN_END_MARKER) {
            let _ = decoder.next_byte();
        }
        if decoder.pos == 0 {
            return Err(smile_err("Smile decoder made no progress"));
        }
        offset += decoder.pos;
    }
    if out.is_empty() {
        return Err(smile_err("Smile stream contained no values"));
    }
    Ok(out)
}

/// Encodes canonical UTF-8 JSON bytes into a Smile 1.0 frame with both shared
/// property-name and shared string-value ring buffers enabled.
pub fn encode_json_to_smile(json: &[u8]) -> QuorixResult<Vec<u8>> {
    let mut encoder = SmileEncoder::new(true, true, false);
    walk_json(json, &mut encoder)?;
    Ok(encoder.finish())
}

struct SmileDecoder<'a> {
    input: &'a [u8],
    pos: usize,
    shared_names: bool,
    shared_values: bool,
    raw_binary: bool,
    names: SharedStringTable,
    values: SharedStringTable,
}

impl<'a> SmileDecoder<'a> {
    fn new(input: &'a [u8]) -> QuorixResult<Self> {
        if input.len() < 4 {
            return Err(smile_err("Smile payload shorter than 4-byte header"));
        }
        if input[0..3] != SMILE_HEADER_PREFIX {
            return Err(smile_err("invalid Smile header magic (expected 3A 29 0A)"));
        }
        let flags = input[3];
        let version = (flags >> 4) & 0x0F;
        if version != 0 {
            return Err(smile_err(format!(
                "unsupported Smile format version [{version}]"
            )));
        }
        Ok(Self {
            input,
            pos: 4,
            shared_names: (flags & FLAG_SHARED_PROPERTY_NAMES) != 0,
            shared_values: (flags & FLAG_SHARED_STRING_VALUES) != 0,
            raw_binary: (flags & FLAG_RAW_BINARY) != 0,
            names: SharedStringTable::new(),
            values: SharedStringTable::new(),
        })
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    #[inline]
    fn next_byte(&mut self) -> QuorixResult<u8> {
        let b = self
            .input
            .get(self.pos)
            .copied()
            .ok_or_else(|| smile_err("unexpected EOF in Smile stream"))?;
        self.pos += 1;
        Ok(b)
    }

    fn take_bytes(&mut self, len: usize) -> QuorixResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| smile_err("length overflow in Smile stream"))?;
        if end > self.input.len() {
            return Err(smile_err("unexpected EOF while reading Smile slice"));
        }
        let slice = &self.input[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_str_len(&mut self, len: usize) -> QuorixResult<&'a str> {
        let bytes = self.take_bytes(len)?;
        std::str::from_utf8(bytes).map_err(|_| smile_err("invalid UTF-8 in Smile string"))
    }

    fn read_terminated_str(&mut self) -> QuorixResult<&'a str> {
        let start = self.pos;
        while let Some(&b) = self.input.get(self.pos) {
            if b == TOKEN_STRING_TERMINATOR {
                let slice = &self.input[start..self.pos];
                self.pos += 1;
                return std::str::from_utf8(slice)
                    .map_err(|_| smile_err("invalid UTF-8 in long Smile string"));
            }
            self.pos += 1;
        }
        Err(smile_err("unterminated long Smile string (missing 0xFC)"))
    }

    /// Reads an unsigned Smile VInt (7 bits per leading byte with MSB 0,
    /// 6 bits in final byte with MSB 1).
    fn read_vint_u64(&mut self) -> QuorixResult<u64> {
        let mut result = 0u64;
        for i in 0..10 {
            let b = self.next_byte()?;
            if (b & 0x80) != 0 {
                // Final byte carries 6 data bits.
                let low = u64::from(b & 0x3F);
                let shifted = result
                    .checked_shl(6)
                    .ok_or_else(|| smile_err("Smile VInt overflow"))?;
                return Ok(shifted | low);
            }
            if i == 9 {
                return Err(smile_err("Smile VInt exceeded maximum byte length"));
            }
            result = result
                .checked_shl(7)
                .ok_or_else(|| smile_err("Smile VInt overflow"))?
                | u64::from(b);
        }
        Err(smile_err("Smile VInt exceeded maximum byte length"))
    }

    fn read_zigzag_i32(&mut self) -> QuorixResult<i32> {
        let raw = self.read_vint_u64()?;
        let val = zigzag_decode_u64(raw);
        i32::try_from(val).map_err(|_| smile_err("Smile i32 out of range"))
    }

    fn read_zigzag_i64(&mut self) -> QuorixResult<i64> {
        let raw = self.read_vint_u64()?;
        Ok(zigzag_decode_u64(raw))
    }

    fn read_7bit_bytes(&mut self, decoded_len: usize) -> QuorixResult<Vec<u8>> {
        if decoded_len > SMILE_MAX_BINARY_LEN {
            return Err(smile_err(format!(
                "Smile binary length [{decoded_len}] exceeds maximum ({SMILE_MAX_BINARY_LEN})"
            )));
        }
        let mut out = Vec::with_capacity(decoded_len);
        let mut remaining = decoded_len;
        while remaining >= 7 {
            let b0 = u64::from(self.next_byte()? & 0x7F);
            let b1 = u64::from(self.next_byte()? & 0x7F);
            let b2 = u64::from(self.next_byte()? & 0x7F);
            let b3 = u64::from(self.next_byte()? & 0x7F);
            let b4 = u64::from(self.next_byte()? & 0x7F);
            let b5 = u64::from(self.next_byte()? & 0x7F);
            let b6 = u64::from(self.next_byte()? & 0x7F);
            let b7 = u64::from(self.next_byte()? & 0x7F);
            let bits = (b0 << 49)
                | (b1 << 42)
                | (b2 << 35)
                | (b3 << 28)
                | (b4 << 21)
                | (b5 << 14)
                | (b6 << 7)
                | b7;
            out.push((bits >> 48) as u8);
            out.push((bits >> 40) as u8);
            out.push((bits >> 32) as u8);
            out.push((bits >> 24) as u8);
            out.push((bits >> 16) as u8);
            out.push((bits >> 8) as u8);
            out.push(bits as u8);
            remaining -= 7;
        }
        if remaining > 0 {
            let encoded_tail = remaining + 1;
            let mut bits = 0u64;
            for _ in 0..encoded_tail {
                bits = (bits << 7) | u64::from(self.next_byte()? & 0x7F);
            }
            for shift_idx in (0..remaining).rev() {
                out.push((bits >> (shift_idx * 8)) as u8);
            }
        }
        Ok(out)
    }

    fn read_float32(&mut self) -> QuorixResult<f32> {
        let b0 = u32::from(self.next_byte()? & 0x7F);
        let b1 = u32::from(self.next_byte()? & 0x7F);
        let b2 = u32::from(self.next_byte()? & 0x7F);
        let b3 = u32::from(self.next_byte()? & 0x7F);
        let b4 = u32::from(self.next_byte()? & 0x7F);
        let bits = (b0 << 28) | (b1 << 21) | (b2 << 14) | (b3 << 7) | b4;
        let f = f32::from_bits(bits);
        if !f.is_finite() {
            return Err(smile_err(format!(
                "non-finite IEEE-754 float [{f}] is not allowed in XContent JSON"
            )));
        }
        Ok(f)
    }

    fn read_float64(&mut self) -> QuorixResult<f64> {
        let mut bits = 0u64;
        for _ in 0..10 {
            bits = (bits << 7) | u64::from(self.next_byte()? & 0x7F);
        }
        let f = f64::from_bits(bits);
        if !f.is_finite() {
            return Err(smile_err(format!(
                "non-finite IEEE-754 double [{f}] is not allowed in XContent JSON"
            )));
        }
        Ok(f)
    }

    fn decode_value(&mut self, out: &mut Vec<u8>, depth: usize) -> QuorixResult<()> {
        if depth > MAX_XCONTENT_DEPTH {
            return Err(smile_err(format!(
                "Smile nesting depth exceeded maximum ({MAX_XCONTENT_DEPTH})"
            )));
        }
        if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
            return Err(smile_err(format!(
                "Smile decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
            )));
        }

        let token = self.next_byte()?;
        match token {
            TOKEN_EMPTY_STRING => out.extend_from_slice(b"\"\""),
            TOKEN_NULL => out.extend_from_slice(b"null"),
            TOKEN_FALSE => write_bool(out, false),
            TOKEN_TRUE => write_bool(out, true),
            TOKEN_INT32 => {
                let v = self.read_zigzag_i32()?;
                write_i64(out, i64::from(v));
            }
            TOKEN_INT64 => {
                let v = self.read_zigzag_i64()?;
                write_i64(out, v);
            }
            TOKEN_BIG_INT => {
                let len = usize::try_from(self.read_vint_u64()?)
                    .map_err(|_| smile_err("Smile BigInteger length overflow"))?;
                let bytes = self.read_7bit_bytes(len)?;
                let decimal = format_twos_complement_be(&bytes);
                out.extend_from_slice(decimal.as_bytes());
            }
            TOKEN_FLOAT32 => {
                let f = self.read_float32()?;
                write_f32(out, f);
            }
            TOKEN_FLOAT64 => {
                let f = self.read_float64()?;
                write_f64(out, f);
            }
            TOKEN_BIG_DECIMAL => {
                let scale = self.read_zigzag_i32()?;
                let len = usize::try_from(self.read_vint_u64()?)
                    .map_err(|_| smile_err("Smile BigDecimal length overflow"))?;
                let bytes = self.read_7bit_bytes(len)?;
                let formatted = format_big_decimal(&bytes, scale);
                out.extend_from_slice(formatted.as_bytes());
            }
            // Short shared string value back-reference (0x01..=0x1F -> index 0..=30).
            0x01..=0x1F => {
                if !self.shared_values {
                    return Err(smile_err(
                        "shared string value back-reference when flag is disabled",
                    ));
                }
                let idx = usize::from(token - 1);
                let s = self.values.get(idx).ok_or_else(|| {
                    smile_err(format!("invalid Smile short value back-reference [{idx}]"))
                })?;
                write_json_str(out, s);
            }
            // Long shared string value back-reference (0xEC..=0xEF -> index 0..=1023).
            0xEC..=0xEF => {
                if !self.shared_values {
                    return Err(smile_err(
                        "shared string value back-reference when flag is disabled",
                    ));
                }
                let lo = usize::from(self.next_byte()?);
                let idx = (usize::from(token & 0x03) << 8) | lo;
                let s = self.values.get(idx).ok_or_else(|| {
                    smile_err(format!("invalid Smile long value back-reference [{idx}]"))
                })?;
                write_json_str(out, s);
            }
            // Tiny ASCII string (1..=32 bytes).
            0x40..=0x5F => {
                let len = usize::from(token - 0x40) + 1;
                let s = self.read_str_len(len)?;
                if self.shared_values {
                    self.values.add(s);
                }
                write_json_str(out, s);
            }
            // Small ASCII string (33..=64 bytes).
            0x60..=0x7F => {
                let len = usize::from(token - 0x60) + 33;
                let s = self.read_str_len(len)?;
                if self.shared_values {
                    self.values.add(s);
                }
                write_json_str(out, s);
            }
            // Tiny Unicode string (2..=33 bytes).
            0x80..=0x9F => {
                let len = usize::from(token - 0x80) + 2;
                let s = self.read_str_len(len)?;
                if self.shared_values {
                    self.values.add(s);
                }
                write_json_str(out, s);
            }
            // Small Unicode string (34..=65 bytes).
            0xA0..=0xBF => {
                let len = usize::from(token - 0xA0) + 34;
                let s = self.read_str_len(len)?;
                if self.shared_values {
                    self.values.add(s);
                }
                write_json_str(out, s);
            }
            // Small integer (ZigZag 5-bit: -16..=15).
            0xC0..=0xDF => {
                let zz = u64::from(token - 0xC0);
                write_i64(out, zigzag_decode_u64(zz));
            }
            // Long ASCII / Unicode variable-length strings terminated by 0xFC.
            TOKEN_LONG_ASCII | TOKEN_LONG_UNICODE => {
                let s = self.read_terminated_str()?;
                write_json_str(out, s);
            }
            // 7-bit encoded binary -> Base64 JSON string.
            TOKEN_BINARY_7BIT => {
                let len = usize::try_from(self.read_vint_u64()?)
                    .map_err(|_| smile_err("Smile 7-bit binary length overflow"))?;
                let bytes = self.read_7bit_bytes(len)?;
                write_base64_json_str(out, &bytes);
            }
            // Raw binary (only if header flag enabled) -> Base64 JSON string.
            TOKEN_BINARY_RAW => {
                if !self.raw_binary {
                    return Err(smile_err(
                        "raw binary token (0xFD) encountered without raw-binary header flag",
                    ));
                }
                let len = usize::try_from(self.read_vint_u64()?)
                    .map_err(|_| smile_err("Smile raw binary length overflow"))?;
                if len > SMILE_MAX_BINARY_LEN {
                    return Err(smile_err(format!(
                        "Smile raw binary length [{len}] exceeds maximum ({SMILE_MAX_BINARY_LEN})"
                    )));
                }
                let bytes = self.take_bytes(len)?;
                write_base64_json_str(out, bytes);
            }
            TOKEN_START_ARRAY => {
                out.push(b'[');
                let mut first = true;
                loop {
                    if self.peek() == Some(TOKEN_END_ARRAY) {
                        let _ = self.next_byte();
                        out.push(b']');
                        break;
                    }
                    if !first {
                        out.push(b',');
                    }
                    first = false;
                    self.decode_value(out, depth + 1)?;
                }
            }
            TOKEN_START_OBJECT => {
                out.push(b'{');
                let mut first = true;
                loop {
                    let key_token = self.next_byte()?;
                    if key_token == TOKEN_END_OBJECT {
                        out.push(b'}');
                        break;
                    }
                    if !first {
                        out.push(b',');
                    }
                    first = false;
                    self.decode_key(key_token, out)?;
                    out.push(b':');
                    self.decode_value(out, depth + 1)?;
                }
            }
            other => {
                return Err(smile_err(format!(
                    "unexpected Smile value token 0x{other:02X}"
                )));
            }
        }

        if out.len() > MAX_XCONTENT_OUTPUT_BYTES {
            return Err(smile_err(format!(
                "Smile decoded output exceeded maximum size ({MAX_XCONTENT_OUTPUT_BYTES} bytes)"
            )));
        }
        Ok(())
    }

    fn decode_key(&mut self, token: u8, out: &mut Vec<u8>) -> QuorixResult<()> {
        match token {
            TOKEN_EMPTY_STRING => {
                out.extend_from_slice(b"\"\"");
                Ok(())
            }
            // Long shared property name back-reference (0x30..=0x33 -> index 0..=1023).
            0x30..=0x33 => {
                if !self.shared_names {
                    return Err(smile_err(
                        "shared property name back-reference when flag is disabled",
                    ));
                }
                let lo = usize::from(self.next_byte()?);
                let idx = (usize::from(token & 0x03) << 8) | lo;
                let s = self.names.get(idx).ok_or_else(|| {
                    smile_err(format!("invalid Smile long name back-reference [{idx}]"))
                })?;
                write_json_str(out, s);
                Ok(())
            }
            // Long variable-length Unicode property name terminated by 0xFC.
            TOKEN_LONG_KEY_UNICODE => {
                let s = self.read_terminated_str()?;
                if self.shared_names {
                    self.names.add(s);
                }
                write_json_str(out, s);
                Ok(())
            }
            // Short shared property name back-reference (0x40..=0x7F -> index 0..=63).
            0x40..=0x7F => {
                if !self.shared_names {
                    return Err(smile_err(
                        "shared property name back-reference when flag is disabled",
                    ));
                }
                let idx = usize::from(token - 0x40);
                let s = self.names.get(idx).ok_or_else(|| {
                    smile_err(format!("invalid Smile short name back-reference [{idx}]"))
                })?;
                write_json_str(out, s);
                Ok(())
            }
            // Short ASCII property name (1..=64 bytes).
            0x80..=0xBF => {
                let len = usize::from(token - 0x80) + 1;
                let s = self.read_str_len(len)?;
                if self.shared_names {
                    self.names.add(s);
                }
                write_json_str(out, s);
                Ok(())
            }
            // Short Unicode property name (2..=57 bytes).
            0xC0..=0xF7 => {
                let len = usize::from(token - 0xC0) + 2;
                let s = self.read_str_len(len)?;
                if self.shared_names {
                    self.names.add(s);
                }
                write_json_str(out, s);
                Ok(())
            }
            other => Err(smile_err(format!(
                "unexpected Smile key token 0x{other:02X}"
            ))),
        }
    }
}

struct SmileEncoder {
    out: Vec<u8>,
    shared_names: bool,
    shared_values: bool,
    names: SharedStringTable,
    values: SharedStringTable,
}

impl SmileEncoder {
    fn new(shared_names: bool, shared_values: bool, raw_binary: bool) -> Self {
        let mut flags = 0u8;
        if shared_names {
            flags |= FLAG_SHARED_PROPERTY_NAMES;
        }
        if shared_values {
            flags |= FLAG_SHARED_STRING_VALUES;
        }
        if raw_binary {
            flags |= FLAG_RAW_BINARY;
        }
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&SMILE_HEADER_PREFIX);
        out.push(flags);
        Self {
            out,
            shared_names,
            shared_values,
            names: SharedStringTable::new(),
            values: SharedStringTable::new(),
        }
    }

    fn finish(self) -> Vec<u8> {
        self.out
    }

    fn write_key(&mut self, key: &str) {
        if key.is_empty() {
            self.out.push(TOKEN_EMPTY_STRING);
            return;
        }
        if self.shared_names
            && let Some(idx) = self.names.find(key)
        {
            if idx < 64 {
                self.out.push(0x40 + idx as u8);
            } else {
                self.out.push(0x30 | ((idx >> 8) as u8 & 0x03));
                self.out.push((idx & 0xFF) as u8);
            }
            return;
        }
        let bytes = key.as_bytes();
        let is_ascii = bytes.is_ascii();
        if is_ascii && bytes.len() <= 64 {
            self.out.push(0x80 + (bytes.len() - 1) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_names {
                self.names.add(key);
            }
        } else if !is_ascii && bytes.len() >= 2 && bytes.len() <= 57 {
            self.out.push(0xC0 + (bytes.len() - 2) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_names {
                self.names.add(key);
            }
        } else {
            self.out.push(TOKEN_LONG_KEY_UNICODE);
            self.out.extend_from_slice(bytes);
            self.out.push(TOKEN_STRING_TERMINATOR);
            if self.shared_names {
                self.names.add(key);
            }
        }
    }

    fn write_string(&mut self, s: &str) {
        if s.is_empty() {
            self.out.push(TOKEN_EMPTY_STRING);
            return;
        }
        if self.shared_values
            && let Some(idx) = self.values.find(s)
        {
            if idx < 31 {
                self.out.push((idx + 1) as u8);
            } else {
                self.out.push(0xEC | ((idx >> 8) as u8 & 0x03));
                self.out.push((idx & 0xFF) as u8);
            }
            return;
        }
        let bytes = s.as_bytes();
        let is_ascii = bytes.is_ascii();
        if is_ascii && bytes.len() <= 32 {
            self.out.push(0x40 + (bytes.len() - 1) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_values {
                self.values.add(s);
            }
        } else if is_ascii && bytes.len() <= 64 {
            self.out.push(0x60 + (bytes.len() - 33) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_values {
                self.values.add(s);
            }
        } else if !is_ascii && bytes.len() >= 2 && bytes.len() <= 33 {
            self.out.push(0x80 + (bytes.len() - 2) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_values {
                self.values.add(s);
            }
        } else if !is_ascii && bytes.len() <= 65 {
            self.out.push(0xA0 + (bytes.len() - 34) as u8);
            self.out.extend_from_slice(bytes);
            if self.shared_values {
                self.values.add(s);
            }
        } else {
            self.out.push(if is_ascii {
                TOKEN_LONG_ASCII
            } else {
                TOKEN_LONG_UNICODE
            });
            self.out.extend_from_slice(bytes);
            self.out.push(TOKEN_STRING_TERMINATOR);
        }
    }

    fn write_vint_u64(&mut self, mut value: u64) {
        let mut buf = [0u8; 10];
        let mut idx = 0usize;
        // Final byte holds 6 data bits with MSB 1.
        buf[idx] = 0x80 | (value as u8 & 0x3F);
        idx += 1;
        value >>= 6;
        while value > 0 {
            buf[idx] = value as u8 & 0x7F;
            idx += 1;
            value >>= 7;
        }
        for &b in buf[..idx].iter().rev() {
            self.out.push(b);
        }
    }

    fn write_i64(&mut self, v: i64) {
        if (-16..=15).contains(&v) {
            let zz = zigzag_encode_i64(v);
            self.out.push(0xC0 + zz as u8);
        } else if let Ok(v32) = i32::try_from(v) {
            self.out.push(TOKEN_INT32);
            self.write_vint_u64(zigzag_encode_i64(i64::from(v32)));
        } else {
            self.out.push(TOKEN_INT64);
            self.write_vint_u64(zigzag_encode_i64(v));
        }
    }

    fn write_f64(&mut self, v: f64) {
        let bits = v.to_bits();
        self.out.push(TOKEN_FLOAT64);
        self.out.push(((bits >> 63) & 0x01) as u8);
        for shift in [56, 49, 42, 35, 28, 21, 14, 7, 0] {
            self.out.push(((bits >> shift) & 0x7F) as u8);
        }
    }
}

impl JsonEventSink for SmileEncoder {
    fn begin_object(&mut self) -> QuorixResult<()> {
        self.out.push(TOKEN_START_OBJECT);
        Ok(())
    }

    fn object_key(&mut self, key: &str) -> QuorixResult<()> {
        self.write_key(key);
        Ok(())
    }

    fn end_object(&mut self) -> QuorixResult<()> {
        self.out.push(TOKEN_END_OBJECT);
        Ok(())
    }

    fn begin_array(&mut self) -> QuorixResult<()> {
        self.out.push(TOKEN_START_ARRAY);
        Ok(())
    }

    fn end_array(&mut self) -> QuorixResult<()> {
        self.out.push(TOKEN_END_ARRAY);
        Ok(())
    }

    fn scalar(&mut self, scalar: JsonScalar<'_>) -> QuorixResult<()> {
        match scalar {
            JsonScalar::Null => self.out.push(TOKEN_NULL),
            JsonScalar::Bool(true) => self.out.push(TOKEN_TRUE),
            JsonScalar::Bool(false) => self.out.push(TOKEN_FALSE),
            JsonScalar::Str(s) => self.write_string(s),
            JsonScalar::Number(raw) => {
                if !raw.contains(['.', 'e', 'E']) {
                    if let Ok(i) = raw.parse::<i64>() {
                        self.write_i64(i);
                    } else {
                        let f = raw
                            .parse::<f64>()
                            .map_err(|_| smile_err(format!("invalid number [{raw}]")))?;
                        if !f.is_finite() {
                            return Err(smile_err(format!("non-finite number [{raw}]")));
                        }
                        self.write_f64(f);
                    }
                } else {
                    let f = raw
                        .parse::<f64>()
                        .map_err(|_| smile_err(format!("invalid number [{raw}]")))?;
                    if !f.is_finite() {
                        return Err(smile_err(format!("non-finite number [{raw}]")));
                    }
                    self.write_f64(f);
                }
            }
        }
        Ok(())
    }
}

#[inline]
const fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
const fn zigzag_decode_u64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

/// Converts big-endian two's complement bytes into a decimal string.
fn format_twos_complement_be(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return "0".to_owned();
    }
    let negative = (bytes[0] & 0x80) != 0;
    let mut mag = bytes.to_vec();
    if negative {
        // Two's complement negate: invert bits + add 1.
        let mut carry = 1u16;
        for b in mag.iter_mut().rev() {
            let sum = u16::from(!*b) + carry;
            *b = sum as u8;
            carry = sum >> 8;
        }
    }
    // Strip leading zeros.
    let start = mag.iter().position(|&b| b != 0).unwrap_or(mag.len());
    if start == mag.len() {
        return "0".to_owned();
    }
    let mut digits: Vec<u8> = vec![0];
    for &byte in &mag[start..] {
        let mut carry = u32::from(byte);
        for d in digits.iter_mut() {
            let val = u32::from(*d) * 256 + carry;
            *d = (val % 10) as u8;
            carry = val / 10;
        }
        while carry > 0 {
            digits.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    let mut out = String::with_capacity(digits.len() + usize::from(negative));
    if negative {
        out.push('-');
    }
    for &d in digits.iter().rev() {
        out.push((b'0' + d) as char);
    }
    out
}

fn format_big_decimal(unscaled_be: &[u8], scale: i32) -> String {
    let raw = format_twos_complement_be(unscaled_be);
    let (sign, digits) = if let Some(rest) = raw.strip_prefix('-') {
        ("-", rest)
    } else {
        ("", raw.as_str())
    };
    if digits == "0" || scale == 0 {
        return raw;
    }
    if scale > 0 {
        let s = scale as usize;
        if s >= digits.len() {
            let zeros = s - digits.len();
            let mut out = String::with_capacity(sign.len() + 2 + zeros + digits.len());
            out.push_str(sign);
            out.push_str("0.");
            for _ in 0..zeros {
                out.push('0');
            }
            out.push_str(digits);
            out
        } else {
            let split = digits.len() - s;
            let mut out = String::with_capacity(raw.len() + 1);
            out.push_str(sign);
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
            out
        }
    } else {
        format!("{raw}e{}", scale.saturating_neg())
    }
}

fn smile_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Deterministic PRNG fuzz harness verifying zero panics across mutated valid Smile
/// frames, truncated frames, bogus back-references, deep nesting, and random bytes.
///
/// Returns the total number of fuzz inputs executed.
#[must_use]
pub fn fuzz_smile_decoder(seed: u64, iterations: usize) -> usize {
    let mut state = seed;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let seeds: Vec<Vec<u8>> = [
        br#"{"hello":"world","n":42,"arr":[1,2,3],"flag":true,"nil":null}"#.as_slice(),
        br#"{"a":"repeat","b":"repeat","c":"repeat","nested":{"a":"repeat"}}"#.as_slice(),
        br#"{"unicode":"Istanbul","emoji":"rust","big":9876543210,"fp":3.14159}"#.as_slice(),
    ]
    .into_iter()
    .filter_map(|j| encode_json_to_smile(j).ok())
    .collect();

    let mut scratch = Vec::with_capacity(256);
    for i in 0..iterations {
        scratch.clear();
        let mode = next_u64() % 5;
        match mode {
            // 0: Mutated valid frame (bit flips / byte overwrites).
            0 if !seeds.is_empty() => {
                let base = &seeds[i % seeds.len()];
                scratch.extend_from_slice(base);
                let flips = 1 + (next_u64() as usize % 4);
                for _ in 0..flips {
                    let pos = next_u64() as usize % scratch.len();
                    scratch[pos] ^= (next_u64() as u8) | 1;
                }
            }
            // 1: Truncated valid frame.
            1 if !seeds.is_empty() => {
                let base = &seeds[i % seeds.len()];
                let len = next_u64() as usize % (base.len() + 1);
                scratch.extend_from_slice(&base[..len]);
            }
            // 2: Bogus back-reference payload.
            2 => {
                scratch.extend_from_slice(&SMILE_HEADER_PREFIX);
                scratch.push(FLAG_SHARED_PROPERTY_NAMES | FLAG_SHARED_STRING_VALUES);
                let kind = next_u64() % 4;
                match kind {
                    0 => {
                        scratch.push(TOKEN_START_OBJECT);
                        scratch.push(0x40 + (next_u64() as u8 % 64));
                        scratch.push(TOKEN_NULL);
                        scratch.push(TOKEN_END_OBJECT);
                    }
                    1 => {
                        scratch.push(TOKEN_START_OBJECT);
                        scratch.push(0x30 + (next_u64() as u8 % 4));
                        scratch.push(next_u64() as u8);
                        scratch.push(TOKEN_END_OBJECT);
                    }
                    2 => {
                        scratch.push(0x01 + (next_u64() as u8 % 31));
                    }
                    _ => {
                        scratch.push(0xEC + (next_u64() as u8 % 4));
                        scratch.push(next_u64() as u8);
                    }
                }
            }
            // 3: Deeply nested containers.
            3 => {
                scratch.extend_from_slice(&SMILE_HEADER_PREFIX);
                scratch.push(FLAG_SHARED_PROPERTY_NAMES | FLAG_SHARED_STRING_VALUES);
                let depth = 1 + (next_u64() as usize % 96);
                for _ in 0..depth {
                    scratch.push(if next_u64() & 1 == 0 {
                        TOKEN_START_ARRAY
                    } else {
                        TOKEN_START_OBJECT
                    });
                }
                scratch.push(TOKEN_NULL);
            }
            // 4: Pure random bytes (with 50% chance of valid Smile header).
            _ => {
                let len = next_u64() as usize % 64;
                if next_u64() & 1 == 0 {
                    scratch.extend_from_slice(&SMILE_HEADER_PREFIX);
                    scratch.push(next_u64() as u8 & 0x07);
                }
                for _ in 0..len {
                    scratch.push(next_u64() as u8);
                }
            }
        }
        let _ = decode_smile_to_json(&scratch);
    }
    iterations
}
