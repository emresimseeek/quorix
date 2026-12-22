//! Streaming JSON event walker built directly on `sonic_rs::parser::Parser<Read<'_>>`
//! (zero `sonic_rs::Value` DOM allocation, preserves exact lexical `RawNumber` tokens).

use quorix_common::{QuorixError, QuorixResult};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use super::MAX_XCONTENT_DEPTH;
use crate::sax::parser::{consume_colon, next_ws, sonic_parsing_error, validate_whole_buffer_utf8};

/// Borrowed/owned scalar token emitted by [`walk_json`].
pub enum JsonScalar<'a> {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// Exact lexical JSON number slice (e.g. `42`, `18446744073709551615`, `3.14e-2`).
    Number(&'a str),
    /// Unescaped UTF-8 string value.
    Str(&'a str),
}

/// Sink receiving balanced JSON events in streaming order.
pub trait JsonEventSink {
    /// Called on opening `{`.
    fn begin_object(&mut self) -> QuorixResult<()>;
    /// Called for each object field key immediately before its value event.
    fn object_key(&mut self, key: &str) -> QuorixResult<()>;
    /// Called on closing `}`.
    fn end_object(&mut self) -> QuorixResult<()>;
    /// Called on opening `[`.
    fn begin_array(&mut self) -> QuorixResult<()>;
    /// Called on closing `]`.
    fn end_array(&mut self) -> QuorixResult<()>;
    /// Called for primitive values (`null`, `bool`, number, string).
    fn scalar(&mut self, scalar: JsonScalar<'_>) -> QuorixResult<()>;
}

#[derive(Clone, Copy)]
enum Frame {
    Object { expect_key: bool, need_comma: bool },
    Array,
}

/// Walks a single UTF-8 JSON value using `sonic_rs::parser::Parser` without allocating
/// any DOM tree, enforcing [`MAX_XCONTENT_DEPTH`] iteratively (O(1) Rust stack depth).
pub fn walk_json(input: &[u8], sink: &mut impl JsonEventSink) -> QuorixResult<()> {
    let mut parser = Parser::new(Read::from(input));
    validate_whole_buffer_utf8(&parser, input)?;
    let mut str_buf = Vec::new();
    let mut stack: Vec<Frame> = Vec::with_capacity(8);

    let first = next_ws::<true>(&mut parser)
        .ok_or_else(|| json_parse_err("unexpected EOF while parsing JSON"))?;
    parse_value_start(&mut parser, input, &mut str_buf, first, &mut stack, sink)?;

    while let Some(frame) = stack.last().copied() {
        match frame {
            Frame::Object {
                expect_key,
                need_comma,
            } => {
                if expect_key {
                    let ch = next_ws::<true>(&mut parser)
                        .ok_or_else(|| json_parse_err("unexpected EOF inside JSON object"))?;
                    if ch == b'}' {
                        if need_comma {
                            return Err(json_parse_err("trailing comma in JSON object"));
                        }
                        stack.pop();
                        sink.end_object()?;
                        continue;
                    }
                    if ch != b'"' {
                        return Err(json_parse_err("expected string key or `}` in JSON object"));
                    }
                    with_parsed_str(&mut parser, input, &mut str_buf, |key| sink.object_key(key))?;
                    consume_colon::<true>(&mut parser, input)?;
                    if let Some(Frame::Object {
                        expect_key: ek,
                        need_comma: nc,
                    }) = stack.last_mut()
                    {
                        *ek = false;
                        *nc = false;
                    }
                    let val_ch = next_ws::<true>(&mut parser)
                        .ok_or_else(|| json_parse_err("unexpected EOF after object key"))?;
                    parse_value_start(&mut parser, input, &mut str_buf, val_ch, &mut stack, sink)?;
                } else {
                    let ch = next_ws::<true>(&mut parser)
                        .ok_or_else(|| json_parse_err("unexpected EOF inside JSON object"))?;
                    match ch {
                        b',' => {
                            if let Some(Frame::Object {
                                expect_key: ek,
                                need_comma: nc,
                            }) = stack.last_mut()
                            {
                                *ek = true;
                                *nc = true;
                            }
                        }
                        b'}' => {
                            stack.pop();
                            sink.end_object()?;
                        }
                        _ => return Err(json_parse_err("expected `,` or `}` in JSON object")),
                    }
                }
            }
            Frame::Array => {
                let ch = next_ws::<true>(&mut parser)
                    .ok_or_else(|| json_parse_err("unexpected EOF inside JSON array"))?;
                match ch {
                    b']' => {
                        stack.pop();
                        sink.end_array()?;
                    }
                    b',' => {
                        let val_ch = next_ws::<true>(&mut parser)
                            .ok_or_else(|| json_parse_err("unexpected EOF after `,`"))?;
                        if val_ch == b']' {
                            return Err(json_parse_err("trailing comma in JSON array"));
                        }
                        parse_value_start(
                            &mut parser,
                            input,
                            &mut str_buf,
                            val_ch,
                            &mut stack,
                            sink,
                        )?;
                    }
                    _ => {
                        return Err(json_parse_err("expected `,` or `]` in JSON array"));
                    }
                }
            }
        }
    }

    if next_ws::<true>(&mut parser).is_some() {
        return Err(json_parse_err("trailing characters after JSON value"));
    }

    Ok(())
}

fn parse_value_start<'de>(
    parser: &mut Parser<Read<'de>>,
    input: &'de [u8],
    str_buf: &mut Vec<u8>,
    ch: u8,
    stack: &mut Vec<Frame>,
    sink: &mut impl JsonEventSink,
) -> QuorixResult<()> {
    match ch {
        b'{' => {
            if stack.len() >= MAX_XCONTENT_DEPTH {
                return Err(json_parse_err(format!(
                    "JSON nesting depth exceeded maximum ({MAX_XCONTENT_DEPTH})"
                )));
            }
            sink.begin_object()?;
            stack.push(Frame::Object {
                expect_key: true,
                need_comma: false,
            });
            Ok(())
        }
        b'[' => {
            if stack.len() >= MAX_XCONTENT_DEPTH {
                return Err(json_parse_err(format!(
                    "JSON nesting depth exceeded maximum ({MAX_XCONTENT_DEPTH})"
                )));
            }
            sink.begin_array()?;
            if let Some(next) = next_ws::<true>(parser) {
                if next == b']' {
                    sink.end_array()?;
                    return Ok(());
                }
                stack.push(Frame::Array);
                return parse_value_start(parser, input, str_buf, next, stack, sink);
            }
            Err(json_parse_err("unexpected EOF inside JSON array"))
        }
        b'"' => with_parsed_str(parser, input, str_buf, |s| sink.scalar(JsonScalar::Str(s))),
        b't' => {
            expect_literal(parser, b"rue")?;
            sink.scalar(JsonScalar::Bool(true))
        }
        b'f' => {
            expect_literal(parser, b"alse")?;
            sink.scalar(JsonScalar::Bool(false))
        }
        b'n' => {
            expect_literal(parser, b"ull")?;
            sink.scalar(JsonScalar::Null)
        }
        b'-' | b'0'..=b'9' => {
            let start = parser.offset().saturating_sub(1);
            let neg = ch == b'-';
            let raw = parse_number_slice(parser, input, start, neg)?;
            sink.scalar(JsonScalar::Number(raw))
        }
        _ => Err(json_parse_err(format!(
            "unexpected byte 0x{ch:02x} in JSON"
        ))),
    }
}

fn with_parsed_str<'de, F>(
    parser: &mut Parser<Read<'de>>,
    input: &'de [u8],
    str_buf: &mut Vec<u8>,
    f: F,
) -> QuorixResult<()>
where
    F: FnOnce(&str) -> QuorixResult<()>,
{
    let s = parser
        .parse_str(str_buf)
        .map_err(|err| sonic_parsing_error(input, &err))?;
    match s {
        Reference::Borrowed(val) => f(val),
        Reference::Copied(val) => f(val),
    }
}

fn expect_literal(parser: &mut Parser<Read<'_>>, tail: &[u8]) -> QuorixResult<()> {
    for &expected in tail {
        match parser.read.next() {
            Some(b) if b == expected => {}
            _ => return Err(json_parse_err("invalid JSON literal")),
        }
    }
    Ok(())
}

fn parse_number_slice<'a>(
    parser: &mut Parser<Read<'a>>,
    input: &'a [u8],
    start: usize,
    neg: bool,
) -> QuorixResult<&'a str> {
    let mut i = start + 1;
    if neg {
        match input.get(i).copied() {
            Some(b'0'..=b'9') => {}
            _ => return Err(json_parse_err("invalid JSON number")),
        }
    }
    // Consume integer part
    let first_digit = if neg { input[i] } else { input[start] };
    if first_digit == b'0' {
        if neg {
            i += 1;
        }
        if matches!(input.get(i), Some(b'0'..=b'9')) {
            return Err(json_parse_err("leading zero in JSON number"));
        }
    } else {
        while matches!(input.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
    }
    // Fractional part
    if input.get(i) == Some(&b'.') {
        i += 1;
        let frac_start = i;
        while matches!(input.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        if i == frac_start {
            return Err(json_parse_err("invalid fractional part in JSON number"));
        }
    }
    // Exponent part
    if matches!(input.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(input.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_start = i;
        while matches!(input.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        if i == exp_start {
            return Err(json_parse_err("invalid exponent in JSON number"));
        }
    }
    let advance = i.saturating_sub(parser.offset());
    parser.read.eat(advance);
    std::str::from_utf8(&input[start..i]).map_err(|_| json_parse_err("invalid UTF-8 in number"))
}

fn json_parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}
