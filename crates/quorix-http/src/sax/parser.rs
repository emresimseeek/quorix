//! Streaming zero-DOM `sonic_rs::parser::Parser<Read<'de>>` SAX document parser.
//!
//! Performs whole-buffer UTF-8 validation once, zero-copy string borrowing when unescaped,
//! SIMD-validated lexical `RawNumber` capture without `f64` conversion, strict nesting
//! depth enforcement ([`MAX_JSON_DEPTH`]), and per-document last-key-wins deduplication.

use bumpalo::{Bump, collections::Vec as BumpVec};
use quorix_common::{QuorixError, QuorixResult};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use super::{
    MAX_JSON_DEPTH,
    dedup::{
        ArenaNumber, ArenaValue, DedupField, DedupObject, DocArenaPool, DocScratch, ParsedDocument,
    },
};

/// Parses a single UTF-8 JSON object document using streaming `sonic_rs::parser::Parser`
/// and per-document arena last-key-wins deduplication.
///
/// Rejects invalid UTF-8, malformed JSON, non-object roots, trailing non-whitespace bytes,
/// and container nesting exceeding [`MAX_JSON_DEPTH`] with [`QuorixError::Parsing`]
/// carrying strictly 1-based `line` and `col` positions.
pub fn parse_document_dedup<'a>(
    input: &'a [u8],
    pool: &'a mut DocArenaPool,
) -> QuorixResult<ParsedDocument<'a>> {
    let mut parser = Parser::new(Read::from(input));
    validate_whole_buffer_utf8(&parser, input)?;

    let doc_start = match next_ws::<true>(&mut parser) {
        Some(b'{') => parser.offset().saturating_sub(1),
        None => {
            return Err(parsing_error(
                input,
                parser.offset(),
                "unexpected EOF while expecting JSON object",
            ));
        }
        Some(_) => {
            let (line, col) = line_col_at(input, parser.offset().saturating_sub(1));
            return Err(QuorixError::Parsing {
                reason: "JSON document root must be an object".to_owned(),
                line: Some(line),
                col: Some(col),
                caused_by: None,
            });
        }
    };

    let mut scratch = pool.reset_and_begin();
    let root = parse_object_dedup_inner::<true, false>(&mut parser, input, 1, &mut scratch)?;
    let doc_end = parser.offset();

    if next_ws::<true>(&mut parser).is_some() {
        return Err(parsing_error(
            input,
            parser.offset().saturating_sub(1),
            "trailing characters after JSON document",
        ));
    }

    Ok(scratch.into_doc(root, &input[doc_start..doc_end], doc_start..doc_end))
}

/// Parses a JSON object document while rejecting duplicate object keys (`json_parse_exception`).
/// Used on search request bodies; `_bulk` documents continue using [`parse_document_dedup`].
pub fn parse_document_strict<'a>(
    input: &'a [u8],
    pool: &'a mut DocArenaPool,
) -> QuorixResult<ParsedDocument<'a>> {
    let mut parser = Parser::new(Read::from(input));
    validate_whole_buffer_utf8(&parser, input)?;

    let doc_start = match next_ws::<true>(&mut parser) {
        Some(b'{') => parser.offset().saturating_sub(1),
        None => {
            return Err(parsing_error(
                input,
                parser.offset(),
                "unexpected EOF while expecting JSON object",
            ));
        }
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "JSON document root must be an object".to_owned(),
                line: Some(1),
                col: Some(parser.offset() as u32),
                caused_by: None,
            });
        }
    };

    let mut scratch = pool.reset_and_begin();
    let root = parse_object_dedup_inner::<true, true>(&mut parser, input, 1, &mut scratch)?;
    let doc_end = parser.offset();

    if next_ws::<true>(&mut parser).is_some() {
        return Err(parsing_error(
            input,
            parser.offset().saturating_sub(1),
            "trailing characters after JSON document",
        ));
    }

    Ok(scratch.into_doc(root, &input[doc_start..doc_end], doc_start..doc_end))
}

/// Internal marker prefix on JSON SAX parse errors mapped to OpenSearch
/// `x_content_parse_exception` at the HTTP error-envelope boundary.
pub const XCONTENT_PARSE_PREFIX: &str = "__x_content_parse: ";

/// Computes strictly 1-based `(line, col)` for byte `offset` inside `input`.
#[inline]
pub(crate) fn line_col_at(input: &[u8], offset: usize) -> (u32, u32) {
    let end = offset.min(input.len());
    let mut line = 1u32;
    let mut col = 1u32;
    for &b in &input[..end] {
        if b == b'\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    (line, col)
}

#[cold]
#[inline(never)]
pub(crate) fn parsing_error(input: &[u8], offset: usize, reason: impl Into<String>) -> QuorixError {
    let (line, col) = line_col_at(input, offset);
    QuorixError::Parsing {
        reason: format!("{XCONTENT_PARSE_PREFIX}{}", reason.into()),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

#[cold]
#[inline(never)]
pub(crate) fn sonic_parsing_error(input: &[u8], err: &sonic_rs::Error) -> QuorixError {
    let (line, col) = line_col_at(input, err.offset());
    QuorixError::Parsing {
        reason: format!("{XCONTENT_PARSE_PREFIX}{err}"),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

#[inline]
pub(crate) fn validate_whole_buffer_utf8(
    parser: &Parser<Read<'_>>,
    payload: &[u8],
) -> QuorixResult<()> {
    if let Err(err) = parser.read.check_utf8_final() {
        let invalid_pos = parser.read.next_invalid_utf8().min(payload.len());
        return Err(parsing_error(
            payload,
            invalid_pos,
            format!("invalid UTF-8: {err}"),
        ));
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn is_ws<const ALLOW_NEWLINES: bool>(b: u8) -> bool {
    if ALLOW_NEWLINES {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    } else {
        b == b' ' || b == b'\t'
    }
}

#[inline(always)]
pub(crate) fn skip_hspace(read: &mut Read<'_>) {
    while let Some(b) = read.peek() {
        if b == b' ' || b == b'\t' {
            read.eat(1);
        } else {
            break;
        }
    }
}

#[inline(always)]
pub(crate) fn next_ws<const ALLOW_NEWLINES: bool>(parser: &mut Parser<Read<'_>>) -> Option<u8> {
    if ALLOW_NEWLINES {
        parser.skip_space()
    } else {
        loop {
            let b = parser.read.next()?;
            if b != b' ' && b != b'\t' {
                return Some(b);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn consume_colon<const ALLOW_NEWLINES: bool>(
    parser: &mut Parser<Read<'_>>,
    payload: &[u8],
) -> QuorixResult<()> {
    match next_ws::<ALLOW_NEWLINES>(parser) {
        Some(b':') => Ok(()),
        Some(_) => Err(parsing_error(
            payload,
            parser.offset().saturating_sub(1),
            "expected `:` after object key",
        )),
        None => Err(parsing_error(
            payload,
            parser.offset(),
            "unexpected EOF while expecting `:`",
        )),
    }
}

#[inline]
fn check_depth(depth: usize, parser: &Parser<Read<'_>>, payload: &[u8]) -> QuorixResult<()> {
    if depth > MAX_JSON_DEPTH {
        Err(parsing_error(
            payload,
            parser.offset().saturating_sub(1),
            format!("JSON nesting depth exceeded maximum ({MAX_JSON_DEPTH})"),
        ))
    } else {
        Ok(())
    }
}

#[inline]
fn parse_str_arena<'de, 'arena>(
    parser: &mut Parser<Read<'de>>,
    str_buf: &mut Vec<u8>,
    arena: &'arena Bump,
    payload: &'de [u8],
) -> QuorixResult<&'arena str>
where
    'de: 'arena,
{
    match parser
        .parse_str(str_buf)
        .map_err(|err| sonic_parsing_error(payload, &err))?
    {
        Reference::Borrowed(s) => Ok(s),
        Reference::Copied(s) => Ok(arena.alloc_str(s)),
    }
}

enum OpenContainer<'arena> {
    Object {
        depth: usize,
        fields: BumpVec<'arena, DedupField<'arena>>,
        pending_key: &'arena str,
    },
    Array {
        items: BumpVec<'arena, ArenaValue<'arena>>,
    },
}

enum NextStep<'arena> {
    StartObject,
    StartArray,
    ParseValue(Option<u8>),
    CompleteValue(ArenaValue<'arena>),
}

#[inline(always)]
fn read_object_val_ch<const ALLOW_NEWLINES: bool>(
    parser: &mut Parser<Read<'_>>,
    payload: &[u8],
) -> QuorixResult<Option<u8>> {
    let pair = parser.read.peek_u16();
    if (pair & 0xFF) == u16::from(b':') {
        let next_b = (pair >> 8) as u8;
        if !is_ws::<ALLOW_NEWLINES>(next_b) && parser.read.remain() >= 2 {
            parser.read.eat(2);
            return Ok(Some(next_b));
        }
        parser.read.eat(1);
        return Ok(next_ws::<ALLOW_NEWLINES>(parser));
    }
    consume_colon::<ALLOW_NEWLINES>(parser, payload)?;
    Ok(next_ws::<ALLOW_NEWLINES>(parser))
}

/// Iteratively parses a JSON object (starting immediately after its opening `{`)
/// using an explicit arena-backed container stack so Rust stack usage is O(1)
/// regardless of nesting depth (up to [`MAX_JSON_DEPTH`]).
pub(crate) fn parse_object_dedup<'de, 'arena, const ALLOW_NEWLINES: bool>(
    parser: &mut Parser<Read<'de>>,
    payload: &'de [u8],
    initial_depth: usize,
    scratch: &mut DocScratch<'arena>,
) -> QuorixResult<DedupObject<'arena>>
where
    'de: 'arena,
{
    parse_object_dedup_inner::<ALLOW_NEWLINES, false>(parser, payload, initial_depth, scratch)
}

fn parse_object_dedup_inner<'de, 'arena, const ALLOW_NEWLINES: bool, const REJECT_DUPES: bool>(
    parser: &mut Parser<Read<'de>>,
    payload: &'de [u8],
    _initial_depth: usize,
    scratch: &mut DocScratch<'arena>,
) -> QuorixResult<DedupObject<'arena>>
where
    'de: 'arena,
{
    let mut stack: BumpVec<'arena, OpenContainer<'arena>> =
        BumpVec::with_capacity_in(8, scratch.arena);
    let mut step = NextStep::StartObject;

    loop {
        match step {
            NextStep::StartObject => {
                let depth = stack.len() + 1;
                check_depth(depth, parser, payload)?;
                let initial_cap = if depth == 1 { 16 } else { 8 };
                let fields: BumpVec<'arena, DedupField<'arena>> =
                    BumpVec::with_capacity_in(initial_cap, scratch.arena);

                match next_ws::<ALLOW_NEWLINES>(parser) {
                    Some(b'}') => {
                        step = NextStep::CompleteValue(ArenaValue::Object(DedupObject { fields }));
                    }
                    Some(b'"') => {
                        let key = parse_str_arena(parser, scratch.str_buf, scratch.arena, payload)?;
                        let val_ch = read_object_val_ch::<ALLOW_NEWLINES>(parser, payload)?;
                        stack.push(OpenContainer::Object {
                            depth,
                            fields,
                            pending_key: key,
                        });
                        step = NextStep::ParseValue(val_ch);
                    }
                    Some(_) => {
                        return Err(if REJECT_DUPES {
                            let (line, col) =
                                line_col_at(payload, parser.offset().saturating_sub(1));
                            QuorixError::Parsing {
                                reason: "__json_parse: expected object key or `}`".to_owned(),
                                line: Some(line),
                                col: Some(col),
                                caused_by: None,
                            }
                        } else {
                            parsing_error(
                                payload,
                                parser.offset().saturating_sub(1),
                                "expected object key or `}`",
                            )
                        });
                    }
                    None => {
                        return Err(if REJECT_DUPES {
                            let (line, col) = line_col_at(payload, parser.offset());
                            QuorixError::Parsing {
                                reason:
                                    "__unexpected_eof: unexpected EOF while expecting object key or `}`"
                                        .to_owned(),
                                line: Some(line),
                                col: Some(col),
                                caused_by: None,
                            }
                        } else {
                            parsing_error(
                                payload,
                                parser.offset(),
                                "unexpected EOF while expecting object key or `}`",
                            )
                        });
                    }
                }
            }
            NextStep::StartArray => {
                let depth = stack.len() + 1;
                check_depth(depth, parser, payload)?;
                let items = BumpVec::with_capacity_in(4, scratch.arena);

                match next_ws::<ALLOW_NEWLINES>(parser) {
                    Some(b']') => {
                        step = NextStep::CompleteValue(ArenaValue::Array(items));
                    }
                    val_ch => {
                        stack.push(OpenContainer::Array { items });
                        step = NextStep::ParseValue(val_ch);
                    }
                }
            }
            NextStep::ParseValue(ch) => {
                step = match ch {
                    Some(b'"') => {
                        let s = parse_str_arena(parser, scratch.str_buf, scratch.arena, payload)?;
                        NextStep::CompleteValue(ArenaValue::Str(s))
                    }
                    Some(c @ b'-' | c @ b'0'..=b'9') => {
                        let raw = parser
                            .skip_number(c)
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        NextStep::CompleteValue(ArenaValue::Number(ArenaNumber::new(raw)))
                    }
                    Some(b't') => {
                        parser
                            .parse_literal("rue")
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        NextStep::CompleteValue(ArenaValue::Bool(true))
                    }
                    Some(b'f') => {
                        parser
                            .parse_literal("alse")
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        NextStep::CompleteValue(ArenaValue::Bool(false))
                    }
                    Some(b'n') => {
                        parser
                            .parse_literal("ull")
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        NextStep::CompleteValue(ArenaValue::Null)
                    }
                    Some(b'{') => NextStep::StartObject,
                    Some(b'[') => NextStep::StartArray,
                    Some(_) => {
                        return Err(parsing_error(
                            payload,
                            parser.offset().saturating_sub(1),
                            "invalid JSON value",
                        ));
                    }
                    None => {
                        return Err(if REJECT_DUPES {
                            let (line, col) = line_col_at(payload, parser.offset());
                            QuorixError::Parsing {
                                reason: "__unexpected_eof: unexpected EOF while parsing JSON value"
                                    .to_owned(),
                                line: Some(line),
                                col: Some(col),
                                caused_by: None,
                            }
                        } else {
                            parsing_error(
                                payload,
                                parser.offset(),
                                "unexpected EOF while parsing JSON value",
                            )
                        });
                    }
                };
            }
            NextStep::CompleteValue(mut val) => loop {
                let Some(top) = stack.last_mut() else {
                    match val {
                        ArenaValue::Object(root) => return Ok(root),
                        _ => unreachable!("root container is always an object"),
                    }
                };

                enum ContainerAction {
                    CloseObject(usize),
                    CloseArray,
                    ParseNext(Option<u8>),
                }

                let action = match top {
                    OpenContainer::Object {
                        depth,
                        fields,
                        pending_key,
                    } => {
                        let d = *depth;
                        let key = *pending_key;
                        let was_dupe = scratch.upsert_field(d, fields, key, val);
                        if REJECT_DUPES && was_dupe {
                            let (line, col) = line_col_at(payload, parser.offset());
                            return Err(QuorixError::Parsing {
                                reason: format!("__json_parse: Duplicate field '{key}'"),
                                line: Some(line),
                                col: Some(col),
                                caused_by: None,
                            });
                        }

                        let sep = parser.read.peek_u16();
                        if sep == u16::from_le_bytes(*b",\"") && parser.read.remain() >= 2 {
                            parser.read.eat(2);
                            let next_key =
                                parse_str_arena(parser, scratch.str_buf, scratch.arena, payload)?;
                            *pending_key = next_key;
                            let val_ch = read_object_val_ch::<ALLOW_NEWLINES>(parser, payload)?;
                            ContainerAction::ParseNext(val_ch)
                        } else if (sep & 0xFF) == u16::from(b'}') && parser.read.remain() >= 1 {
                            parser.read.eat(1);
                            ContainerAction::CloseObject(d)
                        } else {
                            match next_ws::<ALLOW_NEWLINES>(parser) {
                                Some(b'}') => ContainerAction::CloseObject(d),
                                Some(b',') => match next_ws::<ALLOW_NEWLINES>(parser) {
                                    Some(b'"') => {
                                        let next_key = parse_str_arena(
                                            parser,
                                            scratch.str_buf,
                                            scratch.arena,
                                            payload,
                                        )?;
                                        *pending_key = next_key;
                                        let val_ch =
                                            read_object_val_ch::<ALLOW_NEWLINES>(parser, payload)?;
                                        ContainerAction::ParseNext(val_ch)
                                    }
                                    Some(_) => {
                                        return Err(parsing_error(
                                            payload,
                                            parser.offset().saturating_sub(1),
                                            "expected object key after `,`",
                                        ));
                                    }
                                    None => {
                                        return Err(parsing_error(
                                            payload,
                                            parser.offset(),
                                            "unexpected EOF after `,` in JSON object",
                                        ));
                                    }
                                },
                                Some(_) => {
                                    return Err(parsing_error(
                                        payload,
                                        parser.offset().saturating_sub(1),
                                        "expected `,` or `}` in JSON object",
                                    ));
                                }
                                None => {
                                    return Err(parsing_error(
                                        payload,
                                        parser.offset(),
                                        "unexpected EOF while expecting `,` or `}` in JSON object",
                                    ));
                                }
                            }
                        }
                    }
                    OpenContainer::Array { items } => {
                        items.push(val);

                        let sep = parser.read.peek_u16();
                        if (sep & 0xFF) == u16::from(b',') && parser.read.remain() >= 2 {
                            let next_b = (sep >> 8) as u8;
                            if !is_ws::<ALLOW_NEWLINES>(next_b) {
                                parser.read.eat(2);
                                ContainerAction::ParseNext(Some(next_b))
                            } else {
                                parser.read.eat(1);
                                ContainerAction::ParseNext(next_ws::<ALLOW_NEWLINES>(parser))
                            }
                        } else if (sep & 0xFF) == u16::from(b']') && parser.read.remain() >= 1 {
                            parser.read.eat(1);
                            ContainerAction::CloseArray
                        } else {
                            match next_ws::<ALLOW_NEWLINES>(parser) {
                                Some(b']') => ContainerAction::CloseArray,
                                Some(b',') => {
                                    ContainerAction::ParseNext(next_ws::<ALLOW_NEWLINES>(parser))
                                }
                                Some(_) => {
                                    return Err(parsing_error(
                                        payload,
                                        parser.offset().saturating_sub(1),
                                        "expected `,` or `]` in JSON array",
                                    ));
                                }
                                None => {
                                    return Err(parsing_error(
                                        payload,
                                        parser.offset(),
                                        "unexpected EOF while expecting `,` or `]` in JSON array",
                                    ));
                                }
                            }
                        }
                    }
                };

                match action {
                    ContainerAction::ParseNext(next_ch) => {
                        step = NextStep::ParseValue(next_ch);
                        break;
                    }
                    ContainerAction::CloseObject(d) => {
                        scratch.finish_object(d);
                        let Some(OpenContainer::Object { fields, .. }) = stack.pop() else {
                            unreachable!("top container was object");
                        };
                        val = ArenaValue::Object(DedupObject { fields });
                    }
                    ContainerAction::CloseArray => {
                        let Some(OpenContainer::Array { items }) = stack.pop() else {
                            unreachable!("top container was array");
                        };
                        val = ArenaValue::Array(items);
                    }
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sax::{SOURCE_CODEC_RAW_UTF8, SourceCodecPath};

    #[test]
    fn line_col_is_strictly_one_based() {
        let src = b"{\n  \"a\": 1,\n  \"b\": true\n}";
        assert_eq!(line_col_at(src, 0), (1, 1));
        assert_eq!(line_col_at(src, 1), (1, 2));
        assert_eq!(line_col_at(src, 2), (2, 1));
        assert_eq!(line_col_at(src, 4), (2, 3));
        assert_eq!(line_col_at(src, src.len()), (4, 2));
    }

    #[test]
    fn multiline_document_clean_and_error_positions() {
        let input = b"  {\n  \"msg\": \"hello\",\n  \"count\": 42\n}  \n";
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(input, &mut pool).expect("valid multiline JSON");
        assert_eq!(doc.source_range, 2..37);
        assert_eq!(
            doc.codec_path,
            SourceCodecPath::RawUtf8ZeroReencode {
                codec: SOURCE_CODEC_RAW_UTF8,
                bytes: &input[2..37],
            }
        );
        assert_eq!(
            doc.root.get("msg").and_then(ArenaValue::as_str),
            Some("hello")
        );
        assert_eq!(
            doc.root
                .get("count")
                .and_then(ArenaValue::as_number)
                .and_then(|n| n.as_u64()),
            Some(42)
        );
        drop(doc);

        let trailing = b"{\n  \"a\": 1\n} garbage";
        let err = parse_document_dedup(trailing, &mut pool).unwrap_err();
        assert_eq!(err.status_code(), 400);
        match err {
            QuorixError::Parsing { line, col, .. } => {
                assert_eq!(line, Some(3));
                assert_eq!(col, Some(3));
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }

        let bad_utf8 = b"{\"a\": \"\xff\"}";
        let err = parse_document_dedup(bad_utf8, &mut pool).unwrap_err();
        match err {
            QuorixError::Parsing { line, col, .. } => {
                assert_eq!(line, Some(1));
                assert_eq!(col, Some(8));
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }

        let non_object = b"  [1, 2, 3]";
        let err = parse_document_dedup(non_object, &mut pool).unwrap_err();
        match err {
            QuorixError::Parsing { line, col, .. } => {
                assert_eq!(line, Some(1));
                assert_eq!(col, Some(3));
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }
    }

    #[test]
    fn depth_limit_allows_128_and_rejects_129() {
        let mut pool = DocArenaPool::new();

        let make_nested = |depth: usize| {
            let mut s = String::new();
            for _ in 0..depth {
                s.push_str("{\"a\":");
            }
            s.push('1');
            for _ in 0..depth {
                s.push('}');
            }
            s
        };

        let exact = make_nested(MAX_JSON_DEPTH);
        assert!(parse_document_dedup(exact.as_bytes(), &mut pool).is_ok());

        let too_deep = make_nested(MAX_JSON_DEPTH + 1);
        let err = parse_document_dedup(too_deep.as_bytes(), &mut pool).unwrap_err();
        match err {
            QuorixError::Parsing {
                reason, line, col, ..
            } => {
                assert!(reason.contains("128"), "unexpected reason: {reason}");
                assert_eq!(line, Some(1));
                assert!(col.unwrap_or(0) >= 1);
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }
    }

    #[test]
    fn parse_document_strict_rejects_duplicate_after_threshold() {
        let mut pool = DocArenaPool::new();
        let mut body = String::from("{");
        for i in 0..24 {
            if i > 0 {
                body.push(',');
            }
            body.push_str(&format!("\"k{i}\":{i}"));
        }
        body.push_str(",\"k0\":999}");
        let err = parse_document_strict(body.as_bytes(), &mut pool).unwrap_err();
        match err {
            QuorixError::Parsing { reason, .. } => {
                assert!(
                    reason.contains("Duplicate field 'k0'"),
                    "unexpected reason: {reason}"
                );
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }
    }
}
