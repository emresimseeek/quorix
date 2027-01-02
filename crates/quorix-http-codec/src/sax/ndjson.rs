//! Streaming NDJSON `_bulk` parser built on `sonic_rs::parser::Parser<Read<'de>>`.
//!
//! Enforces strict single-line framing (rejecting embedded newlines inside action or document
//! objects, bare CR, trailing garbage, invalid UTF-8, non-object documents, and nesting depth
//! beyond [`super::MAX_JSON_DEPTH`]) while reusing a single [`DocArenaPool`] across documents.

use std::borrow::Cow;
use std::fmt;

use quorix_common::{QuorixError, QuorixResult};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use super::{
    dedup::{DocArenaPool, ParsedDocument},
    parser::{
        consume_colon, next_ws, parse_object_dedup, parsing_error, skip_hspace,
        sonic_parsing_error, validate_whole_buffer_utf8,
    },
};

/// OpenSearch `_bulk` operation kind parsed from an action metadata line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkOp {
    /// `{"index": {...}}` — followed by a source document line.
    Index,
    /// `{"create": {...}}` — followed by a source document line.
    Create,
    /// `{"update": {...}}` — followed by an update payload line.
    Update,
    /// `{"delete": {...}}` — no following source document line.
    Delete,
}

impl BulkOp {
    /// Returns `true` if this operation must be followed by a source/payload JSON object line.
    #[inline]
    #[must_use]
    pub const fn requires_source_line(self) -> bool {
        matches!(self, Self::Index | Self::Create | Self::Update)
    }

    /// Returns the canonical OpenSearch action key name.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Index => "index",
            Self::Create => "create",
            Self::Update => "update",
            Self::Delete => "delete",
        }
    }
}

impl fmt::Display for BulkOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parsed metadata from a single OpenSearch `_bulk` NDJSON action line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkActionMeta<'a> {
    /// Operation kind.
    pub op: BulkOp,
    /// Optional target `_index`.
    pub index: Option<Cow<'a, str>>,
    /// Optional document `_id`.
    pub id: Option<Cow<'a, str>>,
    /// Optional routing key (`routing` or `_routing`).
    pub routing: Option<Cow<'a, str>>,
    /// 1-based NDJSON line number of this action line.
    pub line: u32,
    /// Optional `if_seq_no` optimistic concurrency precondition.
    pub if_seq_no: Option<i64>,
    /// Optional `if_primary_term` optimistic concurrency precondition.
    pub if_primary_term: Option<u64>,
    /// Optional explicit document `version`.
    pub version: Option<u64>,
    /// Negative `version` parsed from metadata so validation rejects it with the exact value.
    pub version_negative: Option<i64>,
    /// Optional `version_type` (`internal`, `external`, `external_gte`).
    pub version_type: Option<Cow<'a, str>>,
    /// Optional `retry_on_conflict` count (`update` actions).
    pub retry_on_conflict: Option<u32>,
    /// Optional ingest `pipeline` name override (`_bulk` action metadata).
    pub pipeline: Option<Cow<'a, str>>,
    /// Optional per-item `require_alias` flag.
    pub require_alias: Option<bool>,
    /// An `index` action with `op_type` `create`.
    pub op_type_create: bool,
    /// Raw JSON of the `_source` filter of an `update` action.
    pub source: Option<Cow<'a, str>>,
}

/// Aggregate counters collected while streaming an NDJSON `_bulk` payload.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BulkStreamStats {
    /// Total input bytes provided to the stream parser.
    pub bytes_scanned: u64,
    /// Total action metadata lines parsed.
    pub actions_total: u64,
    /// Total source document lines parsed (`index` / `create` / `update`).
    pub docs_total: u64,
    /// Total `delete` actions parsed.
    pub deletes_total: u64,
    /// Total raw field occurrences visited across all source documents.
    pub fields_visited: u64,
    /// Total surviving fields after per-document last-key-wins deduplication.
    pub dedup_fields_total: u64,
    /// Documents eligible for `0x01` raw UTF-8 zero-reencode `_source` storage.
    pub docs_raw_source_eligible: u64,
    /// Documents containing at least one overwritten duplicate key.
    pub docs_with_duplicates: u64,
    /// Total duplicate key overwrites performed across all source documents.
    pub duplicate_key_overrides: u64,
}

/// Streams an NDJSON `_bulk` payload in a single pass using `sonic_rs::parser::Parser`,
/// performing per-document `bumpalo` arena last-key-wins deduplication and invoking
/// `on_item` for each parsed action (with `Some(&doc)` for `index`/`create`/`update`
/// and `None` for `delete`).
pub fn parse_bulk_ndjson_stream<'de, F>(
    input: &'de [u8],
    pool: &mut DocArenaPool,
    mut on_item: F,
) -> QuorixResult<BulkStreamStats>
where
    F: for<'a> FnMut(&BulkActionMeta<'de>, Option<&ParsedDocument<'a>>) -> QuorixResult<()>,
{
    let mut stats = BulkStreamStats {
        bytes_scanned: input.len() as u64,
        ..BulkStreamStats::default()
    };
    if !input.is_empty() && !input.ends_with(b"\n") {
        return Err(quorix_common::QuorixError::IllegalArgument {
            reason: "The bulk request must be terminated by a newline [\\n]".to_owned(),
        });
    }
    let payload = strip_single_trailing_eol(input);
    if payload.is_empty() {
        return Ok(stats);
    }

    let mut parser = Parser::new(Read::from(payload));
    validate_whole_buffer_utf8(&parser, payload)?;

    let mut action_strbuf = Vec::with_capacity(128);
    let mut current_line: u32 = 1;

    while parser.read.remain() > 0 {
        let action =
            parse_action_with_parser(&mut parser, &mut action_strbuf, payload, current_line)?;
        let has_next_line = consume_ndjson_eol(&mut parser, payload)?;
        if has_next_line {
            current_line = current_line.saturating_add(1);
        }
        stats.actions_total += 1;

        if !action.op.requires_source_line() {
            stats.deletes_total += 1;
            on_item(&action, None)?;
            continue;
        }

        if !has_next_line || parser.read.remain() == 0 {
            return Err(quorix_common::QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: no requests added;".to_owned(),
            });
        }

        stats.docs_total += 1;
        match next_ws::<false>(&mut parser) {
            Some(b'{') => {
                let doc_start = parser.offset().saturating_sub(1);
                let mut scratch = pool.reset_and_begin();
                let root = parse_object_dedup::<false>(&mut parser, payload, 1, &mut scratch)?;
                let doc_end = parser.offset();
                stats.fields_visited += scratch.raw_fields;
                stats.dedup_fields_total += scratch.dedup_fields;
                if scratch.duplicate_overrides == 0 {
                    stats.docs_raw_source_eligible += 1;
                } else {
                    stats.docs_with_duplicates += 1;
                    stats.duplicate_key_overrides += u64::from(scratch.duplicate_overrides);
                }
                let doc = scratch.into_doc(root, &payload[doc_start..doc_end], doc_start..doc_end);
                if consume_ndjson_eol(&mut parser, payload)? {
                    current_line = current_line.saturating_add(1);
                }
                on_item(&action, Some(&doc))?;
            }
            Some(b'\n' | b'\r') | None => {
                return Err(parsing_error(
                    payload,
                    parser.offset().saturating_sub(1),
                    "empty document line in NDJSON _bulk stream",
                ));
            }
            Some(_) => {
                return Err(parsing_error(
                    payload,
                    parser.offset().saturating_sub(1),
                    "bulk source document must be a JSON object",
                ));
            }
        }
    }

    Ok(stats)
}

/// Like [`parse_bulk_ndjson_stream`], except malformed JSON on a document body line (following
/// a valid action line) is reported per-item via `on_item_error` instead of aborting the stream.
/// Matches OpenSearch 3.10.1 `_bulk` HTTP 200 partial-error behavior (`errors: true`, item status 400).
pub fn parse_bulk_ndjson_stream_with_item_errors<'de, F, E>(
    input: &'de [u8],
    pool: &mut DocArenaPool,
    mut on_item: F,
    mut on_item_error: E,
) -> QuorixResult<BulkStreamStats>
where
    F: for<'a> FnMut(&BulkActionMeta<'de>, Option<&ParsedDocument<'a>>) -> QuorixResult<()>,
    E: FnMut(&BulkActionMeta<'de>, QuorixError) -> QuorixResult<()>,
{
    let mut stats = BulkStreamStats {
        bytes_scanned: input.len() as u64,
        ..BulkStreamStats::default()
    };
    if !input.is_empty() && !input.ends_with(b"\n") {
        return Err(quorix_common::QuorixError::IllegalArgument {
            reason: "The bulk request must be terminated by a newline [\\n]".to_owned(),
        });
    }
    let payload = strip_single_trailing_eol(input);
    if payload.is_empty() {
        return Ok(stats);
    }

    let mut rem = payload;
    let mut parser = Parser::new(Read::from(rem));
    validate_whole_buffer_utf8(&parser, rem)?;

    let mut action_strbuf = Vec::with_capacity(128);
    let mut current_line: u32 = 1;

    while parser.read.remain() > 0 {
        let action = parse_action_with_parser(&mut parser, &mut action_strbuf, rem, current_line)?;
        let has_next_line = consume_ndjson_eol(&mut parser, rem)?;
        if has_next_line {
            current_line = current_line.saturating_add(1);
        }
        stats.actions_total += 1;

        if !action.op.requires_source_line() {
            stats.deletes_total += 1;
            on_item(&action, None)?;
            continue;
        }

        if !has_next_line || parser.read.remain() == 0 {
            return Err(quorix_common::QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: no requests added;".to_owned(),
            });
        }

        stats.docs_total += 1;
        let line_start = parser.offset();

        match next_ws::<false>(&mut parser) {
            Some(b'{') => {
                let doc_start = parser.offset().saturating_sub(1);
                let mut scratch = pool.reset_and_begin();
                match parse_object_dedup::<false>(&mut parser, rem, 1, &mut scratch) {
                    Ok(root) => {
                        let doc_end = parser.offset();
                        stats.fields_visited += scratch.raw_fields;
                        stats.dedup_fields_total += scratch.dedup_fields;
                        if scratch.duplicate_overrides == 0 {
                            stats.docs_raw_source_eligible += 1;
                        } else {
                            stats.docs_with_duplicates += 1;
                            stats.duplicate_key_overrides += u64::from(scratch.duplicate_overrides);
                        }
                        let base = payload.len() - rem.len();
                        let doc = scratch.into_doc(
                            root,
                            &rem[doc_start..doc_end],
                            (base + doc_start)..(base + doc_end),
                        );
                        if consume_ndjson_eol(&mut parser, rem)? {
                            current_line = current_line.saturating_add(1);
                        }
                        on_item(&action, Some(&doc))?;
                    }
                    Err(err) => {
                        let line_rel_end = rem[line_start..]
                            .iter()
                            .position(|&b| b == b'\n')
                            .unwrap_or(rem.len() - line_start);
                        let line_end = line_start + line_rel_end;
                        let next_pos = if line_end < rem.len() {
                            current_line = current_line.saturating_add(1);
                            line_end + 1
                        } else {
                            rem.len()
                        };
                        rem = &rem[next_pos..];
                        parser = Parser::new(Read::from(rem));
                        on_item_error(&action, err)?;
                    }
                }
            }
            Some(b'\n' | b'\r') | None => {
                return Err(parsing_error(
                    rem,
                    parser.offset().saturating_sub(1),
                    "empty document line in NDJSON _bulk stream",
                ));
            }
            Some(_) => {
                let err = parsing_error(
                    rem,
                    parser.offset().saturating_sub(1),
                    "bulk source document must be a JSON object",
                );
                let line_rel_end = rem[line_start..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .unwrap_or(rem.len() - line_start);
                let line_end = line_start + line_rel_end;
                let next_pos = if line_end < rem.len() {
                    current_line = current_line.saturating_add(1);
                    line_end + 1
                } else {
                    rem.len()
                };
                rem = &rem[next_pos..];
                parser = Parser::new(Read::from(rem));
                on_item_error(&action, err)?;
            }
        }
    }

    Ok(stats)
}

/// Frames an already-UTF-8-validated NDJSON `_bulk` payload by parsing action lines and
/// returning the raw byte range of each document line without parsing document bodies twice.
///
/// Document-line JSON syntax validation and last-key-wins deduplication are deferred to the
/// caller's single SAX pass (or sequential fallback for update/pipeline/duplicate-key items).
pub fn parse_bulk_ndjson_framed<'de, F>(input_str: &'de str, mut on_item: F) -> QuorixResult<()>
where
    F: FnMut(&BulkActionMeta<'de>, Option<std::ops::Range<usize>>) -> QuorixResult<()>,
{
    let input = input_str.as_bytes();
    if !input.is_empty() && !input.ends_with(b"\n") {
        return Err(quorix_common::QuorixError::IllegalArgument {
            reason: "The bulk request must be terminated by a newline [\\n]".to_owned(),
        });
    }
    let payload_str = input_str
        .strip_suffix('\n')
        .map_or(input_str, |s| s.strip_suffix('\r').unwrap_or(s));
    let payload = payload_str.as_bytes();
    if payload.is_empty() {
        return Ok(());
    }

    // `payload_str` is already UTF-8 validated, so `Read::from(&str)` skips redundant simdutf8
    // scans; advancing `set_index` keeps framing O(n) across the request.
    let mut parser = Parser::new(Read::from(payload_str));
    let mut action_strbuf = Vec::with_capacity(128);
    let mut current_line: u32 = 1;

    while parser.read.remain() > 0 {
        let action =
            parse_action_with_parser(&mut parser, &mut action_strbuf, payload, current_line)?;
        let has_next_line = consume_ndjson_eol(&mut parser, payload)?;
        if has_next_line {
            current_line = current_line.saturating_add(1);
        }

        if !action.op.requires_source_line() {
            on_item(&action, None)?;
            continue;
        }

        if !has_next_line || parser.read.remain() == 0 {
            return Err(quorix_common::QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: no requests added;".to_owned(),
            });
        }

        let line_start = parser.offset();
        let tail = &payload[line_start..];
        let eol_rel = tail.iter().position(|&b| matches!(b, b'\n' | b'\r'));
        let (doc_rel_end, next_pos) = match eol_rel {
            Some(rel) if tail[rel] == b'\r' => {
                if tail.get(rel + 1) != Some(&b'\n') {
                    return Err(parsing_error(
                        payload,
                        line_start + rel,
                        "bare CR without LF on NDJSON line",
                    ));
                }
                current_line = current_line.saturating_add(1);
                (rel, line_start + rel + 2)
            }
            Some(rel) => {
                current_line = current_line.saturating_add(1);
                (rel, line_start + rel + 1)
            }
            None => (tail.len(), payload.len()),
        };

        let mut doc_start = line_start;
        let mut doc_end = line_start + doc_rel_end;
        while doc_start < doc_end && matches!(payload[doc_start], b' ' | b'\t') {
            doc_start += 1;
        }
        while doc_end > doc_start && matches!(payload[doc_end - 1], b' ' | b'\t') {
            doc_end -= 1;
        }
        if doc_start == doc_end {
            return Err(parsing_error(
                payload,
                doc_start,
                "empty document line in NDJSON _bulk stream",
            ));
        }

        on_item(&action, Some(doc_start..doc_end))?;
        parser.read.set_index(next_pos);
    }

    Ok(())
}

#[inline]
fn strip_single_trailing_eol(input: &[u8]) -> &[u8] {
    if let Some(without_lf) = input.strip_suffix(b"\n") {
        without_lf.strip_suffix(b"\r").unwrap_or(without_lf)
    } else {
        input
    }
}

#[inline(always)]
fn consume_ndjson_eol(parser: &mut Parser<Read<'_>>, payload: &[u8]) -> QuorixResult<bool> {
    skip_hspace(&mut parser.read);
    match parser.read.next() {
        Some(b'\n') => Ok(true),
        Some(b'\r') => {
            if parser.read.next() == Some(b'\n') {
                Ok(true)
            } else {
                Err(parsing_error(
                    payload,
                    parser.offset().saturating_sub(1),
                    "bare CR without LF on NDJSON line",
                ))
            }
        }
        None => Ok(false),
        Some(_) => Err(parsing_error(
            payload,
            parser.offset().saturating_sub(1),
            "trailing characters after JSON object on NDJSON line",
        )),
    }
}

/// Trims surrounding ASCII whitespace and one pair of JSON double quotes from a raw scalar slice.
#[inline]
fn trim_json_scalar(raw: &[u8]) -> &str {
    let text = std::str::from_utf8(raw).unwrap_or("").trim();
    text.strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .unwrap_or(text)
}

#[inline]
fn parse_str_cow<'de>(
    parser: &mut Parser<Read<'de>>,
    strbuf: &mut Vec<u8>,
    payload: &'de [u8],
) -> QuorixResult<Cow<'de, str>> {
    match parser
        .parse_str(strbuf)
        .map_err(|err| sonic_parsing_error(payload, &err))?
    {
        Reference::Borrowed(s) => Ok(Cow::Borrowed(s)),
        Reference::Copied(s) => Ok(Cow::Owned(s.to_owned())),
    }
}

fn parse_action_with_parser<'de>(
    parser: &mut Parser<Read<'de>>,
    strbuf: &mut Vec<u8>,
    payload: &'de [u8],
    action_line: u32,
) -> QuorixResult<BulkActionMeta<'de>> {
    match next_ws::<false>(parser) {
        Some(b'{') => {}
        Some(_) => {
            return Err(parsing_error(
                payload,
                parser.offset().saturating_sub(1),
                "bulk action line must be a JSON object",
            ));
        }
        None => {
            return Err(parsing_error(
                payload,
                parser.offset(),
                "unexpected EOF on bulk action line",
            ));
        }
    }

    match next_ws::<false>(parser) {
        Some(b'}') => {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: format!(
                    "Malformed action/metadata line [{action_line}], expected FIELD_NAME but found [END_OBJECT]"
                ),
            });
        }
        Some(b'"') => {}
        Some(_) => {
            return Err(parsing_error(
                payload,
                parser.offset().saturating_sub(1),
                "expected bulk operation key",
            ));
        }
        None => {
            return Err(parsing_error(
                payload,
                parser.offset(),
                "unexpected EOF while expecting bulk operation key",
            ));
        }
    }

    let op = {
        let op_ref = parser
            .parse_str(strbuf)
            .map_err(|err| sonic_parsing_error(payload, &err))?;
        match &*op_ref {
            "index" => BulkOp::Index,
            "create" => BulkOp::Create,
            "update" => BulkOp::Update,
            "delete" => BulkOp::Delete,
            _ => {
                return Err(quorix_common::QuorixError::IllegalArgument {
                    reason: format!(
                        "Malformed action/metadata line [{action_line}], expected one of [create, delete, index, update] but found [{}]",
                        &*op_ref
                    ),
                });
            }
        }
    };

    let pair = parser.read.peek_u16();
    if pair == u16::from_le_bytes(*b":{") && parser.read.remain() >= 2 {
        parser.read.eat(2);
    } else {
        consume_colon::<false>(parser, payload)?;
        match next_ws::<false>(parser) {
            Some(b'{') => {}
            Some(_) => {
                return Err(parsing_error(
                    payload,
                    parser.offset().saturating_sub(1),
                    "bulk action metadata value must be an object",
                ));
            }
            None => {
                return Err(parsing_error(
                    payload,
                    parser.offset(),
                    "unexpected EOF while expecting bulk action metadata object",
                ));
            }
        }
    }

    let mut index: Option<Cow<'de, str>> = None;
    let mut id: Option<Cow<'de, str>> = None;
    let mut routing: Option<Cow<'de, str>> = None;
    let mut if_seq_no: Option<i64> = None;
    let mut if_primary_term: Option<u64> = None;
    let mut version: Option<u64> = None;
    let mut version_negative: Option<i64> = None;
    let mut version_type: Option<Cow<'de, str>> = None;
    let mut retry_on_conflict: Option<u32> = None;
    let mut pipeline: Option<Cow<'de, str>> = None;
    let mut require_alias: Option<bool> = None;
    let mut op_type_create = false;
    let mut source: Option<Cow<'de, str>> = None;

    match next_ws::<false>(parser) {
        Some(b'}') => {}
        Some(b'"') => loop {
            let key_slot = {
                let key = parser
                    .parse_str(strbuf)
                    .map_err(|err| sonic_parsing_error(payload, &err))?;
                match &*key {
                    "_index" => 1u8,
                    "_id" => 2u8,
                    "routing" | "_routing" => 3u8,
                    "if_seq_no" => 4u8,
                    "if_primary_term" => 5u8,
                    "version" => 6u8,
                    "version_type" => 7u8,
                    "retry_on_conflict" | "_retry_on_conflict" => 8u8,
                    "pipeline" => 9u8,
                    "require_alias" => 10u8,
                    "op_type" => 11u8,
                    "_source" => 12u8,
                    other => {
                        return Err(quorix_common::QuorixError::IllegalArgument {
                            reason: format!(
                                "Action/metadata line [{action_line}] contains an unknown parameter [{other}]"
                            ),
                        });
                    }
                }
            };

            let pair = parser.read.peek_u16();
            let val_ch = if (pair & 0xFF) == u16::from(b':') {
                let next_b = (pair >> 8) as u8;
                if next_b != b' ' && next_b != b'\t' && parser.read.remain() >= 2 {
                    parser.read.eat(2);
                    Some(next_b)
                } else {
                    parser.read.eat(1);
                    next_ws::<false>(parser)
                }
            } else {
                consume_colon::<false>(parser, payload)?;
                next_ws::<false>(parser)
            };

            match key_slot {
                1..=3 | 9 => match val_ch {
                    Some(b'"') => {
                        let s = parse_str_cow(parser, strbuf, payload)?;
                        match key_slot {
                            1 => index = Some(s),
                            2 => id = Some(s),
                            3 => routing = Some(s),
                            _ => pipeline = Some(s),
                        }
                    }
                    Some(b'n') => {
                        parser
                            .parse_literal("ull")
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        match key_slot {
                            1 => index = None,
                            2 => id = None,
                            3 => routing = None,
                            _ => pipeline = None,
                        }
                    }
                    // Any other scalar counts as its text: `{"_id": 1}` is the id `1`.
                    Some(b'-' | b'0'..=b'9' | b't' | b'f') => {
                        parser.read.backward(1);
                        let before = parser.offset();
                        parser
                            .skip_one(true)
                            .map_err(|err| sonic_parsing_error(payload, &err))?;
                        let text = trim_json_scalar(&payload[before..parser.offset()]);
                        let text = Some(Cow::Borrowed(text));
                        match key_slot {
                            1 => index = text,
                            2 => id = text,
                            3 => routing = text,
                            _ => pipeline = text,
                        }
                    }
                    Some(_) => {
                        return Err(parsing_error(
                            payload,
                            parser.offset().saturating_sub(1),
                            "expected string or null for bulk action metadata field",
                        ));
                    }
                    None => {
                        return Err(parsing_error(
                            payload,
                            parser.offset(),
                            "unexpected EOF in bulk action metadata",
                        ));
                    }
                },
                _ => {
                    if val_ch.is_none() {
                        return Err(parsing_error(
                            payload,
                            parser.offset(),
                            "unexpected EOF in bulk action metadata",
                        ));
                    }
                    parser.read.backward(1);
                    let before = parser.offset();
                    parser
                        .skip_one(true)
                        .map_err(|err| sonic_parsing_error(payload, &err))?;
                    let after = parser.offset();
                    if payload[before..after]
                        .iter()
                        .any(|&b| b == b'\n' || b == b'\r')
                    {
                        return Err(parsing_error(
                            payload,
                            before,
                            "embedded newline in bulk action metadata",
                        ));
                    }
                    if key_slot >= 4 {
                        let raw = trim_json_scalar(&payload[before..after]);
                        match key_slot {
                            4 => if_seq_no = raw.parse::<i64>().ok(),
                            5 => if_primary_term = raw.parse::<u64>().ok(),
                            6 => match raw.parse::<u64>() {
                                Ok(v) => {
                                    version = Some(v);
                                    version_negative = None;
                                }
                                Err(_) => {
                                    version = None;
                                    version_negative = raw.parse::<i64>().ok().filter(|&v| v < 0);
                                }
                            },
                            7 => version_type = Some(Cow::Borrowed(raw)),
                            10 => require_alias = Some(raw == "true"),
                            11 => op_type_create = raw == "create",
                            12 => {
                                if raw.starts_with('[') {
                                    return Err(quorix_common::QuorixError::IllegalArgument {
                                        reason: format!(
                                            "Malformed action/metadata line [{action_line}], expected a simple value for field [_source] but found [START_ARRAY]"
                                        ),
                                    });
                                }
                                source = std::str::from_utf8(&payload[before..after])
                                    .ok()
                                    .map(|text| Cow::Borrowed(text.trim()));
                            }
                            _ => retry_on_conflict = raw.parse::<u32>().ok(),
                        }
                    }
                }
            }

            let sep = parser.read.peek_u16();
            if sep == u16::from_le_bytes(*b",\"") && parser.read.remain() >= 2 {
                parser.read.eat(2);
                continue;
            }
            if (sep & 0xFF) == u16::from(b'}') && parser.read.remain() >= 1 {
                parser.read.eat(1);
                break;
            }
            match next_ws::<false>(parser) {
                Some(b'}') => break,
                Some(b',') => match next_ws::<false>(parser) {
                    Some(b'"') => continue,
                    Some(_) => {
                        return Err(parsing_error(
                            payload,
                            parser.offset().saturating_sub(1),
                            "expected key after `,` in bulk action metadata",
                        ));
                    }
                    None => {
                        return Err(parsing_error(
                            payload,
                            parser.offset(),
                            "unexpected EOF in bulk action metadata",
                        ));
                    }
                },
                Some(_) => {
                    return Err(parsing_error(
                        payload,
                        parser.offset().saturating_sub(1),
                        "expected `,` or `}` in bulk action metadata",
                    ));
                }
                None => {
                    return Err(parsing_error(
                        payload,
                        parser.offset(),
                        "unexpected EOF in bulk action metadata",
                    ));
                }
            }
        },
        Some(_) => {
            return Err(parsing_error(
                payload,
                parser.offset().saturating_sub(1),
                "expected key or `}` in bulk action metadata",
            ));
        }
        None => {
            return Err(parsing_error(
                payload,
                parser.offset(),
                "unexpected EOF in bulk action metadata",
            ));
        }
    }

    match next_ws::<false>(parser) {
        Some(b'}') => Ok(BulkActionMeta {
            op,
            index,
            id,
            routing,
            line: action_line,
            if_seq_no,
            if_primary_term,
            version,
            version_negative,
            version_type,
            retry_on_conflict,
            pipeline,
            require_alias,
            op_type_create,
            source,
        }),
        Some(b',') => Err(parsing_error(
            payload,
            parser.offset().saturating_sub(1),
            "bulk action line must contain exactly one operation key",
        )),
        Some(_) => Err(parsing_error(
            payload,
            parser.offset().saturating_sub(1),
            "expected closing `}` on bulk action line",
        )),
        None => Err(parsing_error(
            payload,
            parser.offset(),
            "unexpected EOF while expecting closing `}` on bulk action line",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sax::{ArenaValue, MAX_JSON_DEPTH, SOURCE_CODEC_RAW_UTF8, SourceCodecPath};
    use quorix_common::QuorixError;

    #[test]
    fn streams_mixed_bulk_ops_with_crlf_and_dedup() {
        let payload = concat!(
            "{\"index\":{\"_index\":\"logs\",\"_id\":\"1\",\"routing\":\"r1\"}}\r\n",
            "{\"a\":1,\"a\":2}\r\n",
            "{\"delete\":{\"_index\":\"logs\",\"_id\":\"2\"}}\r\n",
            "{\"create\":{\"_index\":\"logs\",\"_id\":\"3\"}}\r\n",
            "{\"ok\":true,\"nested\":{\"n\":18446744073709551615}}\r\n",
            "{\"update\":{\"_index\":\"logs\",\"_id\":\"4\",\"retry_on_conflict\":3}}\r\n",
            "{\"doc\":{\"ok\":false}}\r\n"
        )
        .as_bytes();

        let mut pool = DocArenaPool::new();
        let mut seen = Vec::new();
        let stats = parse_bulk_ndjson_stream(payload, &mut pool, |meta, doc| {
            let entry = match doc {
                Some(d) => (
                    meta.op,
                    meta.index.as_deref().map(str::to_owned),
                    meta.id.as_deref().map(str::to_owned),
                    meta.line,
                    d.duplicate_overrides,
                    matches!(
                        d.codec_path,
                        SourceCodecPath::RawUtf8ZeroReencode {
                            codec: SOURCE_CODEC_RAW_UTF8,
                            ..
                        }
                    ),
                    d.root
                        .get("a")
                        .and_then(ArenaValue::as_number)
                        .and_then(|n| n.as_u64()),
                ),
                None => (
                    meta.op,
                    meta.index.as_deref().map(str::to_owned),
                    meta.id.as_deref().map(str::to_owned),
                    meta.line,
                    0,
                    false,
                    None,
                ),
            };
            seen.push(entry);
            Ok(())
        })
        .expect("bulk stream should parse");

        assert_eq!(stats.bytes_scanned, payload.len() as u64);
        assert_eq!(stats.actions_total, 4);
        assert_eq!(stats.docs_total, 3);
        assert_eq!(stats.deletes_total, 1);
        assert_eq!(stats.docs_raw_source_eligible, 2);
        assert_eq!(stats.docs_with_duplicates, 1);
        assert_eq!(stats.duplicate_key_overrides, 1);
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[0].0, BulkOp::Index);
        assert_eq!(seen[0].4, 1);
        assert!(!seen[0].5);
        assert_eq!(seen[0].6, Some(2));
        assert_eq!(seen[1].0, BulkOp::Delete);
        assert_eq!(seen[1].3, 3);
        assert_eq!(seen[2].0, BulkOp::Create);
        assert!(seen[2].5);
        assert_eq!(seen[3].0, BulkOp::Update);
        assert!(seen[3].5);
    }

    #[test]
    fn numbers_and_booleans_in_the_metadata_count_as_text() {
        let mut pool = DocArenaPool::new();
        let payload = b"{\"index\":{\"_index\":\"i\",\"_id\": 1,\"routing\":-2.50}}\n{}\n\
{\"index\":{\"_id\":true,\"_index\":\"i\"}}\n{}\n";
        let mut seen = Vec::new();
        parse_bulk_ndjson_stream(payload, &mut pool, |action, _| {
            seen.push((
                action.id.as_deref().map(str::to_owned),
                action.routing.as_deref().map(str::to_owned),
            ));
            Ok(())
        })
        .expect("parse");
        assert_eq!(
            seen,
            [
                (Some("1".to_owned()), Some("-2.50".to_owned())),
                (Some("true".to_owned()), None)
            ]
        );
    }

    #[test]
    fn rejects_malformed_ndjson_with_one_based_line_and_col() {
        let mut pool = DocArenaPool::new();

        let missing_body = parse_bulk_ndjson_stream(
            b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n",
            &mut pool,
            |_, _| Ok(()),
        )
        .expect_err("trailing action without source body must fail");
        match missing_body {
            QuorixError::ActionRequestValidation { reason } => {
                assert!(
                    reason.contains("no requests added"),
                    "unexpected reason: {reason}"
                );
            }
            other => panic!("expected ActionRequestValidation error, got {other:?}"),
        }

        let cases: &[(&[u8], u32)] = &[
            (
                b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n[1,2,3]\n",
                2,
            ),
            (
                b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n{\"a\":1} trailing\n",
                2,
            ),
            (
                b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n{\"a\":\n1}\n",
                2,
            ),
            (
                b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n{\"a\":\"\xff\"}\n",
                2,
            ),
            (
                b"{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n{\"a\":1}\r{\"b\":2}\n",
                2,
            ),
        ];

        for (idx, &(payload, expected_line)) in cases.iter().enumerate() {
            let err = parse_bulk_ndjson_stream(payload, &mut pool, |_, _| Ok(()))
                .expect_err(&format!("case {idx} should fail"));
            match err {
                QuorixError::Parsing { line, col, .. } => {
                    assert_eq!(line, Some(expected_line), "case {idx}");
                    assert!(col.unwrap_or(0) >= 1, "case {idx}");
                }
                other => panic!("case {idx}: expected Parsing error, got {other:?}"),
            }
        }

        let mut deep = String::from("{\"index\":{\"_index\":\"i\",\"_id\":\"d\"}}\n");
        for _ in 0..=MAX_JSON_DEPTH {
            deep.push_str("{\"a\":");
        }
        deep.push('1');
        for _ in 0..=MAX_JSON_DEPTH {
            deep.push('}');
        }
        deep.push('\n');
        let err = parse_bulk_ndjson_stream(deep.as_bytes(), &mut pool, |_, _| Ok(()))
            .expect_err("over-deep NDJSON doc must fail");
        match err {
            QuorixError::Parsing { line, col, .. } => {
                assert_eq!(line, Some(2));
                assert!(col.unwrap_or(0) >= 1);
            }
            other => panic!("expected Parsing error, got {other:?}"),
        }
    }
}
