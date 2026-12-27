//! Zero-DOM streaming `sonic-rs` SAX parser, per-document `bumpalo` arena
//! last-key-wins deduplication, and NDJSON `_bulk` stream framing.

pub mod dedup;
pub mod ndjson;
pub mod parser;

/// Codec tag written to WAL and stored fields when an incoming UTF-8 JSON `_source`
/// slice has zero duplicate keys and can be persisted without re-encoding.
pub const SOURCE_CODEC_RAW_UTF8: u8 = 0x01;

/// Maximum JSON container nesting depth accepted before failing closed.
pub const MAX_JSON_DEPTH: usize = 128;

/// Small-object field count limit for L1-friendly linear duplicate scanning.
///
/// Objects with at most `SMALL_OBJECT_LINEAR_LIMIT` fields use linear scanning;
/// inserting beyond this threshold upgrades lazily to a pooled SwissTable.
pub const SMALL_OBJECT_LINEAR_LIMIT: usize = 16;

pub use dedup::{
    ArenaNumber, ArenaValue, DedupField, DedupObject, DocArenaPool, ParsedDocument, SourceCodecPath,
};
pub use ndjson::{
    BulkActionMeta, BulkOp, BulkStreamStats, parse_bulk_ndjson_framed, parse_bulk_ndjson_stream,
    parse_bulk_ndjson_stream_with_item_errors,
};
pub use parser::parse_document_dedup;
