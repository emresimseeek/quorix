//! Zero-DOM `sonic-rs` SAX parser, `filter_path`, allocation-light JSON writers, and `XContent`
//! codecs (`JSON`, `CBOR`, `Smile`, `YAML`).

#![deny(unsafe_code)]

pub mod content_type;
pub mod filter_path;
pub mod json_out;
pub mod sax;
pub mod xcontent;

pub use content_type::SupportedContentType;
pub use filter_path::{FilterPath, filter_json_response, format_json_pretty};
pub use sax::{
    ArenaNumber, ArenaValue, BulkActionMeta, BulkOp, BulkStreamStats, DedupField, DedupObject,
    DocArenaPool, MAX_JSON_DEPTH, ParsedDocument, SMALL_OBJECT_LINEAR_LIMIT, SOURCE_CODEC_RAW_UTF8,
    SourceCodecPath, parse_bulk_ndjson_stream, parse_document_dedup,
};
pub use xcontent::{
    MAX_XCONTENT_DEPTH, MAX_XCONTENT_OUTPUT_BYTES, XContentType, decode_stream_to_ndjson,
    decode_to_json, encode_from_json, fuzz_smile_decoder, negotiate_response_content_type,
    parse_accept_header, parse_format_param,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-http-codec";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME];
