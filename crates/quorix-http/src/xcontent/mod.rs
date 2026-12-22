//! OpenSearch 3.10.1 `XContent` codecs (`JSON`, `CBOR`, `Smile`, `YAML`) and content
//! negotiation (`?format=`, `Accept`, `Content-Type` mirroring).

pub mod base64;
pub mod cbor;
pub mod json_stream;
pub mod negotiate;
pub mod smile;
pub mod yaml;

use std::fmt;

use hyper::header::HeaderValue;
use quorix_common::QuorixResult;

/// Maximum nesting depth permitted by CBOR, Smile, and YAML codecs.
pub const MAX_XCONTENT_DEPTH: usize = 64;

/// Maximum decoded canonical JSON byte size emitted by CBOR, Smile, or YAML codecs (`16 MiB`).
pub const MAX_XCONTENT_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Supported OpenSearch `XContent` wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum XContentType {
    /// `application/json; charset=UTF-8`
    #[default]
    Json,
    /// `application/cbor`
    Cbor,
    /// `application/smile`
    Smile,
    /// `application/yaml; charset=UTF-8`
    Yaml,
}

impl XContentType {
    /// Canonical media type essence (without `; charset=...`).
    #[must_use]
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::Cbor => "application/cbor",
            Self::Smile => "application/smile",
            Self::Yaml => "application/yaml",
        }
    }

    /// Canonical HTTP `Content-Type` response header value.
    #[must_use]
    pub const fn content_type_header(self) -> &'static str {
        match self {
            Self::Json => "application/json; charset=UTF-8",
            Self::Cbor => "application/cbor",
            Self::Smile => "application/smile",
            Self::Yaml => "application/yaml; charset=UTF-8",
        }
    }

    /// Static [`HeaderValue`] for the response `Content-Type` header.
    #[must_use]
    pub const fn header_value(self) -> HeaderValue {
        HeaderValue::from_static(self.content_type_header())
    }
}

impl fmt::Display for XContentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.media_type())
    }
}

/// Decodes a single request payload in `format` into canonical UTF-8 JSON bytes.
pub fn decode_to_json(format: XContentType, input: &[u8]) -> QuorixResult<Vec<u8>> {
    match format {
        XContentType::Json => Ok(input.to_vec()),
        XContentType::Cbor => cbor::decode_cbor_to_json(input),
        XContentType::Smile => smile::decode_smile_to_json(input),
        XContentType::Yaml => yaml::decode_yaml_to_json(input),
    }
}

/// Decodes a multi-item request payload (e.g. `_bulk`, `_msearch`) in `format` into NDJSON lines.
pub fn decode_stream_to_ndjson(format: XContentType, input: &[u8]) -> QuorixResult<Vec<u8>> {
    match format {
        XContentType::Json => Ok(input.to_vec()),
        XContentType::Cbor => cbor::decode_cbor_stream_to_ndjson(input),
        XContentType::Smile => smile::decode_smile_stream_to_ndjson(input),
        XContentType::Yaml => yaml::decode_yaml_docs_to_ndjson(input),
    }
}

/// Encodes canonical UTF-8 JSON response bytes into `target` format.
pub fn encode_from_json(target: XContentType, json: &[u8]) -> QuorixResult<Vec<u8>> {
    match target {
        XContentType::Json => Ok(json.to_vec()),
        XContentType::Cbor => cbor::encode_json_to_cbor(json),
        XContentType::Smile => smile::encode_json_to_smile(json),
        XContentType::Yaml => yaml::encode_json_to_yaml(json),
    }
}

pub use negotiate::{
    has_accept_header, mirror_request_content_type, negotiate_response_content_type,
    parse_accept_header, parse_format_param,
};
pub use smile::fuzz_smile_decoder;
