//! Streaming HTTP request decompression (with decompression-bomb protection) and
//! `Accept-Encoding` response compression for `gzip`, `deflate`, and `zstd`.

use std::cmp::Reverse;
use std::error::Error;
use std::fmt;
use std::io::{self, ErrorKind, Read, Write};

use flate2::Compression;
use flate2::read::{MultiGzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};
use hyper::body::Bytes;
use hyper::header::{ACCEPT_ENCODING, CONTENT_ENCODING, HeaderValue, VARY};
use hyper::{HeaderMap, Response, StatusCode};
use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, MemoryReservation, OpenSearchErrorBody,
    OpenSearchErrorEnvelope, QuorixError, RootCause,
};

use crate::wire::{
    FullBytesBody, basic_error_response as error_response, error_envelope_response,
    payload_too_large_response,
};

/// Stack buffer size used for incremental bounded decompression reads (`16 KiB`).
const DECODE_CHUNK_SIZE: usize = 16 * 1024;

/// Default zstd compression level for HTTP responses (balanced speed/ratio).
const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Supported HTTP `Content-Encoding` / `Accept-Encoding` codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ContentEncoding {
    /// Uncompressed payload (`identity`).
    #[default]
    Identity,
    /// `gzip` (also accepts `x-gzip` on input).
    Gzip,
    /// `deflate` (zlib stream per RFC 9110 §8.4.1.2).
    Deflate,
    /// `zstd` (RFC 8878).
    Zstd,
}

impl ContentEncoding {
    /// Canonical lowercase HTTP header token for this encoding.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Gzip => "gzip",
            Self::Deflate => "deflate",
            Self::Zstd => "zstd",
        }
    }

    /// Static [`HeaderValue`] matching [`Self::as_str`].
    #[must_use]
    pub const fn header_value(self) -> HeaderValue {
        match self {
            Self::Identity => HeaderValue::from_static("identity"),
            Self::Gzip => HeaderValue::from_static("gzip"),
            Self::Deflate => HeaderValue::from_static("deflate"),
            Self::Zstd => HeaderValue::from_static("zstd"),
        }
    }

    /// Parses a single encoding token (case-insensitive, ASCII-trimmed).
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        let trimmed = token.trim_ascii();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("identity") {
            Some(Self::Identity)
        } else if trimmed.eq_ignore_ascii_case("gzip") || trimmed.eq_ignore_ascii_case("x-gzip") {
            Some(Self::Gzip)
        } else if trimmed.eq_ignore_ascii_case("deflate") {
            Some(Self::Deflate)
        } else if trimmed.eq_ignore_ascii_case("zstd") {
            Some(Self::Zstd)
        } else {
            None
        }
    }

    const fn server_preference(self) -> u8 {
        match self {
            Self::Zstd => 0,
            Self::Gzip => 1,
            Self::Deflate => 2,
            Self::Identity => 3,
        }
    }
}

impl fmt::Display for ContentEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors produced while parsing, decompressing, or compressing HTTP payloads.
#[derive(Debug)]
pub enum CompressionError {
    /// Decoded payload exceeded `max_content_length` (`413 too_long_frame_exception`).
    PayloadTooLarge { wanted: u64, limit: u64 },
    /// Decoded byte reservation tripped [`BreakerKind::InFlightRequests`] or [`BreakerKind::Parent`] (`429`).
    CircuitBreaking(QuorixError),
    /// Malformed or truncated compressed stream (`400 parsing_exception`).
    CorruptPayload {
        encoding: ContentEncoding,
        reason: String,
    },
    /// Unsupported or stacked `Content-Encoding` header (`415 unsupported_media_type_exception`).
    UnsupportedEncoding(String),
    /// Response compression failed unexpectedly (`500 internal_server_error`).
    CompressionFailed {
        encoding: ContentEncoding,
        reason: String,
    },
}

impl CompressionError {
    /// Converts this compression failure into an OpenSearch-compatible HTTP error response.
    #[must_use]
    pub fn into_response(self) -> Response<FullBytesBody> {
        match self {
            Self::PayloadTooLarge { wanted, limit } => payload_too_large_response(wanted, limit),
            Self::CircuitBreaking(err) => error_response(&err),
            Self::CorruptPayload { encoding, reason } => error_response(&QuorixError::Parsing {
                reason: format!(
                    "failed to decompress [{}] request body: {reason}",
                    encoding.as_str()
                ),
                line: None,
                col: None,
                caused_by: None,
            }),
            Self::UnsupportedEncoding(enc) => {
                let reason = format!("Content-Encoding header [{enc}] is not supported");
                let envelope = OpenSearchErrorEnvelope {
                    error: OpenSearchErrorBody::from_root_cause(
                        RootCause::new("unsupported_media_type_exception", reason),
                        None,
                    ),
                    status: StatusCode::UNSUPPORTED_MEDIA_TYPE.as_u16(),
                };
                error_envelope_response(&envelope)
            }
            Self::CompressionFailed { encoding, reason } => {
                error_response(&QuorixError::Internal {
                    reason: format!(
                        "failed to compress [{}] response body: {reason}",
                        encoding.as_str()
                    ),
                    caused_by: None,
                })
            }
        }
    }
}

impl fmt::Display for CompressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { wanted, limit } => write!(
                f,
                "decompressed request body (at least {wanted} bytes) exceeds limit ({limit} bytes)"
            ),
            Self::CircuitBreaking(err) => write!(f, "{err}"),
            Self::CorruptPayload { encoding, reason } => {
                write!(f, "failed to decompress [{encoding}] payload: {reason}")
            }
            Self::UnsupportedEncoding(enc) => {
                write!(f, "unsupported Content-Encoding [{enc}]")
            }
            Self::CompressionFailed { encoding, reason } => {
                write!(f, "failed to compress [{encoding}] payload: {reason}")
            }
        }
    }
}

impl Error for CompressionError {}

/// Parses the request's `Content-Encoding` header(s).
///
/// Rejects unsupported encodings and stacked non-identity encodings (e.g., `gzip, gzip`)
/// with [`CompressionError::UnsupportedEncoding`] (`415 Unsupported Media Type`) to prevent
/// nested decompression amplification.
pub fn parse_content_encoding(headers: &HeaderMap) -> Result<ContentEncoding, CompressionError> {
    let mut selected: Option<ContentEncoding> = None;
    let mut non_identity_tokens: Vec<String> = Vec::new();

    for raw in headers.get_all(CONTENT_ENCODING) {
        let header_str = raw
            .to_str()
            .map_err(|_| CompressionError::UnsupportedEncoding("<non-ascii>".to_owned()))?;
        for part in header_str.split(',') {
            let trimmed = part.trim_ascii();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("identity") {
                continue;
            }
            non_identity_tokens.push(trimmed.to_owned());
            if selected.is_none() {
                let enc = ContentEncoding::from_token(trimmed)
                    .ok_or_else(|| CompressionError::UnsupportedEncoding(trimmed.to_owned()))?;
                selected = Some(enc);
            }
        }
    }

    if non_identity_tokens.len() > 1 {
        return Err(CompressionError::UnsupportedEncoding(
            non_identity_tokens.join(", "),
        ));
    }

    Ok(selected.unwrap_or(ContentEncoding::Identity))
}

/// Decompresses an HTTP request body while enforcing `max_content_length` and reserving
/// decoded bytes incrementally from [`CircuitBreakerRegistry`].
///
/// Both `compressed` and `wire_reservation` stay alive during decompression so wire bytes
/// and decoded bytes are accounted simultaneously under [`BreakerKind::InFlightRequests`]
/// and [`BreakerKind::Parent`]. Once decoding completes cleanly, the wire buffer and wire
/// reservation are dropped and the returned reservation matches the exact decoded byte count.
pub fn decompress_request_body(
    encoding: ContentEncoding,
    compressed: Bytes,
    max_content_length: u64,
    breakers: &CircuitBreakerRegistry,
    wire_reservation: Option<MemoryReservation>,
) -> Result<(Bytes, Option<MemoryReservation>), CompressionError> {
    if encoding == ContentEncoding::Identity || compressed.is_empty() {
        return Ok((compressed, wire_reservation));
    }

    let (decoded, decoded_reservation) =
        match encoding {
            ContentEncoding::Identity => unreachable!("handled above"),
            ContentEncoding::Gzip => {
                let decoder = MultiGzDecoder::new(compressed.as_ref());
                decode_bounded(encoding, decoder, max_content_length, breakers)?
            }
            ContentEncoding::Deflate => {
                let decoder = ZlibDecoder::new(compressed.as_ref());
                decode_bounded(encoding, decoder, max_content_length, breakers)?
            }
            ContentEncoding::Zstd => {
                let decoder = zstd::stream::read::Decoder::with_buffer(compressed.as_ref())
                    .map_err(|err| CompressionError::CorruptPayload {
                        encoding,
                        reason: err.to_string(),
                    })?;
                decode_bounded(encoding, decoder, max_content_length, breakers)?
            }
        };

    drop(compressed);
    drop(wire_reservation);
    Ok((Bytes::from(decoded), decoded_reservation))
}

fn decode_bounded<R: Read>(
    encoding: ContentEncoding,
    mut reader: R,
    max_content_length: u64,
    breakers: &CircuitBreakerRegistry,
) -> Result<(Vec<u8>, Option<MemoryReservation>), CompressionError> {
    let mut chunk = [0u8; DECODE_CHUNK_SIZE];
    let mut decoded_len: u64 = 0;
    let mut out = Vec::new();
    let mut decoded_reservation: Option<MemoryReservation> = None;

    loop {
        let remaining = max_content_length.saturating_sub(decoded_len);
        let read_cap = remaining.saturating_add(1).min(DECODE_CHUNK_SIZE as u64) as usize;

        let n = match reader.read(&mut chunk[..read_cap]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(CompressionError::CorruptPayload {
                    encoding,
                    reason: err.to_string(),
                });
            }
        };

        let new_total = decoded_len.saturating_add(n as u64);
        if new_total > max_content_length {
            return Err(CompressionError::PayloadTooLarge {
                wanted: new_total,
                limit: max_content_length,
            });
        }

        let delta = n as u64;
        match &mut decoded_reservation {
            Some(guard) => guard
                .grow(delta)
                .map_err(CompressionError::CircuitBreaking)?,
            None => {
                let guard = breakers
                    .reserve(BreakerKind::InFlightRequests, delta)
                    .map_err(CompressionError::CircuitBreaking)?;
                decoded_reservation = Some(guard);
            }
        }

        out.extend_from_slice(&chunk[..n]);
        decoded_len = new_total;
    }

    Ok((out, decoded_reservation))
}

/// Compresses a plain HTTP response body using `encoding`.
pub fn compress_response_body(
    encoding: ContentEncoding,
    plain: &[u8],
) -> Result<Vec<u8>, CompressionError> {
    match encoding {
        ContentEncoding::Identity => Ok(plain.to_vec()),
        ContentEncoding::Gzip => {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder
                .write_all(plain)
                .and_then(|()| encoder.finish())
                .map_err(|err| CompressionError::CompressionFailed {
                    encoding,
                    reason: err.to_string(),
                })
        }
        ContentEncoding::Deflate => {
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
            encoder
                .write_all(plain)
                .and_then(|()| encoder.finish())
                .map_err(|err| CompressionError::CompressionFailed {
                    encoding,
                    reason: err.to_string(),
                })
        }
        ContentEncoding::Zstd => {
            zstd::stream::encode_all(io::Cursor::new(plain), DEFAULT_ZSTD_LEVEL).map_err(|err| {
                CompressionError::CompressionFailed {
                    encoding,
                    reason: err.to_string(),
                }
            })
        }
    }
}

/// Negotiates the preferred response encoding from request `Accept-Encoding` headers,
/// respecting `q=` quality weights, explicit-over-wildcard specificity, client order,
/// and server preference (`zstd` > `gzip` > `deflate` > `identity`).
#[must_use]
pub fn negotiate_response_encoding(headers: &HeaderMap) -> ContentEncoding {
    let mut has_header = false;
    let mut state = NegotiationState::default();

    for raw in headers.get_all(ACCEPT_ENCODING) {
        has_header = true;
        if let Ok(value) = raw.to_str() {
            state.ingest(value);
        }
    }

    if !has_header {
        return ContentEncoding::Identity;
    }

    state.select()
}

/// Negotiates the preferred response encoding from a single `Accept-Encoding` header string.
#[must_use]
pub fn negotiate_response_encoding_str(header_value: &str) -> ContentEncoding {
    let mut state = NegotiationState::default();
    state.ingest(header_value);
    state.select()
}

#[derive(Default)]
struct NegotiationState {
    next_order: usize,
    // Indexed by ContentEncoding::server_preference(): 0=zstd, 1=gzip, 2=deflate, 3=identity.
    explicit: [Option<(u16, usize)>; 4],
    wildcard: Option<(u16, usize)>,
}

impl NegotiationState {
    fn ingest(&mut self, header_value: &str) {
        for raw_item in header_value.split(',') {
            let order = self.next_order;
            self.next_order += 1;

            let mut parts = raw_item.split(';');
            let Some(raw_token) = parts.next() else {
                continue;
            };
            let token = raw_token.trim_ascii();
            if token.is_empty() {
                continue;
            }

            let mut q_milli: u16 = 1000;
            let mut valid_params = true;
            for param in parts {
                let param = param.trim_ascii();
                if param.is_empty() {
                    continue;
                }
                if let Some((name, val)) = param.split_once('=')
                    && name.trim_ascii().eq_ignore_ascii_case("q")
                {
                    match parse_qvalue(val.trim_ascii()) {
                        Some(parsed) => q_milli = parsed,
                        None => {
                            valid_params = false;
                            break;
                        }
                    }
                }
            }
            if !valid_params {
                continue;
            }

            if token == "*" {
                update_preference(&mut self.wildcard, q_milli, order);
            } else if let Some(enc) = ContentEncoding::from_token(token) {
                let idx = enc.server_preference() as usize;
                update_preference(&mut self.explicit[idx], q_milli, order);
            }
        }
    }

    fn select(&self) -> ContentEncoding {
        let supported = [
            ContentEncoding::Zstd,
            ContentEncoding::Gzip,
            ContentEncoding::Deflate,
            ContentEncoding::Identity,
        ];

        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct CandidateKey {
            q_milli: u16,
            is_explicit: bool,
            order: Reverse<usize>,
            server_pref: Reverse<u8>,
        }

        let mut best: Option<(CandidateKey, ContentEncoding)> = None;
        for enc in supported {
            let idx = enc.server_preference() as usize;
            let candidate_key = match self.explicit[idx] {
                Some((0, _)) => continue,
                Some((q, order)) => CandidateKey {
                    q_milli: q,
                    is_explicit: true,
                    order: Reverse(order),
                    server_pref: Reverse(enc.server_preference()),
                },
                None => match self.wildcard {
                    Some((q, order)) if q > 0 => CandidateKey {
                        q_milli: q,
                        is_explicit: false,
                        order: Reverse(order),
                        server_pref: Reverse(enc.server_preference()),
                    },
                    _ => continue,
                },
            };

            if best
                .as_ref()
                .is_none_or(|(best_key, _)| candidate_key > *best_key)
            {
                best = Some((candidate_key, enc));
            }
        }

        best.map_or(ContentEncoding::Identity, |(_, enc)| enc)
    }
}

fn update_preference(slot: &mut Option<(u16, usize)>, q_milli: u16, order: usize) {
    match *slot {
        None => *slot = Some((q_milli, order)),
        Some((prev_q, prev_order)) => {
            if q_milli > prev_q || (q_milli == prev_q && order < prev_order) {
                *slot = Some((q_milli, order));
            }
        }
    }
}

/// Parses an RFC 9110 §12.4.2 quality value (`0`..=`1`, up to 3 fractional digits) into
/// integer milli-units (`0..=1000`).
fn parse_qvalue(raw: &str) -> Option<u16> {
    if raw.is_empty() {
        return None;
    }
    let bytes = raw.as_bytes();
    match bytes[0] {
        b'0' => {
            if bytes.len() == 1 {
                return Some(0);
            }
            if bytes[1] != b'.' || bytes.len() > 5 {
                return None;
            }
            let frac = &bytes[2..];
            let mut val: u16 = 0;
            let mut scale: u16 = 100;
            for &b in frac {
                if !b.is_ascii_digit() {
                    return None;
                }
                val += u16::from(b - b'0') * scale;
                scale /= 10;
            }
            Some(val)
        }
        b'1' => {
            if bytes.len() == 1 {
                return Some(1000);
            }
            if bytes[1] != b'.' || bytes.len() > 5 {
                return None;
            }
            for &b in &bytes[2..] {
                if b != b'0' {
                    return None;
                }
            }
            Some(1000)
        }
        _ => None,
    }
}

/// Appends `token` to the `Vary` header if not already present (case-insensitive).
pub fn append_vary_header(headers: &mut HeaderMap, token: &str) {
    let target = token.trim_ascii();
    if target.is_empty() {
        return;
    }

    let mut existing_values = Vec::new();
    for raw in headers.get_all(VARY) {
        if let Ok(s) = raw.to_str() {
            for part in s.split(',') {
                let trimmed = part.trim_ascii();
                if trimmed.eq_ignore_ascii_case(target) {
                    return;
                }
                if !trimmed.is_empty() {
                    existing_values.push(trimmed.to_owned());
                }
            }
        }
    }

    if existing_values.is_empty() {
        if let Ok(val) = HeaderValue::from_str(target) {
            headers.insert(VARY, val);
        }
    } else {
        existing_values.push(target.to_owned());
        if let Ok(val) = HeaderValue::from_str(&existing_values.join(", ")) {
            headers.insert(VARY, val);
        } else if let Ok(val) = HeaderValue::from_str(target) {
            headers.append(VARY, val);
        }
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::BreakerLimits;

    use super::*;

    fn exact_breakers(parent: u64, in_flight: u64) -> CircuitBreakerRegistry {
        CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent,
                request: parent,
                in_flight_requests: in_flight,
                fielddata: parent,
                knn: parent,
                script: parent,
            },
            0,
        )
    }

    #[test]
    #[cfg(not(miri))] // zstd C FFI is unsupported by Miri
    fn round_trip_gzip_deflate_zstd_and_identity() {
        let payload =
            br#"{"query":{"match":{"message":"hello world quorix"}},"size":10}"#.repeat(32);
        let breakers = exact_breakers(1024 * 1024, 1024 * 1024);

        for enc in [
            ContentEncoding::Identity,
            ContentEncoding::Gzip,
            ContentEncoding::Deflate,
            ContentEncoding::Zstd,
        ] {
            let encoded = compress_response_body(enc, &payload).expect("compress");
            let wire_res = breakers
                .reserve(BreakerKind::InFlightRequests, encoded.len() as u64)
                .expect("wire reserve");
            let (decoded, decoded_res) = decompress_request_body(
                enc,
                Bytes::from(encoded),
                1024 * 1024,
                &breakers,
                Some(wire_res),
            )
            .expect("decompress");
            assert_eq!(decoded.as_ref(), payload.as_slice(), "encoding={enc}");
            assert_eq!(
                decoded_res.as_ref().map(MemoryReservation::bytes),
                Some(payload.len() as u64)
            );
            drop(decoded_res);
            assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
            assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
        }
    }

    #[test]
    fn content_encoding_parsing_supports_x_gzip_and_rejects_bad_or_stacked() {
        let mut h = HeaderMap::new();
        assert_eq!(
            parse_content_encoding(&h).unwrap(),
            ContentEncoding::Identity
        );

        h.insert(CONTENT_ENCODING, HeaderValue::from_static("x-gzip"));
        assert_eq!(parse_content_encoding(&h).unwrap(), ContentEncoding::Gzip);

        h.insert(CONTENT_ENCODING, HeaderValue::from_static("identity, ZSTD"));
        assert_eq!(parse_content_encoding(&h).unwrap(), ContentEncoding::Zstd);

        h.insert(CONTENT_ENCODING, HeaderValue::from_static("br"));
        let err = parse_content_encoding(&h).unwrap_err();
        assert!(matches!(err, CompressionError::UnsupportedEncoding(_)));
        assert_eq!(
            err.into_response().status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );

        h.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip, deflate"));
        let err = parse_content_encoding(&h).unwrap_err();
        assert!(matches!(err, CompressionError::UnsupportedEncoding(_)));
    }

    #[cfg(not(miri))] // zstd C FFI is unsupported by Miri
    #[test]
    fn decompression_bomb_rejected_with_413_and_429_without_leaking() {
        let big = vec![b'A'; 128 * 1024];

        for enc in [
            ContentEncoding::Gzip,
            ContentEncoding::Deflate,
            ContentEncoding::Zstd,
        ] {
            let compressed = Bytes::from(compress_response_body(enc, &big).expect("compress"));
            assert!(compressed.len() < 4096, "expected high compression ratio");

            // Exact limit succeeds.
            let ok_breakers = exact_breakers(1024 * 1024, 1024 * 1024);
            let wire_res = ok_breakers
                .reserve(BreakerKind::InFlightRequests, compressed.len() as u64)
                .unwrap();
            let (out, res) = decompress_request_body(
                enc,
                compressed.clone(),
                big.len() as u64,
                &ok_breakers,
                Some(wire_res),
            )
            .expect("exact limit must succeed");
            assert_eq!(out.len(), big.len());
            drop(res);
            assert_eq!(
                ok_breakers.estimated_bytes(BreakerKind::InFlightRequests),
                0
            );

            // One byte under decoded size triggers 413 immediately.
            let limit = (big.len() - 1) as u64;
            let wire_res = ok_breakers
                .reserve(BreakerKind::InFlightRequests, compressed.len() as u64)
                .unwrap();
            let err = decompress_request_body(
                enc,
                compressed.clone(),
                limit,
                &ok_breakers,
                Some(wire_res),
            )
            .unwrap_err();
            assert!(
                matches!(err, CompressionError::PayloadTooLarge { limit: l, .. } if l == limit),
                "enc={enc}, err={err}"
            );
            assert_eq!(err.into_response().status(), StatusCode::PAYLOAD_TOO_LARGE);
            assert_eq!(
                ok_breakers.estimated_bytes(BreakerKind::InFlightRequests),
                0
            );
            assert_eq!(ok_breakers.estimated_bytes(BreakerKind::Parent), 0);

            // Breaker smaller than decoded size trips 429 cleanly with zero leak.
            let tight_breakers = exact_breakers(1024 * 1024, 32 * 1024);
            let wire_res = tight_breakers
                .reserve(BreakerKind::InFlightRequests, compressed.len() as u64)
                .unwrap();
            let err = decompress_request_body(
                enc,
                compressed,
                1024 * 1024,
                &tight_breakers,
                Some(wire_res),
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    CompressionError::CircuitBreaking(QuorixError::CircuitBreaking { .. })
                ),
                "enc={enc}, err={err}"
            );
            assert_eq!(err.into_response().status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                tight_breakers.estimated_bytes(BreakerKind::InFlightRequests),
                0
            );
            assert_eq!(tight_breakers.estimated_bytes(BreakerKind::Parent), 0);
        }
    }

    #[test]
    #[cfg(not(miri))] // zstd C FFI is unsupported by Miri
    fn corrupt_compressed_payloads_return_400_parsing_exception() {
        let breakers = exact_breakers(1024 * 1024, 1024 * 1024);
        let garbage = Bytes::from_static(b"not valid compressed bytes!!!");

        for enc in [
            ContentEncoding::Gzip,
            ContentEncoding::Deflate,
            ContentEncoding::Zstd,
        ] {
            let err =
                decompress_request_body(enc, garbage.clone(), 4096, &breakers, None).unwrap_err();
            assert!(
                matches!(err, CompressionError::CorruptPayload { encoding, .. } if encoding == enc)
            );
            let resp = err.into_response();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let env: OpenSearchErrorEnvelope =
                serde_json::from_slice(resp.body().as_bytes()).expect("envelope");
            assert_eq!(env.error.error_type, "parsing_exception");
        }
    }

    #[test]
    fn accept_encoding_negotiation_and_vary_header() {
        assert_eq!(
            negotiate_response_encoding_str("gzip, deflate, zstd"),
            ContentEncoding::Gzip
        );
        assert_eq!(
            negotiate_response_encoding_str("deflate;q=0.5, zstd;q=0.9, gzip;q=0.8"),
            ContentEncoding::Zstd
        );
        assert_eq!(
            negotiate_response_encoding_str("gzip;q=0, deflate;q=0.4, *;q=0.8"),
            ContentEncoding::Zstd
        );
        assert_eq!(
            negotiate_response_encoding_str("zstd;q=0, gzip;q=0, *;q=0.5"),
            ContentEncoding::Deflate
        );
        assert_eq!(
            negotiate_response_encoding_str("br, identity;q=0.1"),
            ContentEncoding::Identity
        );
        assert_eq!(
            negotiate_response_encoding_str("x-gzip;q=1.0, deflate;q=0.5"),
            ContentEncoding::Gzip
        );
        assert_eq!(
            negotiate_response_encoding_str("zstd;q=1.5, deflate;q=0.3"),
            ContentEncoding::Deflate
        );
        assert_eq!(
            negotiate_response_encoding(&HeaderMap::new()),
            ContentEncoding::Identity
        );

        let mut headers = HeaderMap::new();
        append_vary_header(&mut headers, "Origin");
        append_vary_header(&mut headers, "Accept-Encoding");
        append_vary_header(&mut headers, "accept-encoding");
        assert_eq!(
            headers.get(VARY).and_then(|v| v.to_str().ok()),
            Some("Origin, Accept-Encoding")
        );
    }
}
