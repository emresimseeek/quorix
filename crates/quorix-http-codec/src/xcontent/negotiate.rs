//! Content negotiation (`?format=`, `Accept` with `q=` weights, request `Content-Type` mirror).

use hyper::HeaderMap;
use hyper::header::ACCEPT;
use quorix_common::{QuorixError, QuorixResult};

use super::XContentType;
use crate::content_type::SupportedContentType;

/// Parses a `?format=` query parameter value into an [`XContentType`].
pub fn parse_format_param(raw: &str) -> QuorixResult<XContentType> {
    let trimmed = raw.trim_ascii();
    if trimmed.eq_ignore_ascii_case("json") {
        Ok(XContentType::Json)
    } else if trimmed.eq_ignore_ascii_case("cbor") {
        Ok(XContentType::Cbor)
    } else if trimmed.eq_ignore_ascii_case("smile") {
        Ok(XContentType::Smile)
    } else if trimmed.eq_ignore_ascii_case("yaml") || trimmed.eq_ignore_ascii_case("yml") {
        Ok(XContentType::Yaml)
    } else {
        Err(QuorixError::NotAcceptable {
            reason: format!("Unsupported format parameter [{raw}]"),
        })
    }
}

/// Returns `true` if the request carries an `Accept` header.
#[must_use]
pub fn has_accept_header(headers: &HeaderMap) -> bool {
    headers.contains_key(ACCEPT)
}

/// Maps a request [`SupportedContentType`] to the default mirrored response [`XContentType`].
#[must_use]
pub const fn mirror_request_content_type(ct: SupportedContentType) -> XContentType {
    match ct {
        SupportedContentType::Json | SupportedContentType::Ndjson => XContentType::Json,
        SupportedContentType::Cbor => XContentType::Cbor,
        SupportedContentType::Smile => XContentType::Smile,
        SupportedContentType::Yaml => XContentType::Yaml,
    }
}

/// Parses the HTTP `Accept` header using RFC 9110 quality weights (`q=`).
///
/// Returns:
/// - `Some(Some(format))` when a concrete supported media type matched with `q > 0`.
/// - `Some(None)` when `Accept` matched only `*/*` (caller should mirror request `Content-Type`
///   or default to JSON).
/// - `None` when no `Accept` header is present or all supported types were excluded (`q=0`).
#[must_use]
pub fn parse_accept_header(headers: &HeaderMap) -> (bool, Option<XContentType>) {
    let mut saw_header = false;
    let mut best_q = 0.0f32;
    let mut best_specificity = 0u8;
    let mut best_type: Option<XContentType> = None;
    let mut wildcard_q = 0.0f32;

    for raw_val in headers.get_all(ACCEPT) {
        let Ok(header_str) = raw_val.to_str() else {
            continue;
        };
        saw_header = true;

        for range in header_str.split(',') {
            let range = range.trim_ascii();
            if range.is_empty() {
                continue;
            }
            let mut parts = range.split(';');
            let media = parts.next().unwrap_or("").trim_ascii();
            let mut q = 1.0f32;
            let mut valid_q = true;
            for param in parts {
                let param = param.trim_ascii();
                if let Some((k, v)) = param.split_once('=')
                    && k.trim_ascii().eq_ignore_ascii_case("q")
                {
                    match v.trim_ascii().parse::<f32>() {
                        Ok(parsed) if parsed.is_finite() && (0.0..=1.0).contains(&parsed) => {
                            q = parsed;
                        }
                        _ => {
                            valid_q = false;
                        }
                    }
                }
            }
            if !valid_q || q <= 0.0 {
                continue;
            }

            let matched = match_media_range(media);
            match matched {
                Some((ct, specificity)) => {
                    let better = q > best_q
                        || ((q - best_q).abs() < f32::EPSILON && specificity > best_specificity);
                    if better {
                        best_q = q;
                        best_specificity = specificity;
                        best_type = Some(ct);
                    }
                }
                None if media == "*/*" && q > wildcard_q => {
                    wildcard_q = q;
                }
                None => {}
            }
        }
    }

    if let Some(ct) = best_type
        && best_q >= wildcard_q
    {
        return (saw_header, Some(ct));
    }
    (saw_header, None)
}

fn match_media_range(media: &str) -> Option<(XContentType, u8)> {
    if media.eq_ignore_ascii_case("application/json") {
        Some((XContentType::Json, 2))
    } else if media.eq_ignore_ascii_case("application/cbor") {
        Some((XContentType::Cbor, 2))
    } else if media.eq_ignore_ascii_case("application/smile") {
        Some((XContentType::Smile, 2))
    } else if media.eq_ignore_ascii_case("application/yaml")
        || media.eq_ignore_ascii_case("application/x-yaml")
        || media.eq_ignore_ascii_case("text/yaml")
    {
        Some((XContentType::Yaml, 2))
    } else if media.eq_ignore_ascii_case("application/*") {
        Some((XContentType::Json, 1))
    } else {
        None
    }
}

/// Negotiates the response [`XContentType`] following OpenSearch 3.10.1 precedence:
/// 1. `?format=` query parameter override
/// 2. `Accept` header (quality weights `q=`)
/// 3. Mirror request `Content-Type` when `Accept` is absent or only `*/*`
/// 4. Default [`XContentType::Json`]
pub fn negotiate_response_content_type(
    format_param: Option<&str>,
    headers: &HeaderMap,
    request_content_type: Option<SupportedContentType>,
) -> QuorixResult<XContentType> {
    if let Some(fmt) = format_param
        && !fmt.trim_ascii().is_empty()
    {
        return parse_format_param(fmt);
    }

    let (_has_accept, accept_choice) = parse_accept_header(headers);
    if let Some(ct) = accept_choice {
        return Ok(ct);
    }

    if let Some(req_ct) = request_content_type {
        return Ok(mirror_request_content_type(req_ct));
    }

    Ok(XContentType::Json)
}
