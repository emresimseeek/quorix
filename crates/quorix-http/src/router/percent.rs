//! Safe RFC 3986 path-segment percent-decoding with zero-copy ASCII fast-path.

use std::borrow::Cow;

use super::RouteError;

/// Decodes a single raw URI path segment that has already been split on `/`.
///
/// Segments without `%` borrow directly from the request slice with zero heap
/// allocations. Encoded `%2F` sequences decode to `/` inside the returned
/// segment without splitting it.
pub(crate) fn decode_segment<'req>(raw: &'req str) -> Result<Cow<'req, str>, RouteError> {
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'%') {
        return Ok(Cow::Borrowed(raw));
    }

    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            let hi = *bytes.get(i + 1).ok_or(RouteError::InvalidPercentEncoding)?;
            let lo = *bytes.get(i + 2).ok_or(RouteError::InvalidPercentEncoding)?;
            let hi_val = hex_val(hi).ok_or(RouteError::InvalidPercentEncoding)?;
            let lo_val = hex_val(lo).ok_or(RouteError::InvalidPercentEncoding)?;
            out.push((hi_val << 4) | lo_val);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }

    let decoded = String::from_utf8(out).map_err(|_| RouteError::InvalidUtf8)?;
    Ok(Cow::Owned(decoded))
}

/// Validates percent-encoding and UTF-8 for a raw segment without returning
/// an allocated value (used when rejecting over-depth paths accurately).
pub(crate) fn validate_segment(raw: &str) -> Result<(), RouteError> {
    let _ = decode_segment(raw)?;
    Ok(())
}

#[inline]
fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
