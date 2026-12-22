//! Pure-Rust AWS Signature Version 4 (`AWS4-HMAC-SHA256`) request signer using `ring`.

use std::collections::BTreeMap;
use std::fmt;

use jiff::Timestamp;
use ring::{digest, hmac};
use zeroize::Zeroizing;

/// AWS IAM credentials held transiently in zeroizing memory for SigV4 signing.
#[derive(Clone)]
pub struct AwsCredentials {
    /// AWS access key ID (`AKIA...` or `ASIA...`).
    pub access_key_id: String,
    /// AWS secret access key (zeroized on drop).
    pub secret_key: Zeroizing<String>,
    /// Optional STS temporary session token (zeroized on drop).
    pub session_token: Option<Zeroizing<String>>,
}

impl AwsCredentials {
    /// Constructs AWS credentials with zeroizing secret buffers.
    #[must_use]
    pub fn new(
        access_key_id: impl Into<String>,
        secret_key: impl Into<String>,
        session_token: Option<String>,
    ) -> Self {
        Self {
            access_key_id: access_key_id.into(),
            secret_key: Zeroizing::new(secret_key.into()),
            session_token: session_token.map(Zeroizing::new),
        }
    }
}

impl fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_key", &"[REDACTED]")
            .field("has_session_token", &self.session_token.as_ref().is_some())
            .finish()
    }
}

/// Headers produced by signing an outbound AWS request with SigV4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigV4SignedHeaders {
    /// `Authorization: AWS4-HMAC-SHA256 ...` header value.
    pub authorization: String,
    /// `x-amz-date` timestamp (`YYYYMMDDTHHMMSSZ`).
    pub amz_date: String,
    /// Lowercase hex SHA-256 hash of the request payload.
    pub content_sha256: String,
    /// Optional `x-amz-security-token` value when STS credentials are used.
    pub security_token: Option<String>,
    /// Semicolon-delimited lowercase signed header names.
    pub signed_headers: String,
}

/// Formats the current UTC timestamp in AWS SigV4 basic format (`YYYYMMDDTHHMMSSZ`).
#[must_use]
pub fn format_amz_date_now() -> String {
    format_amz_date(Timestamp::now())
}

/// Formats a [`Timestamp`] in AWS SigV4 basic format (`YYYYMMDDTHHMMSSZ`).
#[must_use]
pub fn format_amz_date(ts: Timestamp) -> String {
    let dt = ts.to_zoned_datetime(jiff::tz::TimeZone::UTC).datetime();
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
        dt.year(),
        dt.month(),
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second()
    )
}

/// Computes lowercase hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = digest::digest(&digest::SHA256, bytes);
    hex_encode(digest.as_ref())
}

/// Derives an AWS SigV4 signing key (`AWS4{secret}` -> date -> region -> service -> `aws4_request`).
#[must_use]
pub fn derive_signing_key(secret_key: &str, date: &str, region: &str, service: &str) -> [u8; 32] {
    let initial = Zeroizing::new(format!("AWS4{secret_key}"));
    let k_date = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, initial.as_bytes()),
        date.as_bytes(),
    );
    let k_region = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, k_date.as_ref()),
        region.as_bytes(),
    );
    let k_service = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, k_region.as_ref()),
        service.as_bytes(),
    );
    let k_signing = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, k_service.as_ref()),
        b"aws4_request",
    );
    let mut out = [0u8; 32];
    out.copy_from_slice(k_signing.as_ref());
    out
}

/// Signs an HTTP request using AWS Signature Version 4.
///
/// The caller provides `method`, `path`, `query`, `host`, `headers` (non-auth headers to include),
/// `payload`, `region`, `service`, `creds`, and an explicit `amz_date` (`YYYYMMDDTHHMMSSZ`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn sign_request(
    method: &str,
    path: &str,
    query: &str,
    host: &str,
    headers: &BTreeMap<String, String>,
    payload: &[u8],
    region: &str,
    service: &str,
    creds: &AwsCredentials,
    amz_date: &str,
) -> SigV4SignedHeaders {
    let date = &amz_date[..8.min(amz_date.len())];
    let content_sha256 = sha256_hex(payload);

    let mut canonical_map: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in headers {
        let lower = k.to_ascii_lowercase();
        if lower == "authorization" {
            continue;
        }
        canonical_map.insert(lower, collapse_whitespace(v.trim()));
    }
    canonical_map.insert("host".to_owned(), host.trim().to_owned());
    canonical_map.insert("x-amz-date".to_owned(), amz_date.to_owned());
    canonical_map.insert("x-amz-content-sha256".to_owned(), content_sha256.clone());
    let security_token = creds.session_token.as_ref().map(|t| t.as_str().to_owned());
    if let Some(ref token) = security_token {
        canonical_map.insert("x-amz-security-token".to_owned(), token.trim().to_owned());
    }

    let mut canonical_headers = String::new();
    let mut signed_header_names = Vec::with_capacity(canonical_map.len());
    for (k, v) in &canonical_map {
        canonical_headers.push_str(k);
        canonical_headers.push(':');
        canonical_headers.push_str(v);
        canonical_headers.push('\n');
        signed_header_names.push(k.as_str());
    }
    let signed_headers = signed_header_names.join(";");

    let canonical_uri = encode_canonical_uri(path);
    let canonical_query = encode_canonical_query(query);
    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.to_ascii_uppercase(),
        canonical_uri,
        canonical_query,
        canonical_headers,
        signed_headers,
        content_sha256
    );

    let scope = format!("{date}/{region}/{service}/aws4_request");
    let canonical_hash = sha256_hex(canonical_request.as_bytes());
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{canonical_hash}");

    let signing_key = derive_signing_key(creds.secret_key.as_str(), date, region, service);
    let sig = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, &signing_key),
        string_to_sign.as_bytes(),
    );
    let sig_hex = hex_encode(sig.as_ref());

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={sig_hex}",
        creds.access_key_id
    );

    SigV4SignedHeaders {
        authorization,
        amz_date: amz_date.to_owned(),
        content_sha256,
        security_token,
        signed_headers,
    }
}

fn encode_canonical_uri(path: &str) -> String {
    let p = if path.is_empty() { "/" } else { path };
    let mut out = String::with_capacity(p.len());
    for b in p.bytes() {
        if is_unreserved(b) || b == b'/' {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper_digit(b >> 4));
            out.push(hex_upper_digit(b & 0x0f));
        }
    }
    out
}

fn encode_canonical_query(query: &str) -> String {
    if query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<(String, String)> = query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            (rfc3986_encode(k), rfc3986_encode(v))
        })
        .collect();
    pairs.sort();
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

fn rfc3986_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if is_unreserved(b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper_digit(b >> 4));
            out.push(hex_upper_digit(b & 0x0f));
        }
    }
    out
}

fn is_unreserved(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_upper_digit(nibble: u8) -> char {
    const LUT: &[u8; 16] = b"0123456789ABCDEF";
    LUT[(nibble & 0x0f) as usize] as char
}
