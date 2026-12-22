//! Chained OpenSearch 3.10.1-compatible authentication domains.
//!
//! Provides:
//! - [`AuthRequestContext`], [`AuthDomainConfig`], and [`AuthDomainChain`] evaluating enabled
//!   domains in ascending `order` with fail-closed `401`/`403` error envelopes.
//! - [`ApiKeyAuthenticator`] (`Authorization: ApiKey <base64(id:secret)>`) with constant-time
//!   SHA-256 verification, expiry via [`QuorixClock`], revocation, and scoped role/tenant limits.
//! - [`JwtOidcAuthenticator`] (`HS256`/`HS384`/`HS512`, `RS256`, `ES256`) with [`JwksCache`]
//!   live `kid` rotation and `exp`/`nbf`/`iss`/`aud` validation.
//! - [`SamlAuthenticator`] for base64-encoded SAML 2.0 XML assertions with digest/signature
//!   verification, `Conditions` time bounds, `Audience`, and replay-ID protection.
//! - [`LdapAuthenticator`] with pluggable [`LdapDirectoryClient`] and [`SecretProvider`]
//!   indirection (never hardcoding or logging plaintext bind secrets).
//! - [`SigV4Authenticator`] implementing AWS Signature Version 4 canonical requests, signing-key
//!   derivation, constant-time HMAC verification, and `±15 min` clock-skew checks.
//! - [`ClientCertAuthenticator`] and [`ProxyAuthenticator`] with trusted-proxy IP checks.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::net::IpAddr;
use std::sync::{Arc, RwLock};

use quorix_common::{OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixClock, RootCause};
use ring::digest::{SHA256, digest};
use ring::hmac;
use ring::signature::{ECDSA_P256_SHA256_FIXED, RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::freshness::SECURITY_EXCEPTION_TYPE;
use crate::rbac::UserIdentity;

/// Default allowed clock skew for JWT and SAML timestamps (seconds).
pub const DEFAULT_AUTH_CLOCK_SKEW_SECS: u64 = 60;

/// Default allowed clock skew for AWS SigV4 timestamps (seconds = 15 minutes).
pub const DEFAULT_SIGV4_MAX_CLOCK_SKEW_SECS: u64 = 900;

/// Maximum number of SAML assertion IDs retained in the replay-protection set.
pub const DEFAULT_SAML_MAX_REPLAY_IDS: usize = 16_384;

/// Maximum accepted SAML XML payload length in bytes to prevent DoS allocations.
const MAX_SAML_XML_BYTES: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// Internal encoding & constant-time helpers (100% safe Rust, no extra crates)
// ---------------------------------------------------------------------------

/// Constant-time slice equality check for secrets, hashes, and signatures.
#[inline]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Lowercase hex encoding helper.
#[must_use]
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Hex decoding helper (accepts upper and lower case ASCII hex).
fn hex_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err("hex string must have even length");
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(chunk[0]).ok_or("invalid hex character")?;
        let lo = hex_nibble(chunk[1]).ok_or("invalid hex character")?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Encodes bytes using standard RFC 4648 base64 with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    base64_encode_with_table(input, TABLE, true)
}

/// Encodes bytes using RFC 4648 base64url without padding (used for JWT/JWS).
pub fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    base64_encode_with_table(input, TABLE, false)
}

fn base64_encode_with_table(input: &[u8], table: &[u8; 64], pad: bool) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(table[((n >> 18) & 0x3f) as usize] as char);
        out.push(table[((n >> 12) & 0x3f) as usize] as char);
        out.push(table[((n >> 6) & 0x3f) as usize] as char);
        out.push(table[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(table[((n >> 18) & 0x3f) as usize] as char);
            out.push(table[((n >> 12) & 0x3f) as usize] as char);
            if pad {
                out.push('=');
                out.push('=');
            }
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(table[((n >> 18) & 0x3f) as usize] as char);
            out.push(table[((n >> 12) & 0x3f) as usize] as char);
            out.push(table[((n >> 6) & 0x3f) as usize] as char);
            if pad {
                out.push('=');
            }
        }
        _ => {}
    }
    out
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    base64_decode_bytes(&clean, false)
}

/// Decodes RFC 4648 base64url (with or without `=` padding).
pub fn base64url_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    base64_decode_bytes(input.as_bytes(), true)
}

fn base64_decode_bytes(bytes: &[u8], url_safe: bool) -> Result<Vec<u8>, &'static str> {
    let trimmed = match bytes.iter().rposition(|&b| b != b'=') {
        Some(idx) => &bytes[..=idx],
        None => return Ok(Vec::new()),
    };
    if trimmed.len() % 4 == 1 {
        return Err("invalid base64 length");
    }
    let mut out = Vec::with_capacity((trimmed.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= trimmed.len() {
        let a = b64_val(trimmed[i], url_safe).ok_or("invalid base64 character")?;
        let b = b64_val(trimmed[i + 1], url_safe).ok_or("invalid base64 character")?;
        let c = b64_val(trimmed[i + 2], url_safe).ok_or("invalid base64 character")?;
        let d = b64_val(trimmed[i + 3], url_safe).ok_or("invalid base64 character")?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
        i += 4;
    }
    match trimmed.len() - i {
        2 => {
            let a = b64_val(trimmed[i], url_safe).ok_or("invalid base64 character")?;
            let b = b64_val(trimmed[i + 1], url_safe).ok_or("invalid base64 character")?;
            out.push((a << 2) | (b >> 4));
        }
        3 => {
            let a = b64_val(trimmed[i], url_safe).ok_or("invalid base64 character")?;
            let b = b64_val(trimmed[i + 1], url_safe).ok_or("invalid base64 character")?;
            let c = b64_val(trimmed[i + 2], url_safe).ok_or("invalid base64 character")?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        }
        _ => {}
    }
    Ok(out)
}

#[inline]
fn b64_val(b: u8, url_safe: bool) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' if !url_safe => Some(62),
        b'/' if !url_safe => Some(63),
        b'-' if url_safe => Some(62),
        b'_' if url_safe => Some(63),
        _ => None,
    }
}

/// Computes SHA-256 of `bytes` and returns a 32-byte array.
fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let d = digest(&SHA256, bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_ref());
    out
}

/// Computes lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&sha256_bytes(bytes))
}

/// Parses an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS(.fff)?Z` or SigV4 `YYYYMMDDTHHMMSSZ`)
/// into Unix epoch seconds.
fn parse_utc_timestamp_secs(s: &str) -> Result<u64, &'static str> {
    let s = s.trim();
    let (year, month, day, hour, min, sec) =
        if s.len() == 16 && s.ends_with('Z') && s.as_bytes()[8] == b'T' {
            // AWS SigV4 basic format: YYYYMMDDTHHMMSSZ
            (
                parse_digits(&s[0..4])?,
                parse_digits(&s[4..6])?,
                parse_digits(&s[6..8])?,
                parse_digits(&s[9..11])?,
                parse_digits(&s[11..13])?,
                parse_digits(&s[13..15])?,
            )
        } else {
            // Extended ISO-8601 format: YYYY-MM-DDTHH:MM:SS(.frac)?Z
            let body = s.strip_suffix('Z').ok_or("timestamp must end with Z")?;
            let main = body.split('.').next().unwrap_or(body);
            if main.len() != 19
                || main.as_bytes()[4] != b'-'
                || main.as_bytes()[7] != b'-'
                || main.as_bytes()[10] != b'T'
                || main.as_bytes()[13] != b':'
                || main.as_bytes()[16] != b':'
            {
                return Err("invalid ISO-8601 UTC timestamp");
            }
            (
                parse_digits(&main[0..4])?,
                parse_digits(&main[5..7])?,
                parse_digits(&main[8..10])?,
                parse_digits(&main[11..13])?,
                parse_digits(&main[14..16])?,
                parse_digits(&main[17..19])?,
            )
        };

    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || hour > 23
        || min > 59
        || sec > 59
        || year < 1970
    {
        return Err("timestamp component out of range");
    }

    let mut days: u64 = 0;
    for y in 1970..year {
        days += if is_leap_year(y) { 366 } else { 365 };
    }
    for m in 1..month {
        days += u64::from(days_in_month(year, m));
    }
    days += u64::from(day - 1);
    Ok(days * 86_400 + u64::from(hour) * 3_600 + u64::from(min) * 60 + u64::from(sec))
}

fn parse_digits(s: &str) -> Result<u32, &'static str> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("expected ASCII digits");
    }
    s.parse::<u32>().map_err(|_| "digit overflow")
}

const fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Core request/domain chain types
// ---------------------------------------------------------------------------

/// HTTP request context passed through [`AuthDomainChain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthRequestContext {
    /// Request headers (matched case-insensitively by [`Self::header`]).
    pub headers: BTreeMap<String, String>,
    /// HTTP method (e.g., `"GET"`, `"POST"`).
    pub method: String,
    /// Request path (e.g., `"/orders/_search"`).
    pub path: String,
    /// Raw query string without leading `?`.
    pub query: String,
    /// Lowercase hex SHA-256 of the request body.
    pub body_sha256_hex: String,
    /// Optional verified TLS client certificate subject DN.
    pub client_cert_dn: Option<String>,
    /// Peer remote IP address.
    pub remote_ip: IpAddr,
}

impl AuthRequestContext {
    /// Looks up a header value case-insensitively.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Errors emitted by authentication domains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthDomainError {
    /// No enabled authentication domain authenticated the request.
    MissingCredentials,
    /// Credentials were present but invalid.
    InvalidCredentials(String),
    /// Token, API key, assertion, or signature timestamp is expired or not yet valid.
    Expired(String),
    /// API key or credential has been revoked.
    Revoked(String),
    /// SAML assertion ID or `InResponseTo` was replayed.
    ReplayDetected(String),
    /// Proxy authentication header came from an untrusted remote IP.
    UntrustedProxy(IpAddr),
    /// Cryptographic signature or digest verification failed.
    InvalidSignature(String),
    /// Malformed token or XML payload.
    InvalidToken(String),
    /// Request is valid structurally but forbidden by policy (e.g., audience mismatch).
    Forbidden(String),
    /// Required secret could not be retrieved from [`SecretProvider`].
    SecretUnavailable(String),
}

impl AuthDomainError {
    /// Returns the HTTP status code associated with this error (`401` or `403`).
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::UntrustedProxy(_) | Self::Forbidden(_) => 403,
            Self::MissingCredentials
            | Self::InvalidCredentials(_)
            | Self::Expired(_)
            | Self::Revoked(_)
            | Self::ReplayDetected(_)
            | Self::InvalidSignature(_)
            | Self::InvalidToken(_)
            | Self::SecretUnavailable(_) => 401,
        }
    }

    /// Converts this error into an OpenSearch-compatible error envelope.
    #[must_use]
    pub fn to_opensearch_envelope(&self) -> OpenSearchErrorEnvelope {
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new(SECURITY_EXCEPTION_TYPE, self.to_string()),
                None,
            ),
            status: self.status_code(),
        }
    }
}

impl fmt::Display for AuthDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCredentials => write!(f, "Unauthorized: no authentication domain matched"),
            Self::InvalidCredentials(msg) => write!(f, "Invalid credentials: {msg}"),
            Self::Expired(msg) => write!(f, "Credential expired: {msg}"),
            Self::Revoked(msg) => write!(f, "Credential revoked: {msg}"),
            Self::ReplayDetected(msg) => write!(f, "Replay detected: {msg}"),
            Self::UntrustedProxy(ip) => {
                write!(f, "Proxy authentication rejected from untrusted IP {ip}")
            }
            Self::InvalidSignature(msg) => write!(f, "Signature verification failed: {msg}"),
            Self::InvalidToken(msg) => write!(f, "Invalid authentication token: {msg}"),
            Self::Forbidden(msg) => write!(f, "Authentication forbidden: {msg}"),
            Self::SecretUnavailable(msg) => write!(f, "Secret provider error: {msg}"),
        }
    }
}

impl std::error::Error for AuthDomainError {}

/// Result of attempting a single authentication domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthOutcome {
    /// Request authenticated successfully.
    Authenticated(UserIdentity),
    /// Domain does not apply to this request (chain should continue).
    NotApplicable,
    /// Domain matched the request but rejected credentials.
    Rejected(AuthDomainError),
}

/// Supported HTTP authenticator kinds matching OpenSearch 3.10.1 config semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HttpAuthenticatorKind {
    ApiKey,
    Jwt,
    Oidc,
    Saml,
    Ldap,
    SigV4,
    ClientCert,
    Proxy,
    Basic,
}

/// Supported authentication backend kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthBackendKind {
    Internal,
    Jwt,
    Oidc,
    Saml,
    Ldap,
    AwsIam,
    Noop,
}

/// Configuration metadata for one domain in [`AuthDomainChain`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthDomainConfig {
    /// Unique domain identifier.
    pub name: String,
    /// Evaluation priority (lower runs first).
    pub order: u32,
    /// Whether this domain emits a `WWW-Authenticate` challenge when unauthenticated.
    pub challenge: bool,
    /// Whether this domain participates in evaluation.
    pub enabled: bool,
    /// HTTP authenticator type.
    pub http_authenticator: HttpAuthenticatorKind,
    /// Authentication backend type.
    pub backend: AuthBackendKind,
}

/// Trait implemented by pluggable authentication domain evaluators.
pub trait AuthDomainAuthenticator: Send + Sync {
    /// Returns the domain's configured name.
    fn name(&self) -> &str;

    /// Attempts to authenticate `ctx`.
    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome;
}

/// Ordered chain of configured authentication domains.
pub struct AuthDomainChain {
    domains: Vec<(AuthDomainConfig, Arc<dyn AuthDomainAuthenticator>)>,
}

impl fmt::Debug for AuthDomainChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let configs: Vec<&AuthDomainConfig> = self.domains.iter().map(|(c, _)| c).collect();
        f.debug_struct("AuthDomainChain")
            .field("domains", &configs)
            .finish()
    }
}

impl AuthDomainChain {
    /// Creates an [`AuthDomainChain`] sorted deterministically by `(order, name)`.
    #[must_use]
    pub fn new(mut domains: Vec<(AuthDomainConfig, Arc<dyn AuthDomainAuthenticator>)>) -> Self {
        domains.sort_by(|(a, _), (b, _)| a.order.cmp(&b.order).then_with(|| a.name.cmp(&b.name)));
        Self { domains }
    }

    /// Returns the sorted domain configurations.
    #[must_use]
    pub fn configs(&self) -> Vec<&AuthDomainConfig> {
        self.domains.iter().map(|(c, _)| c).collect()
    }

    /// Evaluates enabled domains in ascending `order`, stopping on first success.
    pub fn authenticate(&self, ctx: &AuthRequestContext) -> Result<UserIdentity, AuthDomainError> {
        self.authenticate_with_domain(ctx).map(|(_, id)| id)
    }

    /// Evaluates enabled domains and returns `(domain_name, UserIdentity)` on success.
    pub fn authenticate_with_domain(
        &self,
        ctx: &AuthRequestContext,
    ) -> Result<(String, UserIdentity), AuthDomainError> {
        let mut first_rejection: Option<AuthDomainError> = None;

        for (cfg, auth) in &self.domains {
            if !cfg.enabled {
                continue;
            }
            match auth.authenticate(ctx) {
                AuthOutcome::Authenticated(mut identity) => {
                    if identity.host.is_none() {
                        identity.host = Some(ctx.remote_ip.to_string());
                    }
                    return Ok((cfg.name.clone(), identity));
                }
                AuthOutcome::NotApplicable => {}
                AuthOutcome::Rejected(err) => {
                    if first_rejection.is_none() {
                        first_rejection = Some(err);
                    }
                }
            }
        }

        Err(first_rejection.unwrap_or(AuthDomainError::MissingCredentials))
    }
}

// ---------------------------------------------------------------------------
// 1. API Keys (ApiKeyAuthenticator)
// ---------------------------------------------------------------------------

/// Role and tenant restrictions bound to an API key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiKeyScope {
    /// If non-empty, restricts the authenticated identity's `backend_roles` to this list.
    pub allowed_roles: Vec<String>,
    /// If non-empty, records allowed tenant names on the identity attributes.
    pub allowed_tenants: Vec<String>,
}

/// Stored API key record (holds only the SHA-256 hash of the secret, never plaintext).
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKeyRecord {
    /// Public key identifier.
    pub id: String,
    /// SHA-256 hash of the raw secret.
    pub secret_hash: [u8; 32],
    /// Principal username associated with this key.
    pub username: String,
    /// Principal backend roles.
    pub backend_roles: Vec<String>,
    /// Additional identity attributes.
    pub attributes: BTreeMap<String, String>,
    /// Optional Unix epoch expiration timestamp in milliseconds.
    pub expires_at_ms: Option<u64>,
    /// Revocation flag.
    pub revoked: bool,
    /// Optional role/tenant scope limits.
    pub scope: ApiKeyScope,
}

impl fmt::Debug for ApiKeyRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiKeyRecord")
            .field("id", &self.id)
            .field("secret_hash", &"[REDACTED]")
            .field("username", &self.username)
            .field("backend_roles", &self.backend_roles)
            .field("expires_at_ms", &self.expires_at_ms)
            .field("revoked", &self.revoked)
            .field("scope", &self.scope)
            .finish()
    }
}

/// Authenticates `Authorization: ApiKey <base64(id:secret)>` headers.
pub struct ApiKeyAuthenticator {
    name: String,
    clock: Arc<dyn QuorixClock>,
    keys: RwLock<HashMap<String, ApiKeyRecord>>,
}

impl fmt::Debug for ApiKeyAuthenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.keys.read().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("ApiKeyAuthenticator")
            .field("name", &self.name)
            .field("key_count", &count)
            .finish()
    }
}

impl ApiKeyAuthenticator {
    /// Creates an empty [`ApiKeyAuthenticator`].
    #[must_use]
    pub fn new(name: impl Into<String>, clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            name: name.into(),
            clock,
            keys: RwLock::new(HashMap::new()),
        }
    }

    /// Registers an API key with the given plaintext secret (stored only as SHA-256 hash) and
    /// returns the encoded `base64(id:secret)` token suitable for `Authorization: ApiKey <token>`.
    pub fn register_key(
        &self,
        id: impl Into<String>,
        secret: &str,
        username: impl Into<String>,
        backend_roles: Vec<String>,
        ttl_ms: Option<u64>,
        scope: ApiKeyScope,
    ) -> Zeroizing<String> {
        let id = id.into();
        let secret_hash = sha256_bytes(secret.as_bytes());
        let expires_at_ms = ttl_ms.map(|ttl| self.clock.now_unix_ms().saturating_add(ttl));
        let record = ApiKeyRecord {
            id: id.clone(),
            secret_hash,
            username: username.into(),
            backend_roles,
            attributes: BTreeMap::new(),
            expires_at_ms,
            revoked: false,
            scope,
        };
        if let Ok(mut guard) = self.keys.write() {
            guard.insert(id.clone(), record);
        }
        let raw = Zeroizing::new(format!("{id}:{secret}"));
        Zeroizing::new(base64_encode(raw.as_bytes()))
    }

    /// Inserts a pre-built [`ApiKeyRecord`].
    pub fn insert_record(&self, record: ApiKeyRecord) {
        if let Ok(mut guard) = self.keys.write() {
            guard.insert(record.id.clone(), record);
        }
    }

    /// Marks the API key `id` as revoked. Returns `true` if the key existed.
    pub fn revoke_key(&self, id: &str) -> bool {
        if let Ok(mut guard) = self.keys.write()
            && let Some(rec) = guard.get_mut(id)
        {
            rec.revoked = true;
            return true;
        }
        false
    }
}

impl AuthDomainAuthenticator for ApiKeyAuthenticator {
    fn name(&self) -> &str {
        &self.name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(auth_header) = ctx.header("authorization") else {
            return AuthOutcome::NotApplicable;
        };
        let Some(token) = auth_header
            .strip_prefix("ApiKey ")
            .or_else(|| auth_header.strip_prefix("apikey "))
        else {
            return AuthOutcome::NotApplicable;
        };

        let decoded = match base64_decode(token.trim()) {
            Ok(b) => Zeroizing::new(b),
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };
        let decoded_str = match std::str::from_utf8(&decoded) {
            Ok(s) => s,
            Err(_) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                    "API key payload is not valid UTF-8".to_string(),
                ));
            }
        };
        let Some((id, secret)) = decoded_str.split_once(':') else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "API key must be formatted as id:secret".to_string(),
            ));
        };

        let presented_hash = sha256_bytes(secret.as_bytes());
        let record = match self.keys.read() {
            Ok(guard) => match guard.get(id) {
                Some(r) => r.clone(),
                None => {
                    return AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(
                        "unknown API key id".to_string(),
                    ));
                }
            },
            Err(_) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(
                    "API key store lock poisoned".to_string(),
                ));
            }
        };

        if !ct_eq(&presented_hash, &record.secret_hash) {
            return AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(
                "API key secret mismatch".to_string(),
            ));
        }
        if record.revoked {
            return AuthOutcome::Rejected(AuthDomainError::Revoked(format!(
                "API key '{id}' has been revoked"
            )));
        }
        if let Some(exp_ms) = record.expires_at_ms
            && self.clock.now_unix_ms() >= exp_ms
        {
            return AuthOutcome::Rejected(AuthDomainError::Expired(format!(
                "API key '{id}' expired"
            )));
        }

        let roles = if record.scope.allowed_roles.is_empty() {
            record.backend_roles
        } else {
            record.scope.allowed_roles
        };
        let mut identity = UserIdentity::new(record.username)
            .with_backend_roles(roles)
            .with_attribute("auth_type", "api_key")
            .with_attribute("api_key_id", record.id);
        for (k, v) in record.attributes {
            identity.attributes.insert(k, v);
        }
        if !record.scope.allowed_tenants.is_empty() {
            identity.attributes.insert(
                "api_key_tenants".to_string(),
                record.scope.allowed_tenants.join(","),
            );
        }
        AuthOutcome::Authenticated(identity)
    }
}

// ---------------------------------------------------------------------------
// 2. JWT & OIDC (JwtOidcAuthenticator + JwksCache)
// ---------------------------------------------------------------------------

/// Supported JWS signing algorithms for JWT/OIDC tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JwtAlgorithm {
    /// HMAC with SHA-256.
    HS256,
    /// HMAC with SHA-384.
    HS384,
    /// HMAC with SHA-512.
    HS512,
    /// RSASSA-PKCS1-v1_5 with SHA-256.
    RS256,
    /// ECDSA using P-256 and SHA-256 (IEEE P1363 fixed 64-byte signature per RFC 7515).
    ES256,
}

impl JwtAlgorithm {
    fn from_header(alg: &str) -> Option<Self> {
        match alg {
            "HS256" => Some(Self::HS256),
            "HS384" => Some(Self::HS384),
            "HS512" => Some(Self::HS512),
            "RS256" => Some(Self::RS256),
            "ES256" => Some(Self::ES256),
            _ => None,
        }
    }

    /// Returns the JWA string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HS256 => "HS256",
            Self::HS384 => "HS384",
            Self::HS512 => "HS512",
            Self::RS256 => "RS256",
            Self::ES256 => "ES256",
        }
    }
}

/// Key material stored inside [`JwksCache`].
#[derive(Clone)]
pub enum JwkKeyMaterial {
    /// Shared symmetric HMAC secret (zeroized on drop).
    Hmac(Zeroizing<Vec<u8>>),
    /// DER-encoded RSA public key (`PKCS#1 RSAPublicKey` as expected by `ring`).
    RsaPkcs1Der(Vec<u8>),
    /// Uncompressed SEC1 EC P-256 public key bytes (`0x04 || X || Y`, 65 bytes).
    EcP256Uncompressed(Vec<u8>),
}

impl fmt::Debug for JwkKeyMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hmac(_) => write!(f, "Hmac([REDACTED])"),
            Self::RsaPkcs1Der(b) => write!(f, "RsaPkcs1Der({} bytes)", b.len()),
            Self::EcP256Uncompressed(b) => write!(f, "EcP256Uncompressed({} bytes)", b.len()),
        }
    }
}

/// Single JWK entry indexed by `kid`.
#[derive(Debug, Clone)]
pub struct JwkKey {
    /// Key ID (`kid` header parameter).
    pub kid: String,
    /// Allowed algorithm for this key.
    pub algorithm: JwtAlgorithm,
    /// Cryptographic key material.
    pub material: JwkKeyMaterial,
}

/// Thread-safe JWKS key cache supporting live key rotation (`kid` v1 -> v2).
#[derive(Default)]
pub struct JwksCache {
    keys: RwLock<HashMap<String, JwkKey>>,
}

impl fmt::Debug for JwksCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kids: Vec<String> = self
            .keys
            .read()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default();
        f.debug_struct("JwksCache").field("kids", &kids).finish()
    }
}

impl JwksCache {
    /// Creates a [`JwksCache`] initialized with `initial_keys`.
    #[must_use]
    pub fn new(initial_keys: Vec<JwkKey>) -> Self {
        let map = initial_keys
            .into_iter()
            .map(|k| (k.kid.clone(), k))
            .collect();
        Self {
            keys: RwLock::new(map),
        }
    }

    /// Inserts or replaces a single key by `kid`.
    pub fn insert_key(&self, key: JwkKey) {
        if let Ok(mut guard) = self.keys.write() {
            guard.insert(key.kid.clone(), key);
        }
    }

    /// Atomically replaces the entire cached key set (live JWKS rotation).
    pub fn rotate_keys(&self, new_keys: Vec<JwkKey>) {
        let next = new_keys.into_iter().map(|k| (k.kid.clone(), k)).collect();
        if let Ok(mut guard) = self.keys.write() {
            *guard = next;
        }
    }

    /// Removes a key by `kid`.
    pub fn remove_key(&self, kid: &str) -> bool {
        self.keys
            .write()
            .map(|mut g| g.remove(kid).is_some())
            .unwrap_or(false)
    }

    /// Looks up a key by `kid`.
    #[must_use]
    pub fn get_key(&self, kid: &str) -> Option<JwkKey> {
        self.keys.read().ok()?.get(kid).cloned()
    }

    fn single_key_for_alg(&self, alg: JwtAlgorithm) -> Option<JwkKey> {
        let guard = self.keys.read().ok()?;
        let mut iter = guard.values().filter(|k| k.algorithm == alg);
        let first = iter.next()?.clone();
        if iter.next().is_some() {
            None
        } else {
            Some(first)
        }
    }

    /// Returns the number of cached keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Returns `true` if no keys are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Configuration for [`JwtOidcAuthenticator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JwtConfig {
    /// Domain name reported in [`AuthDomainChain`].
    pub domain_name: String,
    /// Expected `iss` claim (when `Some`).
    pub issuer: Option<String>,
    /// Expected `aud` claim (when `Some`).
    pub audience: Option<String>,
    /// Claim key mapped to [`UserIdentity::username`] (default `"sub"`).
    pub subject_key: String,
    /// Claim key mapped to [`UserIdentity::backend_roles`] (default `"roles"`).
    pub roles_key: String,
    /// Clock skew leeway in seconds.
    pub clock_skew_secs: u64,
    /// Allowed JWS algorithms.
    pub allowed_algorithms: Vec<JwtAlgorithm>,
}

impl Default for JwtConfig {
    fn default() -> Self {
        Self {
            domain_name: "jwt_oidc".to_string(),
            issuer: None,
            audience: None,
            subject_key: "sub".to_string(),
            roles_key: "roles".to_string(),
            clock_skew_secs: DEFAULT_AUTH_CLOCK_SKEW_SECS,
            allowed_algorithms: vec![
                JwtAlgorithm::HS256,
                JwtAlgorithm::HS384,
                JwtAlgorithm::HS512,
                JwtAlgorithm::RS256,
                JwtAlgorithm::ES256,
            ],
        }
    }
}

/// Authenticates `Authorization: Bearer <jwt>` tokens against a [`JwksCache`].
pub struct JwtOidcAuthenticator {
    config: JwtConfig,
    jwks: Arc<JwksCache>,
    clock: Arc<dyn QuorixClock>,
}

impl fmt::Debug for JwtOidcAuthenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JwtOidcAuthenticator")
            .field("config", &self.config)
            .field("jwks", &self.jwks)
            .finish()
    }
}

impl JwtOidcAuthenticator {
    /// Creates a new [`JwtOidcAuthenticator`].
    #[must_use]
    pub fn new(config: JwtConfig, jwks: Arc<JwksCache>, clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            config,
            jwks,
            clock,
        }
    }

    /// Returns a reference to the backing [`JwksCache`] for live key rotation.
    #[must_use]
    pub fn jwks(&self) -> &Arc<JwksCache> {
        &self.jwks
    }
}

impl AuthDomainAuthenticator for JwtOidcAuthenticator {
    fn name(&self) -> &str {
        &self.config.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(auth_header) = ctx.header("authorization") else {
            return AuthOutcome::NotApplicable;
        };
        let Some(token) = auth_header
            .strip_prefix("Bearer ")
            .or_else(|| auth_header.strip_prefix("bearer "))
        else {
            return AuthOutcome::NotApplicable;
        };

        let parts: Vec<&str> = token.trim().split('.').collect();
        if parts.len() != 3 {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "JWT must contain exactly 3 dot-separated segments".to_string(),
            ));
        }

        let header_bytes = match base64url_decode(parts[0]) {
            Ok(b) => b,
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };
        let payload_bytes = match base64url_decode(parts[1]) {
            Ok(b) => b,
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };
        let signature_bytes = match base64url_decode(parts[2]) {
            Ok(b) => b,
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };

        let header_json: serde_json::Value = match serde_json::from_slice(&header_bytes) {
            Ok(v) => v,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                    "invalid JWT header JSON: {e}"
                )));
            }
        };
        let Some(alg_str) = header_json.get("alg").and_then(serde_json::Value::as_str) else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "JWT header missing 'alg'".to_string(),
            ));
        };
        let Some(alg) = JwtAlgorithm::from_header(alg_str) else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                "unsupported JWT algorithm '{alg_str}'"
            )));
        };
        if !self.config.allowed_algorithms.contains(&alg) {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                "JWT algorithm '{alg_str}' is not allowed"
            )));
        }

        let key = match header_json.get("kid").and_then(serde_json::Value::as_str) {
            Some(kid) => match self.jwks.get_key(kid) {
                Some(k) => k,
                None => {
                    return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(format!(
                        "unknown JWT kid '{kid}'"
                    )));
                }
            },
            None => match self.jwks.single_key_for_alg(alg) {
                Some(k) => k,
                None => {
                    return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                        "JWT missing 'kid' and no unique matching key exists".to_string(),
                    ));
                }
            },
        };

        if key.algorithm != alg {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(format!(
                "JWT alg '{alg_str}' does not match key alg '{}'",
                key.algorithm.as_str()
            )));
        }

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        if let Err(err) = verify_jws_signature(&key, signing_input.as_bytes(), &signature_bytes) {
            return AuthOutcome::Rejected(err);
        }

        let claims: serde_json::Value = match serde_json::from_slice(&payload_bytes) {
            Ok(v) => v,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                    "invalid JWT payload JSON: {e}"
                )));
            }
        };

        let now_secs = self.clock.now_unix_ms() / 1_000;
        let skew = self.config.clock_skew_secs;

        if let Some(exp) = claims.get("exp").and_then(serde_json::Value::as_u64)
            && now_secs > exp.saturating_add(skew)
        {
            return AuthOutcome::Rejected(AuthDomainError::Expired(
                "JWT token expired".to_string(),
            ));
        }
        if let Some(nbf) = claims.get("nbf").and_then(serde_json::Value::as_u64)
            && now_secs.saturating_add(skew) < nbf
        {
            return AuthOutcome::Rejected(AuthDomainError::Expired(
                "JWT token not yet valid (nbf)".to_string(),
            ));
        }

        if let Some(expected_iss) = &self.config.issuer {
            let actual_iss = claims.get("iss").and_then(serde_json::Value::as_str);
            if actual_iss != Some(expected_iss.as_str()) {
                return AuthOutcome::Rejected(AuthDomainError::Forbidden(
                    "JWT issuer mismatch".to_string(),
                ));
            }
        }

        if let Some(expected_aud) = &self.config.audience {
            let aud_ok = match claims.get("aud") {
                Some(serde_json::Value::String(s)) => s == expected_aud,
                Some(serde_json::Value::Array(arr)) => arr
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .any(|s| s == expected_aud),
                _ => false,
            };
            if !aud_ok {
                return AuthOutcome::Rejected(AuthDomainError::Forbidden(
                    "JWT audience mismatch".to_string(),
                ));
            }
        }

        let Some(username) = claims
            .get(&self.config.subject_key)
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                "JWT missing subject claim '{}'",
                self.config.subject_key
            )));
        };

        let backend_roles = extract_roles_claim(&claims, &self.config.roles_key);
        let mut identity = UserIdentity::new(username)
            .with_backend_roles(backend_roles)
            .with_attribute("auth_type", "jwt");
        if let Some(obj) = claims.as_object() {
            for (k, v) in obj {
                let val_str = match v {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Number(n) => Some(n.to_string()),
                    serde_json::Value::Bool(b) => Some(b.to_string()),
                    _ => None,
                };
                if let Some(s) = val_str {
                    identity.attributes.insert(k.clone(), s);
                }
            }
        }

        AuthOutcome::Authenticated(identity)
    }
}

fn verify_jws_signature(
    key: &JwkKey,
    signing_input: &[u8],
    signature: &[u8],
) -> Result<(), AuthDomainError> {
    match (&key.algorithm, &key.material) {
        (JwtAlgorithm::HS256, JwkKeyMaterial::Hmac(secret)) => {
            let k = hmac::Key::new(hmac::HMAC_SHA256, secret);
            hmac::verify(&k, signing_input, signature)
                .map_err(|_| AuthDomainError::InvalidSignature("HS256 mismatch".to_string()))
        }
        (JwtAlgorithm::HS384, JwkKeyMaterial::Hmac(secret)) => {
            let k = hmac::Key::new(hmac::HMAC_SHA384, secret);
            hmac::verify(&k, signing_input, signature)
                .map_err(|_| AuthDomainError::InvalidSignature("HS384 mismatch".to_string()))
        }
        (JwtAlgorithm::HS512, JwkKeyMaterial::Hmac(secret)) => {
            let k = hmac::Key::new(hmac::HMAC_SHA512, secret);
            hmac::verify(&k, signing_input, signature)
                .map_err(|_| AuthDomainError::InvalidSignature("HS512 mismatch".to_string()))
        }
        (JwtAlgorithm::RS256, JwkKeyMaterial::RsaPkcs1Der(der)) => {
            let pk = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, der);
            pk.verify(signing_input, signature)
                .map_err(|_| AuthDomainError::InvalidSignature("RS256 mismatch".to_string()))
        }
        (JwtAlgorithm::ES256, JwkKeyMaterial::EcP256Uncompressed(pt)) => {
            let pk = UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, pt);
            pk.verify(signing_input, signature)
                .map_err(|_| AuthDomainError::InvalidSignature("ES256 mismatch".to_string()))
        }
        _ => Err(AuthDomainError::InvalidSignature(
            "JWK key material does not match algorithm".to_string(),
        )),
    }
}

fn extract_roles_claim(claims: &serde_json::Value, key: &str) -> Vec<String> {
    match claims.get(key) {
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect(),
        Some(serde_json::Value::String(s)) => s
            .split([',', ' '])
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// 3. SAML 2.0 (SamlAuthenticator)
// ---------------------------------------------------------------------------

/// Verification key used by [`SamlAuthenticator`] to validate IdP signatures.
#[derive(Clone)]
pub enum SamlIdpKey {
    /// HMAC-SHA256 shared key (useful for deterministic testing / symmetric IdP bridges).
    HmacSha256(Zeroizing<Vec<u8>>),
    /// DER-encoded RSA public key (`PKCS#1 RSAPublicKey`).
    RsaPkcs1Der(Vec<u8>),
    /// Uncompressed SEC1 EC P-256 public key bytes.
    EcP256Uncompressed(Vec<u8>),
}

impl fmt::Debug for SamlIdpKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HmacSha256(_) => write!(f, "HmacSha256([REDACTED])"),
            Self::RsaPkcs1Der(b) => write!(f, "RsaPkcs1Der({} bytes)", b.len()),
            Self::EcP256Uncompressed(b) => write!(f, "EcP256Uncompressed({} bytes)", b.len()),
        }
    }
}

/// Configuration for [`SamlAuthenticator`].
#[derive(Debug, Clone)]
pub struct SamlConfig {
    /// Domain name reported in [`AuthDomainChain`].
    pub domain_name: String,
    /// Expected `<Audience>` URI (when `Some`).
    pub audience: Option<String>,
    /// `<Attribute Name="...">` mapped to [`UserIdentity::backend_roles`].
    pub roles_attribute: String,
    /// Clock skew leeway in seconds.
    pub clock_skew_secs: u64,
    /// Maximum cached assertion IDs for replay detection.
    pub max_replay_ids: usize,
    /// IdP verification key.
    pub idp_key: SamlIdpKey,
}

/// Authenticates base64-encoded SAML 2.0 XML responses (`x-saml-response` or `Authorization: SAML`).
pub struct SamlAuthenticator {
    config: SamlConfig,
    clock: Arc<dyn QuorixClock>,
    seen_ids: RwLock<HashSet<String>>,
}

impl fmt::Debug for SamlAuthenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seen_count = self.seen_ids.read().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("SamlAuthenticator")
            .field("config", &self.config)
            .field("seen_id_count", &seen_count)
            .finish()
    }
}

impl SamlAuthenticator {
    /// Creates a new [`SamlAuthenticator`].
    #[must_use]
    pub fn new(config: SamlConfig, clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            config,
            clock,
            seen_ids: RwLock::new(HashSet::new()),
        }
    }
}

impl AuthDomainAuthenticator for SamlAuthenticator {
    fn name(&self) -> &str {
        &self.config.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let encoded = if let Some(h) = ctx.header("x-saml-response") {
            h.trim()
        } else if let Some(auth) = ctx.header("authorization") {
            match auth
                .strip_prefix("SAML ")
                .or_else(|| auth.strip_prefix("saml "))
            {
                Some(v) => v.trim(),
                None => return AuthOutcome::NotApplicable,
            }
        } else {
            return AuthOutcome::NotApplicable;
        };

        let xml_bytes = match base64_decode(encoded) {
            Ok(b) if b.len() <= MAX_SAML_XML_BYTES => b,
            Ok(_) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                    "SAML response exceeds maximum size".to_string(),
                ));
            }
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };
        let xml = match std::str::from_utf8(&xml_bytes) {
            Ok(s) => s,
            Err(_) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                    "SAML response is not valid UTF-8".to_string(),
                ));
            }
        };

        let Some(assertion_xml) = extract_xml_element(xml, "Assertion") else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SAML response missing Assertion element".to_string(),
            ));
        };
        let assertion_id = match extract_xml_attr(assertion_xml, "Assertion", "ID") {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                    "SAML Assertion missing ID attribute".to_string(),
                ));
            }
        };
        let in_response_to = extract_xml_attr(xml, "Response", "InResponseTo")
            .or_else(|| extract_xml_attr(assertion_xml, "SubjectConfirmationData", "InResponseTo"))
            .map(str::to_string);

        // Extract signature components and verify digest over assertion without <Signature>...</Signature>
        let Some(signed_info) = extract_xml_element(assertion_xml, "SignedInfo") else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                "SAML Assertion missing SignedInfo".to_string(),
            ));
        };
        let Some(digest_b64) = extract_xml_text(signed_info, "DigestValue") else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                "SAML SignedInfo missing DigestValue".to_string(),
            ));
        };
        let Some(sig_b64) = extract_xml_text(assertion_xml, "SignatureValue") else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                "SAML Assertion missing SignatureValue".to_string(),
            ));
        };

        let unsigned_assertion = strip_xml_element(assertion_xml, "Signature");
        let computed_digest = sha256_bytes(unsigned_assertion.as_bytes());
        let expected_digest = match base64_decode(digest_b64.trim()) {
            Ok(b) => b,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(format!(
                    "invalid SAML DigestValue: {e}"
                )));
            }
        };
        if !ct_eq(&computed_digest, &expected_digest) {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                "SAML assertion digest mismatch (XML tampered)".to_string(),
            ));
        }

        let sig_bytes = match base64_decode(sig_b64.trim()) {
            Ok(b) => b,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(format!(
                    "invalid SAML SignatureValue: {e}"
                )));
            }
        };
        if let Err(err) =
            verify_saml_signature(&self.config.idp_key, signed_info.as_bytes(), &sig_bytes)
        {
            return AuthOutcome::Rejected(err);
        }

        // Validate Conditions timestamps
        let now_secs = self.clock.now_unix_ms() / 1_000;
        let skew = self.config.clock_skew_secs;
        if let Some(not_before) = extract_xml_attr(assertion_xml, "Conditions", "NotBefore") {
            let nb = match parse_utc_timestamp_secs(not_before) {
                Ok(ts) => ts,
                Err(e) => {
                    return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                        "invalid NotBefore: {e}"
                    )));
                }
            };
            if now_secs.saturating_add(skew) < nb {
                return AuthOutcome::Rejected(AuthDomainError::Expired(
                    "SAML assertion not yet valid".to_string(),
                ));
            }
        }
        if let Some(not_on_or_after) = extract_xml_attr(assertion_xml, "Conditions", "NotOnOrAfter")
        {
            let noa = match parse_utc_timestamp_secs(not_on_or_after) {
                Ok(ts) => ts,
                Err(e) => {
                    return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                        "invalid NotOnOrAfter: {e}"
                    )));
                }
            };
            if now_secs >= noa.saturating_add(skew) {
                return AuthOutcome::Rejected(AuthDomainError::Expired(
                    "SAML assertion expired".to_string(),
                ));
            }
        }

        // Validate Audience
        if let Some(expected_aud) = &self.config.audience {
            let actual_aud = extract_xml_text(assertion_xml, "Audience").map(str::trim);
            if actual_aud != Some(expected_aud.as_str()) {
                return AuthOutcome::Rejected(AuthDomainError::Forbidden(
                    "SAML Audience mismatch".to_string(),
                ));
            }
        }

        // Replay-ID protection (both Assertion ID and InResponseTo when present)
        if let Ok(mut seen) = self.seen_ids.write() {
            if seen.contains(&assertion_id) {
                return AuthOutcome::Rejected(AuthDomainError::ReplayDetected(format!(
                    "SAML assertion ID '{assertion_id}' already consumed"
                )));
            }
            if let Some(irt) = &in_response_to
                && seen.contains(&format!("irt:{irt}"))
            {
                return AuthOutcome::Rejected(AuthDomainError::ReplayDetected(format!(
                    "SAML InResponseTo '{irt}' already consumed"
                )));
            }
            if seen.len() >= self.config.max_replay_ids {
                seen.clear();
            }
            seen.insert(assertion_id.clone());
            if let Some(irt) = &in_response_to {
                seen.insert(format!("irt:{irt}"));
            }
        }

        let Some(name_id) = extract_xml_text(assertion_xml, "NameID")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SAML Assertion missing NameID".to_string(),
            ));
        };

        let attrs = extract_saml_attributes(assertion_xml);
        let roles = attrs
            .get(&self.config.roles_attribute)
            .cloned()
            .unwrap_or_default();

        let mut identity = UserIdentity::new(name_id)
            .with_backend_roles(roles)
            .with_attribute("auth_type", "saml")
            .with_attribute("saml_assertion_id", assertion_id);
        for (k, values) in attrs {
            if k != self.config.roles_attribute && !values.is_empty() {
                identity.attributes.insert(k, values.join(","));
            }
        }

        AuthOutcome::Authenticated(identity)
    }
}

fn verify_saml_signature(
    key: &SamlIdpKey,
    signed_info: &[u8],
    sig: &[u8],
) -> Result<(), AuthDomainError> {
    match key {
        SamlIdpKey::HmacSha256(secret) => {
            let k = hmac::Key::new(hmac::HMAC_SHA256, secret);
            hmac::verify(&k, signed_info, sig).map_err(|_| {
                AuthDomainError::InvalidSignature("SAML HMAC-SHA256 mismatch".to_string())
            })
        }
        SamlIdpKey::RsaPkcs1Der(der) => {
            let pk = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, der);
            pk.verify(signed_info, sig).map_err(|_| {
                AuthDomainError::InvalidSignature("SAML RSA signature mismatch".to_string())
            })
        }
        SamlIdpKey::EcP256Uncompressed(pt) => {
            let pk = UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, pt);
            pk.verify(signed_info, sig).map_err(|_| {
                AuthDomainError::InvalidSignature("SAML ECDSA signature mismatch".to_string())
            })
        }
    }
}

/// Builds a digest- and HMAC-SHA256-signed SAML 2.0 XML response (helper for tests & tooling).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_signed_saml_response_hmac(
    assertion_id: &str,
    in_response_to: Option<&str>,
    name_id: &str,
    audience: &str,
    not_before: &str,
    not_on_or_after: &str,
    roles_attr_name: &str,
    roles: &[&str],
    hmac_secret: &[u8],
) -> String {
    let role_values: String = roles
        .iter()
        .map(|r| format!("<AttributeValue>{r}</AttributeValue>"))
        .collect();
    let irt_attr = in_response_to
        .map(|v| format!(" InResponseTo=\"{v}\""))
        .unwrap_or_default();
    let unsigned_assertion = format!(
        "<Assertion ID=\"{assertion_id}\"><Conditions NotBefore=\"{not_before}\" NotOnOrAfter=\"{not_on_or_after}\"><AudienceRestriction><Audience>{audience}</Audience></AudienceRestriction></Conditions><Subject><NameID>{name_id}</NameID><SubjectConfirmationData{irt_attr}/></Subject><AttributeStatement><Attribute Name=\"{roles_attr_name}\">{role_values}</Attribute></AttributeStatement></Assertion>"
    );
    let digest_b64 = base64_encode(&sha256_bytes(unsigned_assertion.as_bytes()));
    let signed_info = format!("<SignedInfo><DigestValue>{digest_b64}</DigestValue></SignedInfo>");
    let k = hmac::Key::new(hmac::HMAC_SHA256, hmac_secret);
    let sig_b64 = base64_encode(hmac::sign(&k, signed_info.as_bytes()).as_ref());
    let signature_xml =
        format!("<Signature>{signed_info}<SignatureValue>{sig_b64}</SignatureValue></Signature>");
    let signed_assertion =
        unsigned_assertion.replace("</Assertion>", &format!("{signature_xml}</Assertion>"));
    let xml = format!("<Response{irt_attr}>{signed_assertion}</Response>");
    base64_encode(xml.as_bytes())
}

fn find_xml_open_tag(xml: &str, tag: &str) -> Option<usize> {
    let open = format!("<{tag}");
    let mut offset = 0;
    while let Some(rel) = xml[offset..].find(&open) {
        let pos = offset + rel;
        let after = pos + open.len();
        if let Some(next_ch) = xml[after..].chars().next()
            && (next_ch == '>' || next_ch == '/' || next_ch.is_ascii_whitespace())
        {
            return Some(pos);
        }
        offset = after;
    }
    None
}

fn extract_xml_element<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let close = format!("</{tag}>");
    let start = find_xml_open_tag(xml, tag)?;
    let end = xml[start..].find(&close)?;
    Some(&xml[start..start + end + close.len()])
}

fn strip_xml_element(xml: &str, tag: &str) -> String {
    let close = format!("</{tag}>");
    if let Some(start) = find_xml_open_tag(xml, tag)
        && let Some(rel_end) = xml[start..].find(&close)
    {
        let end = start + rel_end + close.len();
        let mut out = String::with_capacity(xml.len() - (end - start));
        out.push_str(&xml[..start]);
        out.push_str(&xml[end..]);
        return out;
    }
    xml.to_string()
}

fn extract_xml_text<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let elem = extract_xml_element(xml, tag)?;
    let gt = elem.find('>')?;
    let close = format!("</{tag}>");
    let end = elem.rfind(&close)?;
    if gt < end {
        Some(&elem[gt + 1..end])
    } else {
        None
    }
}

fn extract_xml_attr<'a>(xml: &'a str, tag: &str, attr: &str) -> Option<&'a str> {
    let start = find_xml_open_tag(xml, tag)?;
    let gt = xml[start..].find('>')?;
    let header = &xml[start..start + gt];
    let needle = format!("{attr}=\"");
    let attr_start = header.find(&needle)? + needle.len();
    let attr_end = header[attr_start..].find('"')?;
    Some(&header[attr_start..attr_start + attr_end])
}

fn extract_saml_attributes(xml: &str) -> BTreeMap<String, Vec<String>> {
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<Attribute ") {
        let slice = &rest[pos..];
        let Some(end_rel) = slice.find("</Attribute>") else {
            break;
        };
        let block = &slice[..end_rel + "</Attribute>".len()];
        if let Some(name) = extract_xml_attr(block, "Attribute", "Name") {
            let mut values = Vec::new();
            let mut v_rest = block;
            while let Some(v_pos) = v_rest.find("<AttributeValue>") {
                let v_slice = &v_rest[v_pos + "<AttributeValue>".len()..];
                if let Some(v_end) = v_slice.find("</AttributeValue>") {
                    values.push(v_slice[..v_end].trim().to_string());
                    v_rest = &v_slice[v_end + "</AttributeValue>".len()..];
                } else {
                    break;
                }
            }
            if !values.is_empty() {
                map.entry(name.to_string()).or_default().extend(values);
            }
        }
        rest = &slice[end_rel + "</Attribute>".len()..];
    }
    map
}

// ---------------------------------------------------------------------------
// 4. LDAP / Active Directory (LdapAuthenticator + SecretProvider)
// ---------------------------------------------------------------------------

/// Indirection for retrieving secrets (compatible with envelope-encrypted secret stores).
pub trait SecretProvider: Send + Sync {
    /// Looks up a secret by key and returns it wrapped in [`Zeroizing`].
    fn get_secret(&self, key: &str) -> Result<Zeroizing<String>, AuthDomainError>;
}

/// In-memory [`SecretProvider`] with redacted [`fmt::Debug`].
#[derive(Default)]
pub struct InMemorySecretProvider {
    secrets: RwLock<HashMap<String, Zeroizing<String>>>,
}

impl fmt::Debug for InMemorySecretProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self
            .secrets
            .read()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default();
        f.debug_struct("InMemorySecretProvider")
            .field("keys", &keys)
            .field("values", &"[REDACTED]")
            .finish()
    }
}

impl InMemorySecretProvider {
    /// Creates an empty [`InMemorySecretProvider`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a secret value.
    pub fn set_secret(&self, key: impl Into<String>, value: impl Into<String>) {
        if let Ok(mut guard) = self.secrets.write() {
            guard.insert(key.into(), Zeroizing::new(value.into()));
        }
    }
}

impl SecretProvider for InMemorySecretProvider {
    fn get_secret(&self, key: &str) -> Result<Zeroizing<String>, AuthDomainError> {
        let guard = self
            .secrets
            .read()
            .map_err(|_| AuthDomainError::SecretUnavailable("secret store poisoned".to_string()))?;
        guard
            .get(key)
            .cloned()
            .ok_or_else(|| AuthDomainError::SecretUnavailable(format!("missing secret '{key}'")))
    }
}

/// LDAP service-account bind credentials with redacted password in [`fmt::Debug`].
#[derive(Clone)]
pub struct LdapBindCredentials {
    /// Service account bind DN.
    pub bind_dn: String,
    /// Service account password (redacted in `Debug`, zeroized on drop).
    pub password: Zeroizing<String>,
}

impl fmt::Debug for LdapBindCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LdapBindCredentials")
            .field("bind_dn", &self.bind_dn)
            .field("password", &"[REDACTED]")
            .finish()
    }
}

/// Entry returned by [`LdapDirectoryClient::bind_and_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdapUserEntry {
    /// Distinguished Name.
    pub dn: String,
    /// Username (`uid` / `sAMAccountName`).
    pub username: String,
    /// Group DNs or names returned from LDAP/AD.
    pub groups: Vec<String>,
    /// Additional directory attributes.
    pub attributes: BTreeMap<String, String>,
}

/// Pluggable LDAP/AD client interface.
pub trait LdapDirectoryClient: Send + Sync {
    /// Binds as `user_dn` with `password` (optionally using `bind_creds` for lookup) and returns
    /// the user's directory entry.
    fn bind_and_search(
        &self,
        user_dn: &str,
        password: &Zeroizing<String>,
        bind_creds: Option<&LdapBindCredentials>,
    ) -> Result<LdapUserEntry, AuthDomainError>;
}

/// In-memory mock LDAPS directory for tests and offline validation.
#[derive(Default)]
pub struct InMemoryLdapDirectory {
    bind_account: RwLock<Option<(String, [u8; 32])>>,
    users: RwLock<HashMap<String, (LdapUserEntry, [u8; 32])>>,
}

impl fmt::Debug for InMemoryLdapDirectory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.users.read().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("InMemoryLdapDirectory")
            .field("user_count", &count)
            .finish()
    }
}

impl InMemoryLdapDirectory {
    /// Creates an empty [`InMemoryLdapDirectory`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures the required service-account bind DN and password hash.
    pub fn set_bind_account(&self, dn: impl Into<String>, password: &str) {
        if let Ok(mut guard) = self.bind_account.write() {
            *guard = Some((dn.into(), sha256_bytes(password.as_bytes())));
        }
    }

    /// Inserts a directory user (storing only the SHA-256 hash of `password`).
    pub fn insert_user(&self, entry: LdapUserEntry, password: &str) {
        if let Ok(mut guard) = self.users.write() {
            guard.insert(entry.dn.clone(), (entry, sha256_bytes(password.as_bytes())));
        }
    }
}

impl LdapDirectoryClient for InMemoryLdapDirectory {
    fn bind_and_search(
        &self,
        user_dn: &str,
        password: &Zeroizing<String>,
        bind_creds: Option<&LdapBindCredentials>,
    ) -> Result<LdapUserEntry, AuthDomainError> {
        if let Ok(guard) = self.bind_account.read()
            && let Some((expected_dn, expected_hash)) = guard.as_ref()
        {
            let Some(creds) = bind_creds else {
                return Err(AuthDomainError::InvalidCredentials(
                    "LDAP bind credentials required".to_string(),
                ));
            };
            let provided_hash = sha256_bytes(creds.password.as_bytes());
            if creds.bind_dn != *expected_dn || !ct_eq(&provided_hash, expected_hash) {
                return Err(AuthDomainError::InvalidCredentials(
                    "LDAP service bind authentication failed".to_string(),
                ));
            }
        }

        let guard = self.users.read().map_err(|_| {
            AuthDomainError::InvalidCredentials("LDAP directory lock poisoned".to_string())
        })?;
        let Some((entry, expected_hash)) = guard.get(user_dn) else {
            return Err(AuthDomainError::InvalidCredentials(format!(
                "LDAP user '{user_dn}' not found"
            )));
        };
        let presented_hash = sha256_bytes(password.as_bytes());
        if !ct_eq(&presented_hash, expected_hash) {
            return Err(AuthDomainError::InvalidCredentials(
                "LDAP user bind password mismatch".to_string(),
            ));
        }
        Ok(entry.clone())
    }
}

/// Configuration for [`LdapAuthenticator`].
#[derive(Debug, Clone)]
pub struct LdapConfig {
    /// Domain name reported in [`AuthDomainChain`].
    pub domain_name: String,
    /// Template for converting username into DN (e.g., `"uid={0},ou=users,dc=example,dc=com"`).
    pub user_dn_template: String,
    /// Optional service-account bind DN.
    pub bind_dn: Option<String>,
    /// Secret key name passed to [`SecretProvider::get_secret`] for the bind password.
    pub bind_password_secret_key: Option<String>,
    /// Mapping from AD/LDAP group name or DN to Quorix `backend_roles`.
    pub group_role_mapping: BTreeMap<String, Vec<String>>,
}

/// Authenticates HTTP Basic credentials against an [`LdapDirectoryClient`].
pub struct LdapAuthenticator {
    config: LdapConfig,
    directory: Arc<dyn LdapDirectoryClient>,
    secrets: Arc<dyn SecretProvider>,
}

impl fmt::Debug for LdapAuthenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LdapAuthenticator")
            .field("config", &self.config)
            .field("bind_secret", &"[REDACTED]")
            .finish()
    }
}

impl LdapAuthenticator {
    /// Creates a new [`LdapAuthenticator`].
    #[must_use]
    pub fn new(
        config: LdapConfig,
        directory: Arc<dyn LdapDirectoryClient>,
        secrets: Arc<dyn SecretProvider>,
    ) -> Self {
        Self {
            config,
            directory,
            secrets,
        }
    }
}

impl AuthDomainAuthenticator for LdapAuthenticator {
    fn name(&self) -> &str {
        &self.config.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(auth_header) = ctx.header("authorization") else {
            return AuthOutcome::NotApplicable;
        };
        let Some(encoded) = auth_header
            .strip_prefix("Basic ")
            .or_else(|| auth_header.strip_prefix("basic "))
        else {
            return AuthOutcome::NotApplicable;
        };

        let decoded = match base64_decode(encoded.trim()) {
            Ok(b) => Zeroizing::new(b),
            Err(e) => return AuthOutcome::Rejected(AuthDomainError::InvalidToken(e.to_string())),
        };
        let decoded_str = match std::str::from_utf8(&decoded) {
            Ok(s) => s,
            Err(_) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                    "Basic auth payload is not valid UTF-8".to_string(),
                ));
            }
        };
        let Some((username, password)) = decoded_str.split_once(':') else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "Basic auth payload must be user:password".to_string(),
            ));
        };

        let bind_creds = match (&self.config.bind_dn, &self.config.bind_password_secret_key) {
            (Some(dn), Some(secret_key)) => match self.secrets.get_secret(secret_key) {
                Ok(secret) => Some(LdapBindCredentials {
                    bind_dn: dn.clone(),
                    password: secret,
                }),
                Err(err) => return AuthOutcome::Rejected(err),
            },
            _ => None,
        };

        let user_dn = self.config.user_dn_template.replace("{0}", username);
        let password = Zeroizing::new(password.to_string());
        let entry = match self
            .directory
            .bind_and_search(&user_dn, &password, bind_creds.as_ref())
        {
            Ok(e) => e,
            Err(err) => return AuthOutcome::Rejected(err),
        };

        let mut roles = Vec::new();
        for group in &entry.groups {
            if let Some(mapped) = self.config.group_role_mapping.get(group) {
                for r in mapped {
                    if !roles.contains(r) {
                        roles.push(r.clone());
                    }
                }
            } else if !roles.contains(group) {
                roles.push(group.clone());
            }
        }

        let mut identity = UserIdentity::new(entry.username)
            .with_backend_roles(roles)
            .with_attribute("auth_type", "ldap")
            .with_attribute("ldap_dn", entry.dn);
        for (k, v) in entry.attributes {
            identity.attributes.insert(k, v);
        }
        AuthOutcome::Authenticated(identity)
    }
}

// ---------------------------------------------------------------------------
// 5. AWS SigV4 (SigV4Authenticator)
// ---------------------------------------------------------------------------

/// Stored AWS IAM access key credential with redacted secret.
#[derive(Clone)]
pub struct SigV4Credential {
    /// AWS secret access key (zeroized on drop, redacted in `Debug`).
    pub secret_key: Zeroizing<String>,
    /// Mapped Quorix username.
    pub username: String,
    /// Mapped Quorix backend roles.
    pub backend_roles: Vec<String>,
    /// Additional identity attributes.
    pub attributes: BTreeMap<String, String>,
}

impl fmt::Debug for SigV4Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigV4Credential")
            .field("secret_key", &"[REDACTED]")
            .field("username", &self.username)
            .field("backend_roles", &self.backend_roles)
            .finish()
    }
}

/// Thread-safe store of AWS SigV4 credentials keyed by `access_key_id`.
#[derive(Default)]
pub struct SigV4CredentialStore {
    creds: RwLock<HashMap<String, SigV4Credential>>,
}

impl fmt::Debug for SigV4CredentialStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.creds.read().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("SigV4CredentialStore")
            .field("credential_count", &count)
            .finish()
    }
}

impl SigV4CredentialStore {
    /// Creates an empty [`SigV4CredentialStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an access key credential.
    pub fn insert(&self, access_key_id: impl Into<String>, credential: SigV4Credential) {
        if let Ok(mut guard) = self.creds.write() {
            guard.insert(access_key_id.into(), credential);
        }
    }

    /// Retrieves a credential by `access_key_id`.
    #[must_use]
    pub fn get(&self, access_key_id: &str) -> Option<SigV4Credential> {
        self.creds.read().ok()?.get(access_key_id).cloned()
    }
}

/// Configuration for [`SigV4Authenticator`].
#[derive(Debug, Clone)]
pub struct SigV4Config {
    /// Domain name reported in [`AuthDomainChain`].
    pub domain_name: String,
    /// Expected AWS region (e.g., `"us-east-1"`).
    pub expected_region: String,
    /// Expected AWS service (e.g., `"es"` or `"aoss"`).
    pub expected_service: String,
    /// Maximum allowed clock skew in seconds (default `900` = ±15 minutes).
    pub max_clock_skew_secs: u64,
}

impl Default for SigV4Config {
    fn default() -> Self {
        Self {
            domain_name: "aws_sigv4".to_string(),
            expected_region: "us-east-1".to_string(),
            expected_service: "es".to_string(),
            max_clock_skew_secs: DEFAULT_SIGV4_MAX_CLOCK_SKEW_SECS,
        }
    }
}

/// Derives an AWS SigV4 signing key (`HMAC-SHA256("AWS4"+secret, date -> region -> service -> "aws4_request")`).
#[must_use]
pub fn sigv4_derive_signing_key(
    secret_key: &str,
    date: &str,
    region: &str,
    service: &str,
) -> [u8; 32] {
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

/// Computes the canonical request string for AWS SigV4.
#[must_use]
pub fn sigv4_canonical_request(
    method: &str,
    path: &str,
    query: &str,
    headers: &BTreeMap<String, String>,
    signed_headers: &[&str],
    payload_sha256_hex: &str,
) -> String {
    let mut lower_headers: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in headers {
        lower_headers.insert(k.to_ascii_lowercase(), v.trim().to_string());
    }
    let mut canonical_headers = String::new();
    for h in signed_headers {
        let key = h.to_ascii_lowercase();
        let val = lower_headers.get(&key).map(String::as_str).unwrap_or("");
        canonical_headers.push_str(&key);
        canonical_headers.push(':');
        canonical_headers.push_str(val);
        canonical_headers.push('\n');
    }
    let signed_headers_str = signed_headers
        .iter()
        .map(|h| h.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(";");
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.to_ascii_uppercase(),
        path,
        query,
        canonical_headers,
        signed_headers_str,
        payload_sha256_hex.to_ascii_lowercase()
    )
}

/// Computes the AWS SigV4 `Authorization` header value for the given request parameters.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn sigv4_sign_authorization_header(
    access_key_id: &str,
    secret_key: &str,
    amz_date: &str,
    region: &str,
    service: &str,
    method: &str,
    path: &str,
    query: &str,
    headers: &BTreeMap<String, String>,
    signed_headers: &[&str],
    payload_sha256_hex: &str,
) -> String {
    let date = &amz_date[..8];
    let scope = format!("{date}/{region}/{service}/aws4_request");
    let canonical = sigv4_canonical_request(
        method,
        path,
        query,
        headers,
        signed_headers,
        payload_sha256_hex,
    );
    let canonical_hash = sha256_hex(canonical.as_bytes());
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{canonical_hash}");
    let signing_key = sigv4_derive_signing_key(secret_key, date, region, service);
    let sig = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, &signing_key),
        string_to_sign.as_bytes(),
    );
    let sig_hex = hex_encode(sig.as_ref());
    let signed_headers_str = signed_headers
        .iter()
        .map(|h| h.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(";");
    format!(
        "AWS4-HMAC-SHA256 Credential={access_key_id}/{scope}, SignedHeaders={signed_headers_str}, Signature={sig_hex}"
    )
}

/// Authenticates AWS Signature Version 4 requests.
pub struct SigV4Authenticator {
    config: SigV4Config,
    store: Arc<SigV4CredentialStore>,
    clock: Arc<dyn QuorixClock>,
}

impl fmt::Debug for SigV4Authenticator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigV4Authenticator")
            .field("config", &self.config)
            .field("store", &self.store)
            .finish()
    }
}

impl SigV4Authenticator {
    /// Creates a new [`SigV4Authenticator`].
    #[must_use]
    pub fn new(
        config: SigV4Config,
        store: Arc<SigV4CredentialStore>,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        Self {
            config,
            store,
            clock,
        }
    }
}

impl AuthDomainAuthenticator for SigV4Authenticator {
    fn name(&self) -> &str {
        &self.config.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(auth_header) = ctx.header("authorization") else {
            return AuthOutcome::NotApplicable;
        };
        let Some(params_str) = auth_header.strip_prefix("AWS4-HMAC-SHA256 ") else {
            return AuthOutcome::NotApplicable;
        };

        let mut credential_param = None;
        let mut signed_headers_param = None;
        let mut signature_param = None;
        for part in params_str.split(',') {
            let trimmed = part.trim();
            if let Some(v) = trimmed.strip_prefix("Credential=") {
                credential_param = Some(v.trim());
            } else if let Some(v) = trimmed.strip_prefix("SignedHeaders=") {
                signed_headers_param = Some(v.trim());
            } else if let Some(v) = trimmed.strip_prefix("Signature=") {
                signature_param = Some(v.trim());
            }
        }

        let (Some(cred_str), Some(signed_headers_str), Some(sig_hex)) =
            (credential_param, signed_headers_param, signature_param)
        else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SigV4 Authorization header missing required fields".to_string(),
            ));
        };

        let cred_parts: Vec<&str> = cred_str.split('/').collect();
        if cred_parts.len() != 5 || cred_parts[4] != "aws4_request" {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SigV4 Credential scope is malformed".to_string(),
            ));
        }
        let (access_key_id, date, region, service) =
            (cred_parts[0], cred_parts[1], cred_parts[2], cred_parts[3]);
        if region != self.config.expected_region || service != self.config.expected_service {
            return AuthOutcome::Rejected(AuthDomainError::Forbidden(
                "SigV4 region or service mismatch".to_string(),
            ));
        }

        let Some(amz_date) = ctx.header("x-amz-date").map(str::trim) else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SigV4 request missing x-amz-date header".to_string(),
            ));
        };
        if amz_date.len() < 8 || &amz_date[..8] != date {
            return AuthOutcome::Rejected(AuthDomainError::InvalidToken(
                "SigV4 x-amz-date does not match credential scope date".to_string(),
            ));
        }
        let req_ts_secs = match parse_utc_timestamp_secs(amz_date) {
            Ok(ts) => ts,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidToken(format!(
                    "invalid x-amz-date: {e}"
                )));
            }
        };
        let now_secs = self.clock.now_unix_ms() / 1_000;
        let skew = now_secs.abs_diff(req_ts_secs);
        if skew > self.config.max_clock_skew_secs {
            return AuthOutcome::Rejected(AuthDomainError::Expired(format!(
                "SigV4 request timestamp skewed by {skew}s"
            )));
        }

        let Some(cred) = self.store.get(access_key_id) else {
            return AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(
                "unknown AWS access key id".to_string(),
            ));
        };

        let signed_headers: Vec<&str> = signed_headers_str
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let canonical = sigv4_canonical_request(
            &ctx.method,
            &ctx.path,
            &ctx.query,
            &ctx.headers,
            &signed_headers,
            &ctx.body_sha256_hex,
        );
        let scope = format!("{date}/{region}/{service}/aws4_request");
        let canonical_hash = sha256_hex(canonical.as_bytes());
        let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{canonical_hash}");
        let signing_key = sigv4_derive_signing_key(&cred.secret_key, date, region, service);
        let expected_sig = hmac::sign(
            &hmac::Key::new(hmac::HMAC_SHA256, &signing_key),
            string_to_sign.as_bytes(),
        );
        let presented_sig = match hex_decode(sig_hex) {
            Ok(b) => b,
            Err(e) => {
                return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(format!(
                    "invalid SigV4 signature hex: {e}"
                )));
            }
        };

        if !ct_eq(expected_sig.as_ref(), &presented_sig) {
            return AuthOutcome::Rejected(AuthDomainError::InvalidSignature(
                "SigV4 signature mismatch".to_string(),
            ));
        }

        let mut identity = UserIdentity::new(cred.username)
            .with_backend_roles(cred.backend_roles)
            .with_attribute("auth_type", "sigv4")
            .with_attribute("aws_access_key_id", access_key_id);
        for (k, v) in cred.attributes {
            identity.attributes.insert(k, v);
        }
        AuthOutcome::Authenticated(identity)
    }
}

// ---------------------------------------------------------------------------
// 6. Client-Cert & Proxy Authenticators
// ---------------------------------------------------------------------------

/// Authenticates users from verified X.509 client certificate DNs.
#[derive(Debug, Clone)]
pub struct ClientCertAuthenticator {
    domain_name: String,
    roles_by_ou: BTreeMap<String, Vec<String>>,
}

impl ClientCertAuthenticator {
    /// Creates a new [`ClientCertAuthenticator`].
    #[must_use]
    pub fn new(domain_name: impl Into<String>) -> Self {
        Self {
            domain_name: domain_name.into(),
            roles_by_ou: BTreeMap::new(),
        }
    }

    /// Maps an `OU` DN attribute value to backend roles.
    #[must_use]
    pub fn with_ou_role_mapping(mut self, ou: impl Into<String>, roles: Vec<String>) -> Self {
        self.roles_by_ou.insert(ou.into(), roles);
        self
    }
}

impl AuthDomainAuthenticator for ClientCertAuthenticator {
    fn name(&self) -> &str {
        &self.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(dn) = ctx
            .client_cert_dn
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        else {
            return AuthOutcome::NotApplicable;
        };

        let mut username = None;
        let mut roles = Vec::new();
        for part in dn.split(',') {
            let trimmed = part.trim();
            if let Some(cn) = trimmed
                .strip_prefix("CN=")
                .or_else(|| trimmed.strip_prefix("cn="))
            {
                username = Some(cn.trim().to_string());
            } else if let Some(ou) = trimmed
                .strip_prefix("OU=")
                .or_else(|| trimmed.strip_prefix("ou="))
                && let Some(mapped) = self.roles_by_ou.get(ou.trim())
            {
                for r in mapped {
                    if !roles.contains(r) {
                        roles.push(r.clone());
                    }
                }
            }
        }

        let user = username.unwrap_or_else(|| dn.trim().to_string());
        AuthOutcome::Authenticated(
            UserIdentity::new(user)
                .with_backend_roles(roles)
                .with_attribute("auth_type", "client_cert")
                .with_attribute("client_cert_dn", dn),
        )
    }
}

/// Authenticates users from reverse-proxy headers (`x-proxy-user`, `x-proxy-roles`) only when the
/// remote IP is present in `trusted_proxy_ips`.
#[derive(Debug, Clone)]
pub struct ProxyAuthenticator {
    domain_name: String,
    trusted_proxy_ips: Vec<IpAddr>,
    user_header: String,
    roles_header: String,
}

impl ProxyAuthenticator {
    /// Creates a new [`ProxyAuthenticator`].
    #[must_use]
    pub fn new(domain_name: impl Into<String>, trusted_proxy_ips: Vec<IpAddr>) -> Self {
        Self {
            domain_name: domain_name.into(),
            trusted_proxy_ips,
            user_header: "x-proxy-user".to_string(),
            roles_header: "x-proxy-roles".to_string(),
        }
    }
}

impl AuthDomainAuthenticator for ProxyAuthenticator {
    fn name(&self) -> &str {
        &self.domain_name
    }

    fn authenticate(&self, ctx: &AuthRequestContext) -> AuthOutcome {
        let Some(proxy_user) = ctx.header(&self.user_header).map(str::trim) else {
            return AuthOutcome::NotApplicable;
        };
        if proxy_user.is_empty() {
            return AuthOutcome::NotApplicable;
        }
        if !self.trusted_proxy_ips.contains(&ctx.remote_ip) {
            return AuthOutcome::Rejected(AuthDomainError::UntrustedProxy(ctx.remote_ip));
        }

        let roles: Vec<String> = ctx
            .header(&self.roles_header)
            .map(|h| {
                h.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        AuthOutcome::Authenticated(
            UserIdentity::new(proxy_user)
                .with_backend_roles(roles)
                .with_attribute("auth_type", "proxy"),
        )
    }
}
