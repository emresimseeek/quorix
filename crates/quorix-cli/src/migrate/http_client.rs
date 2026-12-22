//! Async HTTP/HTTPS client for `quorix migrate` commands.
//!
//! Supports `http://` and `https://` targets, optional Basic Auth (`--user <user:pass>`),
//! custom PEM root CA loading via `rustls` (`--ca-cert <path>`), and explicit `--insecure`
//! mode for dev/test clusters. Uses zero external dependencies beyond `tokio`, `rustls`,
//! `tokio-rustls`, and `serde_json`.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use quorix_security::load_root_store_from_pem;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, SignatureScheme};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_rustls::TlsConnector;

/// Default per-request network timeout (`30s`).
pub const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
/// Hard cap on buffered response payload size (`64 MiB`).
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// HTTP response status code wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StatusCode(pub u16);

impl StatusCode {
    /// Returns the numeric status code.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Returns `true` if the status code is in `200..300`.
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.0 >= 200 && self.0 < 300
    }

    /// Returns `true` if the status code is `404 Not Found`.
    #[must_use]
    pub const fn is_not_found(self) -> bool {
        self.0 == 404
    }

    /// Returns `true` if the status code is `403 Forbidden`.
    #[must_use]
    pub const fn is_forbidden(self) -> bool {
        self.0 == 403
    }
}

impl fmt::Display for StatusCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Structured error type for migrate HTTP/HTTPS requests.
#[derive(Debug)]
pub enum MigrateHttpError {
    /// Invalid or unsupported target URL.
    InvalidUrl(String),
    /// TLS configuration or handshake failure.
    Tls(String),
    /// Network or file I/O failure.
    Io(String),
    /// Connect or request exceeded configured timeout.
    Timeout { url: String, timeout: Duration },
    /// Malformed HTTP/1.1 response.
    Protocol(String),
    /// Failed to serialize request body or parse JSON response.
    Json(String),
}

impl fmt::Display for MigrateHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(msg) => write!(f, "invalid URL: {msg}"),
            Self::Tls(msg) => write!(f, "TLS error: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Timeout { url, timeout } => {
                write!(f, "request to [{url}] timed out after {timeout:?}")
            }
            Self::Protocol(msg) => write!(f, "HTTP protocol error: {msg}"),
            Self::Json(msg) => write!(f, "JSON error: {msg}"),
        }
    }
}

impl std::error::Error for MigrateHttpError {}

/// Convenience result alias for migrate HTTP operations.
pub type MigrateHttpResult<T> = Result<T, MigrateHttpError>;

/// Parsed endpoint URL components.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedUrl {
    is_https: bool,
    host: String,
    port: u16,
    base_path: String,
}

impl ParsedUrl {
    fn parse(raw: &str) -> MigrateHttpResult<Self> {
        let trimmed = raw.trim().trim_end_matches('/');
        let (is_https, rest) = if let Some(after) = trimmed.strip_prefix("https://") {
            (true, after)
        } else if let Some(after) = trimmed.strip_prefix("http://") {
            (false, after)
        } else {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "expected http:// or https:// scheme in [{raw}]"
            )));
        };

        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "missing host in [{raw}]"
            )));
        }

        let default_port = if is_https { 443 } else { 80 };
        let (host, port) = parse_host_port(authority, default_port)?;
        let base_path = path_part.trim_end_matches('/').to_owned();
        Ok(Self {
            is_https,
            host,
            port,
            base_path,
        })
    }

    fn host_header(&self) -> String {
        let default_port = if self.is_https { 443 } else { 80 };
        let display_host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == default_port {
            display_host
        } else {
            format!("{display_host}:{}", self.port)
        }
    }

    fn connect_addr(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn full_path(&self, path: &str) -> String {
        let normalized = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{path}")
        };
        if self.base_path.is_empty() {
            normalized
        } else {
            format!("{}{normalized}", self.base_path)
        }
    }
}

fn parse_host_port(authority: &str, default_port: u16) -> MigrateHttpResult<(String, u16)> {
    if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "unclosed IPv6 bracket in [{authority}]"
            )));
        };
        if ipv6.is_empty() {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "empty IPv6 host in [{authority}]"
            )));
        }
        if tail.is_empty() {
            return Ok((ipv6.to_owned(), default_port));
        }
        let Some(port_str) = tail.strip_prefix(':') else {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "unexpected characters after IPv6 host in [{authority}]"
            )));
        };
        let port = port_str.parse::<u16>().map_err(|_| {
            MigrateHttpError::InvalidUrl(format!("invalid port [{port_str}] in [{authority}]"))
        })?;
        return Ok((ipv6.to_owned(), port));
    }

    if let Some((host, port_str)) = authority.rsplit_once(':') {
        if host.is_empty() {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "empty host in [{authority}]"
            )));
        }
        let port = port_str.parse::<u16>().map_err(|_| {
            MigrateHttpError::InvalidUrl(format!("invalid port [{port_str}] in [{authority}]"))
        })?;
        Ok((host.to_owned(), port))
    } else {
        Ok((authority.to_owned(), default_port))
    }
}

/// Configuration for [`MigrateHttpClient`].
#[derive(Clone)]
pub struct HttpClientConfig {
    /// Cluster base URL (e.g. `http://127.0.0.1:9200` or `https://os.internal:9200`).
    pub base_url: String,
    /// Optional `user:pass` credentials encoded as HTTP Basic Auth.
    pub basic_auth: Option<String>,
    /// Optional path to a PEM-encoded CA certificate bundle for `https://`.
    pub ca_cert_path: Option<PathBuf>,
    /// Skip TLS certificate verification (dev/test clusters only).
    pub insecure: bool,
    /// Per-request timeout.
    pub timeout: Duration,
}

impl fmt::Debug for HttpClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpClientConfig")
            .field("base_url", &self.base_url)
            .field(
                "basic_auth",
                &self.basic_auth.as_ref().map(|_| "<redacted>"),
            )
            .field("ca_cert_path", &self.ca_cert_path)
            .field("insecure", &self.insecure)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl HttpClientConfig {
    /// Creates a new configuration with default timeout (`30s`).
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            basic_auth: None,
            ca_cert_path: None,
            insecure: false,
            timeout: DEFAULT_HTTP_TIMEOUT,
        }
    }

    /// Sets Basic Auth credentials (`user:pass`).
    #[must_use]
    pub fn with_basic_auth(mut self, user_pass: Option<String>) -> Self {
        self.basic_auth = user_pass;
        self
    }

    /// Sets a custom PEM root CA certificate path.
    #[must_use]
    pub fn with_ca_cert(mut self, path: Option<PathBuf>) -> Self {
        self.ca_cert_path = path;
        self
    }

    /// Enables or disables insecure TLS verification bypass.
    #[must_use]
    pub fn with_insecure(mut self, insecure: bool) -> Self {
        self.insecure = insecure;
        self
    }

    /// Sets the per-request timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

/// Async HTTP/HTTPS client with Basic Auth, custom CA, and bounded timeouts.
#[derive(Clone)]
pub struct MigrateHttpClient {
    base_url: String,
    parsed: ParsedUrl,
    auth_header: Option<String>,
    tls: Option<TlsConnector>,
    timeout: Duration,
}

impl fmt::Debug for MigrateHttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MigrateHttpClient")
            .field("base_url", &self.base_url)
            .field("has_auth", &self.auth_header.is_some())
            .field("tls", &self.tls.is_some())
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl MigrateHttpClient {
    /// Builds a new client from [`HttpClientConfig`].
    pub fn new(config: HttpClientConfig) -> MigrateHttpResult<Self> {
        let parsed = ParsedUrl::parse(&config.base_url)?;
        let auth_header = config
            .basic_auth
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|creds| format!("Basic {}", base64_encode(creds.as_bytes())));

        let tls = if parsed.is_https {
            Some(build_tls_connector(
                config.ca_cert_path.as_deref(),
                config.insecure,
            )?)
        } else {
            None
        };

        Ok(Self {
            base_url: config.base_url.trim().trim_end_matches('/').to_owned(),
            parsed,
            auth_header,
            tls,
            timeout: config.timeout,
        })
    }

    /// Returns the normalized base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Issues `GET <path>` and decodes the response body as JSON (empty body -> `Value::Null`).
    pub async fn get_json(&self, path: &str) -> MigrateHttpResult<(StatusCode, Value)> {
        self.request_json("GET", path, None).await
    }

    /// Issues `PUT <path>` with a JSON request body.
    pub async fn put_json(
        &self,
        path: &str,
        body: &Value,
    ) -> MigrateHttpResult<(StatusCode, Value)> {
        self.request_json("PUT", path, Some(body)).await
    }

    /// Issues `POST <path>` with a JSON request body.
    pub async fn post_json(
        &self,
        path: &str,
        body: &Value,
    ) -> MigrateHttpResult<(StatusCode, Value)> {
        self.request_json("POST", path, Some(body)).await
    }

    /// Issues `DELETE <path>` with an optional JSON request body.
    pub async fn delete_json(
        &self,
        path: &str,
        body: Option<&Value>,
    ) -> MigrateHttpResult<(StatusCode, Value)> {
        self.request_json("DELETE", path, body).await
    }

    /// Issues `POST <path>` with a raw NDJSON request body (`application/x-ndjson`).
    pub async fn post_ndjson(
        &self,
        path: &str,
        body: &[u8],
    ) -> MigrateHttpResult<(StatusCode, Value)> {
        let (status, raw_body) = self
            .send_raw("POST", path, Some(body), "application/x-ndjson")
            .await?;
        Ok((status, parse_json_body(raw_body)))
    }

    /// Issues `HEAD <path>` and returns `(StatusCode, Value::Null)`.
    pub async fn head(&self, path: &str) -> MigrateHttpResult<(StatusCode, Value)> {
        let (status, _) = self
            .send_raw("HEAD", path, None, "application/json")
            .await?;
        Ok((status, Value::Null))
    }

    /// Issues `HEAD <path>` and returns `true` on `2xx`, `false` on `404`.
    pub async fn head_exists(&self, path: &str) -> MigrateHttpResult<bool> {
        let (status, _) = self
            .send_raw("HEAD", path, None, "application/json")
            .await?;
        if status.is_success() {
            Ok(true)
        } else if status.is_not_found() {
            Ok(false)
        } else {
            Err(MigrateHttpError::Protocol(format!(
                "unexpected status [{status}] for HEAD {path}"
            )))
        }
    }

    async fn request_json(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> MigrateHttpResult<(StatusCode, Value)> {
        let encoded_body = match body {
            Some(v) => Some(serde_json::to_vec(v).map_err(|e| {
                MigrateHttpError::Json(format!("failed to serialize request body: {e}"))
            })?),
            None => None,
        };
        let (status, raw_body) = self
            .send_raw(method, path, encoded_body.as_deref(), "application/json")
            .await?;
        Ok((status, parse_json_body(raw_body)))
    }

    async fn send_raw(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        content_type: &str,
    ) -> MigrateHttpResult<(StatusCode, Vec<u8>)> {
        let full_path = self.parsed.full_path(path);
        let url_for_err = format!("{}{full_path}", self.base_url);
        let req_bytes = build_http_request(
            method,
            &full_path,
            &self.parsed.host_header(),
            self.auth_header.as_deref(),
            body,
            content_type,
        );
        let is_head = method.eq_ignore_ascii_case("HEAD");
        let addr = self.parsed.connect_addr();
        let tls = self.tls.clone();
        let host = self.parsed.host.clone();

        let fut = async move {
            let tcp = TcpStream::connect(&addr)
                .await
                .map_err(|e| MigrateHttpError::Io(format!("connect {addr}: {e}")))?;
            if let Some(connector) = tls {
                let server_name = ServerName::try_from(host.clone()).map_err(|_| {
                    MigrateHttpError::InvalidUrl(format!("invalid TLS server name [{host}]"))
                })?;
                let mut stream = connector
                    .connect(server_name, tcp)
                    .await
                    .map_err(|e| MigrateHttpError::Tls(format!("TLS handshake {addr}: {e}")))?;
                exchange_http(&mut stream, &req_bytes, is_head).await
            } else {
                let mut stream = tcp;
                exchange_http(&mut stream, &req_bytes, is_head).await
            }
        };

        timeout(self.timeout, fut)
            .await
            .map_err(|_| MigrateHttpError::Timeout {
                url: url_for_err,
                timeout: self.timeout,
            })?
    }
}

fn parse_json_body(raw_body: Vec<u8>) -> Value {
    let trimmed = raw_body.trim_ascii();
    if trimmed.is_empty() {
        return Value::Null;
    }
    serde_json::from_slice::<Value>(trimmed)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(trimmed).into_owned()))
}

fn build_http_request(
    method: &str,
    path: &str,
    host_header: &str,
    auth_header: Option<&str>,
    body: Option<&[u8]>,
    content_type: &str,
) -> Vec<u8> {
    let mut out = String::with_capacity(256 + body.map_or(0, <[u8]>::len));
    out.push_str(method);
    out.push(' ');
    out.push_str(path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(host_header);
    out.push_str("\r\nAccept: application/json\r\nConnection: close\r\n");
    out.push_str("User-Agent: quorix-migrate/0.1\r\n");
    if let Some(auth) = auth_header {
        out.push_str("Authorization: ");
        out.push_str(auth);
        out.push_str("\r\n");
    }
    if let Some(payload) = body {
        out.push_str("Content-Type: ");
        out.push_str(content_type);
        out.push_str("\r\nContent-Length: ");
        out.push_str(&payload.len().to_string());
        out.push_str("\r\n\r\n");
        let mut bytes = out.into_bytes();
        bytes.extend_from_slice(payload);
        bytes
    } else {
        out.push_str("\r\n");
        out.into_bytes()
    }
}

async fn exchange_http<S>(
    stream: &mut S,
    request: &[u8],
    is_head: bool,
) -> MigrateHttpResult<(StatusCode, Vec<u8>)>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    stream
        .write_all(request)
        .await
        .map_err(|e| MigrateHttpError::Io(format!("write request: {e}")))?;
    stream
        .flush()
        .await
        .map_err(|e| MigrateHttpError::Io(format!("flush request: {e}")))?;

    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 8192];
    loop {
        let n = stream
            .read(&mut buf)
            .await
            .map_err(|e| MigrateHttpError::Io(format!("read response: {e}")))?;
        if n == 0 {
            break;
        }
        if raw.len().saturating_add(n) > MAX_RESPONSE_BYTES {
            return Err(MigrateHttpError::Protocol(format!(
                "response exceeded {MAX_RESPONSE_BYTES} byte limit"
            )));
        }
        raw.extend_from_slice(&buf[..n]);
    }
    parse_http_response(&raw, is_head)
}

fn parse_http_response(raw: &[u8], is_head: bool) -> MigrateHttpResult<(StatusCode, Vec<u8>)> {
    let Some(header_end) = find_bytes(raw, b"\r\n\r\n") else {
        return Err(MigrateHttpError::Protocol(
            "missing HTTP header terminator".to_owned(),
        ));
    };
    let head_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|e| MigrateHttpError::Protocol(format!("non-UTF-8 response headers: {e}")))?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| MigrateHttpError::Protocol("missing HTTP status line".to_owned()))?;
    let code_str = status_line.split_whitespace().nth(1).ok_or_else(|| {
        MigrateHttpError::Protocol(format!("malformed status line [{status_line}]"))
    })?;
    let code = code_str
        .parse::<u16>()
        .map_err(|_| MigrateHttpError::Protocol(format!("invalid status code [{code_str}]")))?;

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().ok();
            }
        }
    }

    if is_head || code == 204 || code == 304 {
        return Ok((StatusCode(code), Vec::new()));
    }

    let body_slice = &raw[header_end + 4..];
    let body = if is_chunked {
        decode_chunked_body(body_slice)?
    } else if let Some(len) = content_length {
        if body_slice.len() < len {
            return Err(MigrateHttpError::Protocol(format!(
                "truncated response body: expected {len} bytes, got {}",
                body_slice.len()
            )));
        }
        body_slice[..len].to_vec()
    } else {
        body_slice.to_vec()
    };

    Ok((StatusCode(code), body))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked_body(input: &[u8]) -> MigrateHttpResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(rel_crlf) = find_bytes(&input[pos..], b"\r\n") else {
            return Err(MigrateHttpError::Protocol(
                "unterminated chunk size line".to_owned(),
            ));
        };
        let size_line = std::str::from_utf8(&input[pos..pos + rel_crlf])
            .map_err(|e| MigrateHttpError::Protocol(format!("invalid chunk header UTF-8: {e}")))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| MigrateHttpError::Protocol(format!("invalid chunk size [{hex_part}]")))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            return Ok(out);
        }
        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| MigrateHttpError::Protocol("chunk length overflow".to_owned()))?;
        if end + 2 > input.len() {
            return Err(MigrateHttpError::Protocol(
                "truncated chunk payload".to_owned(),
            ));
        }
        out.extend_from_slice(&input[pos..end]);
        pos = end + 2;
    }
    Ok(out)
}

#[allow(deprecated)]
fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn build_tls_connector(
    ca_cert_path: Option<&std::path::Path>,
    insecure: bool,
) -> MigrateHttpResult<TlsConnector> {
    let provider = ring_provider();
    let cfg = if insecure {
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| MigrateHttpError::Tls(format!("TLS protocol config: {e}")))?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoVerifyServerCert))
            .with_no_client_auth()
    } else if let Some(path) = ca_cert_path {
        let pem = std::fs::read(path)
            .map_err(|e| MigrateHttpError::Io(format!("read --ca-cert {}: {e}", path.display())))?;
        let roots = load_root_store_from_pem(&pem).map_err(|e| {
            MigrateHttpError::Tls(format!("load --ca-cert {}: {e}", path.display()))
        })?;
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| MigrateHttpError::Tls(format!("TLS protocol config: {e}")))?
            .with_root_certificates(roots)
            .with_no_client_auth()
    } else {
        return Err(MigrateHttpError::Tls(
            "https:// target requires either --ca-cert <pem-path> or --insecure".to_owned(),
        ));
    };
    Ok(TlsConnector::from(Arc::new(cfg)))
}

#[derive(Debug)]
struct NoVerifyServerCert;

impl ServerCertVerifier for NoVerifyServerCert {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![
            SignatureScheme::RSA_PKCS1_SHA256,
            SignatureScheme::RSA_PKCS1_SHA384,
            SignatureScheme::RSA_PKCS1_SHA512,
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::RSA_PSS_SHA256,
            SignatureScheme::RSA_PSS_SHA384,
            SignatureScheme::RSA_PSS_SHA512,
            SignatureScheme::ED25519,
        ]
    }
}

/// Standard RFC 4648 base64 encoder (with `=` padding).
#[must_use]
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"admin:admin"), "YWRtaW46YWRtaW4=");
    }

    #[test]
    fn parses_http_and_https_urls() {
        let http = ParsedUrl::parse("http://127.0.0.1:9200/").expect("parse http");
        assert!(!http.is_https);
        assert_eq!(http.host, "127.0.0.1");
        assert_eq!(http.port, 9200);
        assert_eq!(http.host_header(), "127.0.0.1:9200");

        let https = ParsedUrl::parse("https://os.local/api").expect("parse https");
        assert!(https.is_https);
        assert_eq!(https.port, 443);
        assert_eq!(https.full_path("/_count"), "/api/_count");

        let v6 = ParsedUrl::parse("http://[::1]:9201").expect("parse ipv6");
        assert_eq!(v6.connect_addr(), "[::1]:9201");
    }

    #[test]
    fn decodes_chunked_response() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"ok\"\r\n6\r\n:true}\r\n0\r\n\r\n";
        let (status, body) = parse_http_response(raw, false).expect("parse chunked");
        assert_eq!(status, StatusCode(200));
        assert_eq!(body, br#"{"ok":true}"#);
    }

    #[test]
    fn debug_redacts_basic_auth() {
        let cfg = HttpClientConfig::new("http://127.0.0.1:9200")
            .with_basic_auth(Some("admin:super-secret".to_owned()));
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret"));
        assert!(dbg.contains("<redacted>"));
    }
}
