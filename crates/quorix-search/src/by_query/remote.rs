//! SSRF-safe `reindex.remote.whitelist` validation and lightweight HTTP/1.1 remote `_reindex`
//! client over `tokio::net::TcpStream`.
//!
//! Zero DOM allocations (`sonic_rs::LazyValue` captures raw `_source` slices directly) and
//! zero credential leakage in error messages or `Debug` output.

use std::collections::HashSet;
use std::time::Duration;

use quorix_common::outbound_tls::OutboundTls;
use quorix_common::{BoxFuture, QuorixError, QuorixResult};
use serde::Deserialize;
use sonic_rs::LazyValue;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::by_query::dto::{ByQuerySourceDoc, RemoteSourceConfig, SliceRef};

/// Default TCP connect timeout for remote `_reindex` connections (ms).
pub const DEFAULT_REMOTE_CONNECT_TIMEOUT_MS: u64 = 10_000;

/// Default socket read/write timeout for remote `_reindex` requests (ms).
pub const DEFAULT_REMOTE_SOCKET_TIMEOUT_MS: u64 = 30_000;

/// Largest response read from a remote cluster (the buffer limit OpenSearch uses).
const MAX_REMOTE_RESPONSE_BYTES: u64 = 100 * 1024 * 1024;

trait RemoteIo: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> RemoteIo for T {}

/// Parsed and validated remote endpoint URL (strictly `http` or `https`, no embedded creds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRemoteEndpoint {
    /// Lowercase URL scheme (`"http"` or `"https"`).
    pub scheme: String,
    /// Lowercase normalized host (without IPv6 brackets).
    pub host: String,
    /// Explicit TCP port number.
    pub port: u16,
    /// Host header authority string (e.g. `"127.0.0.1:9200"` or `"[::1]:9200"`).
    pub authority: String,
    /// Normalized base path prefix (empty or starting with `/`, never trailing `/`).
    pub base_path: String,
}

impl ParsedRemoteEndpoint {
    /// Parses and validates a remote OpenSearch base URL (rejecting wildcards, unsupported
    /// schemes, embedded credentials, query strings, fragments, and missing ports).
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        let trimmed = raw.trim();
        let Some((scheme_raw, rest)) = trimmed.split_once("://") else {
            return Err(QuorixError::IllegalArgument {
                reason: "remote host must include an explicit scheme (http:// or https://)"
                    .to_owned(),
            });
        };
        let scheme = scheme_raw.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported remote reindex scheme [{scheme}]: only http and https are allowed"
                ),
            });
        }

        if rest.contains('?') || rest.contains('#') {
            return Err(QuorixError::IllegalArgument {
                reason: "remote host must not contain query strings or fragments".to_owned(),
            });
        }

        let (authority_raw, path_raw) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        if authority_raw.contains('@') {
            return Err(QuorixError::IllegalArgument {
                reason: "remote host must not embed credentials in the URL; use username/password fields"
                    .to_owned(),
            });
        }
        if authority_raw.contains('*') || authority_raw.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "remote host must specify an explicit non-wildcard host and port"
                    .to_owned(),
            });
        }
        if path_raw.contains("..") {
            return Err(QuorixError::IllegalArgument {
                reason: "remote host path must not contain traversal segments".to_owned(),
            });
        }

        let (host, port) = parse_host_port(authority_raw)?;
        let normalized_authority = if host.contains(':') {
            format!("[{host}]:{port}")
        } else {
            format!("{host}:{port}")
        };
        let base_path = path_raw.trim_end_matches('/').to_owned();

        Ok(Self {
            scheme,
            host,
            port,
            authority: normalized_authority,
            base_path,
        })
    }
}

fn parse_host_port(authority: &str) -> QuorixResult<(String, u16)> {
    if authority.contains('*') {
        return Err(QuorixError::IllegalArgument {
            reason: "wildcard host entries are not allowed in remote reindex host/whitelist"
                .to_owned(),
        });
    }

    let (host_part, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6, rest)) = after_bracket.split_once(']') else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid IPv6 host authority [{authority}]"),
            });
        };
        let Some(port_s) = rest.strip_prefix(':') else {
            return Err(QuorixError::IllegalArgument {
                reason: "remote reindex host must include an explicit :port".to_owned(),
            });
        };
        (ipv6, port_s)
    } else {
        let Some((h, p)) = authority.rsplit_once(':') else {
            return Err(QuorixError::IllegalArgument {
                reason: "remote reindex host must include an explicit :port".to_owned(),
            });
        };
        (h, p)
    };

    let host = host_part.trim().to_ascii_lowercase();
    if host.is_empty()
        || host
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err(QuorixError::IllegalArgument {
            reason: "remote reindex host is empty or contains invalid characters".to_owned(),
        });
    }

    let port = port_str
        .parse::<u16>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid remote reindex port [{port_str}]"),
        })?;
    if port == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "remote reindex port must be between 1 and 65535".to_owned(),
        });
    }

    Ok((host, port))
}

/// Strict SSRF-safe allowlist corresponding to `reindex.remote.whitelist`.
///
/// Only exact lowercase `(host, port)` matches are permitted; wildcards, missing ports, and
/// embedded credentials are rejected.
#[derive(Debug, Clone, Default)]
pub struct RemoteWhitelist {
    entries: HashSet<(String, u16)>,
}

impl RemoteWhitelist {
    /// Creates an empty whitelist that denies all remote `_reindex` hosts.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            entries: HashSet::new(),
        }
    }

    /// Parses a list of `host:port` (or `[::1]:port`) allowlist entries.
    pub fn from_entries<I, S>(entries: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut set = HashSet::new();
        for entry in entries {
            let trimmed = entry.as_ref().trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.contains("://") {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("whitelist entry [{trimmed}] must be host:port without scheme"),
                });
            }
            let (host, port) = parse_host_port(trimmed)?;
            set.insert((host, port));
        }
        Ok(Self { entries: set })
    }

    /// Returns `true` if the whitelist contains no allowed hosts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Validates `raw_host` URL and enforces explicit membership in this whitelist.
    pub fn validate(&self, raw_host: &str) -> QuorixResult<ParsedRemoteEndpoint> {
        let endpoint = ParsedRemoteEndpoint::parse(raw_host)?;
        if !self
            .entries
            .contains(&(endpoint.host.clone(), endpoint.port))
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "[{}:{}] not whitelisted in reindex.remote.whitelist",
                    endpoint.host, endpoint.port
                ),
            });
        }
        Ok(endpoint)
    }
}

/// Single page returned from a remote OpenSearch scroll request.
#[derive(Debug, Clone, Default)]
pub struct RemoteScrollPage {
    /// Remote scroll identifier to pass to `next_scroll` / `clear_scroll`.
    pub scroll_id: Option<String>,
    /// Total matching hit count reported by the remote server.
    pub total: u64,
    /// Decoded documents from this page.
    pub hits: Vec<ByQuerySourceDoc>,
}

/// Polymorphic remote OpenSearch scroll client trait (`Arc<dyn RemoteReindexClient>`).
pub trait RemoteReindexClient: Send + Sync {
    /// Opens a scroll search against a remote OpenSearch cluster.
    #[allow(clippy::too_many_arguments)]
    fn open_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        indices: &'a [String],
        query_json: Option<&'a str>,
        size: usize,
        slice: Option<SliceRef>,
        keep_alive: &'a str,
    ) -> BoxFuture<'a, QuorixResult<RemoteScrollPage>>;

    /// Fetches the next page for an active remote scroll cursor.
    fn next_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        scroll_id: &'a str,
        keep_alive: &'a str,
    ) -> BoxFuture<'a, QuorixResult<RemoteScrollPage>>;

    /// Clears a remote scroll cursor (best-effort cleanup).
    fn clear_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        scroll_id: &'a str,
    ) -> BoxFuture<'a, QuorixResult<()>>;
}

/// Lightweight HTTP/1.1 remote `_reindex` client built directly on `tokio::net::TcpStream`.
///
/// Supports `Content-Length` and `Transfer-Encoding: chunked` decoding, Basic Auth, and
/// streaming `sonic_rs` JSON parsing with zero DOM allocations.
#[derive(Debug, Clone)]
pub struct HttpRemoteReindexClient {
    whitelist: RemoteWhitelist,
    tls: Option<OutboundTls>,
}

impl HttpRemoteReindexClient {
    /// Creates a client enforcing `whitelist` before opening any TCP connection.
    #[must_use]
    pub fn new(whitelist: RemoteWhitelist) -> Self {
        Self {
            whitelist,
            tls: None,
        }
    }

    /// Uses `tls` for `https://` sources instead of the client built from `reindex.ssl.*`.
    #[must_use]
    pub fn with_tls(mut self, tls: OutboundTls) -> Self {
        self.tls = Some(tls);
        self
    }

    /// Returns a reference to the configured [`RemoteWhitelist`].
    #[must_use]
    pub const fn whitelist(&self) -> &RemoteWhitelist {
        &self.whitelist
    }

    async fn send_request(
        &self,
        config: &RemoteSourceConfig,
        method: &str,
        path_and_query: &str,
        body: Option<&str>,
    ) -> QuorixResult<(u16, Vec<u8>)> {
        let endpoint = self.whitelist.validate(&config.host)?;
        let tls = if endpoint.scheme == "https" {
            Some(match &self.tls {
                Some(tls) => tls.clone(),
                None => OutboundTls::for_reindex()?,
            })
        } else {
            None
        };

        let connect_timeout = Duration::from_millis(
            config
                .connect_timeout_ms
                .unwrap_or(DEFAULT_REMOTE_CONNECT_TIMEOUT_MS),
        );
        let socket_timeout = Duration::from_millis(
            config
                .socket_timeout_ms
                .unwrap_or(DEFAULT_REMOTE_SOCKET_TIMEOUT_MS),
        );

        let connect_addr = endpoint.authority.as_str();
        let connect_err = |err: std::io::Error| QuorixError::Io {
            reason: format!(
                "remote reindex connect to [{}] failed: {err}",
                endpoint.authority
            ),
            caused_by: None,
        };
        let connect_timed_out = || QuorixError::Timeout {
            reason: format!(
                "remote reindex connect to [{}] timed out",
                endpoint.authority
            ),
        };
        let tcp = tokio::time::timeout(connect_timeout, TcpStream::connect(connect_addr))
            .await
            .map_err(|_| connect_timed_out())?
            .map_err(connect_err)?;
        let mut stream: Box<dyn RemoteIo> = match tls {
            Some(tls) => Box::new(
                tokio::time::timeout(connect_timeout, tls.connect(tcp, &endpoint.host))
                    .await
                    .map_err(|_| connect_timed_out())?
                    .map_err(connect_err)?,
            ),
            None => Box::new(tcp),
        };

        let full_path = format!("{}{path_and_query}", endpoint.base_path);
        let body_bytes = body.map_or(&[][..], str::as_bytes);
        let mut req_buf = String::with_capacity(256 + body_bytes.len());
        req_buf.push_str(method);
        req_buf.push(' ');
        req_buf.push_str(&full_path);
        req_buf.push_str(" HTTP/1.1\r\nHost: ");
        req_buf.push_str(&endpoint.authority);
        req_buf.push_str("\r\nConnection: close\r\nAccept: application/json\r\n");

        if !body_bytes.is_empty() {
            req_buf.push_str("Content-Type: application/json\r\nContent-Length: ");
            req_buf.push_str(&body_bytes.len().to_string());
            req_buf.push_str("\r\n");
        }

        if let Some(ref user) = config.username {
            let pass = config.password.as_deref().unwrap_or("");
            let encoded = base64_encode(format!("{user}:{pass}").as_bytes());
            req_buf.push_str("Authorization: Basic ");
            req_buf.push_str(&encoded);
            req_buf.push_str("\r\n");
        }

        for (k, v) in &config.headers {
            if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) {
                return Err(QuorixError::IllegalArgument {
                    reason: "remote request header must not contain CRLF characters".to_owned(),
                });
            }
            if k.eq_ignore_ascii_case("host")
                || k.eq_ignore_ascii_case("content-length")
                || k.eq_ignore_ascii_case("connection")
            {
                continue;
            }
            req_buf.push_str(k);
            req_buf.push_str(": ");
            req_buf.push_str(v);
            req_buf.push_str("\r\n");
        }

        req_buf.push_str("\r\n");

        tokio::time::timeout(socket_timeout, async {
            stream.write_all(req_buf.as_bytes()).await?;
            if !body_bytes.is_empty() {
                stream.write_all(body_bytes).await?;
            }
            stream.flush().await
        })
        .await
        .map_err(|_| QuorixError::Timeout {
            reason: format!("remote reindex write to [{}] timed out", endpoint.authority),
        })?
        .map_err(|err| QuorixError::Io {
            reason: format!(
                "remote reindex write to [{}] failed: {err}",
                endpoint.authority
            ),
            caused_by: None,
        })?;

        let mut raw_resp = Vec::new();
        let read = tokio::time::timeout(
            socket_timeout,
            (&mut stream)
                .take(MAX_REMOTE_RESPONSE_BYTES + 1)
                .read_to_end(&mut raw_resp),
        )
        .await
        .map_err(|_| QuorixError::Timeout {
            reason: format!(
                "remote reindex read from [{}] timed out",
                endpoint.authority
            ),
        })?;
        match read {
            Ok(_) => {}
            // A server that closes a TLS connection without close_notify after its answer.
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof && !raw_resp.is_empty() => {
            }
            Err(err) => {
                return Err(QuorixError::Io {
                    reason: format!(
                        "remote reindex read from [{}] failed: {err}",
                        endpoint.authority
                    ),
                    caused_by: None,
                });
            }
        }
        if raw_resp.len() as u64 > MAX_REMOTE_RESPONSE_BYTES {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "remote reindex response from [{}] exceeds the buffer limit of {MAX_REMOTE_RESPONSE_BYTES} bytes",
                    endpoint.authority
                ),
            });
        }
        parse_http_response(&raw_resp, &endpoint.authority)
    }
}

impl RemoteReindexClient for HttpRemoteReindexClient {
    fn open_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        indices: &'a [String],
        query_json: Option<&'a str>,
        size: usize,
        slice: Option<SliceRef>,
        keep_alive: &'a str,
    ) -> BoxFuture<'a, QuorixResult<RemoteScrollPage>> {
        Box::pin(async move {
            let path = if indices.is_empty() {
                format!("/_search?scroll={keep_alive}")
            } else {
                format!("/{}/_search?scroll={keep_alive}", indices.join(","))
            };

            let mut body = String::with_capacity(128 + query_json.map_or(0, str::len));
            body.push_str("{\"size\":");
            body.push_str(&size.to_string());
            if let Some(q) = query_json {
                let trimmed = q.trim();
                if !trimmed.is_empty() {
                    body.push_str(",\"query\":");
                    body.push_str(trimmed);
                }
            }
            if let Some(sl) = slice
                && sl.max > 1
            {
                body.push_str(",\"slice\":{\"id\":");
                body.push_str(&sl.id.to_string());
                body.push_str(",\"max\":");
                body.push_str(&sl.max.to_string());
                body.push('}');
            }
            body.push('}');

            let (status, payload) = self
                .send_request(config, "POST", &path, Some(&body))
                .await?;
            if !(200..300).contains(&status) {
                return Err(remote_http_status_error(status, &payload));
            }
            decode_scroll_page(&payload)
        })
    }

    fn next_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        scroll_id: &'a str,
        keep_alive: &'a str,
    ) -> BoxFuture<'a, QuorixResult<RemoteScrollPage>> {
        Box::pin(async move {
            let escaped_scroll_id =
                sonic_rs::to_string(scroll_id).map_err(|e| QuorixError::Internal {
                    reason: format!("failed to serialize scroll_id: {e}"),
                    caused_by: None,
                })?;
            let escaped_keep_alive =
                sonic_rs::to_string(keep_alive).map_err(|e| QuorixError::Internal {
                    reason: format!("failed to serialize scroll keep_alive: {e}"),
                    caused_by: None,
                })?;
            let body =
                format!("{{\"scroll\":{escaped_keep_alive},\"scroll_id\":{escaped_scroll_id}}}");

            let (status, payload) = self
                .send_request(config, "POST", "/_search/scroll", Some(&body))
                .await?;
            if !(200..300).contains(&status) {
                return Err(remote_http_status_error(status, &payload));
            }
            decode_scroll_page(&payload)
        })
    }

    fn clear_scroll<'a>(
        &'a self,
        config: &'a RemoteSourceConfig,
        scroll_id: &'a str,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move {
            let escaped_scroll_id =
                sonic_rs::to_string(scroll_id).map_err(|e| QuorixError::Internal {
                    reason: format!("failed to serialize scroll_id: {e}"),
                    caused_by: None,
                })?;
            let body = format!("{{\"scroll_id\":[{escaped_scroll_id}]}}");
            let _ = self
                .send_request(config, "DELETE", "/_search/scroll", Some(&body))
                .await?;
            Ok(())
        })
    }
}

fn remote_http_status_error(status: u16, body: &[u8]) -> QuorixError {
    let snippet = String::from_utf8_lossy(&body[..body.len().min(256)]);
    if status == 401 {
        return QuorixError::Unauthorized {
            reason: format!("remote reindex returned HTTP 401: {snippet}"),
        };
    }
    if status == 403 {
        return QuorixError::Forbidden {
            reason: format!("remote reindex returned HTTP 403: {snippet}"),
        };
    }
    QuorixError::Internal {
        reason: format!("remote reindex returned HTTP {status}: {snippet}"),
        caused_by: None,
    }
}

/// Splits a complete HTTP/1.1 response into its status and its decoded body.
pub fn parse_http_response(raw: &[u8], authority: &str) -> QuorixResult<(u16, Vec<u8>)> {
    let Some(header_end) = find_subslice(raw, b"\r\n\r\n") else {
        return Err(QuorixError::Internal {
            reason: format!(
                "malformed HTTP/1.1 response from [{authority}]: missing header terminator"
            ),
            caused_by: None,
        });
    };

    let head = std::str::from_utf8(&raw[..header_end]).map_err(|_| QuorixError::Internal {
        reason: format!("malformed HTTP/1.1 response headers from [{authority}]"),
        caused_by: None,
    })?;
    let body_raw = &raw[header_end + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| QuorixError::Internal {
            reason: format!("malformed HTTP status line from [{authority}]"),
            caused_by: None,
        })?;

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if name.trim().eq_ignore_ascii_case("content-length") {
                let parsed = value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| QuorixError::Internal {
                        reason: format!("malformed Content-Length header from [{authority}]"),
                        caused_by: None,
                    })?;
                if content_length.is_some_and(|prev| prev != parsed) {
                    return Err(QuorixError::Internal {
                        reason: format!("conflicting Content-Length headers from [{authority}]"),
                        caused_by: None,
                    });
                }
                content_length = Some(parsed);
            }
        }
    }

    if is_chunked && content_length.is_some() {
        return Err(QuorixError::Internal {
            reason: format!(
                "ambiguous HTTP response from [{authority}]: both Transfer-Encoding and Content-Length present"
            ),
            caused_by: None,
        });
    }

    let decoded = if is_chunked {
        decode_chunked(body_raw)?
    } else if let Some(len) = content_length {
        if body_raw.len() < len {
            return Err(QuorixError::Internal {
                reason: format!(
                    "truncated HTTP response from [{authority}]: expected {len} bytes, got {}",
                    body_raw.len()
                ),
                caused_by: None,
            });
        }
        body_raw[..len].to_vec()
    } else {
        body_raw.to_vec()
    };

    Ok((status, decoded))
}

fn decode_chunked(mut input: &[u8]) -> QuorixResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(line_end) = find_subslice(input, b"\r\n") else {
            return Err(QuorixError::Internal {
                reason: "malformed chunked HTTP body: missing chunk size CRLF".to_owned(),
                caused_by: None,
            });
        };
        let size_line =
            std::str::from_utf8(&input[..line_end]).map_err(|_| QuorixError::Internal {
                reason: "malformed chunked HTTP body: non-UTF8 chunk size".to_owned(),
                caused_by: None,
            })?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| QuorixError::Internal {
            reason: format!("malformed chunked HTTP body: invalid chunk size [{hex_part}]"),
            caused_by: None,
        })?;
        input = &input[line_end + 2..];
        if chunk_len == 0 {
            break;
        }
        let Some(chunk_end) = chunk_len.checked_add(2) else {
            return Err(QuorixError::Internal {
                reason: "malformed chunked HTTP body: chunk size overflow".to_owned(),
                caused_by: None,
            });
        };
        if input.len() < chunk_end {
            return Err(QuorixError::Internal {
                reason: "truncated chunked HTTP body".to_owned(),
                caused_by: None,
            });
        }
        if &input[chunk_len..chunk_end] != b"\r\n" {
            return Err(QuorixError::Internal {
                reason: "malformed chunked HTTP body: missing chunk terminator CRLF".to_owned(),
                caused_by: None,
            });
        }
        out.extend_from_slice(&input[..chunk_len]);
        input = &input[chunk_end..];
    }
    Ok(out)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTotalHits {
    Object { value: u64 },
    Scalar(u64),
}

impl RawTotalHits {
    fn value(self) -> u64 {
        match self {
            Self::Object { value } | Self::Scalar(value) => value,
        }
    }
}

#[derive(Deserialize)]
struct RawScrollHit<'a> {
    #[serde(rename = "_index")]
    index: String,
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_routing", default)]
    routing: Option<String>,
    #[serde(rename = "_seq_no", default)]
    seq_no: Option<u64>,
    #[serde(rename = "_primary_term", default)]
    primary_term: Option<u64>,
    #[serde(rename = "_version", default)]
    version: Option<u64>,
    #[serde(rename = "_source", borrow)]
    source: Option<LazyValue<'a>>,
}

#[derive(Deserialize)]
struct RawScrollHitsSection<'a> {
    #[serde(default)]
    total: Option<RawTotalHits>,
    #[serde(default, borrow)]
    hits: Vec<RawScrollHit<'a>>,
}

#[derive(Deserialize)]
struct RawScrollResponse<'a> {
    #[serde(rename = "_scroll_id", default)]
    scroll_id: Option<String>,
    #[serde(borrow)]
    hits: RawScrollHitsSection<'a>,
}

fn decode_scroll_page(payload: &[u8]) -> QuorixResult<RemoteScrollPage> {
    let raw: RawScrollResponse<'_> =
        sonic_rs::from_slice(payload).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse remote scroll response: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?;

    let total = raw
        .hits
        .total
        .map_or(raw.hits.hits.len() as u64, RawTotalHits::value);
    let hits = raw
        .hits
        .hits
        .into_iter()
        .map(|h| ByQuerySourceDoc {
            index: h.index,
            id: h.id,
            routing: h.routing,
            seq_no: h.seq_no,
            primary_term: h.primary_term,
            version: h.version,
            source_json: h
                .source
                .map_or_else(|| "{}".to_owned(), |v| v.as_raw_str().to_owned()),
        })
        .collect();

    Ok(RemoteScrollPage {
        scroll_id: raw.scroll_id,
        total,
        hits,
    })
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };

        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitelist_allows_exact_host_port_and_denies_others() {
        let wl = RemoteWhitelist::from_entries(["127.0.0.1:9200", "[::1]:9200"]).unwrap();
        let ep = wl.validate("http://127.0.0.1:9200").unwrap();
        assert_eq!(ep.host, "127.0.0.1");
        assert_eq!(ep.port, 9200);

        assert!(wl.validate("http://127.0.0.1:9201").is_err());
        assert!(wl.validate("http://evil.example:9200").is_err());
        assert!(wl.validate("file://127.0.0.1:9200").is_err());
        assert!(wl.validate("http://user:pass@127.0.0.1:9200").is_err());
        assert!(wl.validate("http://*:9200").is_err());
        assert!(RemoteWhitelist::from_entries(["*:9200"]).is_err());
        assert!(RemoteWhitelist::from_entries(["127.0.0.1"]).is_err());
    }

    #[test]
    fn remote_source_config_debug_redacts_credentials() {
        let mut cfg = RemoteSourceConfig::new("http://127.0.0.1:9200");
        cfg.username = Some("secret_user".to_owned());
        cfg.password = Some("super_secret_pw".to_owned());
        cfg.headers
            .insert("Authorization".to_owned(), "Bearer tok".to_owned());
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("secret_user"));
        assert!(!dbg.contains("super_secret_pw"));
        assert!(!dbg.contains("Bearer tok"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn decode_chunked_handles_multiple_chunks() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let out = decode_chunked(raw).unwrap();
        assert_eq!(out, b"hello world");
    }

    #[test]
    fn parse_http_response_rejects_overflow_and_ambiguous_framing() {
        assert!(decode_chunked(b"FFFFFFFFFFFFFFFF\r\n").is_err());
        assert!(decode_chunked(b"FFFFFFFFFFFFFFFE\r\n").is_err());
        assert!(decode_chunked(b"2\r\nabXX0\r\n\r\n").is_err());

        let bad_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999999999999\r\n\r\n{}";
        assert!(parse_http_response(bad_cl, "127.0.0.1:9200").is_err());

        let dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}";
        assert!(parse_http_response(dup_cl, "127.0.0.1:9200").is_err());

        let both =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n";
        assert!(parse_http_response(both, "127.0.0.1:9200").is_err());
    }

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"user:pass"), "dXNlcjpwYXNz");
    }
}
