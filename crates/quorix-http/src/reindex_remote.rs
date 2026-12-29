//! `_reindex` from a remote cluster: the allowlist, the `remote` object of a request and the
//! scroll reads over HTTP or HTTPS (`reindex.ssl.*`).

use std::fmt;
use std::sync::RwLock;
use std::time::Duration;

use quorix_common::outbound_tls::OutboundTls;
use quorix_common::{CausedBy, QuorixError, QuorixResult};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::runtime::Handle;

use crate::by_query::SourceDoc;

/// Most bytes of one answer of the remote cluster.
pub(crate) const MAX_RESPONSE_BYTES: usize = 100 * 1024 * 1024;

/// How long the remote keeps the scroll between two pages.
const SCROLL_KEEP_ALIVE: &str = "5m";

/// Default of `socket_timeout` and `connect_timeout`.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// A timeout of `-1` has no end in OpenSearch, and no timeout may hold a worker longer than
/// this here.
pub(crate) const UNLIMITED_TIMEOUT: Duration = Duration::from_secs(3600);

static ALLOWLIST: RwLock<Vec<String>> = RwLock::new(Vec::new());

/// Sets `reindex.remote.allowlist`: patterns of `host:port` in which `*` matches any run of
/// characters.
pub fn set_reindex_remote_allowlist(patterns: Vec<String>) {
    *ALLOWLIST
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = patterns;
}

/// `Regex.simpleMatch`: `*` is the only wildcard.
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = Some((pi, ti));
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some((star_p, star_t)) = star {
            pi = star_p + 1;
            ti = star_t + 1;
            star = Some((star_p, star_t + 1));
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn typed(
    status: u16,
    error_type: &str,
    reason: impl Into<String>,
    cause: Option<CausedBy>,
) -> QuorixError {
    QuorixError::Typed {
        status,
        error_type: error_type.to_owned(),
        reason: reason.into(),
        caused_by: cause.map(Box::new),
    }
}

/// The `remote` object of a `_reindex` request or a remote cluster endpoint.
#[derive(Clone)]
pub(crate) struct RemoteSpec {
    scheme: String,
    host: String,
    port: u16,
    path_prefix: String,
    username: Option<String>,
    password: Option<String>,
    headers: Vec<(String, String)>,
    socket_timeout: Duration,
    connect_timeout: Duration,
    query: Value,
    use_remote_cluster_tls: bool,
    max_response_bytes: usize,
}

/// Failure category of a raw HTTP(S) call before mapping to endpoint-specific error text.
pub(crate) enum RawCallError {
    BadScheme(String),
    BadHeader,
    ConnectTimeout,
    ConnectRefused,
    ConnectIo(String),
    TlsConfig(String),
    TlsHandshakeTimeout,
    TlsHandshake(String),
    SocketTimeout,
    Io(String),
    ResponseTooLarge,
    InvalidResponse,
}

impl fmt::Debug for RemoteSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteSpec")
            .field("host", &self.host)
            .field("port", &self.port)
            .finish_non_exhaustive()
    }
}

/// The order in which a `java.util.HashMap` of these keys, put in this order, lists them.
fn java_hash_order(keys: &[String]) -> Vec<String> {
    let mut capacity = 16usize;
    while keys.len() * 4 > capacity * 3 {
        capacity *= 2;
    }
    let mut slots: Vec<(usize, usize, &String)> = keys
        .iter()
        .enumerate()
        .map(|(position, key)| {
            let mut hash: u32 = 0;
            for unit in key.encode_utf16() {
                hash = hash.wrapping_mul(31).wrapping_add(u32::from(unit));
            }
            let spread = hash ^ (hash >> 16);
            ((spread as usize) & (capacity - 1), position, key)
        })
        .collect();
    slots.sort_by_key(|(bucket, position, _)| (*bucket, *position));
    slots.into_iter().map(|(_, _, key)| key.clone()).collect()
}

fn extract_string(map: &mut Map<String, Value>, name: &str) -> QuorixResult<Option<String>> {
    match map.remove(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(other) => Err(illegal(format!(
            "Expected [{name}] to be a string but was [{other}]"
        ))),
    }
}

/// `scheme://host:port/path` as `java.net.URI` reads it: the port is required.
pub(crate) fn split_host(host: &str) -> Option<(String, String, u16, String)> {
    if host.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }
    let (scheme, rest) = host.split_once("://")?;
    let mut chars = scheme.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphabetic()
        || !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (name, port) = if authority.starts_with('[') {
        let close = authority.find(']')?;
        (
            &authority[..=close],
            authority[close + 1..].strip_prefix(':')?,
        )
    } else {
        authority.rsplit_once(':')?
    };
    if name.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
    Some((
        scheme.to_owned(),
        name.to_owned(),
        port.parse().ok()?,
        tail[..path_end].to_owned(),
    ))
}

/// The number a time value holds before its unit, as `TimeValue` tries to read it.
fn time_number_part(raw: &str) -> String {
    let normalized = raw.to_lowercase();
    let normalized = normalized.trim();
    for suffix in ["nanos", "micros", "ms", "s"] {
        if let Some(number) = normalized.strip_suffix(suffix) {
            return number.trim().to_owned();
        }
    }
    for suffix in ["m", "h", "d"] {
        let hit = if suffix == "m" {
            raw.ends_with('m')
        } else {
            normalized.ends_with(suffix)
        };
        if hit {
            return normalized[..normalized.len() - 1].trim().to_owned();
        }
    }
    normalized.to_owned()
}

pub(crate) fn time_value(raw: &str, name: &str) -> QuorixResult<Duration> {
    match crate::async_search::parse_time_value(raw, name) {
        Ok(value) => Ok(u64::try_from(value.millis())
            .map_or(UNLIMITED_TIMEOUT, Duration::from_millis)
            .min(UNLIMITED_TIMEOUT)),
        Err(QuorixError::IllegalArgument { reason })
            if reason == format!("failed to parse [{raw}]") =>
        {
            let cause = CausedBy::new(
                "number_format_exception",
                format!("For input string: \"{}\"", time_number_part(raw)),
            );
            Err(typed(
                400,
                "illegal_argument_exception",
                reason,
                Some(cause),
            ))
        }
        Err(other) => Err(other),
    }
}

/// Reads the `remote` object of a request. The `query` of `source` moves into it, as it does in
/// OpenSearch.
pub(crate) fn parse_remote(
    remote: &Value,
    source: &mut Map<String, Value>,
) -> QuorixResult<RemoteSpec> {
    let Value::Object(original) = remote else {
        return Err(illegal("[remote] must be an object"));
    };
    let original_keys: Vec<String> = original.keys().cloned().collect();
    let mut remote = original.clone();
    let username = extract_string(&mut remote, "username")?;
    let password = extract_string(&mut remote, "password")?;
    let host = extract_string(&mut remote, "host")?
        .ok_or_else(|| illegal("[host] must be specified to reindex from a remote cluster"))?;
    let (scheme, name, port, path) = split_host(&host).ok_or_else(|| {
        illegal(format!(
            "[host] must be of the form [scheme]://[host]:[port](/[pathPrefix])? but was [{host}]"
        ))
    })?;
    let mut headers = Vec::new();
    match remote.remove("headers") {
        None | Some(Value::Null) => {}
        Some(Value::Object(map)) => {
            for (key, value) in map {
                let Value::String(value) = value else {
                    return Err(illegal(format!(
                        "Expected [headers] to be an object containing strings but has [{key}={value}]"
                    )));
                };
                headers.push((key, value));
            }
        }
        Some(other) => {
            return Err(illegal(format!(
                "Expected [headers] to be an object containing strings but was [{other}]"
            )));
        }
    }
    let socket_timeout = match extract_string(&mut remote, "socket_timeout")? {
        Some(raw) => time_value(&raw, "socket_timeout")?,
        None => DEFAULT_TIMEOUT,
    };
    let connect_timeout = match extract_string(&mut remote, "connect_timeout")? {
        Some(raw) => time_value(&raw, "connect_timeout")?,
        None => DEFAULT_TIMEOUT,
    };
    if !remote.is_empty() {
        let left: Vec<String> = java_hash_order(&original_keys)
            .into_iter()
            .filter(|key| remote.contains_key(key))
            .collect();
        return Err(illegal(format!(
            "Unsupported fields in [remote]: [{}]",
            left.join(",")
        )));
    }
    let query = source
        .remove("query")
        .unwrap_or_else(|| json!({"match_all": {}}));
    Ok(RemoteSpec {
        scheme,
        host: name,
        port,
        path_prefix: path.trim_end_matches('/').to_owned(),
        username,
        password,
        headers,
        socket_timeout,
        connect_timeout,
        query,
        use_remote_cluster_tls: false,
        max_response_bytes: MAX_RESPONSE_BYTES,
    })
}

impl RemoteSpec {
    /// Builds a spec targeting a remote cluster endpoint over HTTP(S).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_remote_cluster(
        scheme: String,
        host: String,
        port: u16,
        path_prefix: String,
        username: Option<String>,
        password: Option<String>,
        connect_timeout: Duration,
        socket_timeout: Duration,
        max_response_bytes: usize,
    ) -> Self {
        Self {
            scheme,
            host,
            port,
            path_prefix,
            username,
            password,
            headers: Vec::new(),
            socket_timeout,
            connect_timeout,
            query: Value::Null,
            use_remote_cluster_tls: true,
            max_response_bytes,
        }
    }

    /// Refuses a host that `reindex.remote.allowlist` does not name.
    pub(crate) fn check_allowed(&self) -> QuorixResult<()> {
        let check = format!("{}:{}", self.host, self.port);
        let allowed = ALLOWLIST
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|pattern| wildcard_match(pattern, &check));
        if allowed {
            return Ok(());
        }
        Err(illegal(format!(
            "[{check}] not allowlisted in reindex.remote.allowlist"
        )))
    }

    /// `host:port` as shown in messages.
    pub(crate) fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Executes one HTTP(S) call without following redirects or wrapping status >= 400 bodies.
    pub(crate) async fn call_raw(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<(u16, Vec<u8>), RawCallError> {
        let tls = match self.scheme.as_str() {
            "http" => None,
            "https" => {
                let loaded = if self.use_remote_cluster_tls {
                    OutboundTls::for_remote_clusters()
                } else {
                    OutboundTls::for_reindex()
                };
                Some(loaded.map_err(|err| RawCallError::TlsConfig(err.to_string()))?)
            }
            other => return Err(RawCallError::BadScheme(other.to_owned())),
        };
        let authority = self.authority();
        let stream = match tokio::time::timeout(
            self.connect_timeout,
            TcpStream::connect(&authority),
        )
        .await
        {
            Err(_) => return Err(RawCallError::ConnectTimeout),
            Ok(Err(err)) if err.kind() == std::io::ErrorKind::ConnectionRefused => {
                return Err(RawCallError::ConnectRefused);
            }
            Ok(Err(err)) => return Err(RawCallError::ConnectIo(err.to_string())),
            Ok(Ok(stream)) => stream,
        };
        let mut request = format!(
            "{method} {}{path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nAccept: application/json\r\n",
            self.path_prefix
        );
        if let Some(body) = body {
            request.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            ));
        }
        if let Some(user) = &self.username {
            let pair = format!("{user}:{}", self.password.as_deref().unwrap_or(""));
            request.push_str(&format!(
                "Authorization: Basic {}\r\n",
                crate::xcontent::base64::encode_base64(pair.as_bytes())
            ));
        }
        for (key, value) in &self.headers {
            if key.contains(['\r', '\n', ':']) || value.contains(['\r', '\n']) {
                return Err(RawCallError::BadHeader);
            }
            if ["host", "content-length", "connection"]
                .iter()
                .any(|name| key.eq_ignore_ascii_case(name))
            {
                continue;
            }
            request.push_str(&format!("{key}: {value}\r\n"));
        }
        request.push_str("\r\n");
        let max_bytes = self.max_response_bytes;
        let answer = match tls {
            None => {
                tokio::time::timeout(
                    self.socket_timeout,
                    exchange(stream, &request, body, max_bytes),
                )
                .await
            }
            Some(tls) => {
                let handshake = tls.connect(stream, &self.host);
                match tokio::time::timeout(self.connect_timeout, handshake).await {
                    Err(_) => return Err(RawCallError::TlsHandshakeTimeout),
                    Ok(Err(err)) => return Err(RawCallError::TlsHandshake(err.to_string())),
                    Ok(Ok(stream)) => {
                        tokio::time::timeout(
                            self.socket_timeout,
                            exchange(stream, &request, body, max_bytes),
                        )
                        .await
                    }
                }
            }
        };
        let raw = match answer {
            Err(_) => return Err(RawCallError::SocketTimeout),
            Ok(Err(err)) => return Err(RawCallError::Io(err.to_string())),
            Ok(Ok(raw)) => raw,
        };
        if raw.len() > max_bytes {
            return Err(RawCallError::ResponseTooLarge);
        }
        quorix_search::by_query::remote::parse_http_response(&raw, &authority)
            .map_err(|_| RawCallError::InvalidResponse)
    }

    async fn call(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> QuorixResult<(u16, Vec<u8>)> {
        let authority = self.authority();
        let (status, body) = self.call_raw(method, path, body).await.map_err(|err| match err {
            RawCallError::BadScheme(other) => illegal(format!(
                "reindex from a remote cluster over [{other}] is not supported, use [http] or [https]"
            )),
            RawCallError::BadHeader => {
                illegal("a remote request header must not contain line breaks")
            }
            RawCallError::ConnectTimeout => typed(
                500,
                "connect_timeout_exception",
                format!("Connect to [{authority}] timed out"),
                None,
            ),
            RawCallError::ConnectRefused => {
                typed(500, "connect_exception", "Connection refused", None)
            }
            RawCallError::ConnectIo(reason) => typed(500, "connect_exception", reason, None),
            RawCallError::TlsConfig(reason) => illegal(reason),
            RawCallError::TlsHandshakeTimeout => typed(
                500,
                "connect_timeout_exception",
                format!("TLS handshake with [{authority}] timed out"),
                None,
            ),
            RawCallError::TlsHandshake(reason) => {
                typed(500, "s_s_l_handshake_exception", reason, None)
            }
            RawCallError::SocketTimeout => typed(
                500,
                "socket_timeout_exception",
                format!("{authority} did not answer in time"),
                None,
            ),
            RawCallError::Io(reason) => typed(500, "i_o_exception", reason, None),
            RawCallError::ResponseTooLarge => illegal(
                "Remote responded with a chunk that was too large. Use a smaller batch size.",
            ),
            RawCallError::InvalidResponse => typed(
                500,
                "exception",
                "Error deserializing response, remote is likely not an OpenSearch instance",
                None,
            ),
        })?;
        if status >= 400 {
            let text = String::from_utf8_lossy(&body).into_owned();
            let cause = CausedBy::new(
                "response_exception",
                format!(
                    "method [{method}], host [{}://{authority}], URI [{}{path}], status line [HTTP/1.1 {status}]\n{text}",
                    self.scheme, self.path_prefix
                ),
            );
            let known = matches!(
                status,
                400 | 401
                    | 403
                    | 404
                    | 405
                    | 406
                    | 408
                    | 409
                    | 413
                    | 429
                    | 500
                    | 501
                    | 502
                    | 503
                    | 504
            );
            return Err(typed(
                if known { status } else { 500 },
                "status_exception",
                format!(
                    "{}body={text}",
                    if known {
                        String::new()
                    } else {
                        format!("Couldn't extract status [{status}]. ")
                    }
                ),
                Some(cause),
            ));
        }
        Ok((status, body))
    }

    async fn json(&self, method: &str, path: &str, body: Option<&[u8]>) -> QuorixResult<Value> {
        let (_, bytes) = self.call(method, path, body).await?;
        serde_json::from_slice(&bytes).map_err(|_| {
            typed(
                500,
                "exception",
                "Error parsing the response, remote is likely not an OpenSearch instance",
                None,
            )
        })
    }
}

/// Sends one request and reads the answer until the remote closes the connection.
async fn exchange<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    request: &str,
    body: Option<&[u8]>,
    max_bytes: usize,
) -> std::io::Result<Vec<u8>> {
    stream.write_all(request.as_bytes()).await?;
    if let Some(body) = body {
        stream.write_all(body).await?;
    }
    stream.flush().await?;
    let mut raw = Vec::new();
    let mut limited = (&mut stream).take(max_bytes as u64 + 1);
    match limited.read_to_end(&mut raw).await {
        // Many servers close a TLS connection without the closing message; a body that was cut
        // off does not parse.
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof && !raw.is_empty() => {}
        Err(err) => return Err(err),
        Ok(_) => {}
    }
    Ok(raw)
}

/// One scroll over the documents of a remote cluster.
pub(crate) struct RemoteReader {
    spec: RemoteSpec,
    indices: Vec<String>,
    size: usize,
    source_filter: Option<Value>,
    scroll_id: Option<String>,
}

/// What `RemoteReader` reads of one answer.
pub(crate) struct RemotePage {
    pub docs: Vec<SourceDoc>,
    pub total: u64,
}

/// Percent-encodes an index name for a path, as `URLEncoder` does.
pub(crate) fn encode_index(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for byte in name.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'-' | b'*' | b'_' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

impl RemoteReader {
    pub(crate) fn new(
        spec: RemoteSpec,
        indices: Vec<String>,
        size: usize,
        source_filter: Option<Value>,
    ) -> Self {
        Self {
            spec,
            indices,
            size,
            source_filter,
            scroll_id: None,
        }
    }

    /// The first page: asks the main endpoint of the remote, then opens the scroll.
    pub(crate) fn first_page(&mut self, handle: &Handle) -> QuorixResult<RemotePage> {
        handle.block_on(self.open())
    }

    /// The page after the one read last.
    pub(crate) fn next_page(&mut self, handle: &Handle) -> QuorixResult<RemotePage> {
        handle.block_on(self.advance())
    }

    /// Closes the scroll on the remote; a failure does not matter.
    pub(crate) fn finish(&mut self, handle: &Handle) {
        let Some(id) = self.scroll_id.take() else {
            return;
        };
        let body = json!({ "scroll_id": [id] }).to_string();
        let _ = handle.block_on(
            self.spec
                .call("DELETE", "/_search/scroll", Some(body.as_bytes())),
        );
    }

    /// Closes an unclosed scroll asynchronously on `handle` (safe to invoke from `Drop`).
    pub(crate) fn finish_detached(&mut self, handle: &Handle) {
        let Some(id) = self.scroll_id.take() else {
            return;
        };
        let body = json!({ "scroll_id": [id] }).to_string().into_bytes();
        let spec = self.spec.clone();
        handle.spawn(async move {
            let _ = spec.call("DELETE", "/_search/scroll", Some(&body)).await;
        });
    }

    async fn open(&mut self) -> QuorixResult<RemotePage> {
        let main = self.spec.json("GET", "/", None).await?;
        if main
            .pointer("/version/number")
            .and_then(Value::as_str)
            .is_none()
        {
            return Err(typed(
                500,
                "exception",
                "Error parsing the response, remote is likely not an OpenSearch instance",
                None,
            ));
        }
        let mut path = String::from("/");
        if !self.indices.is_empty() {
            let names: Vec<String> = self.indices.iter().map(|n| encode_index(n)).collect();
            path.push_str(&names.join(","));
            path.push('/');
        }
        path.push_str(&format!(
            "_search?scroll={SCROLL_KEEP_ALIVE}&size={}&version=true&sort=_doc:asc&allow_partial_search_results=false",
            self.size
        ));
        let mut body = Map::new();
        body.insert("query".to_owned(), self.spec.query.clone());
        body.insert(
            "_source".to_owned(),
            self.source_filter.clone().unwrap_or(Value::Bool(true)),
        );
        let bytes = serde_json::to_vec(&Value::Object(body))
            .map_err(|e| illegal(format!("failed to write the remote query: {e}")))?;
        let answer = self.spec.json("POST", &path, Some(&bytes)).await?;
        self.read_page(&answer)
    }

    async fn advance(&mut self) -> QuorixResult<RemotePage> {
        let Some(id) = self.scroll_id.clone() else {
            return Ok(RemotePage {
                docs: Vec::new(),
                total: 0,
            });
        };
        let body = json!({ "scroll_id": id }).to_string();
        let path = format!("/_search/scroll?scroll={SCROLL_KEEP_ALIVE}");
        let answer = self.spec.json("POST", &path, Some(body.as_bytes())).await?;
        self.read_page(&answer)
    }

    fn read_page(&mut self, answer: &Value) -> QuorixResult<RemotePage> {
        if let Some(id) = answer.get("_scroll_id").and_then(Value::as_str) {
            self.scroll_id = Some(id.to_owned());
        }
        let total = answer
            .pointer("/hits/total/value")
            .or_else(|| answer.pointer("/hits/total"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let hits = answer
            .pointer("/hits/hits")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                typed(
                    500,
                    "exception",
                    "Error parsing the response, remote is likely not an OpenSearch instance",
                    None,
                )
            })?;
        let mut docs = Vec::with_capacity(hits.len());
        for hit in hits {
            let text = |key: &str| hit.get(key).and_then(Value::as_str).map(str::to_owned);
            docs.push(SourceDoc {
                index: text("_index").unwrap_or_default(),
                id: text("_id").unwrap_or_default(),
                source: hit
                    .get("_source")
                    .map(serde_json::to_vec)
                    .transpose()
                    .map_err(|e| illegal(format!("failed to read a remote document: {e}")))?,
                routing: text("_routing"),
                version: hit.get("_version").and_then(Value::as_u64),
                seq_no: hit.get("_seq_no").and_then(Value::as_i64),
                primary_term: hit.get("_primary_term").and_then(Value::as_u64),
            });
        }
        Ok(RemotePage { docs, total })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_https_remote_is_read_when_its_authority_is_trusted() {
        use quorix_common::outbound_tls::test_support::{TestPki, TestTlsServer};
        use quorix_common::outbound_tls::{OutboundSettings, OutboundTlsConfig, install_settings};

        const ANSWER: &[u8] =
            b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"version\":{\"number\":\"3.10.1\"}}";
        let (trusted, unknown) = (TestPki::new(), TestPki::new());
        let ca = std::env::temp_dir().join(format!("quorix-reindex-ca-{}.pem", std::process::id()));
        std::fs::write(&ca, &trusted.ca_pem).expect("ca file");
        // Settings are per process, and every test runs in its own.
        install_settings(OutboundSettings {
            reindex_tls: OutboundTlsConfig {
                certificate_authorities: vec![ca.clone()],
                replace_system_roots: true,
                ..Default::default()
            },
            ..Default::default()
        });
        for (pki, accepted) in [(&trusted, true), (&unknown, false)] {
            let seen = std::sync::Arc::default();
            let server = TestTlsServer::spawn_http(&pki.issue(&["127.0.0.1"], false), ANSWER, seen);
            let spec = RemoteSpec {
                scheme: "https".to_owned(),
                host: server.addr.ip().to_string(),
                port: server.addr.port(),
                path_prefix: String::new(),
                username: None,
                password: None,
                headers: Vec::new(),
                socket_timeout: DEFAULT_TIMEOUT,
                connect_timeout: DEFAULT_TIMEOUT,
                query: Value::Null,
                use_remote_cluster_tls: false,
                max_response_bytes: MAX_RESPONSE_BYTES,
            };
            let answer = spec.json("GET", "/", None).await;
            if accepted {
                let main = answer.expect("trusted authority");
                assert_eq!(main["version"]["number"], "3.10.1");
            } else {
                let err = answer.expect_err("unknown authority").to_string();
                assert!(err.contains("UnknownIssuer"), "{err}");
            }
        }
        let _ = std::fs::remove_file(ca);
    }

    #[test]
    fn the_allowlist_knows_only_the_star() {
        assert!(wildcard_match("127.0.0.1:*", "127.0.0.1:9200"));
        assert!(wildcard_match("*:9200", "badremote:9200"));
        assert!(wildcard_match("a*c*e", "abcde"));
        assert!(!wildcard_match("127.0.0.1:9200", "127.0.0.1:92000"));
        assert!(!wildcard_match("host?:9200", "host1:9200"));
        assert!(wildcard_match("host.example:9200", "host.example:9200"));
    }

    #[test]
    fn unknown_keys_come_in_the_order_of_a_java_hash_map() {
        let keys: Vec<String> = ["host", "weird", "badkey"].map(str::to_owned).to_vec();
        // Buckets 1, 8 and 10 of a table with 16.
        assert_eq!(java_hash_order(&keys), ["weird", "host", "badkey"]);
    }

    #[test]
    fn a_host_needs_scheme_and_port() {
        let (scheme, host, port, path) = split_host("http://127.0.0.1:9200/prefix").unwrap();
        assert_eq!(
            (scheme.as_str(), host.as_str(), port, path.as_str()),
            ("http", "127.0.0.1", 9200, "/prefix")
        );
        let (_, host, port, path) = split_host("https://[::1]:9201").unwrap();
        assert_eq!((host.as_str(), port, path.as_str()), ("[::1]", 9201, ""));
        assert!(split_host("badremote").is_none());
        assert!(split_host("http://nohost").is_none());
        assert!(split_host("http://host:port").is_none());
        assert!(split_host("http://h:9200/x HTTP/1.1\r\nX: y").is_none());
    }

    #[test]
    fn a_bad_timeout_names_the_number_format() {
        let err = time_value("borked", "socket_timeout").unwrap_err();
        let body = crate::server::err_to_http_envelope(&err);
        assert_eq!(body.status, 400);
        assert_eq!(
            body.error.caused_by.map(|c| c.error_type),
            Some("number_format_exception".to_owned())
        );
        assert_eq!(time_value("1m", "t").unwrap(), Duration::from_secs(60));
    }

    #[test]
    fn the_query_moves_into_the_remote() {
        let mut source = Map::new();
        source.insert("query".to_owned(), json!({"match": {"text": "x"}}));
        let spec = parse_remote(&json!({"host": "http://h:9200"}), &mut source).unwrap();
        assert!(source.is_empty());
        assert_eq!(spec.query, json!({"match": {"text": "x"}}));
        let err = parse_remote(
            &json!({"host": "http://h:9200", "weird": 1, "badkey": 2}),
            &mut Map::new(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("[weird,badkey]"));
        // `hosd` falls into the same bucket as `host`.
        let err = parse_remote(
            &json!({"host": "http://h:9200", "badkey": 2, "hosd": 3, "weird": 1}),
            &mut Map::new(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("[weird,hosd,badkey]"));
    }
}
