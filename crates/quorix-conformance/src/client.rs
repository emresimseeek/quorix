//! Lightweight zero-`reqwest` HTTP/1.1 client built on `tokio` + `hyper` 1.x.
//!
//! Supports `GET` with request bodies, `HEAD`, `OPTIONS`, `POST`, `PUT`, `DELETE`,
//! custom `Content-Type` / headers, and query strings.

use std::fmt;
use std::future::poll_fn;
use std::pin::Pin;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::client::conn::http1;
use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST, HeaderName, HeaderValue};
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use quorix_http::FullBytesBody;
use tokio::net::TcpStream;

/// Default per-request HTTP timeout.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Error returned by [`ConformanceHttpClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpClientError(pub String);

impl fmt::Display for HttpClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HttpClientError {}

/// Response returned from [`ConformanceHttpClient::send`].
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Returns the first header value matching `name` (case-insensitive).
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Returns the body decoded as lossy UTF-8 text.
    #[must_use]
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// Parses the response body as JSON if valid.
    #[must_use]
    pub fn body_json(&self) -> Option<serde_json::Value> {
        if self.body.is_empty() {
            return None;
        }
        serde_json::from_slice(&self.body).ok()
    }
}

/// Outgoing HTTP request constructed by the classic or story runner.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
}

impl HttpRequest {
    /// Formats the request target (`path` + optional encoded query string).
    #[must_use]
    pub fn uri_target(&self) -> String {
        let mut target = if self.path.starts_with('/') {
            self.path.clone()
        } else {
            format!("/{}", self.path)
        };
        if !self.query.is_empty() {
            let sep = if target.contains('?') { '&' } else { '?' };
            target.push(sep);
            for (idx, (k, v)) in self.query.iter().enumerate() {
                if idx > 0 {
                    target.push('&');
                }
                target.push_str(&encode_query_component(k));
                target.push('=');
                target.push_str(&encode_query_component(v));
            }
        }
        target
    }
}

/// Minimal HTTP/1.1 client targeting a single OpenSearch/Quorix base URL (`http://host:port`).
#[derive(Debug, Clone)]
pub struct ConformanceHttpClient {
    authority: String,
    timeout: Duration,
}

impl ConformanceHttpClient {
    /// Creates a new client from a base URL (e.g. `http://127.0.0.1:9200` or `127.0.0.1:9200`).
    #[must_use]
    pub fn new(base_url: &str) -> Self {
        let stripped = base_url
            .trim()
            .strip_prefix("http://")
            .unwrap_or_else(|| base_url.trim());
        let authority = stripped.trim_end_matches('/').to_owned();
        Self {
            authority,
            timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }

    /// Sets the per-request timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns the base URL authority (`host:port`).
    #[must_use]
    pub fn authority(&self) -> &str {
        &self.authority
    }

    /// Sends an HTTP/1.1 request and returns the full response.
    pub async fn send(&self, req: &HttpRequest) -> Result<HttpResponse, HttpClientError> {
        let fut = self.send_inner(req);
        tokio::time::timeout(self.timeout, fut).await.map_err(|_| {
            HttpClientError(format!("HTTP request timed out after {:?}", self.timeout))
        })?
    }

    async fn send_inner(&self, req: &HttpRequest) -> Result<HttpResponse, HttpClientError> {
        let stream = TcpStream::connect(&self.authority)
            .await
            .map_err(|e| HttpClientError(format!("connect to `{}` failed: {e}", self.authority)))?;
        let io = TokioIo::new(stream);

        let (mut sender, conn) = http1::handshake(io)
            .await
            .map_err(|e| HttpClientError(format!("HTTP/1.1 handshake failed: {e}")))?;

        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });

        let method = Method::from_bytes(req.method.as_bytes())
            .map_err(|e| HttpClientError(format!("invalid HTTP method `{}`: {e}", req.method)))?;
        let target = req.uri_target();

        let body_bytes = req
            .body
            .as_ref()
            .map(|b| Bytes::copy_from_slice(b))
            .unwrap_or_default();
        let has_body = !body_bytes.is_empty();

        let mut builder = Request::builder().method(method).uri(&target);

        let host_val = HeaderValue::from_str(&self.authority).map_err(|e| {
            HttpClientError(format!("invalid Host header `{}`: {e}", self.authority))
        })?;
        builder = builder.header(HOST, host_val);

        let mut has_content_type = false;
        for (k, v) in &req.headers {
            if k.eq_ignore_ascii_case("content-type") {
                has_content_type = true;
            }
            let name = HeaderName::from_bytes(k.as_bytes())
                .map_err(|e| HttpClientError(format!("invalid header name `{k}`: {e}")))?;
            let val = HeaderValue::from_str(v)
                .map_err(|e| HttpClientError(format!("invalid header value for `{k}`: {e}")))?;
            builder = builder.header(name, val);
        }

        if has_body {
            if !has_content_type {
                builder =
                    builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            }
            builder = builder.header(CONTENT_LENGTH, body_bytes.len().to_string());
        }

        let hyper_req = builder
            .body(FullBytesBody::new(body_bytes))
            .map_err(|e| HttpClientError(format!("failed to build HTTP request: {e}")))?;

        let resp = sender
            .send_request(hyper_req)
            .await
            .map_err(|e| HttpClientError(format!("HTTP send failed: {e}")))?;

        let status = resp.status().as_u16();
        let headers: Vec<(String, String)> = resp
            .headers()
            .iter()
            .map(|(k, v)| (k.as_str().to_owned(), v.to_str().unwrap_or("").to_owned()))
            .collect();

        let body = if req.method.eq_ignore_ascii_case("HEAD") {
            Vec::new()
        } else {
            collect_incoming_body(resp.into_body()).await?
        };

        conn_task.abort();
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }
}

async fn collect_incoming_body(mut body: Incoming) -> Result<Vec<u8>, HttpClientError> {
    let mut out = Vec::new();
    while let Some(frame_res) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        let frame =
            frame_res.map_err(|e| HttpClientError(format!("HTTP body read failed: {e}")))?;
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Ok(out)
}

fn encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b',') {
            out.push(b as char);
        } else {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_uri_target_with_query() {
        let req = HttpRequest {
            method: "GET".to_owned(),
            path: "books/_search".to_owned(),
            query: vec![
                ("q".to_owned(), "hello world".to_owned()),
                ("pretty".to_owned(), "true".to_owned()),
            ],
            headers: Vec::new(),
            body: None,
        };
        assert_eq!(
            req.uri_target(),
            "/books/_search?q=hello%20world&pretty=true"
        );
    }
}
