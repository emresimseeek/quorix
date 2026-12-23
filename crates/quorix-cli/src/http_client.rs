//! Minimal plain-HTTP client for tests that talk to a started node.

use std::net::SocketAddr;

use quorix_common::{QuorixError, QuorixResult};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// HTTP response returned by [`http_request`].
#[derive(Debug, Clone)]
pub struct HttpReply {
    /// HTTP status code.
    pub status: u16,
    /// Response body as UTF-8 text.
    pub body: String,
}

impl HttpReply {
    /// Parses the response body as JSON.
    pub fn json(&self) -> QuorixResult<serde_json::Value> {
        serde_json::from_str(&self.body).map_err(|err| QuorixError::Parsing {
            reason: format!("invalid JSON response: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })
    }
}

/// Minimal plain-HTTP client used by cluster harness tests.
pub async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> QuorixResult<HttpReply> {
    http_request_with(addr, method, path, body, &[]).await
}

/// Like [`http_request`], with extra request headers.
pub async fn http_request_with(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    headers: &[(&str, &str)],
) -> QuorixResult<HttpReply> {
    let extra: String = headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    let mut stream = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP connect to {addr} failed: {err}"),
            caused_by: None,
        })?;
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP write failed: {err}"),
            caused_by: None,
        })?;
    stream.flush().await.ok();
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP read failed: {err}"),
            caused_by: None,
        })?;
    let text = String::from_utf8_lossy(&raw);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return Err(QuorixError::Parsing {
            reason: "HTTP response missing header terminator".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok(HttpReply {
        status,
        body: body.to_owned(),
    })
}
