//! Runs an HTTP request with the handler of this node, through its internal listener.
//!
//! A forwarded request must pass the same steps as a request of a client: authentication from
//! the original credentials, permission checks, limits. The internal listener is the normal
//! HTTP server bound to the loopback address; the marker header carries a secret that only this
//! process knows, so a client cannot use it to skip forwarding.

use std::net::SocketAddr;
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_transport::NodeCallError;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::wire::MAX_HTTP_ANSWER;

pub use quorix_http::cluster_service::NODE_CALL_HEADER as FORWARD_HEADER;
use quorix_http::cluster_service::{NODE_IDENTITY_HEADER, NODE_USER_HEADER};

/// Longest head of a response that is read.
const MAX_HEAD_BYTES: usize = 64 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Client of the internal listener of this node.
#[derive(Debug, Clone)]
pub struct LocalHttp {
    addr: SocketAddr,
    secret: String,
}

/// Why a request got no answer from the listener.
enum RunError {
    /// The listener could not be reached, for example because the node shuts down. The handler
    /// saw nothing of the request.
    NotSent(QuorixError),
    /// Anything later, or a request that no other node can run either.
    Failed(QuorixError),
}

impl From<QuorixError> for RunError {
    fn from(err: QuorixError) -> Self {
        Self::Failed(err)
    }
}

impl LocalHttp {
    /// Creates the client of the listener at `addr`; `secret` is the value of the marker header.
    #[must_use]
    pub fn new(addr: SocketAddr, secret: String) -> Self {
        Self { addr, secret }
    }

    /// The marker value that the handler of this node accepts.
    #[must_use]
    pub fn secret(&self) -> &str {
        &self.secret
    }

    /// Runs `request` and returns the answer. Fails after `request.timeout`. The error says
    /// whether the request may have been executed.
    pub async fn run(&self, request: &NodeHttpRequest) -> Result<NodeHttpResponse, NodeCallError> {
        self.run_as(request, true).await.map_err(|err| match err {
            RunError::NotSent(err) => NodeCallError::unreachable(err.to_string()),
            RunError::Failed(err) => NodeCallError::from_quorix(&err, true),
        })
    }

    /// Like [`Self::run`], but the request is not marked as forwarded: the handler of this node
    /// decides again which node answers it.
    pub async fn run_routed(&self, request: &NodeHttpRequest) -> QuorixResult<NodeHttpResponse> {
        self.run_as(request, false).await.map_err(|err| match err {
            RunError::NotSent(err) | RunError::Failed(err) => err,
        })
    }

    async fn run_as(
        &self,
        request: &NodeHttpRequest,
        forwarded: bool,
    ) -> Result<NodeHttpResponse, RunError> {
        match tokio::time::timeout(request.timeout, self.exchange(request, forwarded)).await {
            Ok(result) => result,
            Err(_) => Err(RunError::Failed(QuorixError::Timeout {
                reason: format!(
                    "request {} {} did not finish within {:?}",
                    request.method, request.path, request.timeout
                ),
            })),
        }
    }

    async fn exchange(
        &self,
        request: &NodeHttpRequest,
        forwarded: bool,
    ) -> Result<NodeHttpResponse, RunError> {
        let io_err = |what: &str, err: std::io::Error| QuorixError::Io {
            reason: format!("internal HTTP {what} failed: {err}"),
            caused_by: None,
        };
        let head = self.request_head(request, forwarded)?;
        let mut stream =
            tokio::time::timeout(CONNECT_TIMEOUT, tokio::net::TcpStream::connect(self.addr))
                .await
                .map_err(|_| {
                    RunError::NotSent(QuorixError::ServiceUnavailable {
                        reason: "internal HTTP listener did not accept a connection".to_owned(),
                    })
                })?
                .map_err(|err| RunError::NotSent(io_err("connect", err)))?;
        stream
            .write_all(head.as_bytes())
            .await
            .map_err(|err| io_err("write", err))?;
        stream
            .write_all(&request.body)
            .await
            .map_err(|err| io_err("write", err))?;
        stream.flush().await.map_err(|err| io_err("write", err))?;

        // `Connection: close` makes the end of the stream the end of the answer.
        let mut raw = Vec::with_capacity(4096);
        let mut limited =
            (&mut stream).take(u64::try_from(MAX_HTTP_ANSWER).unwrap_or(u64::MAX) + 1);
        limited
            .read_to_end(&mut raw)
            .await
            .map_err(|err| io_err("read", err))?;
        if raw.len() > MAX_HTTP_ANSWER {
            // Not a server error: the request would end the same way when it is repeated.
            return Err(RunError::Failed(QuorixError::IllegalArgument {
                reason: format!("the answer is larger than {MAX_HTTP_ANSWER} bytes"),
            }));
        }
        Ok(parse_response(&raw)?)
    }

    fn request_head(&self, request: &NodeHttpRequest, forwarded: bool) -> QuorixResult<String> {
        let bad = |reason: String| QuorixError::IllegalArgument { reason };
        if request.method.is_empty()
            || !request
                .method
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(bad(format!("invalid HTTP method [{}]", request.method)));
        }
        if request.path.bytes().any(|b| b <= b' ' || b == 0x7f) || !request.path.starts_with('/') {
            return Err(bad("invalid request path".to_owned()));
        }
        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\n",
            request.method, request.path, self.addr
        );
        for (name, value) in &request.headers {
            let lower = name.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "host"
                    | "content-length"
                    | "connection"
                    | "transfer-encoding"
                    | "accept-encoding"
                    | "content-encoding"
                    | "expect"
                    | "upgrade"
                    | FORWARD_HEADER
                    | NODE_IDENTITY_HEADER
            ) || (lower == NODE_USER_HEADER && !request.node_identity)
            {
                continue;
            }
            if name.is_empty()
                || !name.bytes().all(|b| b.is_ascii_graphic() && b != b':')
                || value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
            {
                continue;
            }
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        if forwarded {
            head.push_str(&format!("{FORWARD_HEADER}: {}\r\n", self.secret));
        }
        if request.node_identity {
            head.push_str(&format!("{NODE_IDENTITY_HEADER}: {}\r\n", self.secret));
        }
        head.push_str(&format!(
            "Connection: close\r\nContent-Length: {}\r\n\r\n",
            request.body.len()
        ));
        Ok(head)
    }
}

/// Parses an HTTP/1.1 response that was read until the connection closed.
fn parse_response(raw: &[u8]) -> QuorixResult<NodeHttpResponse> {
    let broken = |why: &str| QuorixError::Internal {
        reason: format!("internal HTTP answer is damaged: {why}"),
        caused_by: None,
    };
    let head_end = find(raw, b"\r\n\r\n").ok_or_else(|| broken("no end of head"))?;
    if head_end > MAX_HEAD_BYTES {
        return Err(broken("head is too large"));
    }
    let head = std::str::from_utf8(&raw[..head_end]).map_err(|_| broken("head is not text"))?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| broken("no status line"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| broken("no status"))?;
    let mut headers = Vec::new();
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim().to_owned();
        if name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked") {
            chunked = true;
            continue;
        }
        if matches!(name.as_str(), "content-length" | "connection") {
            continue;
        }
        headers.push((name, value));
    }
    let body_bytes = &raw[head_end + 4..];
    let body = if chunked {
        decode_chunked(body_bytes).ok_or_else(|| broken("bad chunked body"))?
    } else {
        body_bytes.to_vec()
    };
    Ok(NodeHttpResponse {
        status,
        headers,
        body: body.into(),
    })
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked(mut data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = find(data, b"\r\n")?;
        let size_text = std::str::from_utf8(&data[..line_end]).ok()?;
        let size_text = size_text.split(';').next()?.trim();
        let size = usize::from_str_radix(size_text, 16).ok()?;
        data = &data[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        let end = size.checked_add(2)?;
        if data.len() < end {
            return None;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[end..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_length_and_chunked_answers() {
        let plain = b"HTTP/1.1 201 Created\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}";
        let answer = parse_response(plain).expect("plain");
        assert_eq!(answer.status, 201);
        assert_eq!(answer.body.as_ref(), b"{}");
        assert_eq!(answer.headers.len(), 1);

        let chunked = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n";
        let answer = parse_response(chunked).expect("chunked");
        assert_eq!(answer.body.as_ref(), b"abcde");

        assert!(parse_response(b"garbage").is_err());
        assert!(
            parse_response(b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n5\r\nab")
                .is_err()
        );
    }

    fn write_request() -> NodeHttpRequest {
        NodeHttpRequest {
            method: "PUT".to_owned(),
            path: "/a/_doc/1".to_owned(),
            headers: Vec::new(),
            body: b"{}".to_vec().into(),
            timeout: Duration::from_secs(30),
            node_identity: false,
        }
    }

    #[tokio::test]
    async fn a_closed_listener_has_not_run_the_request() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        let err = LocalHttp::new(addr, "secret".to_owned())
            .run(&write_request())
            .await
            .expect_err("nobody listens");
        assert!(!err.may_have_executed, "{err}");
        assert_eq!(err.status, 503);
    }

    #[tokio::test]
    async fn a_connection_that_ends_without_an_answer_may_have_run_the_request() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut first = [0u8; 16];
            stream.read_exact(&mut first).await.expect("read");
        });
        let err = LocalHttp::new(addr, "secret".to_owned())
            .run(&write_request())
            .await
            .expect_err("no answer");
        assert!(err.may_have_executed, "{err}");
        server.await.expect("server");
    }

    #[test]
    fn request_head_drops_client_markers_and_unsafe_headers() {
        let local = LocalHttp::new("127.0.0.1:9200".parse().expect("addr"), "secret".to_owned());
        let request = NodeHttpRequest {
            method: "POST".to_owned(),
            path: "/a/_doc/1?x=y".to_owned(),
            headers: vec![
                ("Authorization".to_owned(), "Basic abc".to_owned()),
                (FORWARD_HEADER.to_owned(), "guess".to_owned()),
                ("X-Evil".to_owned(), "a\r\nB: c".to_owned()),
                ("Content-Length".to_owned(), "999".to_owned()),
            ],
            body: b"{}".to_vec().into(),
            timeout: Duration::from_secs(1),
            node_identity: false,
        };
        let head = local.request_head(&request, true).expect("head");
        assert!(head.contains("Authorization: Basic abc"));
        assert!(head.contains(&format!("{FORWARD_HEADER}: secret")));
        assert!(!head.contains("guess"));
        assert!(!head.contains("X-Evil"));
        assert!(head.contains("Content-Length: 2"));
        let bad = NodeHttpRequest {
            path: "/a b".to_owned(),
            ..request
        };
        assert!(local.request_head(&bad, true).is_err());
    }

    #[test]
    fn the_identity_of_a_node_is_only_what_the_request_flag_asks_for() {
        let local = LocalHttp::new("127.0.0.1:9200".parse().expect("addr"), "secret".to_owned());
        let headers = vec![
            (NODE_IDENTITY_HEADER.to_owned(), "guess".to_owned()),
            (NODE_USER_HEADER.to_owned(), "dXNlcg".to_owned()),
        ];
        let mut request = NodeHttpRequest {
            method: "GET".to_owned(),
            path: "/a/_search".to_owned(),
            headers,
            body: Vec::new().into(),
            timeout: Duration::from_secs(1),
            node_identity: false,
        };
        // A request of a user carries neither header, forwarded or not.
        for forwarded in [true, false] {
            let head = local.request_head(&request, forwarded).expect("head");
            assert!(!head.contains(NODE_IDENTITY_HEADER), "{head}");
            assert!(!head.contains(NODE_USER_HEADER), "{head}");
            assert!(!head.contains("guess"), "{head}");
        }
        // A request of a job carries the secret of this process and its user, not the guess.
        request.node_identity = true;
        let head = local.request_head(&request, false).expect("head");
        assert!(
            head.contains(&format!("{NODE_IDENTITY_HEADER}: secret")),
            "{head}"
        );
        assert!(
            head.contains(&format!("{NODE_USER_HEADER}: dXNlcg")),
            "{head}"
        );
        assert!(!head.contains("guess"), "{head}");
        // Only a request that is forwarded carries the marker of a node call.
        assert!(!head.contains(&format!("{FORWARD_HEADER}:")), "{head}");
        let head = local.request_head(&request, true).expect("head");
        assert!(
            head.contains(&format!("{FORWARD_HEADER}: secret")),
            "{head}"
        );
    }
}
