//! A minimal HTTP/1.1 client on `std::net`: one request per connection, a hard limit on the
//! whole request.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

pub struct Reply {
    pub status: u16,
    pub body: String,
}

impl Reply {
    pub fn json(&self) -> Option<serde_json::Value> {
        serde_json::from_str(&self.body).ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// Nothing was sent: the connection was refused or did not open.
    NotSent,
    /// The request may have reached the node: reset, closed early or no answer in time.
    Unknown,
    /// No answer within the limit.
    TimedOut,
}

pub fn request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    limit: Duration,
) -> Result<Reply, Failure> {
    let started = Instant::now();
    let mut stream = TcpStream::connect_timeout(&addr, limit.min(Duration::from_secs(5)))
        .map_err(|_| Failure::NotSent)?;
    let _ = stream.set_nodelay(true);
    let kind = if path.contains("_bulk") {
        "application/x-ndjson"
    } else {
        "application/json"
    };
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {kind}\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream
        .set_write_timeout(Some(limit))
        .map_err(|_| Failure::Unknown)?;
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(body.as_bytes()))
        .map_err(|_| Failure::Unknown)?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 16384];
    loop {
        let left = limit
            .checked_sub(started.elapsed())
            .filter(|d| !d.is_zero());
        let Some(left) = left else {
            return Err(Failure::TimedOut);
        };
        stream
            .set_read_timeout(Some(left))
            .map_err(|_| Failure::Unknown)?;
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(Failure::TimedOut);
            }
            Err(_) => return Err(Failure::Unknown),
        }
    }
    parse(&raw).ok_or(Failure::Unknown)
}

fn parse(raw: &[u8]) -> Option<Reply> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
    let status = head.split(' ').nth(1)?.parse().ok()?;
    let rest = &raw[split + 4..];
    let body = if head.contains("transfer-encoding: chunked") {
        unchunk(rest)?
    } else {
        rest.to_vec()
    };
    Some(Reply {
        status,
        body: String::from_utf8_lossy(&body).into_owned(),
    })
}

fn unchunk(mut rest: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = rest.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(
            std::str::from_utf8(&rest[..line_end])
                .ok()?
                .split(';')
                .next()?
                .trim(),
            16,
        )
        .ok()?;
        rest = &rest[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        out.extend_from_slice(rest.get(..size)?);
        rest = rest.get(size + 2..)?;
    }
}
