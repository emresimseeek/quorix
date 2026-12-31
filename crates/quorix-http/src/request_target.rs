//! Request targets without a leading slash (`GET _nodes/plugins`).
//!
//! The Java low-level client sends them and OpenSearch accepts them, but hyper refuses such a request line before any
//! handler runs. [`SlashTarget`] sits between the socket and hyper and adds the slash. To find the next request line it
//! follows the HTTP/1 framing; whatever it does not understand passes through unchanged, so hyper stays the judge of it.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// Longest request or header line that is looked at; hyper's own limit is far below it.
const MAX_LINE: usize = 512 * 1024;

#[derive(Debug)]
enum State {
    /// Collects the request line; nothing of it is handed on before it is complete.
    RequestLine,
    Header {
        length: u64,
        chunked: bool,
    },
    Body(u64),
    ChunkSize,
    ChunkData(u64),
    Trailer,
    /// HTTP/2, an upgrade or anything malformed: copy from here on.
    Raw,
}

/// The request side of one connection.
#[derive(Debug)]
struct Framer {
    state: State,
    line: Vec<u8>,
}

impl Framer {
    fn new() -> Self {
        Self {
            state: State::RequestLine,
            line: Vec::new(),
        }
    }

    /// Body bytes that can be read without looking at them.
    fn opaque(&self) -> u64 {
        match self.state {
            State::Body(n) | State::ChunkData(n) => n,
            State::Raw => u64::MAX,
            _ => 0,
        }
    }

    fn consumed(&mut self, n: u64) {
        match &mut self.state {
            State::Body(left) => {
                *left -= n;
                if *left == 0 {
                    self.state = State::RequestLine;
                }
            }
            State::ChunkData(left) => {
                *left -= n;
                if *left == 0 {
                    self.state = State::ChunkSize;
                }
            }
            _ => {}
        }
    }

    /// Appends what hyper is to see of `input` to `out`.
    fn feed(&mut self, mut input: &[u8], out: &mut Vec<u8>) {
        while !input.is_empty() {
            let opaque = self.opaque();
            if opaque > 0 {
                let take = usize::try_from(opaque).map_or(input.len(), |n| n.min(input.len()));
                out.extend_from_slice(&input[..take]);
                self.consumed(take as u64);
                input = &input[take..];
                continue;
            }
            let end = input.iter().position(|&b| b == b'\n').map(|i| i + 1);
            let part = &input[..end.unwrap_or(input.len())];
            let held = matches!(self.state, State::RequestLine);
            if !held {
                out.extend_from_slice(part);
            }
            self.line.extend_from_slice(part);
            input = &input[part.len()..];
            if self.line.len() > MAX_LINE {
                if held {
                    out.append(&mut self.line);
                }
                self.line.clear();
                self.state = State::Raw;
            } else if end.is_some() {
                self.end_of_line(out);
            }
        }
    }

    fn end_of_line(&mut self, out: &mut Vec<u8>) {
        let mut line = std::mem::take(&mut self.line);
        let text = line.strip_suffix(b"\n").unwrap_or(&line);
        let text = text.strip_suffix(b"\r").unwrap_or(text);
        self.state = match self.state {
            // Empty lines before a request line are allowed.
            State::RequestLine if text.is_empty() => {
                out.extend_from_slice(&line);
                State::RequestLine
            }
            State::RequestLine => {
                let next = if text.ends_with(b" HTTP/1.1") || text.ends_with(b" HTTP/1.0") {
                    State::Header {
                        length: 0,
                        chunked: false,
                    }
                } else {
                    State::Raw
                };
                if matches!(next, State::Header { .. })
                    && let Some(at) = missing_slash(text)
                {
                    line.insert(at, b'/');
                }
                out.extend_from_slice(&line);
                next
            }
            State::Header { length, chunked } if text.is_empty() => {
                if chunked {
                    State::ChunkSize
                } else if length > 0 {
                    State::Body(length)
                } else {
                    State::RequestLine
                }
            }
            State::Header {
                mut length,
                mut chunked,
            } => {
                let mut parts = text.splitn(2, |&b| b == b':');
                let name = parts.next().unwrap_or_default();
                let value = std::str::from_utf8(parts.next().unwrap_or_default())
                    .unwrap_or("")
                    .trim();
                if name.eq_ignore_ascii_case(b"content-length") {
                    match value.parse() {
                        Ok(n) => length = n,
                        Err(_) => return self.state = State::Raw,
                    }
                } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
                    chunked = value.to_ascii_lowercase().ends_with("chunked");
                } else if name.eq_ignore_ascii_case(b"upgrade") {
                    return self.state = State::Raw;
                }
                State::Header { length, chunked }
            }
            State::ChunkSize => {
                let digits = std::str::from_utf8(text)
                    .unwrap_or("")
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim();
                match u64::from_str_radix(digits, 16) {
                    Ok(0) => State::Trailer,
                    // The data and the line break after it.
                    Ok(n) => State::ChunkData(n.saturating_add(2)),
                    Err(_) => State::Raw,
                }
            }
            State::Trailer if text.is_empty() => State::RequestLine,
            State::Trailer => State::Trailer,
            State::Body(n) => State::Body(n),
            State::ChunkData(n) => State::ChunkData(n),
            State::Raw => State::Raw,
        };
    }
}

/// Where a slash is missing in a request line. `CONNECT`, `OPTIONS *` and absolute URLs are complete without one.
fn missing_slash(line: &[u8]) -> Option<usize> {
    let at = line.iter().position(|&b| b == b' ')? + 1;
    let method = &line[..at - 1];
    let target = line[at..].split(|&b| b == b' ').next()?;
    let absolute = [&b"http://"[..], b"https://"].iter().any(|scheme| {
        target.len() >= scheme.len() && target[..scheme.len()].eq_ignore_ascii_case(scheme)
    });
    let complete = target.is_empty()
        || target.starts_with(b"/")
        || absolute
        || method == b"CONNECT"
        || (method == b"OPTIONS" && target == b"*");
    (!complete).then_some(at)
}

/// A connection whose request targets all start with a slash.
#[derive(Debug)]
pub(crate) struct SlashTarget<S> {
    inner: S,
    framer: Framer,
    ready: Vec<u8>,
    sent: usize,
}

impl<S> SlashTarget<S> {
    pub(crate) fn new(inner: S) -> Self {
        Self {
            inner,
            framer: Framer::new(),
            ready: Vec::new(),
            sent: 0,
        }
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for SlashTarget<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = &mut *self;
        loop {
            if this.sent < this.ready.len() {
                let n = buf.remaining().min(this.ready.len() - this.sent);
                buf.put_slice(&this.ready[this.sent..this.sent + n]);
                this.sent += n;
                if this.sent == this.ready.len() {
                    this.ready.clear();
                    this.sent = 0;
                }
                return Poll::Ready(Ok(()));
            }
            // Bodies, the bulk of the bytes, go straight into hyper's buffer, never past their end.
            let opaque = usize::try_from(this.framer.opaque()).unwrap_or(usize::MAX);
            if opaque > 0 {
                let before = buf.filled().len();
                if opaque >= buf.remaining() {
                    ready!(Pin::new(&mut this.inner).poll_read(cx, buf))?;
                } else {
                    let mut part = ReadBuf::new(buf.initialize_unfilled_to(opaque));
                    ready!(Pin::new(&mut this.inner).poll_read(cx, &mut part))?;
                    let read = part.filled().len();
                    buf.advance(read);
                }
                this.framer.consumed((buf.filled().len() - before) as u64);
                return Poll::Ready(Ok(()));
            }
            // Request lines, headers and chunk sizes are looked at. They arrive in hyper's buffer as they are,
            // and are taken back only when a slash goes in or a request line is not complete yet.
            let before = buf.filled().len();
            ready!(Pin::new(&mut this.inner).poll_read(cx, buf))?;
            let read = &buf.filled()[before..];
            if read.is_empty() {
                // End of the stream: hand on an unfinished request line so that hyper sees it.
                if this.framer.line.is_empty() || !matches!(this.framer.state, State::RequestLine) {
                    return Poll::Ready(Ok(()));
                }
                this.ready.append(&mut this.framer.line);
                this.framer.state = State::Raw;
                continue;
            }
            this.framer.feed(read, &mut this.ready);
            if this.ready == read {
                this.ready.clear();
                return Poll::Ready(Ok(()));
            }
            buf.set_filled(before);
        }
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for SlashTarget<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{QuorixRng, SimRng};
    use tokio::io::AsyncReadExt;

    use super::*;

    fn pick<'a>(rng: &mut SimRng, from: &[&'a str]) -> &'a str {
        from[rng.gen_range_u64(from.len() as u64) as usize]
    }

    fn line_end(rng: &mut SimRng) -> &'static str {
        pick(rng, &["\r\n", "\r\n", "\r\n", "\n"])
    }

    /// Bytes of a body: text that looks like the framing, and any other byte.
    fn body(rng: &mut SimRng, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            match rng.gen_range_u64(4) {
                0 => out.extend_from_slice(b"GET x HTTP/1.1\r\n\r\n"),
                1 => out.extend_from_slice(b"\r\n0\r\n\r\nContent-Length: 5\r\n"),
                _ => out.extend((0..rng.gen_range_u64(40)).map(|_| rng.next_u32() as u8)),
            }
        }
        out.truncate(len);
        out
    }

    fn size(rng: &mut SimRng) -> usize {
        let most = [1, 10, 200, 5_000, 40_000][rng.gen_range_u64(5) as usize];
        rng.gen_range_u64(most) as usize
    }

    /// One request with any of the framings hyper accepts.
    fn request(rng: &mut SimRng, out: &mut Vec<u8>) {
        if rng.gen_range_u64(10) == 0 {
            out.extend_from_slice(b"\r\n");
        }
        let long = "i/".repeat(rng.gen_range_u64(4_000) as usize);
        let method = pick(rng, &["GET", "PUT", "POST", "DELETE", "HEAD", "OPTIONS"]);
        let target = pick(
            rng,
            &[
                "_bulk",
                "/_bulk",
                "i/_doc/1",
                "/",
                "*",
                "*?expand_wildcards=all",
                "?pretty",
                "http://h/i",
                "HTTPS://h/i",
                "hits/_count?q=a://b",
                "httpd/_search",
                "//a",
                &long,
            ],
        );
        let version = pick(rng, &["HTTP/1.1", "HTTP/1.0"]);
        let end = line_end(rng);
        out.extend_from_slice(format!("{method} {target} {version}{end}").as_bytes());
        for _ in 0..rng.gen_range_u64(3) {
            let value = "v".repeat(size(rng) % 6_000);
            out.extend_from_slice(format!("X-Other: {value}{}", line_end(rng)).as_bytes());
        }
        match rng.gen_range_u64(3) {
            0 => out.extend_from_slice(line_end(rng).as_bytes()),
            1 => {
                let data = {
                    let len = size(rng);
                    body(rng, len)
                };
                let name = pick(rng, &["Content-Length", "content-length", "CONTENT-LENGTH"]);
                let space = pick(rng, &["", " ", "  "]);
                let end = line_end(rng);
                out.extend_from_slice(
                    format!("{name}:{space}{}{end}{}", data.len(), line_end(rng)).as_bytes(),
                );
                out.extend_from_slice(&data);
            }
            _ => {
                let coding = pick(rng, &["chunked", "Chunked", "gzip, chunked"]);
                let end = line_end(rng);
                out.extend_from_slice(
                    format!("Transfer-Encoding: {coding}{end}{}", line_end(rng)).as_bytes(),
                );
                for _ in 0..rng.gen_range_u64(4) {
                    let len = 1 + size(rng);
                    let data = body(rng, len);
                    let extension = pick(rng, &["", ";a", ";name=value", " "]);
                    let head = if rng.gen_range_u64(2) == 0 {
                        format!("{len:x}{extension}\r\n")
                    } else {
                        format!("{len:X}{extension}\r\n")
                    };
                    out.extend_from_slice(head.as_bytes());
                    out.extend_from_slice(&data);
                    out.extend_from_slice(b"\r\n");
                }
                out.extend_from_slice(b"0\r\n");
                for _ in 0..rng.gen_range_u64(3) {
                    out.extend_from_slice(b"X-Trailer: GET y HTTP/1.1\r\n");
                }
                out.extend_from_slice(b"\r\n");
            }
        }
    }

    /// What has to come out, by a parser that sees the whole input at once.
    fn reference(mut input: &[u8]) -> Vec<u8> {
        fn take<'a>(input: &mut &'a [u8], n: usize) -> &'a [u8] {
            let (head, rest) = input.split_at(n);
            *input = rest;
            head
        }
        fn line<'a>(input: &mut &'a [u8]) -> (&'a [u8], String) {
            let n = input.iter().position(|&b| b == b'\n').expect("line") + 1;
            let raw = take(input, n);
            let text = String::from_utf8_lossy(raw);
            (raw, text.trim_end_matches(['\r', '\n']).to_owned())
        }
        let mut out = Vec::new();
        while !input.is_empty() {
            let (raw, text) = line(&mut input);
            if text.is_empty() {
                out.extend_from_slice(raw);
                continue;
            }
            let mut words = text.split(' ');
            let (method, target) = (words.next().expect("method"), words.next().expect("target"));
            let lower = target.to_ascii_lowercase();
            let complete = target.starts_with('/')
                || lower.starts_with("http://")
                || lower.starts_with("https://")
                || (method == "OPTIONS" && target == "*");
            let at = method.len() + 1;
            out.extend_from_slice(&raw[..at]);
            if !complete {
                out.push(b'/');
            }
            out.extend_from_slice(&raw[at..]);
            let (mut length, mut chunked) = (0, false);
            loop {
                let (raw, text) = line(&mut input);
                out.extend_from_slice(raw);
                if text.is_empty() {
                    break;
                }
                let (name, value) = text.split_once(':').expect("header");
                match name.to_ascii_lowercase().as_str() {
                    "content-length" => length = value.trim().parse().expect("length"),
                    "transfer-encoding" => chunked = true,
                    _ => {}
                }
            }
            if !chunked {
                out.extend_from_slice(take(&mut input, length));
                continue;
            }
            loop {
                let (raw, text) = line(&mut input);
                out.extend_from_slice(raw);
                let digits = text.split(';').next().unwrap_or_default().trim();
                let n = usize::from_str_radix(digits, 16).expect("chunk size");
                if n == 0 {
                    break;
                }
                out.extend_from_slice(take(&mut input, n + 2));
            }
            loop {
                let (raw, text) = line(&mut input);
                out.extend_from_slice(raw);
                if text.is_empty() {
                    break;
                }
            }
        }
        out
    }

    /// A socket that delivers its bytes cut anywhere.
    struct Cut {
        data: Vec<u8>,
        sent: usize,
        most: u64,
        rng: SimRng,
    }

    impl AsyncRead for Cut {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            let this = &mut *self;
            let n = (1 + this.rng.gen_range_u64(this.most) as usize)
                .min(buf.remaining())
                .min(this.data.len() - this.sent);
            buf.put_slice(&this.data[this.sent..this.sent + n]);
            this.sent += n;
            Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn whatever_the_framing_and_the_cuts_only_the_target_gets_a_slash() {
        for seed in 0..1_500 {
            let mut rng = SimRng::from_seed(seed);
            let mut input = Vec::new();
            for _ in 0..1 + rng.gen_range_u64(6) {
                request(&mut rng, &mut input);
            }
            let wanted = reference(&input);
            let most = [3, 64, 4_096, 70_000][rng.gen_range_u64(4) as usize];
            let room = [5, 100, 8_192, 400_000][rng.gen_range_u64(4) as usize];
            let mut socket = SlashTarget::new(Cut {
                data: input,
                sent: 0,
                most,
                rng: SimRng::from_seed(seed ^ 0x5eed),
            });
            let mut got = Vec::with_capacity(wanted.len());
            let mut buf = vec![0; room];
            loop {
                let asked = 1 + rng.gen_range_u64(room as u64) as usize;
                let n = socket.read(&mut buf[..asked]).await.expect("read");
                if n == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..n]);
            }
            let differs = got.iter().zip(&wanted).position(|(a, b)| a != b);
            assert!(
                got == wanted,
                "seed {seed}: {} bytes instead of {}, first difference at {differs:?}",
                got.len(),
                wanted.len()
            );
        }
    }

    #[test]
    fn an_http2_preface_passes_unchanged() {
        let preface = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\nGET x HTTP/1.1\r\n\r\n";
        let mut framer = Framer::new();
        let mut out = Vec::new();
        framer.feed(preface, &mut out);
        assert_eq!(out, preface);
    }
}
