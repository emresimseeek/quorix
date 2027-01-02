//! Lightweight 3-plane TCP+TLS 1.3 stream multiplexer.
//!
//! A single TLS 1.3 connection carries many logical stream IDs. Every frame has a
//! fixed 12-byte little-endian header:
//!
//! | Offset | Size | Field                     |
//! |--------|------|---------------------------|
//! | 0      | 1    | protocol version (`1`)    |
//! | 1      | 1    | frame kind                |
//! | 2..4   | 2    | flags (reserved, `0`)     |
//! | 4..8   | 4    | `stream_id` (`u32`)       |
//! | 8..12  | 4    | payload length (`u32`)    |
//! | 12..   | ..   | payload bytes             |
//!
//! DATA frames are sender flow-controlled by a per-stream receive credit window
//! (default 256 KiB). Receivers replenish credit with `WINDOW_UPDATE` frames only as
//! the application consumes bytes, so a stalled consumer on one stream never blocks
//! sibling streams sharing the same TCP+TLS connection. `CANCEL_STREAM` carries a
//! 32-bit error code and cancels exactly one logical stream without closing the TLS
//! connection.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use rustls::pki_types::ServerName;
use tokio::net::TcpStream;
use tokio::sync::{Notify, mpsc, watch};

/// Mux protocol version encoded in every frame header.
pub const MUX_PROTOCOL_VERSION: u8 = 1;

/// Fixed mux frame header length in bytes.
pub const MUX_FRAME_HEADER_LEN: usize = 12;

/// Default per-stream credit window (256 KiB).
pub const DEFAULT_STREAM_WINDOW_BYTES: u32 = 256 * 1024;

/// Default maximum DATA payload carried by a single mux frame (64 KiB).
pub const DEFAULT_MAX_DATA_FRAME_BYTES: usize = 64 * 1024;

/// Hard upper bound on any mux frame payload (1 MiB).
pub const MAX_MUX_FRAME_PAYLOAD_LEN: usize = 1024 * 1024;

/// Stream cancellation error code: cancelled by the coordinator/user.
pub const MUX_ERR_CANCELLED: u32 = 0x0051_0001;

/// Stream cancellation error code: monotonic timeout budget expired.
pub const MUX_ERR_TIMEOUT: u32 = 0x0051_0002;

/// Stream cancellation error code: the receiver has too many open streams.
pub const MUX_ERR_REFUSED: u32 = 0x0051_0003;

/// Default number of streams a peer may have open on one connection.
pub const DEFAULT_MAX_CONCURRENT_STREAMS: usize = 1024;

/// Bytes of encoded frames that may wait for the TLS writer before senders wait.
pub const MAX_OUTBOUND_QUEUE_BYTES: usize = 1024 * 1024;

/// Mux flow-control tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxConfig {
    /// Per-stream receive credit window in bytes.
    pub stream_window_bytes: u32,
    /// Maximum DATA payload per mux frame.
    pub max_data_frame_bytes: usize,
    /// Streams the peer may have open on this connection at the same time.
    pub max_concurrent_streams: usize,
}

impl Default for MuxConfig {
    fn default() -> Self {
        Self {
            stream_window_bytes: DEFAULT_STREAM_WINDOW_BYTES,
            max_data_frame_bytes: DEFAULT_MAX_DATA_FRAME_BYTES,
            max_concurrent_streams: DEFAULT_MAX_CONCURRENT_STREAMS,
        }
    }
}

/// Stream multiplexer frame kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MuxFrameKind {
    /// Stream payload bytes (consumes per-stream send credit).
    Data = 1,
    /// Replenishes the peer's send credit by the little-endian `u32` payload.
    WindowUpdate = 2,
    /// Cancels one stream; payload is the little-endian `u32` error code.
    CancelStream = 3,
    /// Clean half-close / end-of-stream.
    Fin = 4,
    /// Connection keepalive probe.
    Ping = 5,
    /// Connection keepalive reply echoing the PING payload.
    Pong = 6,
}

impl MuxFrameKind {
    /// Parses a wire frame kind byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Data),
            2 => Some(Self::WindowUpdate),
            3 => Some(Self::CancelStream),
            4 => Some(Self::Fin),
            5 => Some(Self::Ping),
            6 => Some(Self::Pong),
            _ => None,
        }
    }
}

/// Decoded multiplexer frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuxFrame {
    /// Frame kind.
    pub kind: MuxFrameKind,
    /// Logical stream identifier (`0` for connection-level PING/PONG).
    pub stream_id: u32,
    /// Frame payload bytes.
    pub payload: Vec<u8>,
}

impl MuxFrame {
    /// Creates a mux frame.
    #[must_use]
    pub fn new(kind: MuxFrameKind, stream_id: u32, payload: Vec<u8>) -> Self {
        Self {
            kind,
            stream_id,
            payload,
        }
    }

    /// Creates a `WINDOW_UPDATE` frame carrying `credited_bytes`.
    #[must_use]
    pub fn window_update(stream_id: u32, credited_bytes: u32) -> Self {
        Self::new(
            MuxFrameKind::WindowUpdate,
            stream_id,
            credited_bytes.to_le_bytes().to_vec(),
        )
    }

    /// Creates a `CANCEL_STREAM` frame carrying `error_code`.
    #[must_use]
    pub fn cancel_stream(stream_id: u32, error_code: u32) -> Self {
        Self::new(
            MuxFrameKind::CancelStream,
            stream_id,
            error_code.to_le_bytes().to_vec(),
        )
    }

    /// Returns the little-endian `u32` payload for control frames carrying one.
    pub fn u32_payload(&self) -> QuorixResult<u32> {
        let bytes: [u8; 4] = self.payload.as_slice().try_into().map_err(|_| {
            protocol_error(format!(
                "mux frame {:?} requires a 4-byte payload, got {} bytes",
                self.kind,
                self.payload.len()
            ))
        })?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Encodes this frame into its wire representation.
    pub fn encode(&self) -> QuorixResult<Vec<u8>> {
        encode_mux_frame(self)
    }
}

fn protocol_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn io_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
    }
}

fn would_block(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::WouldBlock
}

fn validate_frame_fields(kind: MuxFrameKind, stream_id: u32, payload: &[u8]) -> QuorixResult<()> {
    match kind {
        MuxFrameKind::Data => {
            if stream_id == 0 {
                return Err(protocol_error("DATA frame must carry a non-zero stream_id"));
            }
        }
        MuxFrameKind::Fin => {
            if stream_id == 0 {
                return Err(protocol_error("FIN frame must carry a non-zero stream_id"));
            }
            if !payload.is_empty() {
                return Err(protocol_error("FIN frame must not carry a payload"));
            }
        }
        MuxFrameKind::WindowUpdate | MuxFrameKind::CancelStream => {
            if stream_id == 0 {
                return Err(protocol_error(format!(
                    "{kind:?} frame must carry a non-zero stream_id"
                )));
            }
            if payload.len() != 4 {
                return Err(protocol_error(format!(
                    "{kind:?} frame requires a 4-byte payload, got {} bytes",
                    payload.len()
                )));
            }
        }
        MuxFrameKind::Ping | MuxFrameKind::Pong => {
            if stream_id != 0 {
                return Err(protocol_error(format!(
                    "{kind:?} frame must use stream_id 0, got {stream_id}"
                )));
            }
        }
    }
    if payload.len() > MAX_MUX_FRAME_PAYLOAD_LEN {
        return Err(protocol_error(format!(
            "mux frame payload ({} bytes) exceeds maximum ({MAX_MUX_FRAME_PAYLOAD_LEN} bytes)",
            payload.len()
        )));
    }
    Ok(())
}

/// Encodes a [`MuxFrame`] into its exact wire bytes.
pub fn encode_mux_frame(frame: &MuxFrame) -> QuorixResult<Vec<u8>> {
    validate_frame_fields(frame.kind, frame.stream_id, &frame.payload)?;
    let payload_len = u32::try_from(frame.payload.len()).map_err(|_| {
        protocol_error(format!(
            "mux frame payload ({} bytes) exceeds u32::MAX",
            frame.payload.len()
        ))
    })?;
    let mut out = Vec::with_capacity(MUX_FRAME_HEADER_LEN + frame.payload.len());
    out.push(MUX_PROTOCOL_VERSION);
    out.push(frame.kind as u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&frame.stream_id.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&frame.payload);
    Ok(out)
}

/// Decodes a complete wire mux frame, rejecting trailing bytes.
pub fn decode_mux_frame(bytes: &[u8]) -> QuorixResult<MuxFrame> {
    let (frame, used) =
        parse_mux_frame(bytes)?.ok_or_else(|| protocol_error("truncated mux frame header"))?;
    if used != bytes.len() {
        return Err(protocol_error(format!(
            "unexpected trailing mux frame bytes: {} extra bytes",
            bytes.len().saturating_sub(used)
        )));
    }
    Ok(frame)
}

/// Parses one mux frame from `bytes`, returning `None` when more bytes are needed.
pub fn parse_mux_frame(bytes: &[u8]) -> QuorixResult<Option<(MuxFrame, usize)>> {
    if bytes.len() < MUX_FRAME_HEADER_LEN {
        return Ok(None);
    }
    if bytes[0] != MUX_PROTOCOL_VERSION {
        return Err(protocol_error(format!(
            "unsupported mux protocol version {}",
            bytes[0]
        )));
    }
    let kind = MuxFrameKind::from_u8(bytes[1])
        .ok_or_else(|| protocol_error(format!("unknown mux frame kind {}", bytes[1])))?;
    let flags = u16::from_le_bytes([bytes[2], bytes[3]]);
    if flags != 0 {
        return Err(protocol_error(format!(
            "unsupported mux frame flags 0x{flags:04x}"
        )));
    }
    let stream_id = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if payload_len > MAX_MUX_FRAME_PAYLOAD_LEN {
        return Err(protocol_error(format!(
            "mux frame payload ({payload_len} bytes) exceeds maximum ({MAX_MUX_FRAME_PAYLOAD_LEN} bytes)"
        )));
    }
    let total = MUX_FRAME_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| protocol_error("mux frame length overflow"))?;
    if bytes.len() < total {
        return Ok(None);
    }
    let payload = bytes[MUX_FRAME_HEADER_LEN..total].to_vec();
    validate_frame_fields(kind, stream_id, &payload)?;
    Ok(Some((
        MuxFrame {
            kind,
            stream_id,
            payload,
        },
        total,
    )))
}

fn cancel_error(code: u32) -> QuorixError {
    if code == MUX_ERR_TIMEOUT {
        QuorixError::Timeout {
            reason: "TCP+TLS stream timed out".to_owned(),
        }
    } else if code == MUX_ERR_REFUSED {
        QuorixError::ServiceUnavailable {
            reason: "TCP+TLS peer refused the stream: too many open streams".to_owned(),
        }
    } else {
        QuorixError::TaskCancelled {
            reason: format!("TCP+TLS stream cancelled (code 0x{code:08x})"),
        }
    }
}

/// Returns whether stream `stream_id` is client-initiated (odd).
const fn is_client_stream(stream_id: u32) -> bool {
    stream_id % 2 == 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MuxRole {
    Client,
    Server,
}

struct StreamInner {
    inbound: VecDeque<u8>,
    inbound_finished: bool,
    cancelled: Option<u32>,
    closed: Option<String>,
    send_credit: u32,
    local_finished: bool,
    local_cancel_sent: bool,
    local_started: bool,
}

impl StreamInner {
    /// Copies received bytes into `buf`; `Some(Ok(0))` is the end of the stream, `None` means that
    /// nothing has arrived yet.
    ///
    /// A peer that answers early cancels the stream right after its answer, so what it sent
    /// before the cancellation is still delivered. After a cancellation on this side nothing is.
    fn poll_read(&mut self, buf: &mut [u8]) -> Option<QuorixResult<usize>> {
        if let Some(code) = self.cancelled
            && (self.local_cancel_sent || (self.inbound.is_empty() && !self.inbound_finished))
        {
            return Some(Err(cancel_error(code)));
        }
        if !self.inbound.is_empty() {
            let n = buf.len().min(self.inbound.len());
            let (front, back) = self.inbound.as_slices();
            let first = n.min(front.len());
            buf[..first].copy_from_slice(&front[..first]);
            buf[first..n].copy_from_slice(&back[..n - first]);
            self.inbound.drain(..n);
            return Some(Ok(n));
        }
        if self.inbound_finished {
            return Some(Ok(0));
        }
        self.closed
            .as_ref()
            .map(|reason| Err(io_error(format!("TCP+TLS stream closed: {reason}"))))
    }
}

struct StreamState {
    inner: Mutex<StreamInner>,
    notify: Notify,
}

impl StreamState {
    fn new(window_bytes: u32) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(StreamInner {
                inbound: VecDeque::new(),
                inbound_finished: false,
                cancelled: None,
                closed: None,
                send_credit: window_bytes.max(1),
                local_finished: false,
                local_cancel_sent: false,
                local_started: false,
            }),
            notify: Notify::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, StreamInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Ids of peer-opened streams that are finished, kept as ranges so that the memory depends on
/// the number of long-lived streams and not on the number of streams ever opened.
#[derive(Default)]
struct ReleasedIds {
    ranges: BTreeMap<u32, u32>,
}

impl ReleasedIds {
    const fn index(stream_id: u32) -> u32 {
        stream_id / 2
    }

    fn contains(&self, stream_id: u32) -> bool {
        let index = Self::index(stream_id);
        self.ranges
            .range(..=index)
            .next_back()
            .is_some_and(|(_, end)| *end >= index)
    }

    fn insert(&mut self, stream_id: u32) {
        if self.contains(stream_id) {
            return;
        }
        let index = Self::index(stream_id);
        let mut start = index;
        let mut end = index;
        if let Some((prev_start, prev_end)) = self
            .ranges
            .range(..index)
            .next_back()
            .map(|(start, end)| (*start, *end))
            && prev_end + 1 == index
        {
            start = prev_start;
            self.ranges.remove(&prev_start);
        }
        if let Some(next_end) = self.ranges.get(&(index + 1)).copied() {
            end = next_end;
            self.ranges.remove(&(index + 1));
        }
        self.ranges.insert(start, end);
    }
}

struct SessionStreams {
    active: HashMap<u32, Arc<StreamState>>,
    released: ReleasedIds,
}

struct SessionCore {
    role: MuxRole,
    config: MuxConfig,
    next_stream_id: AtomicU32,
    streams: Mutex<SessionStreams>,
    out_tx: mpsc::UnboundedSender<Vec<u8>>,
    /// Encoded bytes queued for the TLS writer and not yet encrypted. Data senders wait while
    /// this is above [`MAX_OUTBOUND_QUEUE_BYTES`], which bounds the queue.
    out_pending: AtomicUsize,
    rx_bytes: AtomicU64,
    out_space: Notify,
    incoming_tx: mpsc::UnboundedSender<MuxStream>,
    shutdown_tx: watch::Sender<bool>,
    closed: AtomicBool,
    closed_reason: Mutex<Option<String>>,
    closed_notify: Notify,
}

impl SessionCore {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn closed_reason(&self) -> String {
        self.closed_reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or_else(|| "connection closed".to_owned())
    }

    fn send_frame(&self, frame: MuxFrame) -> QuorixResult<()> {
        if self.is_closed() {
            return Err(io_error(format!(
                "TCP+TLS connection closed: {}",
                self.closed_reason()
            )));
        }
        let encoded = frame.encode()?;
        let len = encoded.len();
        self.out_pending.fetch_add(len, Ordering::AcqRel);
        self.out_tx.send(encoded).map_err(|_| {
            self.out_pending.fetch_sub(len, Ordering::AcqRel);
            io_error(format!(
                "TCP+TLS connection actor stopped: {}",
                self.closed_reason()
            ))
        })
    }

    fn mark_closed(&self, reason: impl Into<String>) {
        let reason = reason.into();
        {
            let mut slot = self
                .closed_reason
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if slot.is_none() {
                *slot = Some(reason.clone());
            }
        }
        self.closed.store(true, Ordering::Release);
        self.out_space.notify_waiters();
        let states: Vec<Arc<StreamState>> = {
            let streams = self
                .streams
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            streams.active.values().map(Arc::clone).collect::<Vec<_>>()
        };
        for state in states {
            {
                let mut inner = state.lock();
                if inner.closed.is_none() {
                    inner.closed = Some(reason.clone());
                }
            }
            state.notify.notify_waiters();
        }
        self.closed_notify.notify_waiters();
    }

    fn release_stream(&self, stream_id: u32) {
        let state = {
            let mut streams = self
                .streams
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.role == MuxRole::Server && is_client_stream(stream_id) {
                streams.released.insert(stream_id);
            }
            streams.active.remove(&stream_id)
        };
        if let Some(state) = state {
            state.notify.notify_waiters();
        }
    }
}

/// A multiplexed, flow-controlled bidirectional byte stream over TLS 1.3.
pub struct MuxStream {
    core: Arc<SessionCore>,
    id: u32,
    state: Arc<StreamState>,
}

impl std::fmt::Debug for MuxStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxStream")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Cloneable cancellation observer for a [`MuxStream`].
pub struct StreamControl {
    state: Arc<StreamState>,
}

impl StreamControl {
    /// Waits until the peer sends `CANCEL_STREAM` for this stream (or the
    /// connection closes) and returns the cancellation error code.
    pub async fn wait_remote_cancel(&self) -> u32 {
        loop {
            let notified = self.state.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let inner = self.state.lock();
                if let Some(code) = inner.cancelled {
                    return code;
                }
                if inner.closed.is_some() {
                    return MUX_ERR_CANCELLED;
                }
            }
            notified.await;
        }
    }
}

impl MuxStream {
    fn new(core: Arc<SessionCore>, id: u32, state: Arc<StreamState>) -> Self {
        Self { core, id, state }
    }

    /// Returns this logical stream's identifier.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Returns a cloneable cancellation observer for this stream.
    #[must_use]
    pub fn control(&self) -> StreamControl {
        StreamControl {
            state: Arc::clone(&self.state),
        }
    }

    /// Sends `CANCEL_STREAM` for this stream only, leaving the TLS connection intact.
    pub fn cancel(&self, error_code: u32) {
        let should_send = {
            let mut inner = self.state.lock();
            if inner.cancelled.is_none() {
                inner.cancelled = Some(error_code);
            }
            let send = !inner.local_cancel_sent;
            inner.local_cancel_sent = true;
            inner.local_started = true;
            send
        };
        self.state.notify.notify_waiters();
        if should_send {
            let _ = self
                .core
                .send_frame(MuxFrame::cancel_stream(self.id, error_code));
        }
    }

    /// Returns `true` when this stream was cancelled locally or by the peer.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state.lock().cancelled.is_some()
    }

    /// Returns the cancellation code when this stream was cancelled.
    #[must_use]
    pub fn cancel_code(&self) -> Option<u32> {
        self.state.lock().cancelled
    }

    /// Sends FIN on the outbound half of this stream (idempotent).
    pub fn finish(&self) -> QuorixResult<()> {
        {
            let mut inner = self.state.lock();
            if inner.local_finished {
                return Ok(());
            }
            inner.local_finished = true;
            inner.local_started = true;
        }
        self.core
            .send_frame(MuxFrame::new(MuxFrameKind::Fin, self.id, Vec::new()))
    }

    /// Writes all of `data`, chunked and paced by the per-stream credit window and by the
    /// bounded outbound queue of the connection.
    pub async fn write_all(&self, data: &[u8]) -> QuorixResult<()> {
        let max_frame = self.core.config.max_data_frame_bytes.max(1);
        let mut offset = 0usize;
        while offset < data.len() {
            let notified = self.state.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let space = self.core.out_space.notified();
            tokio::pin!(space);
            space.as_mut().enable();

            let available = {
                let mut inner = self.state.lock();
                if let Some(code) = inner.cancelled {
                    return Err(cancel_error(code));
                }
                if let Some(reason) = &inner.closed {
                    return Err(io_error(format!("TCP+TLS stream closed: {reason}")));
                }
                if inner.send_credit == 0
                    || self.core.out_pending.load(Ordering::Acquire) >= MAX_OUTBOUND_QUEUE_BYTES
                {
                    None
                } else {
                    let chunk = (data.len() - offset)
                        .min(max_frame)
                        .min(inner.send_credit as usize);
                    inner.send_credit -= chunk as u32;
                    inner.local_started = true;
                    Some(chunk)
                }
            };

            let Some(chunk_len) = available else {
                tokio::select! {
                    () = &mut notified => {}
                    () = &mut space => {}
                }
                continue;
            };

            let payload = data[offset..offset + chunk_len].to_vec();
            self.core
                .send_frame(MuxFrame::new(MuxFrameKind::Data, self.id, payload))?;
            offset += chunk_len;
        }
        Ok(())
    }

    /// Reads available plaintext bytes, returning `0` after the peer's FIN.
    pub async fn read(&self, buf: &mut [u8]) -> QuorixResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let (read_len, window_credit) = loop {
            let notified = self.state.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(outcome) = self.state.lock().poll_read(buf) {
                let n = outcome?;
                if n == 0 {
                    return Ok(0);
                }
                break (n, u32::try_from(n).unwrap_or(u32::MAX));
            }
            notified.await;
        };
        if window_credit > 0 {
            // Credit is replenished only once the application consumes bytes.
            let _ = self
                .core
                .send_frame(MuxFrame::window_update(self.id, window_credit));
        }
        Ok(read_len)
    }

    /// Reads exactly `buf.len()` bytes, returning an error on premature EOF.
    pub async fn read_exact(&self, mut buf: &mut [u8]) -> QuorixResult<()> {
        while !buf.is_empty() {
            let n = self.read(buf).await?;
            if n == 0 {
                return Err(io_error(
                    "TCP+TLS mux stream reached FIN before expected bytes",
                ));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

impl Drop for MuxStream {
    fn drop(&mut self) {
        // A stream that never sent a frame would stay unknown to the peer; closing it keeps the
        // peer's bookkeeping of finished streams compact.
        if self.core.role == MuxRole::Client && !self.state.lock().local_started {
            let _ = self
                .core
                .send_frame(MuxFrame::new(MuxFrameKind::Fin, self.id, Vec::new()));
        }
        self.core.release_stream(self.id);
    }
}

/// Multiplexed client/server connection over a single TCP+TLS 1.3 socket.
pub struct MuxConnection {
    core: Arc<SessionCore>,
    incoming_rx: tokio::sync::Mutex<Option<mpsc::UnboundedReceiver<MuxStream>>>,
    remote_addr: SocketAddr,
    alpn: Option<Vec<u8>>,
    /// Subject of the certificate that the peer proved; `None` without a client certificate.
    peer_subject: Option<String>,
}

impl std::fmt::Debug for MuxConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxConnection")
            .field("remote_addr", &self.remote_addr)
            .field("alpn", &self.alpn)
            .field("closed", &self.core.is_closed())
            .finish_non_exhaustive()
    }
}

impl MuxConnection {
    fn build(
        tls: TlsStream,
        role: MuxRole,
        config: MuxConfig,
        remote_addr: SocketAddr,
    ) -> Arc<Self> {
        let alpn = tls.alpn_protocol();
        let peer_subject = tls.peer_subject();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let first_id = match role {
            MuxRole::Client => 1,
            MuxRole::Server => 2,
        };
        let core = Arc::new(SessionCore {
            role,
            config,
            next_stream_id: AtomicU32::new(first_id),
            streams: Mutex::new(SessionStreams {
                active: HashMap::new(),
                released: ReleasedIds::default(),
            }),
            out_tx,
            out_pending: AtomicUsize::new(0),
            rx_bytes: AtomicU64::new(0),
            out_space: Notify::new(),
            incoming_tx,
            shutdown_tx,
            closed: AtomicBool::new(false),
            closed_reason: Mutex::new(None),
            closed_notify: Notify::new(),
        });
        let connection = Arc::new(Self {
            core: Arc::clone(&core),
            incoming_rx: tokio::sync::Mutex::new(Some(incoming_rx)),
            remote_addr,
            alpn,
            peer_subject,
        });
        tokio::spawn(run_mux_actor(tls, core, out_rx, shutdown_rx));
        connection
    }

    /// Total plaintext bytes received on this connection since the handshake completed.
    #[must_use]
    pub fn bytes_received(&self) -> u64 {
        self.core.rx_bytes.load(Ordering::Acquire)
    }

    /// Returns the remote peer socket address.
    #[must_use]
    pub fn remote_addr(&self) -> SocketAddr {
        self.remote_addr
    }

    /// Subject of the client certificate the peer proved in the handshake.
    #[must_use]
    pub fn peer_subject(&self) -> Option<String> {
        self.peer_subject.clone()
    }

    /// Returns the ALPN protocol negotiated by the TLS 1.3 handshake.
    #[must_use]
    pub fn alpn_protocol(&self) -> Option<Vec<u8>> {
        self.alpn.clone()
    }

    /// Completes when the connection has stopped.
    pub async fn closed(&self) {
        loop {
            let notified = self.core.closed_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.core.is_closed() {
                return;
            }
            notified.await;
        }
    }

    /// Returns `true` once the connection actor has stopped.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.core.is_closed()
    }

    /// Returns the mux configuration for this connection.
    #[must_use]
    pub fn mux_config(&self) -> MuxConfig {
        self.core.config
    }

    /// Opens a new client-initiated logical stream.
    pub fn open_stream(&self) -> QuorixResult<MuxStream> {
        if self.core.is_closed() {
            return Err(io_error(format!(
                "TCP+TLS connection closed: {}",
                self.core.closed_reason()
            )));
        }
        let id = self.core.next_stream_id.fetch_add(2, Ordering::Relaxed);
        if id == 0 || id > u32::MAX - 1 {
            return Err(QuorixError::Internal {
                reason: "TCP+TLS stream identifier space exhausted".to_owned(),
                caused_by: None,
            });
        }
        let state = StreamState::new(self.core.config.stream_window_bytes);
        {
            let mut streams = self
                .core
                .streams
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.core.is_closed() {
                return Err(io_error(format!(
                    "TCP+TLS connection closed: {}",
                    self.core.closed_reason()
                )));
            }
            streams.active.insert(id, Arc::clone(&state));
        }
        Ok(MuxStream::new(Arc::clone(&self.core), id, state))
    }

    /// Accepts the next peer-initiated logical stream (server role only).
    pub async fn accept(&self) -> Option<MuxStream> {
        if self.core.role != MuxRole::Server {
            return None;
        }
        let mut guard = self.incoming_rx.lock().await;
        let receiver = guard.as_mut()?;
        loop {
            let notified = self.core.closed_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match receiver.try_recv() {
                Ok(stream) => return Some(stream),
                Err(mpsc::error::TryRecvError::Disconnected) => return None,
                Err(mpsc::error::TryRecvError::Empty) => {}
            }
            if self.core.is_closed() {
                return None;
            }
            tokio::select! {
                biased;
                stream = receiver.recv() => return stream,
                () = &mut notified => {
                    if self.core.is_closed() {
                        return None;
                    }
                }
            }
        }
    }

    /// Closes the underlying TLS connection and wakes all waiting streams.
    pub fn close(&self) {
        let _ = self.core.shutdown_tx.send(true);
        self.core.mark_closed("connection closed locally");
    }
}

/// Creates the state for a stream the peer just opened, or refuses it. Returns `None` for
/// streams that are finished, refused or not allowed to be opened by the peer.
fn open_peer_stream(
    core: &Arc<SessionCore>,
    streams: &mut SessionStreams,
    stream_id: u32,
) -> Option<(Arc<StreamState>, MuxStream)> {
    if core.role != MuxRole::Server
        || !is_client_stream(stream_id)
        || streams.released.contains(stream_id)
    {
        return None;
    }
    if streams.active.len() >= core.config.max_concurrent_streams.max(1) {
        streams.released.insert(stream_id);
        let _ = core.send_frame(MuxFrame::cancel_stream(stream_id, MUX_ERR_REFUSED));
        return None;
    }
    let state = StreamState::new(core.config.stream_window_bytes);
    streams.active.insert(stream_id, Arc::clone(&state));
    let stream = MuxStream::new(Arc::clone(core), stream_id, Arc::clone(&state));
    Some((state, stream))
}

fn dispatch_frame(core: &Arc<SessionCore>, frame: MuxFrame) -> QuorixResult<()> {
    match frame.kind {
        MuxFrameKind::Data | MuxFrameKind::Fin => {
            let is_data = frame.kind == MuxFrameKind::Data;
            let mut newly_accepted = None;
            let mut violation = false;
            {
                let mut streams = core
                    .streams
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let state = match streams.active.get(&frame.stream_id) {
                    Some(state) => Some(Arc::clone(state)),
                    None => open_peer_stream(core, &mut streams, frame.stream_id).map(
                        |(state, stream)| {
                            newly_accepted = Some(stream);
                            state
                        },
                    ),
                };
                if let Some(state) = state {
                    {
                        let mut inner = state.lock();
                        if is_data {
                            let window = core.config.stream_window_bytes as usize;
                            if inner.inbound.len() + frame.payload.len() > window {
                                // The peer sent more than the credit it was given.
                                violation = true;
                                if inner.cancelled.is_none() {
                                    inner.cancelled = Some(MUX_ERR_CANCELLED);
                                }
                                inner.local_cancel_sent = true;
                            } else {
                                inner.inbound.extend(frame.payload.iter().copied());
                            }
                        } else {
                            inner.inbound_finished = true;
                        }
                    }
                    state.notify.notify_waiters();
                }
            }
            if violation {
                let _ =
                    core.send_frame(MuxFrame::cancel_stream(frame.stream_id, MUX_ERR_CANCELLED));
            }
            if let Some(stream) = newly_accepted {
                let _ = core.incoming_tx.send(stream);
            }
        }
        MuxFrameKind::WindowUpdate => {
            let delta = frame.u32_payload()?;
            let streams = core
                .streams
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(state) = streams.active.get(&frame.stream_id) {
                {
                    let mut inner = state.lock();
                    inner.send_credit = inner
                        .send_credit
                        .saturating_add(delta)
                        .min(core.config.stream_window_bytes.max(1));
                }
                state.notify.notify_waiters();
            }
        }
        MuxFrameKind::CancelStream => {
            let code = frame.u32_payload()?;
            let streams = core
                .streams
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(state) = streams.active.get(&frame.stream_id) {
                {
                    let mut inner = state.lock();
                    if inner.cancelled.is_none() {
                        inner.cancelled = Some(code);
                    }
                }
                state.notify.notify_waiters();
            }
        }
        MuxFrameKind::Ping => {
            // A flood of pings must not grow the outbound queue.
            if core.out_pending.load(Ordering::Acquire) < MAX_OUTBOUND_QUEUE_BYTES {
                core.send_frame(MuxFrame::new(MuxFrameKind::Pong, 0, frame.payload))?;
            }
        }
        MuxFrameKind::Pong => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// TLS 1.3 stream driver (rustls `Connection` + non-blocking `TcpStream`)
// ---------------------------------------------------------------------------

struct SocketReader<'a> {
    sock: &'a TcpStream,
}

impl Read for SocketReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.sock.try_read(buf)
    }
}

struct SocketWriter<'a> {
    sock: &'a TcpStream,
}

impl Write for SocketWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.sock.try_write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct TlsStream {
    sock: TcpStream,
    conn: rustls::Connection,
}

#[derive(Debug, Clone, Copy)]
struct FlushState {
    wrote: bool,
    would_block: bool,
}

#[derive(Debug, Clone, Copy)]
struct ReadState {
    read_any: bool,
    would_block: bool,
    eof: bool,
}

#[derive(Debug, Clone, Copy)]
struct DrainState {
    wrote: bool,
    closed: bool,
}

enum ReadOnce {
    Data,
    WouldBlock,
    Eof,
}

impl TlsStream {
    fn peer_subject(&self) -> Option<String> {
        let certs = self.conn.peer_certificates()?;
        crate::mtls::certificate_subject(certs.first()?.as_ref())
    }

    fn new_client(
        sock: TcpStream,
        config: Arc<rustls::ClientConfig>,
        server_name: &str,
    ) -> QuorixResult<Self> {
        let name = ServerName::try_from(server_name.to_owned()).map_err(|err| {
            QuorixError::IllegalArgument {
                reason: format!("invalid TLS server name {server_name:?}: {err}"),
            }
        })?;
        let conn =
            rustls::ClientConnection::new(config, name).map_err(|err| QuorixError::Internal {
                reason: format!("failed to create TLS 1.3 client connection: {err}"),
                caused_by: None,
            })?;
        Ok(Self {
            sock,
            conn: rustls::Connection::Client(conn),
        })
    }

    fn new_server(sock: TcpStream, config: Arc<rustls::ServerConfig>) -> QuorixResult<Self> {
        let conn = rustls::ServerConnection::new(config).map_err(|err| QuorixError::Internal {
            reason: format!("failed to create TLS 1.3 server connection: {err}"),
            caused_by: None,
        })?;
        Ok(Self {
            sock,
            conn: rustls::Connection::Server(conn),
        })
    }

    fn alpn_protocol(&self) -> Option<Vec<u8>> {
        match &self.conn {
            rustls::Connection::Client(conn) => conn.alpn_protocol().map(<[u8]>::to_vec),
            rustls::Connection::Server(conn) => conn.alpn_protocol().map(<[u8]>::to_vec),
        }
    }

    fn read_tls_once(&mut self) -> io::Result<ReadOnce> {
        loop {
            let mut reader = SocketReader { sock: &self.sock };
            match self.conn.read_tls(&mut reader) {
                Ok(0) => return Ok(ReadOnce::Eof),
                Ok(_) => {
                    self.conn
                        .process_new_packets()
                        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
                    return Ok(ReadOnce::Data);
                }
                Err(err) if would_block(&err) => return Ok(ReadOnce::WouldBlock),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn drain_plaintext(&mut self, out: &mut Vec<u8>) -> io::Result<DrainState> {
        let mut buf = [0u8; 16 * 1024];
        let mut wrote = false;
        loop {
            let result: io::Result<usize> = {
                let mut reader = self.conn.reader();
                reader.read(&mut buf)
            };
            match result {
                Ok(0) => {
                    return Ok(DrainState {
                        wrote,
                        closed: true,
                    });
                }
                Ok(n) => {
                    out.extend_from_slice(&buf[..n]);
                    wrote = true;
                }
                Err(err) if would_block(&err) => {
                    return Ok(DrainState {
                        wrote,
                        closed: false,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn encrypt_plaintext(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut writer = self.conn.writer();
        writer.write(data)
    }

    fn flush_nonblocking(&mut self) -> io::Result<FlushState> {
        let mut wrote = false;
        loop {
            let mut writer = SocketWriter { sock: &self.sock };
            match self.conn.write_tls(&mut writer) {
                Ok(0) => {
                    return Ok(FlushState {
                        wrote,
                        would_block: false,
                    });
                }
                Ok(_) => wrote = true,
                Err(err) if would_block(&err) => {
                    return Ok(FlushState {
                        wrote,
                        would_block: true,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
    }

    async fn handshake(&mut self) -> QuorixResult<()> {
        loop {
            let mut progressed = false;
            let need_read = loop {
                // What follows the handshake belongs to the connection: a fast peer sends data
                // at once, and reading on here without taking it out would fill the plaintext
                // buffer of the TLS session and end the connection with an error.
                if !self.conn.is_handshaking() {
                    break false;
                }
                match self
                    .read_tls_once()
                    .map_err(|err| io_error(format!("TCP+TLS handshake read failed: {err}")))?
                {
                    ReadOnce::Data => progressed = true,
                    ReadOnce::WouldBlock => break true,
                    ReadOnce::Eof => {
                        return Err(io_error(
                            "peer closed TCP connection during TLS 1.3 handshake",
                        ));
                    }
                }
            };
            let flush = self
                .flush_nonblocking()
                .map_err(|err| io_error(format!("TCP+TLS handshake write failed: {err}")))?;
            progressed |= flush.wrote;
            if !self.conn.is_handshaking() && !flush.would_block {
                return Ok(());
            }
            let need_write = flush.would_block;
            if !progressed && !need_read && !need_write {
                tokio::task::yield_now().await;
                continue;
            }
            if need_read && need_write {
                tokio::select! {
                    result = self.sock.readable() => {
                        result.map_err(|err| io_error(format!("TCP readable wait failed: {err}")))?;
                    }
                    result = self.sock.writable() => {
                        result.map_err(|err| io_error(format!("TCP writable wait failed: {err}")))?;
                    }
                }
            } else if need_read {
                self.sock
                    .readable()
                    .await
                    .map_err(|err| io_error(format!("TCP readable wait failed: {err}")))?;
            } else if need_write {
                self.sock
                    .writable()
                    .await
                    .map_err(|err| io_error(format!("TCP writable wait failed: {err}")))?;
            } else {
                tokio::task::yield_now().await;
            }
        }
    }
}

async fn run_mux_actor(
    mut tls: TlsStream,
    core: Arc<SessionCore>,
    mut out_rx: mpsc::UnboundedReceiver<Vec<u8>>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut out_plain: Vec<u8> = Vec::new();
    let mut in_buf: Vec<u8> = Vec::new();
    let mut in_offset: usize = 0;
    let close_reason: String;

    'outer: loop {
        if *shutdown_rx.borrow() {
            close_reason = "local shutdown".to_owned();
            break;
        }
        let mut progressed = false;

        loop {
            match out_rx.try_recv() {
                Ok(bytes) => {
                    out_plain.extend_from_slice(&bytes);
                    progressed = true;
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    close_reason = "session dropped".to_owned();
                    break 'outer;
                }
            }
        }

        if !out_plain.is_empty() {
            match tls.encrypt_plaintext(&out_plain) {
                Ok(0) => {}
                Ok(n) => {
                    out_plain.drain(..n);
                    core.out_pending.fetch_sub(n, Ordering::AcqRel);
                    core.out_space.notify_waiters();
                    progressed = true;
                }
                Err(err) => {
                    close_reason = format!("TLS encrypt failed: {err}");
                    break;
                }
            }
        }

        let flush = match tls.flush_nonblocking() {
            Ok(state) => state,
            Err(err) => {
                close_reason = format!("TLS socket write failed: {err}");
                break;
            }
        };
        progressed |= flush.wrote;

        let read_state = match tls.read_tls_once() {
            Ok(ReadOnce::Data) => ReadState {
                read_any: true,
                would_block: false,
                eof: false,
            },
            Ok(ReadOnce::WouldBlock) => ReadState {
                read_any: false,
                would_block: true,
                eof: false,
            },
            Ok(ReadOnce::Eof) => ReadState {
                read_any: false,
                would_block: false,
                eof: true,
            },
            Err(err) => {
                close_reason = format!("TLS socket read failed: {err}");
                break;
            }
        };
        progressed |= read_state.read_any;

        let in_len_before = in_buf.len();
        let drain = match tls.drain_plaintext(&mut in_buf) {
            Ok(state) => state,
            Err(err) => {
                close_reason = format!("TLS plaintext read failed: {err}");
                break;
            }
        };
        let drained_bytes = in_buf.len().saturating_sub(in_len_before);
        if drained_bytes > 0 {
            core.rx_bytes
                .fetch_add(drained_bytes as u64, Ordering::Release);
        }
        progressed |= drain.wrote;

        let flush_after = match tls.flush_nonblocking() {
            Ok(state) => state,
            Err(err) => {
                close_reason = format!("TLS socket write failed: {err}");
                break;
            }
        };
        progressed |= flush_after.wrote;

        if in_buf.len() > in_offset {
            loop {
                match parse_mux_frame(&in_buf[in_offset..]) {
                    Ok(Some((frame, used))) => {
                        in_offset += used;
                        if let Err(err) = dispatch_frame(&core, frame) {
                            close_reason = format!("mux protocol error: {err}");
                            break 'outer;
                        }
                        progressed = true;
                    }
                    Ok(None) => break,
                    Err(err) => {
                        close_reason = format!("mux protocol error: {err}");
                        break 'outer;
                    }
                }
            }
            if in_offset == in_buf.len() {
                in_buf.clear();
                in_offset = 0;
            } else if in_offset > 8192 {
                in_buf.drain(..in_offset);
                in_offset = 0;
            }
        }

        if read_state.eof || drain.closed {
            close_reason = "peer closed TCP+TLS connection".to_owned();
            break;
        }

        let need_write = !out_plain.is_empty() || flush_after.would_block;
        let need_read = read_state.would_block;
        if progressed {
            continue;
        }

        tokio::select! {
            biased;
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    close_reason = "local shutdown".to_owned();
                    break;
                }
            }
            maybe = out_rx.recv() => {
                match maybe {
                    Some(bytes) => out_plain.extend_from_slice(&bytes),
                    None => {
                        close_reason = "session dropped".to_owned();
                        break;
                    }
                }
            }
            result = tls.sock.readable(), if need_read => {
                let _ = result;
            }
            result = tls.sock.writable(), if need_write => {
                let _ = result;
            }
        }
    }

    core.mark_closed(close_reason);
    tls.conn.send_close_notify();
    let _ = tls.flush_nonblocking();
}

/// Handshake timeout for a newly accepted or dialed TCP+TLS 1.3 connection.
pub const DEFAULT_TCP_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Dials `addr`, completes a TLS 1.3 handshake limited to `client_config`, and
/// starts the stream multiplexer in client role.
pub(crate) async fn connect_tls_client(
    addr: SocketAddr,
    client_config: Arc<rustls::ClientConfig>,
    server_name: &str,
    mux_config: MuxConfig,
    connect_timeout: Duration,
) -> QuorixResult<Arc<MuxConnection>> {
    let sock = tokio::time::timeout(connect_timeout, TcpStream::connect(addr))
        .await
        .map_err(|_| QuorixError::Timeout {
            reason: format!("TCP connect to {addr} timed out after {connect_timeout:?}"),
        })?
        .map_err(|err| io_error(format!("TCP connect to {addr} failed: {err}")))?;
    let _ = sock.set_nodelay(true);
    let mut tls = TlsStream::new_client(sock, client_config, server_name)?;
    tokio::time::timeout(DEFAULT_TCP_HANDSHAKE_TIMEOUT, tls.handshake())
        .await
        .map_err(|_| QuorixError::Timeout {
            reason: format!("TCP+TLS handshake with {addr} timed out"),
        })??;
    let remote_addr = tls.sock.peer_addr().unwrap_or(addr);
    Ok(MuxConnection::build(
        tls,
        MuxRole::Client,
        mux_config,
        remote_addr,
    ))
}

/// Accepts `sock`, completes a TLS 1.3 server handshake with `server_config`,
/// validates the negotiated ALPN against `required_alpn`, and starts the stream
/// multiplexer in server role.
pub(crate) async fn accept_tls_server(
    sock: TcpStream,
    server_config: Arc<rustls::ServerConfig>,
    required_alpn: Option<&[u8]>,
    mux_config: MuxConfig,
) -> QuorixResult<Arc<MuxConnection>> {
    let _ = sock.set_nodelay(true);
    let remote_addr = sock
        .peer_addr()
        .map_err(|err| io_error(format!("failed to read accepted TCP peer address: {err}")))?;
    let mut tls = TlsStream::new_server(sock, server_config)?;
    tokio::time::timeout(DEFAULT_TCP_HANDSHAKE_TIMEOUT, tls.handshake())
        .await
        .map_err(|_| QuorixError::Timeout {
            reason: format!("TCP+TLS handshake with {remote_addr} timed out"),
        })??;
    if let Some(required) = required_alpn
        && tls.alpn_protocol().as_deref() != Some(required)
    {
        tls.conn.send_close_notify();
        let _ = tls.flush_nonblocking();
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "TCP+TLS client did not negotiate required ALPN {:?}",
                String::from_utf8_lossy(required)
            ),
        });
    }
    Ok(MuxConnection::build(
        tls,
        MuxRole::Server,
        mux_config,
        remote_addr,
    ))
}

/// Returns the process-wide default TCP mux configuration.
#[must_use]
pub const fn default_mux_config() -> MuxConfig {
    MuxConfig {
        stream_window_bytes: DEFAULT_STREAM_WINDOW_BYTES,
        max_data_frame_bytes: DEFAULT_MAX_DATA_FRAME_BYTES,
        max_concurrent_streams: DEFAULT_MAX_CONCURRENT_STREAMS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BULK_ALPN;
    use crate::config::test_support::loopback_tls_config;

    /// The peer finishes the handshake and sends a large request before this side looks at the
    /// socket again.
    #[tokio::test]
    async fn data_that_follows_the_handshake_at_once_is_kept() {
        const DATA: usize = 64 * 1024;
        let tls = loopback_tls_config().expect("tls");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener");
        let addr = listener.local_addr().expect("address");
        let (client_sock, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
        let mut client = TlsStream::new_client(
            client_sock.expect("connect"),
            Arc::new(tls.build_client_config(&[BULK_ALPN]).expect("client")),
            "localhost",
        )
        .expect("client session");
        let mut server = TlsStream::new_server(
            accepted.expect("accept").0,
            Arc::new(tls.build_server_config(&[BULK_ALPN]).expect("server")),
        )
        .expect("server session");

        // First flight of both sides, by hand.
        client.flush_nonblocking().expect("client hello");
        while server.conn.wants_read() && !server.conn.wants_write() {
            server.sock.readable().await.expect("readable");
            server.read_tls_once().expect("client hello");
        }
        assert!(!server.flush_nonblocking().expect("flight").would_block);
        client.handshake().await.expect("client handshake");

        // The data follows; the server reads only when all of it waits in the socket.
        let data = vec![7u8; DATA];
        let mut sent = 0;
        while sent < DATA {
            sent += client.encrypt_plaintext(&data[sent..]).expect("encrypt");
            while client.flush_nonblocking().expect("send").would_block {
                client.sock.writable().await.expect("writable");
            }
        }
        let mut waiting = vec![0u8; DATA];
        while server.sock.peek(&mut waiting).await.expect("peek") < DATA {
            tokio::task::yield_now().await;
        }

        server.handshake().await.expect("server handshake");
        let mut received = Vec::new();
        loop {
            server.drain_plaintext(&mut received).expect("plaintext");
            if received.len() >= DATA {
                break;
            }
            server.sock.readable().await.expect("readable");
            server.read_tls_once().expect("data");
        }
        assert_eq!(received, data);
    }

    #[test]
    fn mux_frame_roundtrip_and_validation() {
        let frame = MuxFrame::new(MuxFrameKind::Data, 7, vec![1, 2, 3, 4]);
        let encoded = encode_mux_frame(&frame).expect("encode");
        assert_eq!(encoded.len(), MUX_FRAME_HEADER_LEN + 4);
        assert_eq!(encoded[0], MUX_PROTOCOL_VERSION);
        assert_eq!(encoded[1], MuxFrameKind::Data as u8);
        assert_eq!(&encoded[4..8], &7u32.to_le_bytes());
        assert_eq!(&encoded[8..12], &4u32.to_le_bytes());
        assert_eq!(decode_mux_frame(&encoded).expect("decode"), frame);

        let wu = MuxFrame::window_update(9, 65536);
        assert_eq!(
            decode_mux_frame(&wu.encode().expect("wu")).expect("decode"),
            wu
        );
        let cancel = MuxFrame::cancel_stream(11, MUX_ERR_TIMEOUT);
        assert_eq!(
            decode_mux_frame(&cancel.encode().expect("cancel")).expect("decode"),
            cancel
        );
        assert_eq!(cancel.u32_payload().expect("code"), MUX_ERR_TIMEOUT);

        // Partial frame returns None.
        assert!(parse_mux_frame(&encoded[..5]).expect("partial").is_none());
        assert!(
            parse_mux_frame(&encoded[..MUX_FRAME_HEADER_LEN + 2])
                .expect("partial")
                .is_none()
        );
        // Zero stream id is rejected for DATA.
        let mut bad = encoded.clone();
        bad[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_mux_frame(&bad).is_err());
        // Trailing bytes are rejected.
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode_mux_frame(&trailing).is_err());
    }

    #[test]
    fn what_the_peer_sent_before_it_cancelled_is_still_read() {
        let state = StreamState::new(1024);
        let mut inner = state.lock();
        let mut buf = [0u8; 2];
        assert!(inner.poll_read(&mut buf).is_none());

        inner.inbound.extend([1, 2, 3]);
        inner.cancelled = Some(MUX_ERR_CANCELLED);
        assert_eq!(inner.poll_read(&mut buf).expect("data").expect("ok"), 2);
        assert_eq!(buf, [1, 2]);
        assert_eq!(inner.poll_read(&mut buf).expect("data").expect("ok"), 1);
        assert!(inner.poll_read(&mut buf).expect("cancelled").is_err());

        // The end of the answer counts too.
        inner.inbound_finished = true;
        assert_eq!(inner.poll_read(&mut buf).expect("end").expect("ok"), 0);

        // A cancellation on this side drops everything.
        inner.inbound.push_back(4);
        inner.local_cancel_sent = true;
        assert!(inner.poll_read(&mut buf).expect("cancelled").is_err());
    }

    #[test]
    fn released_ids_merge_into_ranges() {
        let mut released = ReleasedIds::default();
        for id in [1u32, 5, 3, 9, 11, 7] {
            released.insert(id);
        }
        assert_eq!(released.ranges.len(), 1);
        assert!(released.contains(1) && released.contains(11) && !released.contains(13));
        released.insert(15);
        assert_eq!(released.ranges.len(), 2);
        released.insert(13);
        assert_eq!(released.ranges.len(), 1);
        released.insert(5);
        assert_eq!(released.ranges.len(), 1);
    }
}
