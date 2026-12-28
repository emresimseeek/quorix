//! Streamed node-to-node calls shared by the QUIC, TCP+TLS and simulated transports.
//!
//! A call is one bidirectional stream. The caller sends an opening frame (method, opaque
//! header, deadline, identity), then the request body as data frames followed by an end frame.
//! The callee answers with data frames followed by an end frame, or with one typed error frame.
//! A stream that stops without the end frame is always an error, never a short success.
//!
//! Both directions are bounded: chunks pass through queues of [`CALL_QUEUE_CHUNKS`] entries, so
//! a slow reader stops the writer through the queue and then through stream flow control.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quinn::{RecvStream, SendStream, VarInt};
use quorix_common::{BoxFuture, NodeId, OsRng, QuorixError, QuorixRng};
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream, ReadHalf, WriteHalf};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio::time::Instant;

use crate::config::Plane;
use crate::negotiation::{HelloIdentity, validate_cluster_identity};
use crate::proto_codec::{NodeCallErrorProto, NodeCallHeadProto, decode_message, encode_message};
use crate::quic::QuicServerHandler;
use crate::tcp_mux::MuxStream;
use crate::wire::{
    RpcOpcode, TransportFrame, W3C_TRACE_TLV_LEN, WIRE_HEADER_LEN, decode_frame, encode_frame,
};

/// Error type reported when a peer cannot be reached.
pub const NODE_UNREACHABLE_TYPE: &str = "node_not_connected_exception";

/// Number of chunks a call queue holds before the producer waits.
pub const CALL_QUEUE_CHUNKS: usize = 8;

/// Largest chunk the transport writes in one frame.
pub const CALL_CHUNK_BYTES: usize = 64 * 1024;

/// Largest payload of any frame of a call that the transport accepts from the network.
pub const MAX_CALL_FRAME_PAYLOAD: usize = 1024 * 1024;

/// Largest opaque header of a call.
pub const MAX_CALL_HEADER_BYTES: usize = 256 * 1024;

/// Largest method name of a call.
pub const MAX_CALL_METHOD_BYTES: usize = 256;

/// Longest deadline a call may carry.
pub const MAX_CALL_TIMEOUT: Duration = Duration::from_secs(3600);

/// Time a handler gets to stop after its call was cancelled before it is aborted.
const HANDLER_GRACE: Duration = Duration::from_secs(5);

/// Time spent on writing a final error frame to a peer that may be gone.
const FINAL_FRAME_BUDGET: Duration = Duration::from_millis(250);

const CODE_CANCELLED: u32 = 0x0051_0001;
const CODE_TIMEOUT: u32 = 0x0051_0002;

/// The two classes of calls. Each class has its own connection to a peer, so small control
/// messages are never queued behind bulk data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallClass {
    /// Small messages: consensus, pings, cluster metadata.
    Control,
    /// Large bodies and answers: replication, recovery, forwarded requests.
    Bulk,
}

impl CallClass {
    /// Returns the transport plane that carries this class.
    #[must_use]
    pub const fn plane(self) -> Plane {
        match self {
            Self::Control => Plane::Control,
            Self::Bulk => Plane::Bulk,
        }
    }

    const fn code(self) -> u32 {
        match self {
            Self::Control => 0,
            Self::Bulk => 1,
        }
    }

    const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Control),
            1 => Some(Self::Bulk),
            _ => None,
        }
    }
}

/// Typed failure of a node call, the same on both ends of the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeCallError {
    /// HTTP status.
    pub status: u16,
    /// OpenSearch error type, for example `illegal_argument_exception`.
    pub error_type: String,
    /// Human-readable reason.
    pub reason: String,
    /// `true` when the receiver may have executed the request before the failure. A caller must
    /// not repeat a request that may have been executed unless the method is idempotent.
    pub may_have_executed: bool,
}

impl NodeCallError {
    /// Creates an error.
    #[must_use]
    pub fn new(
        status: u16,
        error_type: impl Into<String>,
        reason: impl Into<String>,
        may_have_executed: bool,
    ) -> Self {
        Self {
            status,
            error_type: error_type.into(),
            reason: reason.into(),
            may_have_executed,
        }
    }

    /// Converts a [`QuorixError`] keeping its status and type.
    #[must_use]
    pub fn from_quorix(err: &QuorixError, may_have_executed: bool) -> Self {
        let envelope = err.to_envelope();
        let reason = envelope
            .error
            .root_cause
            .first()
            .map_or_else(|| err.to_string(), |cause| cause.reason.clone());
        Self::new(
            err.status_code(),
            err.error_type(),
            reason,
            may_have_executed,
        )
    }

    /// The request was refused before any handler ran.
    #[must_use]
    pub fn refused(err: &QuorixError) -> Self {
        Self::from_quorix(err, false)
    }

    /// The peer could not be reached; nothing was sent.
    #[must_use]
    pub fn unreachable(reason: impl Into<String>) -> Self {
        Self::new(503, NODE_UNREACHABLE_TYPE, reason, false)
    }

    /// The stream stopped before the end marker.
    #[must_use]
    pub fn cut(reason: impl Into<String>) -> Self {
        Self::new(500, "node_disconnected_exception", reason, true)
    }

    /// The deadline of the call passed.
    #[must_use]
    pub fn timed_out(may_have_executed: bool) -> Self {
        Self::new(
            408,
            "timeout_exception",
            "node call deadline exceeded",
            may_have_executed,
        )
    }

    /// The call was cancelled by the other side or by a local drop.
    #[must_use]
    pub fn cancelled(reason: impl Into<String>) -> Self {
        Self::new(400, "task_cancelled_exception", reason, true)
    }

    /// The receiver has no handler for the method.
    #[must_use]
    pub fn unsupported_method(method: &str) -> Self {
        Self::new(
            400,
            "illegal_argument_exception",
            format!("unknown node call method [{method}]"),
            false,
        )
    }

    /// Returns `true` when this error matches [`Self::unsupported_method`] for `method`.
    #[must_use]
    pub fn is_unsupported_method(&self, method: &str) -> bool {
        self.status == 400
            && self.error_type == "illegal_argument_exception"
            && self.reason == format!("unknown node call method [{method}]")
    }

    /// Returns `true` when the peer was not reachable (refused, timed out connecting, no
    /// address, backing off). A failure detector can count these.
    #[must_use]
    pub fn is_unreachable(&self) -> bool {
        self.error_type == NODE_UNREACHABLE_TYPE
    }

    /// Converts this error into a [`QuorixError`] with the closest variant.
    #[must_use]
    pub fn to_quorix(&self) -> QuorixError {
        let reason = format!("[{}] {}", self.error_type, self.reason);
        match self.status {
            400 => QuorixError::IllegalArgument { reason },
            408 => QuorixError::Timeout { reason },
            409 => QuorixError::VersionConflict {
                index: String::new(),
                index_uuid: None,
                shard: None,
                reason,
            },
            429 => QuorixError::RejectedExecution { reason },
            503 => QuorixError::ServiceUnavailable { reason },
            _ => QuorixError::Internal {
                reason,
                caused_by: None,
            },
        }
    }

    fn to_proto(&self) -> NodeCallErrorProto {
        NodeCallErrorProto {
            status: u32::from(self.status),
            error_type: self.error_type.clone(),
            reason: self.reason.clone(),
            may_have_executed: self.may_have_executed,
        }
    }

    fn from_proto(proto: NodeCallErrorProto) -> Self {
        Self {
            status: u16::try_from(proto.status).unwrap_or(500),
            error_type: proto.error_type,
            reason: proto.reason,
            may_have_executed: proto.may_have_executed,
        }
    }
}

impl std::fmt::Display for NodeCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}] {} (status {})",
            self.error_type, self.reason, self.status
        )
    }
}

impl std::error::Error for NodeCallError {}

impl From<QuorixError> for NodeCallError {
    /// A handler error: the handler ran, so the request may have been executed.
    fn from(err: QuorixError) -> Self {
        Self::from_quorix(&err, true)
    }
}

/// Failed call attempt. `request` is returned when nothing was sent, so that a caller may try
/// another route; it is `None` once the request, or part of it, left the node.
#[derive(Debug)]
pub struct CallAttemptError {
    /// The failure.
    pub error: NodeCallError,
    /// The unsent request.
    pub request: Option<Box<NodeCallRequest>>,
}

enum ChunkItem {
    Data(Vec<u8>),
    End,
    Failed(NodeCallError),
}

/// Receives a stream of chunks that ends with an explicit marker. Used for answers on the
/// caller and for request bodies in a handler.
#[derive(Debug)]
pub struct ChunkReceiver {
    rx: mpsc::Receiver<ChunkItem>,
    terminal: Option<Result<(), NodeCallError>>,
}

impl std::fmt::Debug for ChunkItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(data) => write!(f, "Data({} bytes)", data.len()),
            Self::End => f.write_str("End"),
            Self::Failed(err) => write!(f, "Failed({err})"),
        }
    }
}

impl ChunkReceiver {
    /// Returns the next chunk, `Ok(None)` after the end marker, or the failure of the stream.
    /// A stream that stops without an end marker is an error.
    pub async fn recv(&mut self) -> Result<Option<Vec<u8>>, NodeCallError> {
        if let Some(terminal) = &self.terminal {
            return terminal.clone().map(|()| None);
        }
        match self.rx.recv().await {
            Some(ChunkItem::Data(data)) => Ok(Some(data)),
            Some(ChunkItem::End) => {
                self.terminal = Some(Ok(()));
                Ok(None)
            }
            Some(ChunkItem::Failed(err)) => {
                self.terminal = Some(Err(err.clone()));
                Err(err)
            }
            None => {
                let err = NodeCallError::cut("stream ended without an end marker");
                self.terminal = Some(Err(err.clone()));
                Err(err)
            }
        }
    }

    /// Number of chunks waiting in the queue.
    #[must_use]
    pub fn queued(&self) -> usize {
        self.rx.len()
    }

    /// Reads the whole stream. More than `limit` bytes is an error and cancels the call.
    pub async fn collect(mut self, limit: usize) -> Result<Vec<u8>, NodeCallError> {
        let mut out = Vec::new();
        while let Some(chunk) = self.recv().await? {
            if out.len().saturating_add(chunk.len()) > limit {
                return Err(NodeCallError::new(
                    400,
                    "illegal_argument_exception",
                    format!("answer is larger than {limit} bytes"),
                    true,
                ));
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}

/// Transport side of a [`ChunkReceiver`].
pub(crate) struct ChunkFeed {
    tx: mpsc::Sender<ChunkItem>,
}

pub(crate) fn chunk_channel(capacity: usize) -> (ChunkFeed, ChunkReceiver) {
    let (tx, rx) = mpsc::channel(capacity.max(2));
    (ChunkFeed { tx }, ChunkReceiver { rx, terminal: None })
}

impl ChunkFeed {
    /// Queues a chunk; `false` when the receiver is gone.
    async fn data(&self, chunk: Vec<u8>) -> bool {
        self.tx.send(ChunkItem::Data(chunk)).await.is_ok()
    }

    async fn end(&self) {
        let _ = self.tx.send(ChunkItem::End).await;
    }

    async fn fail(&self, err: NodeCallError) {
        let _ = self.tx.send(ChunkItem::Failed(err)).await;
    }

    async fn closed(&self) {
        self.tx.closed().await;
    }
}

/// Cancellation of a call, observable synchronously and by waiting.
#[derive(Debug, Clone)]
pub struct CallCancel {
    tx: Arc<watch::Sender<bool>>,
    rx: watch::Receiver<bool>,
}

impl Default for CallCancel {
    fn default() -> Self {
        Self::new()
    }
}

impl CallCancel {
    /// Creates a token that is not cancelled.
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            tx: Arc::new(tx),
            rx,
        }
    }

    /// Cancels the call.
    pub fn cancel(&self) {
        self.tx.send_replace(true);
    }

    /// Returns `true` once the call is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    /// Completes when the call is cancelled.
    pub async fn cancelled(&self) {
        let mut rx = self.rx.clone();
        let _ = rx.wait_for(|cancelled| *cancelled).await;
    }
}

/// Sends the answer chunks of a handler. Waits when the queue is full, which is how a slow
/// caller slows the handler down.
#[derive(Debug)]
pub struct ResponseSender {
    tx: mpsc::Sender<Vec<u8>>,
    cancel: CallCancel,
}

/// Why a chunk could not be queued without waiting.
#[derive(Debug, PartialEq, Eq)]
pub enum TrySendError {
    /// The queue is full; the chunk is returned.
    Full(Vec<u8>),
    /// The call is gone.
    Closed,
    /// The chunk is larger than [`CALL_CHUNK_BYTES`].
    TooLarge,
}

impl ResponseSender {
    async fn send_one(&self, chunk: Vec<u8>) -> Result<(), NodeCallError> {
        tokio::select! {
            biased;
            () = self.cancel.cancelled() => Err(NodeCallError::cancelled("call cancelled")),
            sent = self.tx.send(chunk) => sent.map_err(|_| NodeCallError::cancelled("caller is gone")),
        }
    }

    /// Queues answer data, split into chunks of at most [`CALL_CHUNK_BYTES`] so that the queue
    /// holds a bounded number of bytes. Waits while the queue is full. Fails when the call is
    /// cancelled or the caller is gone.
    pub async fn send(&self, chunk: Vec<u8>) -> Result<(), NodeCallError> {
        if chunk.len() <= CALL_CHUNK_BYTES {
            return self.send_one(chunk).await;
        }
        for part in chunk.chunks(CALL_CHUNK_BYTES) {
            self.send_one(part.to_vec()).await?;
        }
        Ok(())
    }

    /// Queues one answer chunk of at most [`CALL_CHUNK_BYTES`] without waiting.
    pub fn try_send(&self, chunk: Vec<u8>) -> Result<(), TrySendError> {
        if chunk.len() > CALL_CHUNK_BYTES {
            return Err(TrySendError::TooLarge);
        }
        self.tx.try_send(chunk).map_err(|err| match err {
            mpsc::error::TrySendError::Full(chunk) => TrySendError::Full(chunk),
            mpsc::error::TrySendError::Closed(_) => TrySendError::Closed,
        })
    }

    /// Number of chunks waiting in the queue.
    #[must_use]
    pub fn queued(&self) -> usize {
        self.tx.max_capacity() - self.tx.capacity()
    }

    /// Maximum number of chunks the queue holds.
    #[must_use]
    pub fn queue_capacity(&self) -> usize {
        self.tx.max_capacity()
    }
}

/// Producer of a request body.
#[derive(Debug)]
pub struct BodySender {
    tx: mpsc::Sender<Vec<u8>>,
    finished: Arc<AtomicBool>,
}

impl BodySender {
    /// Queues body data, split into chunks of at most [`CALL_CHUNK_BYTES`]. Waits while the
    /// queue is full. Fails when the call is gone.
    pub async fn send(&self, chunk: Vec<u8>) -> Result<(), NodeCallError> {
        let gone = |_| NodeCallError::cancelled("call is gone");
        if chunk.len() <= CALL_CHUNK_BYTES {
            return self.tx.send(chunk).await.map_err(gone);
        }
        for part in chunk.chunks(CALL_CHUNK_BYTES) {
            self.tx.send(part.to_vec()).await.map_err(gone)?;
        }
        Ok(())
    }

    /// Marks the body complete. Dropping the sender without calling this cancels the call, so a
    /// producer that fails never turns into a short body.
    pub fn finish(self) {
        self.finished.store(true, Ordering::Release);
    }
}

/// Consumer side of [`body_channel`].
#[derive(Debug)]
pub struct BodyReceiver {
    rx: mpsc::Receiver<Vec<u8>>,
    finished: Arc<AtomicBool>,
}

/// Creates a request body that is produced while the call runs.
#[must_use]
pub fn body_channel(capacity: usize) -> (BodySender, BodyReceiver) {
    let (tx, rx) = mpsc::channel(capacity.max(1));
    let finished = Arc::new(AtomicBool::new(false));
    (
        BodySender {
            tx,
            finished: Arc::clone(&finished),
        },
        BodyReceiver { rx, finished },
    )
}

/// Request body of a call.
#[derive(Debug, Default)]
pub enum CallBody {
    /// No body.
    #[default]
    Empty,
    /// A body that is already in memory; sent in chunks.
    Bytes(Vec<u8>),
    /// A body that is produced while it is sent.
    Stream(BodyReceiver),
}

/// A call to another node.
#[derive(Debug)]
pub struct NodeCallRequest {
    /// Class of the call.
    pub class: CallClass,
    /// Method name routed by the receiving handler.
    pub method: String,
    /// Opaque header bytes.
    pub header: Vec<u8>,
    /// Request body.
    pub body: CallBody,
    /// Time the caller allows for the whole call. The callee sees the rest of it.
    pub timeout: Duration,
}

impl NodeCallRequest {
    /// Creates a call without a body.
    #[must_use]
    pub fn new(
        class: CallClass,
        method: impl Into<String>,
        header: Vec<u8>,
        timeout: Duration,
    ) -> Self {
        Self {
            class,
            method: method.into(),
            header,
            body: CallBody::Empty,
            timeout,
        }
    }

    /// Sets a body that is in memory.
    #[must_use]
    pub fn with_body_bytes(mut self, body: Vec<u8>) -> Self {
        self.body = CallBody::Bytes(body);
        self
    }

    /// Sets a body that is produced while the call runs.
    #[must_use]
    pub fn with_body_stream(mut self, body: BodyReceiver) -> Self {
        self.body = CallBody::Stream(body);
        self
    }

    pub(crate) fn validate(&self) -> Result<Instant, NodeCallError> {
        let refuse =
            |reason: String| NodeCallError::new(400, "illegal_argument_exception", reason, false);
        if self.method.is_empty() || self.method.len() > MAX_CALL_METHOD_BYTES {
            return Err(refuse(format!(
                "node call method must have 1 to {MAX_CALL_METHOD_BYTES} bytes"
            )));
        }
        if self.header.len() > MAX_CALL_HEADER_BYTES {
            return Err(refuse(format!(
                "node call header is larger than {MAX_CALL_HEADER_BYTES} bytes"
            )));
        }
        if self.timeout.is_zero() || self.timeout > MAX_CALL_TIMEOUT {
            return Err(refuse(format!(
                "node call timeout must be between 1 ms and {} s",
                MAX_CALL_TIMEOUT.as_secs()
            )));
        }
        Ok(Instant::now() + self.timeout)
    }
}

/// Answer of a call: a stream of chunks that ends with an explicit marker.
#[derive(Debug)]
pub struct NodeCallResponse {
    /// The answer chunks. Dropping this cancels the call on the other node.
    pub chunks: ChunkReceiver,
}

impl NodeCallResponse {
    /// Reads the whole answer, failing when it is larger than `limit` bytes.
    pub async fn collect(self, limit: usize) -> Result<Vec<u8>, NodeCallError> {
        self.chunks.collect(limit).await
    }
}

/// Identity of the calling node as the receiver knows it.
#[derive(Debug, Clone)]
pub struct CallPeer {
    /// Node id the peer declared in its call.
    pub node_id: NodeId,
    /// Node name the peer declared.
    pub node_name: String,
    /// `true` when the peer proved itself with a client certificate that the transport verified
    /// against the configured certificate authority and allowlist. `false` in the explicit mode
    /// without TLS files, where the node id is only a claim.
    pub authenticated: bool,
    /// Network address of the peer.
    pub addr: SocketAddr,
    /// Subject of the certificate the peer proved; `node_id` is bound to it. `None` without a
    /// verified certificate.
    pub certificate_subject: Option<String>,
}

/// Everything a handler receives for one call.
#[derive(Debug)]
pub struct NodeCallContext {
    /// Class of the call.
    pub class: CallClass,
    /// Method name.
    pub method: String,
    /// Opaque header bytes.
    pub header: Vec<u8>,
    /// Request body. A body that stops without its end marker is an error.
    pub body: ChunkReceiver,
    /// Deadline set by the caller, anchored on this node's clock.
    pub deadline: Instant,
    /// The calling node.
    pub peer: CallPeer,
    /// Cancelled when the caller is gone, the body was cut or the deadline passed.
    pub cancel: CallCancel,
    /// Sender for the answer chunks. Returning `Ok(())` ends the answer; returning an error
    /// sends it to the caller.
    pub respond: ResponseSender,
}

// ---------------------------------------------------------------------------
// Stream halves
// ---------------------------------------------------------------------------

pub(crate) enum CallRead {
    Quic(RecvStream),
    Mux(Arc<MuxStream>),
    Mem(ReadHalf<DuplexStream>),
}

pub(crate) enum CallWrite {
    Quic(SendStream),
    Mux(Arc<MuxStream>),
    Mem(WriteHalf<DuplexStream>),
}

fn io_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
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

const READ_STEP: usize = 64 * 1024;

impl CallRead {
    async fn read_some(&mut self, buf: &mut [u8]) -> Result<usize, QuorixError> {
        match self {
            Self::Quic(stream) => match stream.read(buf).await {
                Ok(Some(n)) => Ok(n),
                Ok(None) => Ok(0),
                Err(err) => Err(io_error(format!("QUIC stream read failed: {err}"))),
            },
            Self::Mux(stream) => stream.read(buf).await,
            Self::Mem(stream) => stream
                .read(buf)
                .await
                .map_err(|err| io_error(format!("in-memory stream read failed: {err}"))),
        }
    }

    async fn read_exact(&mut self, mut buf: &mut [u8]) -> Result<(), QuorixError> {
        while !buf.is_empty() {
            let n = self.read_some(buf).await?;
            if n == 0 {
                return Err(io_error("stream ended inside a frame"));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }

    /// Reads one length-prefixed frame. Memory grows with the bytes that arrive, never with the
    /// length field alone.
    pub(crate) async fn read_frame(
        &mut self,
        max_payload: usize,
    ) -> Result<Option<TransportFrame>, QuorixError> {
        let mut prefix = [0u8; 4];
        if self.read_some(&mut prefix[..1]).await? == 0 {
            return Ok(None);
        }
        self.read_exact(&mut prefix[1..]).await?;
        let len = u32::from_le_bytes(prefix) as usize;
        let max = max_payload + WIRE_HEADER_LEN + W3C_TRACE_TLV_LEN;
        if len > max {
            return Err(protocol_error(format!(
                "frame length {len} exceeds the limit of {max} bytes"
            )));
        }
        let mut frame = Vec::with_capacity(len.min(READ_STEP));
        while frame.len() < len {
            let start = frame.len();
            let step = (len - start).min(READ_STEP);
            frame.resize(start + step, 0);
            let n = self.read_some(&mut frame[start..]).await?;
            if n == 0 {
                return Err(io_error("stream ended inside a frame"));
            }
            frame.truncate(start + n);
        }
        decode_frame(&frame).map(Some)
    }

    fn abort(&mut self, code: u32) {
        match self {
            Self::Quic(stream) => {
                let _ = stream.stop(VarInt::from_u32(code));
            }
            Self::Mux(stream) => stream.cancel(code),
            Self::Mem(_) => {}
        }
    }
}

impl CallWrite {
    pub(crate) async fn write_frame(&mut self, frame: &TransportFrame) -> Result<(), QuorixError> {
        let encoded = encode_frame(frame)?;
        let len = u32::try_from(encoded.len())
            .map_err(|_| protocol_error("frame is larger than the length prefix allows"))?
            .to_le_bytes();
        match self {
            Self::Quic(stream) => {
                stream
                    .write_all(&len)
                    .await
                    .map_err(|err| io_error(format!("QUIC stream write failed: {err}")))?;
                stream
                    .write_all(&encoded)
                    .await
                    .map_err(|err| io_error(format!("QUIC stream write failed: {err}")))
            }
            Self::Mux(stream) => {
                stream.write_all(&len).await?;
                stream.write_all(&encoded).await
            }
            Self::Mem(stream) => {
                stream
                    .write_all(&len)
                    .await
                    .map_err(|err| io_error(format!("in-memory stream write failed: {err}")))?;
                stream
                    .write_all(&encoded)
                    .await
                    .map_err(|err| io_error(format!("in-memory stream write failed: {err}")))
            }
        }
    }

    async fn finish(&mut self) {
        match self {
            Self::Quic(stream) => {
                let _ = stream.finish();
            }
            Self::Mux(stream) => {
                let _ = stream.finish();
            }
            Self::Mem(stream) => {
                let _ = stream.shutdown().await;
            }
        }
    }

    fn abort(&mut self, code: u32) {
        match self {
            Self::Quic(stream) => {
                let _ = stream.reset(VarInt::from_u32(code));
            }
            Self::Mux(stream) => stream.cancel(code),
            Self::Mem(_) => {}
        }
    }

    /// Completes when the other side stopped reading this stream.
    fn peer_gone(&self) -> BoxFuture<'static, ()> {
        match self {
            Self::Quic(stream) => {
                let stopped = stream.stopped();
                Box::pin(async move {
                    let _ = stopped.await;
                })
            }
            Self::Mux(stream) => {
                let control = stream.control();
                Box::pin(async move {
                    control.wait_remote_cancel().await;
                })
            }
            Self::Mem(_) => Box::pin(std::future::pending()),
        }
    }
}

fn data_frame(chunk: &[u8]) -> TransportFrame {
    TransportFrame::new(RpcOpcode::NodeCallData, chunk.to_vec())
}

fn end_frame() -> TransportFrame {
    TransportFrame::new(RpcOpcode::NodeCallEnd, Vec::new())
}

fn error_frame(err: &NodeCallError) -> TransportFrame {
    let payload = encode_message(&err.to_proto()).unwrap_or_default();
    TransportFrame::new(RpcOpcode::NodeCallError, payload)
}

fn decode_error_frame(frame: &TransportFrame) -> NodeCallError {
    match decode_message::<NodeCallErrorProto>(&frame.payload) {
        Ok(proto) => NodeCallError::from_proto(proto),
        Err(err) => NodeCallError::cut(format!("undecodable error frame: {err}")),
    }
}

// ---------------------------------------------------------------------------
// Caller
// ---------------------------------------------------------------------------

/// Runs the caller side of a call over an opened stream.
///
/// `keepalive` is held until the call ends; it carries the per-peer permit and the connection
/// lease.
pub(crate) async fn run_client_call(
    mut read: CallRead,
    mut write: CallWrite,
    identity: &HelloIdentity,
    target: &NodeId,
    request: NodeCallRequest,
    deadline: Instant,
    keepalive: Box<dyn Send>,
) -> Result<NodeCallResponse, NodeCallError> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let remaining_ms = u32::try_from(remaining.as_millis().max(1)).unwrap_or(u32::MAX);
    let head = NodeCallHeadProto {
        method: request.method,
        header: request.header,
        class: request.class.code(),
        target_node_id: target.as_str().to_owned(),
        caller_node_id: identity.node_id.as_str().to_owned(),
        caller_node_name: identity.node_name.clone(),
        cluster_name: identity.cluster_name.clone(),
        cluster_uuid: identity.cluster_uuid.get(),
    };
    let payload = encode_message(&head).map_err(|err| NodeCallError::refused(&err))?;
    let head_frame =
        TransportFrame::new(RpcOpcode::NodeCall, payload).with_timeout_ms(remaining_ms);
    match tokio::time::timeout_at(deadline, write.write_frame(&head_frame)).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            write.abort(CODE_CANCELLED);
            read.abort(CODE_CANCELLED);
            return Err(NodeCallError::cut(format!(
                "request could not be sent: {err}"
            )));
        }
        Err(_) => {
            write.abort(CODE_TIMEOUT);
            read.abort(CODE_TIMEOUT);
            return Err(NodeCallError::timed_out(true));
        }
    }

    let cancel = CallCancel::new();
    // Dropping this future before the answer starts stops the body pump and the stream.
    let mut drop_guard = CancelOnDrop(Some(cancel.clone()));
    let failure: Arc<Mutex<Option<NodeCallError>>> = Arc::new(Mutex::new(None));
    tokio::spawn(body_pump(
        write,
        request.body,
        deadline,
        cancel.clone(),
        Arc::clone(&failure),
    ));

    let first = tokio::select! {
        biased;
        () = cancel.cancelled() => Err(take_failure(&failure)),
        () = tokio::time::sleep_until(deadline) => Err(NodeCallError::timed_out(true)),
        frame = read.read_frame(MAX_CALL_FRAME_PAYLOAD) => match frame {
            Ok(Some(frame)) => Ok(frame),
            Ok(None) => Err(NodeCallError::cut("stream ended before an answer")),
            Err(err) => Err(NodeCallError::cut(format!("answer could not be read: {err}"))),
        },
    };
    let first = match first {
        Ok(frame) => frame,
        Err(err) => {
            cancel.cancel();
            read.abort(if err.error_type == "timeout_exception" {
                CODE_TIMEOUT
            } else {
                CODE_CANCELLED
            });
            return Err(err);
        }
    };

    let (feed, chunks) = chunk_channel(CALL_QUEUE_CHUNKS);
    let first_is_data =
        first.header.opcode == RpcOpcode::NodeCallData && first.payload.len() <= CALL_CHUNK_BYTES;
    if first_is_data {
        // From here the response pump owns the cancellation.
        drop_guard.0 = None;
    }
    match first.header.opcode {
        RpcOpcode::NodeCallError => {
            cancel.cancel();
            Err(decode_error_frame(&first))
        }
        RpcOpcode::NodeCallEnd => {
            feed.end().await;
            cancel.cancel();
            drop(keepalive);
            Ok(NodeCallResponse { chunks })
        }
        RpcOpcode::NodeCallData if first.payload.len() > CALL_CHUNK_BYTES => {
            cancel.cancel();
            read.abort(CODE_CANCELLED);
            Err(NodeCallError::cut("answer chunk is too large"))
        }
        RpcOpcode::NodeCallData => {
            feed.data(first.payload).await;
            tokio::spawn(response_pump(
                read, feed, deadline, cancel, failure, keepalive,
            ));
            Ok(NodeCallResponse { chunks })
        }
        other => {
            cancel.cancel();
            read.abort(CODE_CANCELLED);
            Err(NodeCallError::cut(format!(
                "unexpected frame {other:?} in answer"
            )))
        }
    }
}

struct CancelOnDrop(Option<CallCancel>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(cancel) = self.0.take() {
            cancel.cancel();
        }
    }
}

fn take_failure(failure: &Mutex<Option<NodeCallError>>) -> NodeCallError {
    failure
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .unwrap_or_else(|| NodeCallError::cancelled("call cancelled"))
}

fn set_failure(failure: &Mutex<Option<NodeCallError>>, err: NodeCallError) {
    let mut slot = failure
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if slot.is_none() {
        *slot = Some(err);
    }
}

async fn body_pump(
    mut write: CallWrite,
    body: CallBody,
    deadline: Instant,
    cancel: CallCancel,
    failure: Arc<Mutex<Option<NodeCallError>>>,
) {
    let outcome = send_body(&mut write, body, deadline, &cancel).await;
    match outcome {
        Ok(()) => {
            write.finish().await;
        }
        Err(BodyStop::Cancelled) => write.abort(CODE_CANCELLED),
        Err(BodyStop::PeerClosed) => {}
        Err(BodyStop::Failed(err)) => {
            set_failure(&failure, err);
            write.abort(CODE_CANCELLED);
            cancel.cancel();
        }
    }
}

enum BodyStop {
    Cancelled,
    /// The other node takes no more of the body. It may have answered already, so the reading
    /// side goes on and reports either the answer or the cut stream.
    PeerClosed,
    Failed(NodeCallError),
}

async fn send_frame_guarded(
    write: &mut CallWrite,
    frame: &TransportFrame,
    deadline: Instant,
    cancel: &CallCancel,
) -> Result<(), BodyStop> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(BodyStop::Cancelled),
        () = tokio::time::sleep_until(deadline) => Err(BodyStop::Failed(NodeCallError::timed_out(true))),
        written = write.write_frame(frame) => written
            .map_err(|_| BodyStop::PeerClosed),
    }
}

async fn send_body(
    write: &mut CallWrite,
    body: CallBody,
    deadline: Instant,
    cancel: &CallCancel,
) -> Result<(), BodyStop> {
    match body {
        CallBody::Empty => {}
        CallBody::Bytes(bytes) => {
            for chunk in bytes.chunks(CALL_CHUNK_BYTES) {
                send_frame_guarded(write, &data_frame(chunk), deadline, cancel).await?;
            }
        }
        CallBody::Stream(mut body) => loop {
            let next = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(BodyStop::Cancelled),
                chunk = body.rx.recv() => chunk,
            };
            let Some(chunk) = next else {
                if body.finished.load(Ordering::Acquire) {
                    break;
                }
                return Err(BodyStop::Failed(NodeCallError::cancelled(
                    "request body producer stopped before finishing the body",
                )));
            };
            for part in chunk.chunks(CALL_CHUNK_BYTES) {
                send_frame_guarded(write, &data_frame(part), deadline, cancel).await?;
            }
        },
    }
    send_frame_guarded(write, &end_frame(), deadline, cancel).await
}

async fn response_pump(
    mut read: CallRead,
    feed: ChunkFeed,
    deadline: Instant,
    cancel: CallCancel,
    failure: Arc<Mutex<Option<NodeCallError>>>,
    keepalive: Box<dyn Send>,
) {
    let _keepalive = keepalive;
    loop {
        let frame = tokio::select! {
            biased;
            () = feed.closed() => {
                read.abort(CODE_CANCELLED);
                cancel.cancel();
                return;
            }
            () = cancel.cancelled() => {
                feed.fail(take_failure(&failure)).await;
                read.abort(CODE_CANCELLED);
                return;
            }
            () = tokio::time::sleep_until(deadline) => {
                feed.fail(NodeCallError::timed_out(true)).await;
                read.abort(CODE_TIMEOUT);
                cancel.cancel();
                return;
            }
            frame = read.read_frame(MAX_CALL_FRAME_PAYLOAD) => frame,
        };
        match frame {
            Ok(Some(frame)) => match frame.header.opcode {
                RpcOpcode::NodeCallData if frame.payload.len() > CALL_CHUNK_BYTES => {
                    feed.fail(NodeCallError::cut("answer chunk is too large"))
                        .await;
                    read.abort(CODE_CANCELLED);
                    cancel.cancel();
                    return;
                }
                RpcOpcode::NodeCallData => {
                    let queued = tokio::select! {
                        biased;
                        () = tokio::time::sleep_until(deadline) => {
                            feed.fail(NodeCallError::timed_out(true)).await;
                            read.abort(CODE_TIMEOUT);
                            cancel.cancel();
                            return;
                        }
                        queued = feed.data(frame.payload) => queued,
                    };
                    if !queued {
                        read.abort(CODE_CANCELLED);
                        cancel.cancel();
                        return;
                    }
                }
                RpcOpcode::NodeCallEnd => {
                    feed.end().await;
                    cancel.cancel();
                    return;
                }
                RpcOpcode::NodeCallError => {
                    feed.fail(decode_error_frame(&frame)).await;
                    cancel.cancel();
                    return;
                }
                other => {
                    feed.fail(NodeCallError::cut(format!(
                        "unexpected frame {other:?} in answer"
                    )))
                    .await;
                    read.abort(CODE_CANCELLED);
                    cancel.cancel();
                    return;
                }
            },
            Ok(None) => {
                feed.fail(NodeCallError::cut("stream ended without an end marker"))
                    .await;
                cancel.cancel();
                return;
            }
            Err(err) => {
                feed.fail(NodeCallError::cut(format!(
                    "answer could not be read: {err}"
                )))
                .await;
                cancel.cancel();
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Callee
// ---------------------------------------------------------------------------

/// Counts running calls per calling node and class, so one node cannot take every slot.
pub(crate) struct PeerLimiter {
    max_control: usize,
    max_bulk: usize,
    counts: Mutex<LimiterCounts>,
}

#[derive(Default)]
struct LimiterCounts {
    per_peer: HashMap<(NodeId, CallClass), usize>,
    control_total: usize,
    bulk_total: usize,
}

/// Calls of all peers together that one node serves at the same time. The node id of a call is
/// a claim, so the per-peer limit alone would not bound the memory of the node.
const MAX_TOTAL_CONTROL_CALLS: usize = 16 * 1024;
const MAX_TOTAL_BULK_CALLS: usize = 2 * 1024;

pub(crate) struct LimiterGuard {
    limiter: Arc<PeerLimiter>,
    key: (NodeId, CallClass),
}

impl PeerLimiter {
    pub(crate) fn new(max_control: usize, max_bulk: usize) -> Arc<Self> {
        Arc::new(Self {
            max_control,
            max_bulk,
            counts: Mutex::new(LimiterCounts::default()),
        })
    }

    fn try_acquire(self: &Arc<Self>, peer: &NodeId, class: CallClass) -> Option<LimiterGuard> {
        let max = match class {
            CallClass::Control => self.max_control,
            CallClass::Bulk => self.max_bulk,
        };
        let key = (peer.clone(), class);
        let mut counts = self
            .counts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (total, total_max) = match class {
            CallClass::Control => (counts.control_total, MAX_TOTAL_CONTROL_CALLS),
            CallClass::Bulk => (counts.bulk_total, MAX_TOTAL_BULK_CALLS),
        };
        if total >= total_max {
            return None;
        }
        let count = counts.per_peer.entry(key.clone()).or_insert(0);
        if *count >= max {
            return None;
        }
        *count += 1;
        match class {
            CallClass::Control => counts.control_total += 1,
            CallClass::Bulk => counts.bulk_total += 1,
        }
        Some(LimiterGuard {
            limiter: Arc::clone(self),
            key,
        })
    }

    #[cfg(test)]
    fn tracked(&self) -> usize {
        self.counts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .per_peer
            .len()
    }
}

impl Drop for LimiterGuard {
    fn drop(&mut self) {
        let mut counts = self
            .limiter
            .counts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(count) = counts.per_peer.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.per_peer.remove(&self.key);
            }
            match self.key.1 {
                CallClass::Control => counts.control_total = counts.control_total.saturating_sub(1),
                CallClass::Bulk => counts.bulk_total = counts.bulk_total.saturating_sub(1),
            }
        }
    }
}

/// Server side of node calls of one transport.
pub(crate) struct NodeCallServer {
    pub(crate) handler: Arc<dyn QuicServerHandler>,
    pub(crate) identity: HelloIdentity,
    pub(crate) authenticated: bool,
    pub(crate) limiter: Arc<PeerLimiter>,
    /// Certificate subject that first called as a node id; another subject may not take the id.
    bindings: Mutex<HashMap<NodeId, String>>,
}

/// Most node ids that are bound to a certificate subject; further ids are refused, so a peer
/// cannot grow the table without end.
const MAX_BOUND_NODES: usize = 4096;

impl NodeCallServer {
    pub(crate) fn new(
        handler: Arc<dyn QuicServerHandler>,
        identity: HelloIdentity,
        authenticated: bool,
        max_control: usize,
        max_bulk: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            handler,
            identity,
            authenticated,
            // Honest callers stop at their own limit; the server allows twice as many so that
            // a call that just ended on the caller is never refused here.
            limiter: PeerLimiter::new(max_control.saturating_mul(2), max_bulk.saturating_mul(2)),
            bindings: Mutex::new(HashMap::new()),
        })
    }

    /// Binds `node` to the certificate `subject` on its first call. A call that names a node by
    /// a different subject acts under the id of another node and is refused.
    fn bind_node(&self, node: &NodeId, subject: &str) -> Result<(), NodeCallError> {
        let mut bound = self.bindings.lock().unwrap_or_else(|p| p.into_inner());
        match bound.get(node) {
            Some(owner) if owner == subject => Ok(()),
            Some(_) => Err(NodeCallError::new(
                403,
                "security_exception",
                format!("node [{node}] is bound to the certificate of another peer"),
                false,
            )),
            None if bound.len() >= MAX_BOUND_NODES => Err(NodeCallError::new(
                429,
                "rejected_execution_exception",
                "too many nodes announced themselves",
                false,
            )),
            None => {
                bound.insert(node.clone(), subject.to_owned());
                Ok(())
            }
        }
    }
}

enum CallEnd {
    Gone,
    Cancelled,
    Deadline,
    WriteFailed,
}

async fn guarded<T>(
    work: impl std::future::Future<Output = T>,
    gone: &mut BoxFuture<'static, ()>,
    cancel: &CallCancel,
    deadline: Instant,
) -> Result<T, CallEnd> {
    tokio::select! {
        biased;
        () = &mut *gone => Err(CallEnd::Gone),
        () = cancel.cancelled() => Err(CallEnd::Cancelled),
        () = tokio::time::sleep_until(deadline) => Err(CallEnd::Deadline),
        value = work => Ok(value),
    }
}

async fn write_guarded(
    write: &mut CallWrite,
    frame: &TransportFrame,
    gone: &mut BoxFuture<'static, ()>,
    cancel: &CallCancel,
    deadline: Instant,
) -> Result<(), CallEnd> {
    guarded(write.write_frame(frame), gone, cancel, deadline)
        .await?
        .map_err(|_| CallEnd::WriteFailed)
}

async fn reply_error(write: &mut CallWrite, err: &NodeCallError) {
    let frame = error_frame(err);
    let _ = tokio::time::timeout(FINAL_FRAME_BUDGET, write.write_frame(&frame)).await;
    write.finish().await;
}

/// Serves one call whose opening frame was read from the stream.
pub(crate) async fn serve_node_call(
    server: Arc<NodeCallServer>,
    plane: Plane,
    head_frame: TransportFrame,
    read: CallRead,
    write: CallWrite,
    peer_addr: SocketAddr,
) {
    serve_node_call_as(server, plane, head_frame, read, write, peer_addr, None).await;
}

/// [`serve_node_call`] for a peer that proved the certificate with `peer_subject`.
pub(crate) async fn serve_node_call_as(
    server: Arc<NodeCallServer>,
    plane: Plane,
    head_frame: TransportFrame,
    mut read: CallRead,
    mut write: CallWrite,
    peer_addr: SocketAddr,
    peer_subject: Option<String>,
) {
    if head_frame.payload.len() > MAX_CALL_HEADER_BYTES + 4096 {
        reply_error(
            &mut write,
            &NodeCallError::new(
                400,
                "illegal_argument_exception",
                "node call opening frame is too large".to_owned(),
                false,
            ),
        )
        .await;
        return;
    }
    let head: NodeCallHeadProto = match decode_message(&head_frame.payload) {
        Ok(head) => head,
        Err(err) => {
            reply_error(&mut write, &NodeCallError::refused(&err)).await;
            return;
        }
    };
    let refuse =
        |reason: String| NodeCallError::new(400, "illegal_argument_exception", reason, false);
    let Some(class) = CallClass::from_code(head.class).filter(|class| class.plane() == plane)
    else {
        reply_error(
            &mut write,
            &refuse(format!(
                "call class {} is not accepted on {}",
                head.class,
                plane.as_str()
            )),
        )
        .await;
        return;
    };
    if head.method.is_empty()
        || head.method.len() > MAX_CALL_METHOD_BYTES
        || head.header.len() > MAX_CALL_HEADER_BYTES
    {
        reply_error(&mut write, &refuse("malformed call".to_owned())).await;
        return;
    }
    let caller = match NodeId::new(head.caller_node_id.clone()) {
        Ok(caller) => caller,
        Err(err) => {
            reply_error(&mut write, &NodeCallError::refused(&err)).await;
            return;
        }
    };
    if let Err(err) = validate_cluster_identity(
        &server.identity.cluster_name,
        &server.identity.cluster_uuid.get(),
        &head.caller_node_id,
        &head.cluster_name,
        &head.cluster_uuid,
    ) {
        reply_error(&mut write, &NodeCallError::refused(&err)).await;
        return;
    }
    if server.authenticated {
        // With mutual TLS every call needs a verified certificate, and the node id of the call
        // belongs to the certificate that first used it.
        let bound = match peer_subject.as_deref() {
            Some(subject) => server.bind_node(&caller, subject),
            None => Err(NodeCallError::new(
                403,
                "security_exception",
                "the peer did not prove a certificate",
                false,
            )),
        };
        if let Err(err) = bound {
            reply_error(&mut write, &err).await;
            return;
        }
    }
    if head.target_node_id != server.identity.node_id.as_str() {
        reply_error(
            &mut write,
            &refuse(format!(
                "call is addressed to node [{}] but this node is [{}]",
                head.target_node_id,
                server.identity.node_id.as_str()
            )),
        )
        .await;
        return;
    }
    let remaining_ms = head_frame.header.remaining_timeout_ms;
    if remaining_ms == 0 {
        reply_error(&mut write, &refuse("call carries no deadline".to_owned())).await;
        return;
    }
    let Some(_slot) = server.limiter.try_acquire(&caller, class) else {
        reply_error(
            &mut write,
            &NodeCallError::new(
                429,
                "rejected_execution_exception",
                format!(
                    "too many concurrent calls from node [{}]",
                    head.caller_node_id
                ),
                false,
            ),
        )
        .await;
        return;
    };
    let deadline =
        Instant::now() + Duration::from_millis(u64::from(remaining_ms)).min(MAX_CALL_TIMEOUT);

    let cancel = CallCancel::new();
    let (body_feed, body) = chunk_channel(CALL_QUEUE_CHUNKS);
    let (resp_tx, mut resp_rx) = mpsc::channel::<Vec<u8>>(CALL_QUEUE_CHUNKS);
    let mut gone = write.peer_gone();

    let reader_cancel = cancel.clone();
    tokio::spawn(async move {
        loop {
            let frame = tokio::select! {
                biased;
                () = reader_cancel.cancelled() => {
                    read.abort(CODE_CANCELLED);
                    return;
                }
                () = tokio::time::sleep_until(deadline) => {
                    read.abort(CODE_TIMEOUT);
                    return;
                }
                frame = read.read_frame(MAX_CALL_FRAME_PAYLOAD) => frame,
            };
            match frame {
                Ok(Some(frame)) => match frame.header.opcode {
                    RpcOpcode::NodeCallData if frame.payload.len() > CALL_CHUNK_BYTES => {
                        body_feed
                            .fail(NodeCallError::cut("request body chunk is too large"))
                            .await;
                        reader_cancel.cancel();
                        return;
                    }
                    RpcOpcode::NodeCallData => {
                        let queued = tokio::select! {
                            biased;
                            () = reader_cancel.cancelled() => {
                                read.abort(CODE_CANCELLED);
                                return;
                            }
                            queued = body_feed.data(frame.payload) => queued,
                        };
                        if !queued {
                            // The handler dropped its body: it does not need more.
                            return;
                        }
                    }
                    RpcOpcode::NodeCallEnd => {
                        body_feed.end().await;
                        return;
                    }
                    other => {
                        body_feed
                            .fail(NodeCallError::cut(format!(
                                "unexpected frame {other:?} in request body"
                            )))
                            .await;
                        reader_cancel.cancel();
                        return;
                    }
                },
                Ok(None) => {
                    body_feed
                        .fail(NodeCallError::cut(
                            "request body ended without an end marker",
                        ))
                        .await;
                    reader_cancel.cancel();
                    return;
                }
                Err(err) => {
                    body_feed
                        .fail(NodeCallError::cut(format!(
                            "request body could not be read: {err}"
                        )))
                        .await;
                    reader_cancel.cancel();
                    return;
                }
            }
        }
    });

    let context = NodeCallContext {
        class,
        method: head.method,
        header: head.header,
        body,
        deadline,
        peer: CallPeer {
            node_id: caller,
            node_name: head.caller_node_name,
            authenticated: server.authenticated,
            addr: peer_addr,
            certificate_subject: peer_subject,
        },
        cancel: cancel.clone(),
        respond: ResponseSender {
            tx: resp_tx,
            cancel: cancel.clone(),
        },
    };
    let handler_server = Arc::clone(&server);
    let mut handler =
        tokio::spawn(async move { handler_server.handler.handle_node_call(context).await });

    let mut result: Option<Result<(), NodeCallError>> = None;
    let mut queue_open = true;
    let end = loop {
        if result.is_some() && !queue_open {
            break None;
        }
        let step = tokio::select! {
            biased;
            () = &mut gone => Some(CallEnd::Gone),
            () = cancel.cancelled() => Some(CallEnd::Cancelled),
            () = tokio::time::sleep_until(deadline) => Some(CallEnd::Deadline),
            joined = &mut handler, if result.is_none() => {
                result = Some(match joined {
                    Ok(outcome) => outcome,
                    Err(_) => Err(NodeCallError::new(
                        500,
                        "internal_server_error",
                        "node call handler failed",
                        true,
                    )),
                });
                None
            }
            chunk = resp_rx.recv(), if queue_open => {
                match chunk {
                    Some(chunk) => {
                        let mut ended = None;
                        for part in chunk.chunks(CALL_CHUNK_BYTES) {
                            if let Err(end) = write_guarded(&mut write, &data_frame(part), &mut gone, &cancel, deadline).await {
                                ended = Some(end);
                                break;
                            }
                        }
                        ended
                    }
                    None => {
                        queue_open = false;
                        None
                    }
                }
            }
        };
        if let Some(end) = step {
            break Some(end);
        }
    };

    match end {
        None => match result {
            Some(Ok(())) => {
                let _ = write_guarded(&mut write, &end_frame(), &mut gone, &cancel, deadline).await;
                write.finish().await;
            }
            Some(Err(err)) => reply_error(&mut write, &err).await,
            None => {}
        },
        Some(end) => {
            cancel.cancel();
            match end {
                CallEnd::Deadline => {
                    reply_error(&mut write, &NodeCallError::timed_out(true)).await;
                }
                CallEnd::Gone | CallEnd::Cancelled | CallEnd::WriteFailed => {
                    write.abort(CODE_CANCELLED);
                }
            }
            if result.is_none() {
                tokio::spawn(async move {
                    if tokio::time::timeout(HANDLER_GRACE, &mut handler)
                        .await
                        .is_err()
                    {
                        handler.abort();
                    }
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Peer state of the caller
// ---------------------------------------------------------------------------

/// Concurrent-call limits of one peer on the caller side.
pub(crate) struct PeerCallLimits {
    control: Arc<Semaphore>,
    bulk: Arc<Semaphore>,
}

impl PeerCallLimits {
    pub(crate) fn new(max_control: usize, max_bulk: usize) -> Arc<Self> {
        Arc::new(Self {
            control: Arc::new(Semaphore::new(max_control.max(1))),
            bulk: Arc::new(Semaphore::new(max_bulk.max(1))),
        })
    }

    /// Waits for a free slot until `deadline`.
    pub(crate) async fn acquire(
        &self,
        class: CallClass,
        deadline: Instant,
    ) -> Result<OwnedSemaphorePermit, NodeCallError> {
        let semaphore = match class {
            CallClass::Control => Arc::clone(&self.control),
            CallClass::Bulk => Arc::clone(&self.bulk),
        };
        match tokio::time::timeout_at(deadline, semaphore.acquire_owned()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(_)) => Err(NodeCallError::unreachable("peer was removed")),
            Err(_) => Err(NodeCallError::new(
                429,
                "rejected_execution_exception",
                "too many concurrent calls to this node",
                false,
            )),
        }
    }

    pub(crate) fn close(&self) {
        self.control.close();
        self.bulk.close();
    }
}

// ---------------------------------------------------------------------------
// Reconnect backoff
// ---------------------------------------------------------------------------

const BACKOFF_BASE: Duration = Duration::from_millis(50);
const BACKOFF_MAX: Duration = Duration::from_secs(5);

/// Delay before the next connect attempt after `failures` failures in a row. The first failure
/// is retried at once. After that the delay doubles up to five seconds; `jitter` (any value)
/// picks a point between half and the full delay so that nodes do not retry in step.
#[must_use]
pub(crate) fn backoff_delay(failures: u32, jitter: u64) -> Duration {
    if failures <= 1 {
        return Duration::ZERO;
    }
    let shift = (failures - 2).min(16);
    let full = BACKOFF_BASE.saturating_mul(1u32 << shift).min(BACKOFF_MAX);
    let half = full / 2;
    let half_ms = u64::try_from(half.as_millis()).unwrap_or(u64::MAX).max(1);
    half + Duration::from_millis(jitter % half_ms)
}

/// Connect failure state of one peer connection slot.
#[derive(Debug, Default)]
pub(crate) struct ConnectBackoff {
    state: Mutex<BackoffState>,
}

#[derive(Debug, Default)]
struct BackoffState {
    failures: u32,
    not_before: Option<Instant>,
}

impl ConnectBackoff {
    /// Time left before a new attempt is allowed.
    pub(crate) fn remaining(&self) -> Option<Duration> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .not_before
            .map(|at| at.saturating_duration_since(Instant::now()))
            .filter(|left| !left.is_zero())
    }

    pub(crate) fn record_failure(&self) {
        let jitter = OsRng::new().next_u64();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.failures = state.failures.saturating_add(1);
        let delay = backoff_delay(state.failures, jitter);
        state.not_before = (!delay.is_zero()).then(|| Instant::now() + delay);
    }

    pub(crate) fn record_success(&self) {
        *self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = BackoffState::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_grows_and_stays_bounded() {
        assert_eq!(backoff_delay(0, 7), Duration::ZERO);
        assert_eq!(backoff_delay(1, 7), Duration::ZERO);
        let second = backoff_delay(2, 0);
        assert_eq!(second, Duration::from_millis(25));
        assert!(backoff_delay(3, 0) > second);
        for failures in [10, 100, u32::MAX] {
            for jitter in [0, 1, 999, u64::MAX] {
                let delay = backoff_delay(failures, jitter);
                assert!(delay >= BACKOFF_MAX / 2 && delay <= BACKOFF_MAX);
            }
        }
    }

    #[test]
    fn error_survives_the_wire_encoding() {
        let err = NodeCallError::new(409, "version_conflict_engine_exception", "stale", true);
        let frame = error_frame(&err);
        assert_eq!(decode_error_frame(&frame), err);
        let unreachable = NodeCallError::unreachable("refused");
        assert!(unreachable.is_unreachable());
        assert!(!unreachable.may_have_executed);
    }

    #[test]
    fn quorix_error_keeps_status_and_type() {
        let err = NodeCallError::from_quorix(
            &QuorixError::IllegalArgument {
                reason: "bad".to_owned(),
            },
            false,
        );
        assert_eq!(err.status, 400);
        assert_eq!(err.error_type, "illegal_argument_exception");
        assert_eq!(err.reason, "bad");
        assert!(!err.may_have_executed);
    }

    #[test]
    fn limiter_counts_per_peer_and_forgets_idle_peers() {
        let limiter = PeerLimiter::new(1, 1);
        let a = NodeId::new("a").expect("id");
        let b = NodeId::new("b").expect("id");
        let first = limiter.try_acquire(&a, CallClass::Control).expect("slot");
        assert!(limiter.try_acquire(&a, CallClass::Control).is_none());
        assert!(limiter.try_acquire(&a, CallClass::Bulk).is_some());
        assert!(limiter.try_acquire(&b, CallClass::Control).is_some());
        drop(first);
        assert!(limiter.try_acquire(&a, CallClass::Control).is_some());
        assert_eq!(limiter.tracked(), 0);
    }

    #[test]
    fn limiter_bounds_all_peers_together() {
        let limiter = PeerLimiter::new(usize::MAX, usize::MAX);
        let mut guards = Vec::new();
        for i in 0..MAX_TOTAL_BULK_CALLS {
            let peer = NodeId::new(format!("n{i}")).expect("id");
            guards.push(limiter.try_acquire(&peer, CallClass::Bulk).expect("slot"));
        }
        let extra = NodeId::new("extra").expect("id");
        assert!(limiter.try_acquire(&extra, CallClass::Bulk).is_none());
        assert!(limiter.try_acquire(&extra, CallClass::Control).is_some());
        guards.pop();
        assert!(limiter.try_acquire(&extra, CallClass::Bulk).is_some());
    }

    #[tokio::test]
    async fn chunk_stream_without_end_marker_is_an_error() {
        let (feed, mut receiver) = chunk_channel(4);
        assert!(feed.data(vec![1, 2]).await);
        drop(feed);
        assert_eq!(receiver.recv().await.expect("chunk"), Some(vec![1, 2]));
        let err = receiver.recv().await.expect_err("cut stream");
        assert_eq!(err.error_type, "node_disconnected_exception");
        assert!(receiver.recv().await.is_err());

        let (feed, mut receiver) = chunk_channel(4);
        feed.end().await;
        assert_eq!(receiver.recv().await.expect("end"), None);
        assert_eq!(receiver.recv().await.expect("end again"), None);
    }

    #[tokio::test]
    async fn frame_reader_rejects_a_length_field_that_exceeds_the_limit() {
        let (mut client, server) = tokio::io::duplex(1024);
        let (server_read, _server_write) = tokio::io::split(server);
        let mut read = CallRead::Mem(server_read);
        let oversized =
            u32::try_from(MAX_CALL_FRAME_PAYLOAD + WIRE_HEADER_LEN + W3C_TRACE_TLV_LEN + 1)
                .expect("fits");
        client
            .write_all(&oversized.to_le_bytes())
            .await
            .expect("write");
        let err = read
            .read_frame(MAX_CALL_FRAME_PAYLOAD)
            .await
            .expect_err("oversized");
        assert!(err.to_string().contains("exceeds the limit"));
    }
}

#[cfg(test)]
mod engine_tests {
    //! The call engine over in-memory streams: no sockets, deterministic scheduling.

    use std::sync::atomic::AtomicUsize;

    use tokio::sync::Notify;

    use super::*;
    use crate::config::QuicConfig;
    use crate::proto_codec::{SegmentFetchRequest, TransportSearchRequest};
    use crate::quic::EchoServerHandler;
    use crate::rkyv_codec::{BulkWalBatch, SearchHitBlock, SegmentChunkBlock};

    struct TestHandler {
        sent: AtomicUsize,
        seen: Notify,
        body_error: Mutex<Option<NodeCallError>>,
        echo: EchoServerHandler,
    }

    impl TestHandler {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                sent: AtomicUsize::new(0),
                seen: Notify::new(),
                body_error: Mutex::new(None),
                echo: EchoServerHandler,
            })
        }
    }

    impl QuicServerHandler for TestHandler {
        fn handle_control(
            &self,
            peer: SocketAddr,
            frame: TransportFrame,
        ) -> BoxFuture<'_, Result<TransportFrame, QuorixError>> {
            self.echo.handle_control(peer, frame)
        }

        fn handle_bulk_wal(
            &self,
            peer: SocketAddr,
            mapping_version: u64,
            batch: BulkWalBatch,
        ) -> BoxFuture<'_, Result<TransportFrame, QuorixError>> {
            self.echo.handle_bulk_wal(peer, mapping_version, batch)
        }

        fn handle_search_stream(
            &self,
            peer: SocketAddr,
            req: TransportSearchRequest,
        ) -> BoxFuture<'_, Result<Vec<SearchHitBlock>, QuorixError>> {
            self.echo.handle_search_stream(peer, req)
        }

        fn handle_segment_fetch(
            &self,
            peer: SocketAddr,
            req: SegmentFetchRequest,
            mapping_version: u64,
        ) -> BoxFuture<'_, Result<Vec<SegmentChunkBlock>, QuorixError>> {
            self.echo.handle_segment_fetch(peer, req, mapping_version)
        }

        fn handle_node_call(
            &self,
            mut call: NodeCallContext,
        ) -> BoxFuture<'_, Result<(), NodeCallError>> {
            Box::pin(async move {
                match call.method.as_str() {
                    "flood" => {
                        for _ in 0..1000 {
                            if call
                                .respond
                                .send(vec![0u8; CALL_CHUNK_BYTES])
                                .await
                                .is_err()
                            {
                                self.seen.notify_one();
                                return Err(NodeCallError::cancelled("caller is gone"));
                            }
                            self.sent.fetch_add(1, Ordering::SeqCst);
                        }
                        Ok(())
                    }
                    "read_body" => loop {
                        match call.body.recv().await {
                            Ok(Some(_)) => {}
                            Ok(None) => return Ok(()),
                            Err(err) => {
                                *self
                                    .body_error
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                                    Some(err.clone());
                                self.seen.notify_one();
                                return Err(err);
                            }
                        }
                    },
                    "wait" => {
                        call.cancel.cancelled().await;
                        self.seen.notify_one();
                        Err(NodeCallError::cancelled("cancelled"))
                    }
                    other => Err(NodeCallError::unsupported_method(other)),
                }
            })
        }
    }

    fn identity(name: &str) -> HelloIdentity {
        HelloIdentity::from_config(&QuicConfig::new(NodeId::new(name).expect("node id")))
    }

    fn server_for(handler: Arc<TestHandler>, name: &str) -> Arc<NodeCallServer> {
        NodeCallServer::new(handler, identity(name), false, 8, 8)
    }

    fn peer_addr() -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], 9))
    }

    fn call(method: &str) -> NodeCallRequest {
        NodeCallRequest::new(
            CallClass::Bulk,
            method,
            Vec::new(),
            Duration::from_secs(3600),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn slow_reader_bounds_the_chunks_in_flight() {
        let handler = TestHandler::new();
        let server = server_for(Arc::clone(&handler), "node-b");
        let (client_io, server_io) = tokio::io::duplex(CALL_CHUNK_BYTES);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);
        tokio::spawn(async move {
            let mut read = CallRead::Mem(server_read);
            let head = read
                .read_frame(MAX_CALL_FRAME_PAYLOAD)
                .await
                .expect("head")
                .expect("some head");
            serve_node_call(
                server,
                Plane::Bulk,
                head,
                read,
                CallWrite::Mem(server_write),
                peer_addr(),
            )
            .await;
        });
        let target = NodeId::new("node-b").expect("node id");
        let mut response = run_client_call(
            CallRead::Mem(client_read),
            CallWrite::Mem(client_write),
            &identity("node-a"),
            &target,
            call("flood"),
            Instant::now() + MAX_CALL_TIMEOUT,
            Box::new(()),
        )
        .await
        .expect("answer starts");

        // The reader does not read. With paused time this sleep ends only when every task is
        // blocked, so the count below is the number of chunks the queues and the stream held.
        tokio::time::sleep(Duration::from_secs(1)).await;
        let in_flight = handler.sent.load(Ordering::SeqCst);
        assert!(
            in_flight < 4 * CALL_QUEUE_CHUNKS,
            "{in_flight} chunks were accepted for a reader that reads nothing"
        );
        assert!(response.chunks.queued() <= CALL_QUEUE_CHUNKS);

        let first = response.chunks.recv().await.expect("chunk").expect("data");
        assert_eq!(first.len(), CALL_CHUNK_BYTES);
        drop(response);
        handler.seen.notified().await;
        assert!(handler.sent.load(Ordering::SeqCst) < 1000);
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_ends_the_call_and_cancels_the_handler() {
        let handler = TestHandler::new();
        let server = server_for(Arc::clone(&handler), "node-b");
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);
        tokio::spawn(async move {
            let mut read = CallRead::Mem(server_read);
            let head = read
                .read_frame(MAX_CALL_FRAME_PAYLOAD)
                .await
                .expect("head")
                .expect("some head");
            serve_node_call(
                server,
                Plane::Bulk,
                head,
                read,
                CallWrite::Mem(server_write),
                peer_addr(),
            )
            .await;
        });
        let target = NodeId::new("node-b").expect("node id");
        let deadline = Instant::now() + Duration::from_millis(200);
        let err = run_client_call(
            CallRead::Mem(client_read),
            CallWrite::Mem(client_write),
            &identity("node-a"),
            &target,
            call("wait"),
            deadline,
            Box::new(()),
        )
        .await
        .expect_err("deadline");
        assert_eq!(err.status, 408, "{err}");
        assert!(err.may_have_executed);
        assert_eq!(Instant::now(), deadline, "neither earlier nor later");
        handler.seen.notified().await;
    }

    #[tokio::test]
    async fn answer_that_stops_without_end_marker_is_an_error() {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);
        tokio::spawn(async move {
            let mut read = CallRead::Mem(server_read);
            let _head = read.read_frame(MAX_CALL_FRAME_PAYLOAD).await.expect("head");
            let mut write = CallWrite::Mem(server_write);
            write
                .write_frame(&data_frame(&[1, 2, 3]))
                .await
                .expect("one chunk");
            // Dropping both halves closes the stream without an end frame.
        });
        let target = NodeId::new("node-b").expect("node id");
        let mut response = run_client_call(
            CallRead::Mem(client_read),
            CallWrite::Mem(client_write),
            &identity("node-a"),
            &target,
            call("anything"),
            Instant::now() + MAX_CALL_TIMEOUT,
            Box::new(()),
        )
        .await
        .expect("first chunk arrives");
        assert_eq!(
            response.chunks.recv().await.expect("chunk"),
            Some(vec![1, 2, 3])
        );
        let err = response.chunks.recv().await.expect_err("cut stream");
        assert_eq!(err.error_type, "node_disconnected_exception");
        assert!(err.may_have_executed);
    }

    #[tokio::test]
    async fn request_body_that_stops_without_end_marker_reaches_the_handler_as_an_error() {
        let handler = TestHandler::new();
        let server = server_for(Arc::clone(&handler), "node-b");
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);

        let head = NodeCallHeadProto {
            method: "read_body".to_owned(),
            header: Vec::new(),
            class: CallClass::Bulk.code(),
            target_node_id: "node-b".to_owned(),
            caller_node_id: "node-a".to_owned(),
            caller_node_name: "node-a".to_owned(),
            cluster_name: "quorix".to_owned(),
            cluster_uuid: String::new(),
        };
        let head_frame = TransportFrame::new(
            RpcOpcode::NodeCall,
            encode_message(&head).expect("encode head"),
        )
        .with_timeout_ms(60_000);
        let mut write = CallWrite::Mem(client_write);
        write.write_frame(&head_frame).await.expect("head");
        write
            .write_frame(&data_frame(&[9; 16]))
            .await
            .expect("one body chunk");
        // The body stops here: no end frame, then the stream closes.
        drop(write);
        drop(client_read);

        let mut read = CallRead::Mem(server_read);
        let head = read
            .read_frame(MAX_CALL_FRAME_PAYLOAD)
            .await
            .expect("head")
            .expect("some head");
        serve_node_call(
            server,
            Plane::Bulk,
            head,
            read,
            CallWrite::Mem(server_write),
            peer_addr(),
        )
        .await;
        handler.seen.notified().await;
        let err = handler
            .body_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("handler saw the cut body");
        assert_eq!(err.error_type, "node_disconnected_exception");
    }

    #[test]
    fn is_unsupported_method_matches_exact_error() {
        let err = NodeCallError::unsupported_method("cluster.repo_verify");
        assert!(err.is_unsupported_method("cluster.repo_verify"));
        assert!(!err.is_unsupported_method("cluster.ping"));
        assert!(
            !NodeCallError::new(
                500,
                "repository_verification_exception",
                "unsupported filesystem operation",
                false
            )
            .is_unsupported_method("cluster.repo_verify")
        );
        assert!(
            !NodeCallError::new(
                400,
                "illegal_argument_exception",
                "unsupported something else",
                false
            )
            .is_unsupported_method("cluster.repo_verify")
        );
        assert!(
            !NodeCallError::new(
                500,
                "illegal_argument_exception",
                "unknown node call method [cluster.repo_verify]",
                false
            )
            .is_unsupported_method("cluster.repo_verify")
        );
    }
}
