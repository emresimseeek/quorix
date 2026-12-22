//! Fixed 24-byte little-endian wire header and optional 25-byte W3C Trace Context TLV.
//!
//! Every transport frame begins with a fixed 24-byte little-endian header:
//!
//! | Offset | Size | Field                  |
//! |--------|------|------------------------|
//! | 0..2   | 2    | `magic_ver` (`u16`)    |
//! | 2..4   | 2    | `schema_ver` (`u16`)   |
//! | 4..6   | 2    | `opcode` (`u16`)       |
//! | 6..8   | 2    | `flags` (`u16`)        |
//! | 8..12  | 4    | `payload_len` (`u32`)  |
//! | 12..16 | 4    | `remaining_timeout_ms` (`u32`) |
//! | 16..24 | 8    | `security_epoch` (`u64`) |
//!
//! When [`FLAG_HAS_TRACE_TLV`] is set, a 25-byte W3C Trace Context TLV immediately follows
//! the header: 16-byte `trace_id`, 8-byte `span_id`, and 1-byte `trace_flags`. Unsampled
//! frames carry zero trace bytes on the wire.

use quorix_common::{QuorixError, QuorixResult};

/// Fixed wire header size in bytes.
pub const WIRE_HEADER_LEN: usize = 24;

/// Fixed W3C Trace Context TLV size in bytes (`16 + 8 + 1`).
pub const W3C_TRACE_TLV_LEN: usize = 25;

/// Hard upper bound on a single frame payload (`64 MiB`).
pub const MAX_FRAME_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

/// Magic + wire protocol version word for wire v1 (`0x5158`).
pub const WIRE_MAGIC_V1: u16 = 0x5158;

/// High byte of [`WIRE_MAGIC_V1`] identifying the Quorix wire magic (`'Q'`).
pub const WIRE_MAGIC_PREFIX: u8 = 0x51;

/// Default schema version stamped into new headers.
pub const WIRE_SCHEMA_VERSION: u16 = 1;

/// Frame carries a 25-byte W3C Trace Context TLV after the header.
pub const FLAG_HAS_TRACE_TLV: u16 = 1 << 0;
/// Payload is compressed with LZ4.
pub const FLAG_COMPRESSED_LZ4: u16 = 1 << 1;
/// Payload uses the version-pinned `little_endian` rkyv codec.
pub const FLAG_CODEC_RKYV: u16 = 1 << 2;
/// Frame is a response to a previous request.
pub const FLAG_IS_RESPONSE: u16 = 1 << 3;
/// Frame carries an error response.
pub const FLAG_IS_ERROR: u16 = 1 << 4;

/// Bitmask of all flags understood by wire v1.
pub const KNOWN_FLAGS_MASK: u16 =
    FLAG_HAS_TRACE_TLV | FLAG_COMPRESSED_LZ4 | FLAG_CODEC_RKYV | FLAG_IS_RESPONSE | FLAG_IS_ERROR;

/// Typed RPC opcode stored in the 16-bit wire header `opcode` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum RpcOpcode {
    /// Liveness probe request.
    Ping = 0x0001,
    /// Liveness probe response.
    Pong = 0x0002,
    /// Node handshake and capability negotiation.
    Hello = 0x0003,
    /// Protocol or feature upgrade negotiation.
    Upgrade = 0x0004,
    /// Generic control RPC envelope (cluster metadata, routing, admin).
    Control = 0x0010,
    /// Raft consensus control RPC.
    Raft = 0x0011,
    /// Replicated WAL bulk ingest batch.
    BulkWal = 0x0020,
    /// Streamed distributed search request/response block.
    SearchStream = 0x0030,
    /// Segment file chunk transfer.
    SegmentChunk = 0x0040,
    /// Cancellation notification for an in-flight request.
    Cancel = 0x0050,
    /// Opening frame of a node call.
    NodeCall = 0x0060,
    /// Body or answer chunk of a node call.
    NodeCallData = 0x0061,
    /// End marker of a node call body or answer.
    NodeCallEnd = 0x0062,
    /// Typed failure of a node call.
    NodeCallError = 0x0063,
    /// Transport-level error response.
    Error = 0x00FF,
}

impl RpcOpcode {
    /// Returns the wire representation of this opcode.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Parses a wire opcode, returning `None` for unknown values.
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0x0001 => Some(Self::Ping),
            0x0002 => Some(Self::Pong),
            0x0003 => Some(Self::Hello),
            0x0004 => Some(Self::Upgrade),
            0x0010 => Some(Self::Control),
            0x0011 => Some(Self::Raft),
            0x0020 => Some(Self::BulkWal),
            0x0030 => Some(Self::SearchStream),
            0x0040 => Some(Self::SegmentChunk),
            0x0050 => Some(Self::Cancel),
            0x0060 => Some(Self::NodeCall),
            0x0061 => Some(Self::NodeCallData),
            0x0062 => Some(Self::NodeCallEnd),
            0x0063 => Some(Self::NodeCallError),
            0x00FF => Some(Self::Error),
            _ => None,
        }
    }
}

impl TryFrom<u16> for RpcOpcode {
    type Error = QuorixError;

    fn try_from(raw: u16) -> Result<Self, <Self as TryFrom<u16>>::Error> {
        Self::from_u16(raw).ok_or_else(|| QuorixError::Parsing {
            reason: format!("unknown transport RPC opcode 0x{raw:04x}"),
            line: None,
            col: None,
            caused_by: None,
        })
    }
}

/// W3C Trace Context subset carried in the optional 25-byte TLV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct W3cTraceContext {
    /// 16-byte trace identifier.
    pub trace_id: [u8; 16],
    /// 8-byte parent span identifier.
    pub span_id: [u8; 8],
    /// W3C trace flags (bit 0 is `sampled`).
    pub trace_flags: u8,
}

impl W3cTraceContext {
    /// Creates a new trace context.
    #[must_use]
    pub const fn new(trace_id: [u8; 16], span_id: [u8; 8], trace_flags: u8) -> Self {
        Self {
            trace_id,
            span_id,
            trace_flags,
        }
    }

    /// Returns `true` when the W3C `sampled` flag is set.
    #[must_use]
    pub const fn is_sampled(&self) -> bool {
        self.trace_flags & 0x01 != 0
    }

    /// Validates W3C non-zero trace and span identifiers.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.trace_id == [0u8; 16] {
            return Err(wire_error("malformed W3C trace TLV: trace_id is all zero"));
        }
        if self.span_id == [0u8; 8] {
            return Err(wire_error("malformed W3C trace TLV: span_id is all zero"));
        }
        Ok(())
    }

    /// Encodes this context into the exact 25-byte TLV representation.
    #[must_use]
    pub fn to_tlv_bytes(&self) -> [u8; W3C_TRACE_TLV_LEN] {
        let mut out = [0u8; W3C_TRACE_TLV_LEN];
        out[..16].copy_from_slice(&self.trace_id);
        out[16..24].copy_from_slice(&self.span_id);
        out[24] = self.trace_flags;
        out
    }

    /// Decodes and validates a 25-byte TLV representation.
    pub fn from_tlv_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        if bytes.len() < W3C_TRACE_TLV_LEN {
            return Err(wire_error(format!(
                "truncated W3C trace TLV: expected {W3C_TRACE_TLV_LEN} bytes, got {}",
                bytes.len()
            )));
        }
        let mut trace_id = [0u8; 16];
        trace_id.copy_from_slice(&bytes[..16]);
        let mut span_id = [0u8; 8];
        span_id.copy_from_slice(&bytes[16..24]);
        let ctx = Self {
            trace_id,
            span_id,
            trace_flags: bytes[24],
        };
        ctx.validate()?;
        Ok(ctx)
    }
}

/// Decoded 24-byte wire header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireHeader {
    /// Magic + wire protocol version word (see [`WIRE_MAGIC_V1`]).
    pub magic_ver: u16,
    /// Payload schema version.
    pub schema_ver: u16,
    /// Typed RPC opcode.
    pub opcode: RpcOpcode,
    /// Header flags bitmask.
    pub flags: u16,
    /// Payload byte length (`<= MAX_FRAME_PAYLOAD_LEN`).
    pub payload_len: u32,
    /// Remaining request timeout in milliseconds.
    pub remaining_timeout_ms: u32,
    /// Security epoch for fail-closed authorization freshness.
    pub security_epoch: u64,
}

impl WireHeader {
    /// Creates a new v1 header with default schema version and zero metadata.
    #[must_use]
    pub fn new(opcode: RpcOpcode, payload_len: u32) -> Self {
        Self {
            magic_ver: WIRE_MAGIC_V1,
            schema_ver: WIRE_SCHEMA_VERSION,
            opcode,
            flags: 0,
            payload_len,
            remaining_timeout_ms: 0,
            security_epoch: 0,
        }
    }

    /// Returns `true` when `flag` is set.
    #[must_use]
    pub const fn has_flag(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }

    /// Sets `flag` in the header bitmask.
    pub fn set_flag(&mut self, flag: u16) {
        self.flags |= flag;
    }

    /// Returns `true` when this header advertises a W3C trace TLV.
    #[must_use]
    pub const fn has_trace_tlv(&self) -> bool {
        self.has_flag(FLAG_HAS_TRACE_TLV)
    }

    /// Serializes the header into its fixed 24-byte little-endian layout.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WIRE_HEADER_LEN] {
        let mut out = [0u8; WIRE_HEADER_LEN];
        out[0..2].copy_from_slice(&self.magic_ver.to_le_bytes());
        out[2..4].copy_from_slice(&self.schema_ver.to_le_bytes());
        out[4..6].copy_from_slice(&self.opcode.as_u16().to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.payload_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.remaining_timeout_ms.to_le_bytes());
        out[16..24].copy_from_slice(&self.security_epoch.to_le_bytes());
        out
    }
}

/// Complete transport frame: header, optional W3C trace TLV, and payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportFrame {
    /// Decoded frame header.
    pub header: WireHeader,
    /// Optional W3C trace context emitted as a 25-byte TLV when present.
    pub trace: Option<W3cTraceContext>,
    /// Opaque frame payload (Protobuf or version-pinned rkyv bytes).
    pub payload: Vec<u8>,
}

impl TransportFrame {
    /// Creates a frame with default metadata for `opcode` and `payload`.
    #[must_use]
    pub fn new(opcode: RpcOpcode, payload: impl Into<Vec<u8>>) -> Self {
        let payload = payload.into();
        let payload_len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        Self {
            header: WireHeader::new(opcode, payload_len),
            trace: None,
            payload,
        }
    }

    /// Overrides the header schema version.
    #[must_use]
    pub fn with_schema_version(mut self, schema_ver: u16) -> Self {
        self.header.schema_ver = schema_ver;
        self
    }

    /// Attaches a W3C trace context and sets [`FLAG_HAS_TRACE_TLV`].
    #[must_use]
    pub fn with_trace(mut self, trace: W3cTraceContext) -> Self {
        self.header.set_flag(FLAG_HAS_TRACE_TLV);
        self.trace = Some(trace);
        self
    }

    /// Sets the remaining request timeout in milliseconds.
    #[must_use]
    pub fn with_timeout_ms(mut self, remaining_timeout_ms: u32) -> Self {
        self.header.remaining_timeout_ms = remaining_timeout_ms;
        self
    }

    /// Sets the security epoch carried on the wire.
    #[must_use]
    pub fn with_security_epoch(mut self, security_epoch: u64) -> Self {
        self.header.security_epoch = security_epoch;
        self
    }

    /// Sets an additional header flag bitmask.
    #[must_use]
    pub fn with_flags(mut self, flags: u16) -> Self {
        self.header.flags |= flags;
        self
    }
}

fn wire_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Encodes a [`TransportFrame`] into its wire representation.
///
/// Rejects frames whose payload exceeds [`MAX_FRAME_PAYLOAD_LEN`], whose header
/// `payload_len` disagrees with the payload, whose `magic_ver` is unsupported, or
/// whose trace TLV flag disagrees with [`TransportFrame::trace`].
pub fn encode_frame(frame: &TransportFrame) -> QuorixResult<Vec<u8>> {
    let payload_len = frame.payload.len();
    if payload_len > MAX_FRAME_PAYLOAD_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "transport frame payload ({payload_len} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)"
            ),
        });
    }
    let payload_len_u32 = u32::try_from(payload_len).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("transport frame payload ({payload_len} bytes) exceeds u32::MAX"),
    })?;
    if frame.header.magic_ver != WIRE_MAGIC_V1 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "cannot encode transport frame with unsupported magic_ver 0x{:04x}",
                frame.header.magic_ver
            ),
        });
    }
    if frame.header.payload_len != payload_len_u32 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "header payload_len ({}) disagrees with payload length ({payload_len_u32})",
                frame.header.payload_len
            ),
        });
    }
    if frame.header.has_trace_tlv() != frame.trace.is_some() {
        return Err(QuorixError::IllegalArgument {
            reason: "header FLAG_HAS_TRACE_TLV disagrees with frame trace presence".to_owned(),
        });
    }
    if let Some(trace) = &frame.trace {
        trace.validate()?;
    }

    let trace_len = if frame.trace.is_some() {
        W3C_TRACE_TLV_LEN
    } else {
        0
    };
    let mut out = Vec::with_capacity(WIRE_HEADER_LEN + trace_len + payload_len);
    out.extend_from_slice(&frame.header.to_bytes());
    if let Some(trace) = &frame.trace {
        out.extend_from_slice(&trace.to_tlv_bytes());
    }
    out.extend_from_slice(&frame.payload);
    Ok(out)
}

/// Decodes and validates only the fixed 24-byte wire header from `bytes`.
pub fn decode_frame_header(bytes: &[u8]) -> QuorixResult<WireHeader> {
    if bytes.len() < WIRE_HEADER_LEN {
        return Err(wire_error(format!(
            "truncated wire header: expected {WIRE_HEADER_LEN} bytes, got {}",
            bytes.len()
        )));
    }

    let magic_ver = u16::from_le_bytes([bytes[0], bytes[1]]);
    if magic_ver != WIRE_MAGIC_V1 {
        let high = (magic_ver >> 8) as u8;
        if high == WIRE_MAGIC_PREFIX {
            return Err(wire_error(format!(
                "unsupported wire protocol version: magic_ver 0x{magic_ver:04x}"
            )));
        }
        return Err(wire_error(format!(
            "bad wire magic: magic_ver 0x{magic_ver:04x}"
        )));
    }
    let schema_ver = u16::from_le_bytes([bytes[2], bytes[3]]);
    let raw_opcode = u16::from_le_bytes([bytes[4], bytes[5]]);
    let opcode = RpcOpcode::try_from(raw_opcode)?;
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if payload_len as usize > MAX_FRAME_PAYLOAD_LEN {
        return Err(wire_error(format!(
            "wire header payload_len ({payload_len} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)"
        )));
    }
    let remaining_timeout_ms = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let security_epoch = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);

    Ok(WireHeader {
        magic_ver,
        schema_ver,
        opcode,
        flags,
        payload_len,
        remaining_timeout_ms,
        security_epoch,
    })
}

/// Decodes and validates a complete [`TransportFrame`] from wire bytes.
///
/// Enforces the 24-byte header, optional 25-byte W3C trace TLV, exact payload length,
/// and rejects trailing bytes.
pub fn decode_frame(bytes: &[u8]) -> QuorixResult<TransportFrame> {
    let header = decode_frame_header(bytes)?;
    let mut cursor = WIRE_HEADER_LEN;

    let trace = if header.has_trace_tlv() {
        let end = cursor
            .checked_add(W3C_TRACE_TLV_LEN)
            .ok_or_else(|| wire_error("wire trace TLV offset overflow"))?;
        if bytes.len() < end {
            return Err(wire_error(format!(
                "truncated W3C trace TLV: expected {W3C_TRACE_TLV_LEN} bytes at offset {cursor}, got {}",
                bytes.len().saturating_sub(cursor)
            )));
        }
        let trace = W3cTraceContext::from_tlv_bytes(&bytes[cursor..end])?;
        cursor = end;
        Some(trace)
    } else {
        None
    };

    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| wire_error("wire payload_len does not fit in usize"))?;
    let expected_len = cursor
        .checked_add(payload_len)
        .ok_or_else(|| wire_error("wire payload length overflow"))?;
    if bytes.len() < expected_len {
        return Err(wire_error(format!(
            "truncated wire payload: expected {payload_len} bytes at offset {cursor}, got {}",
            bytes.len().saturating_sub(cursor)
        )));
    }
    if bytes.len() > expected_len {
        return Err(wire_error(format!(
            "unexpected trailing wire bytes: {} extra bytes after payload",
            bytes.len() - expected_len
        )));
    }

    let payload = bytes[cursor..expected_len].to_vec();
    Ok(TransportFrame {
        header,
        trace,
        payload,
    })
}
