//! Protobuf (`prost`) codecs for transport control and streaming RPCs.
//!
//! Canonical schema: `proto/quorix_transport.proto`. Uses `#[derive(prost::Message)]`
//! directly without `prost-build` or `protoc`. All decode entry points enforce
//! [`MAX_FRAME_PAYLOAD_LEN`] before decoding.

use prost::Message;
use quorix_common::{QuorixError, QuorixResult};

use crate::wire::{MAX_FRAME_PAYLOAD_LEN, W3cTraceContext};

/// Protobuf representation of a W3C Trace Context.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct W3cTraceProto {
    /// 16-byte trace identifier.
    #[prost(bytes = "vec", tag = "1")]
    pub trace_id: Vec<u8>,
    /// 8-byte parent span identifier.
    #[prost(bytes = "vec", tag = "2")]
    pub span_id: Vec<u8>,
    /// W3C trace flags.
    #[prost(uint32, tag = "3")]
    pub trace_flags: u32,
}

impl From<W3cTraceContext> for W3cTraceProto {
    fn from(ctx: W3cTraceContext) -> Self {
        Self {
            trace_id: ctx.trace_id.to_vec(),
            span_id: ctx.span_id.to_vec(),
            trace_flags: u32::from(ctx.trace_flags),
        }
    }
}

impl TryFrom<W3cTraceProto> for W3cTraceContext {
    type Error = QuorixError;

    fn try_from(proto: W3cTraceProto) -> Result<Self, Self::Error> {
        let trace_id =
            <[u8; 16]>::try_from(proto.trace_id.as_slice()).map_err(|_| QuorixError::Parsing {
                reason: format!(
                    "invalid W3C trace_id length: expected 16, got {}",
                    proto.trace_id.len()
                ),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let span_id =
            <[u8; 8]>::try_from(proto.span_id.as_slice()).map_err(|_| QuorixError::Parsing {
                reason: format!(
                    "invalid W3C span_id length: expected 8, got {}",
                    proto.span_id.len()
                ),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let trace_flags = u8::try_from(proto.trace_flags).map_err(|_| QuorixError::Parsing {
            reason: format!("invalid W3C trace_flags value {}", proto.trace_flags),
            line: None,
            col: None,
            caused_by: None,
        })?;
        let ctx = W3cTraceContext {
            trace_id,
            span_id,
            trace_flags,
        };
        ctx.validate()?;
        Ok(ctx)
    }
}

/// Handshake request exchanged when a transport connection is established.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct HelloRequest {
    /// Sending node identifier.
    #[prost(string, tag = "1")]
    pub node_id: String,
    /// Cluster name the sender belongs to.
    #[prost(string, tag = "2")]
    pub cluster_name: String,
    /// Quorix build/version string.
    #[prost(string, tag = "3")]
    pub version: String,
    /// Advertised feature capability names.
    #[prost(string, repeated, tag = "4")]
    pub capabilities: Vec<String>,
    /// Minimum supported wire protocol version.
    #[prost(uint32, tag = "5")]
    pub min_wire_version: u32,
    /// Maximum supported wire protocol version.
    #[prost(uint32, tag = "6")]
    pub max_wire_version: u32,
    /// Minimum supported schema version.
    #[prost(uint32, tag = "7")]
    pub min_schema_version: u32,
    /// Maximum supported schema version.
    #[prost(uint32, tag = "8")]
    pub max_schema_version: u32,
    /// Feature capability bitmask.
    #[prost(uint64, tag = "9")]
    pub feature_bits: u64,
    /// Binary cluster version supported by the sender.
    #[prost(uint32, tag = "10")]
    pub node_version: u32,
    /// Minimum cluster version the sender can participate in.
    #[prost(uint32, tag = "11")]
    pub min_cluster_version: u32,
    /// Maximum cluster version the sender can participate in.
    #[prost(uint32, tag = "12")]
    pub max_cluster_version: u32,
    /// Node roles (e.g., `voter`, `learner`, `data`, `ingest`, `ml`).
    #[prost(string, repeated, tag = "13")]
    pub node_roles: Vec<String>,
    /// Human-readable node name.
    #[prost(string, tag = "14")]
    pub node_name: String,
    /// Cluster uuid known to the sender (empty while it has none).
    #[prost(string, tag = "15")]
    pub cluster_uuid: String,
}

/// Handshake response returned by the remote peer.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct HelloResponse {
    /// Responding node identifier.
    #[prost(string, tag = "1")]
    pub node_id: String,
    /// Cluster name of the responder.
    #[prost(string, tag = "2")]
    pub cluster_name: String,
    /// Quorix version string.
    #[prost(string, tag = "3")]
    pub version: String,
    /// Advertised feature capability names.
    #[prost(string, repeated, tag = "4")]
    pub capabilities: Vec<String>,
    /// Minimum supported wire protocol version.
    #[prost(uint32, tag = "5")]
    pub min_wire_version: u32,
    /// Maximum supported wire protocol version.
    #[prost(uint32, tag = "6")]
    pub max_wire_version: u32,
    /// Minimum supported schema version.
    #[prost(uint32, tag = "7")]
    pub min_schema_version: u32,
    /// Maximum supported schema version.
    #[prost(uint32, tag = "8")]
    pub max_schema_version: u32,
    /// Feature capability bitmask.
    #[prost(uint64, tag = "9")]
    pub feature_bits: u64,
    /// Binary cluster version supported by the responder.
    #[prost(uint32, tag = "10")]
    pub node_version: u32,
    /// Minimum cluster version the responder can participate in.
    #[prost(uint32, tag = "11")]
    pub min_cluster_version: u32,
    /// Maximum cluster version the responder can participate in.
    #[prost(uint32, tag = "12")]
    pub max_cluster_version: u32,
    /// Node roles (e.g., `voter`, `learner`, `data`, `ingest`, `ml`).
    #[prost(string, repeated, tag = "13")]
    pub node_roles: Vec<String>,
    /// Human-readable node name.
    #[prost(string, tag = "14")]
    pub node_name: String,
    /// Cluster uuid known to the sender (empty while it has none).
    #[prost(string, tag = "15")]
    pub cluster_uuid: String,
}

/// Opening frame of a node call.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct NodeCallHeadProto {
    /// Method name routed by the receiving handler.
    #[prost(string, tag = "1")]
    pub method: String,
    /// Opaque method header.
    #[prost(bytes = "vec", tag = "2")]
    pub header: Vec<u8>,
    /// Call class (`0` control, `1` bulk).
    #[prost(uint32, tag = "3")]
    pub class: u32,
    /// Node the caller believes it is talking to.
    #[prost(string, tag = "4")]
    pub target_node_id: String,
    /// Caller node identifier.
    #[prost(string, tag = "5")]
    pub caller_node_id: String,
    /// Caller node name.
    #[prost(string, tag = "6")]
    pub caller_node_name: String,
    /// Caller cluster name.
    #[prost(string, tag = "7")]
    pub cluster_name: String,
    /// Caller cluster uuid (empty while it has none).
    #[prost(string, tag = "8")]
    pub cluster_uuid: String,
}

/// Typed failure of a node call.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct NodeCallErrorProto {
    /// HTTP status.
    #[prost(uint32, tag = "1")]
    pub status: u32,
    /// OpenSearch error type.
    #[prost(string, tag = "2")]
    pub error_type: String,
    /// Human-readable reason.
    #[prost(string, tag = "3")]
    pub reason: String,
    /// Whether the receiver may have executed the request.
    #[prost(bool, tag = "4")]
    pub may_have_executed: bool,
}

/// Envelope for Raft and cluster-control RPC requests.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct ControlRpcRequest {
    /// Caller-assigned correlation identifier.
    #[prost(uint64, tag = "1")]
    pub request_id: u64,
    /// Logical control RPC method (e.g., `"raft.append_entries"`).
    #[prost(string, tag = "2")]
    pub rpc_method: String,
    /// Opaque method-specific request payload.
    #[prost(bytes = "vec", tag = "3")]
    pub payload: Vec<u8>,
    /// Security epoch attached to the caller's authorization context.
    #[prost(uint64, tag = "4")]
    pub security_epoch: u64,
    /// Remaining request timeout in milliseconds.
    #[prost(uint32, tag = "5")]
    pub remaining_timeout_ms: u32,
    /// Optional W3C trace context.
    #[prost(message, optional, tag = "6")]
    pub trace: Option<W3cTraceProto>,
}

/// Envelope for Raft and cluster-control RPC responses.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct ControlRpcResponse {
    /// Correlation identifier matching the request.
    #[prost(uint64, tag = "1")]
    pub request_id: u64,
    /// Whether the control RPC succeeded.
    #[prost(bool, tag = "2")]
    pub ok: bool,
    /// Opaque method-specific response payload.
    #[prost(bytes = "vec", tag = "3")]
    pub payload: Vec<u8>,
    /// Optional failure description when `ok` is `false`.
    #[prost(string, optional, tag = "4")]
    pub error: Option<String>,
    /// Security epoch used when executing the request.
    #[prost(uint64, tag = "5")]
    pub security_epoch: u64,
}

/// Shard-level distributed search request.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct TransportSearchRequest {
    /// Target index name.
    #[prost(string, tag = "1")]
    pub index: String,
    /// Target shard identifier.
    #[prost(uint32, tag = "2")]
    pub shard_id: u32,
    /// Encoded query DSL / IR bytes.
    #[prost(bytes = "vec", tag = "3")]
    pub query_bytes: Vec<u8>,
    /// Pagination offset.
    #[prost(uint32, tag = "4")]
    pub from: u32,
    /// Page size.
    #[prost(uint32, tag = "5")]
    pub size: u32,
    /// Security epoch for fail-closed authorization freshness.
    #[prost(uint64, tag = "6")]
    pub security_epoch: u64,
    /// Remaining request timeout in milliseconds.
    #[prost(uint32, tag = "7")]
    pub remaining_timeout_ms: u32,
    /// Optional W3C trace context.
    #[prost(message, optional, tag = "8")]
    pub trace: Option<W3cTraceProto>,
}

/// Shard-level distributed search response block.
#[derive(Clone, PartialEq, Message)]
pub struct TransportSearchResponse {
    /// Source index name.
    #[prost(string, tag = "1")]
    pub index: String,
    /// Source shard identifier.
    #[prost(uint32, tag = "2")]
    pub shard_id: u32,
    /// Total matching documents on the shard.
    #[prost(uint64, tag = "3")]
    pub total_hits: u64,
    /// Maximum score across matching documents.
    #[prost(double, tag = "4")]
    pub max_score: f64,
    /// Encoded `SearchHitBlock` rkyv archive.
    #[prost(bytes = "vec", tag = "5")]
    pub hits_block: Vec<u8>,
    /// Server-side execution time in milliseconds.
    #[prost(uint64, tag = "6")]
    pub took_ms: u64,
    /// Whether the shard timed out before completing.
    #[prost(bool, tag = "7")]
    pub timed_out: bool,
    /// Optional shard error description.
    #[prost(string, optional, tag = "8")]
    pub error: Option<String>,
}

/// Cluster-state delta replicated to peers.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct ClusterStateDeltaProto {
    /// Raft term in which the delta was proposed.
    #[prost(uint64, tag = "1")]
    pub term: u64,
    /// Monotonic cluster-state version.
    #[prost(uint64, tag = "2")]
    pub version: u64,
    /// Encoded metadata delta bytes.
    #[prost(bytes = "vec", tag = "3")]
    pub metadata_delta_bytes: Vec<u8>,
}

/// Request to fetch a byte range from a segment file held by a peer.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SegmentFetchRequest {
    /// Index owning the segment.
    #[prost(string, tag = "1")]
    pub index: String,
    /// Shard owning the segment.
    #[prost(uint32, tag = "2")]
    pub shard_id: u32,
    /// Segment identifier.
    #[prost(string, tag = "3")]
    pub segment_id: String,
    /// Segment file name (e.g., `".qseg"`, `".del"`).
    #[prost(string, tag = "4")]
    pub file_name: String,
    /// Byte offset of the requested range.
    #[prost(uint64, tag = "5")]
    pub offset: u64,
    /// Requested byte length.
    #[prost(uint32, tag = "6")]
    pub length: u32,
}

/// Response carrying a segment file chunk.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SegmentChunkResponse {
    /// Index owning the segment.
    #[prost(string, tag = "1")]
    pub index: String,
    /// Shard owning the segment.
    #[prost(uint32, tag = "2")]
    pub shard_id: u32,
    /// Segment identifier.
    #[prost(string, tag = "3")]
    pub segment_id: String,
    /// Segment file name.
    #[prost(string, tag = "4")]
    pub file_name: String,
    /// Byte offset of this chunk.
    #[prost(uint64, tag = "5")]
    pub offset: u64,
    /// Number of bytes in `data`.
    #[prost(uint32, tag = "6")]
    pub length: u32,
    /// Chunk bytes.
    #[prost(bytes = "vec", tag = "7")]
    pub data: Vec<u8>,
    /// Whether this chunk reaches the end of the requested range/file.
    #[prost(bool, tag = "8")]
    pub eof: bool,
    /// XXH3 checksum over the chunk bytes.
    #[prost(uint64, tag = "9")]
    pub xxh3: u64,
}

fn proto_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Encodes a Protobuf message, enforcing [`MAX_FRAME_PAYLOAD_LEN`].
pub fn encode_message<M: Message>(message: &M) -> QuorixResult<Vec<u8>> {
    let encoded_len = message.encoded_len();
    if encoded_len > MAX_FRAME_PAYLOAD_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "protobuf message ({encoded_len} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)"
            ),
        });
    }
    let bytes = message.encode_to_vec();
    if bytes.len() > MAX_FRAME_PAYLOAD_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "protobuf message ({} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)",
                bytes.len()
            ),
        });
    }
    Ok(bytes)
}

/// Decodes a Protobuf message after enforcing [`MAX_FRAME_PAYLOAD_LEN`] on the input.
pub fn decode_message<M>(bytes: &[u8]) -> QuorixResult<M>
where
    M: Message + Default,
{
    if bytes.len() > MAX_FRAME_PAYLOAD_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "protobuf payload ({} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)",
                bytes.len()
            ),
        });
    }
    M::decode(bytes).map_err(|err| proto_error(format!("protobuf decode failed: {err}")))
}
