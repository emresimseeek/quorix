//! 3-plane QUIC and TCP+TLS fallback transport, ALPN, Protobuf, and version-pinned rkyv.

pub mod config;
pub mod fallback;
pub mod mtls;
pub mod negotiation;
pub mod network;
pub mod node_call;
mod port_socket;
pub mod proto_codec;
pub mod quic;
pub mod rkyv_codec;
pub mod sim;
pub mod sim_turmoil;
pub mod tcp;
pub mod tcp_mux;
pub mod timeout;
pub mod upgrade_barrier;
pub mod wire;

pub use config::{
    BULK_ALPN, CONTROL_ALPN, DEFAULT_CONNECT_TIMEOUT, DEFAULT_CONNECTION_RECEIVE_WINDOW_BYTES,
    DEFAULT_CONTROL_IDLE_TIMEOUT, DEFAULT_CONTROL_KEEP_ALIVE_INTERVAL, DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT, DEFAULT_DSCP_CS6, DEFAULT_MAX_BIDI_STREAMS, DEFAULT_PLANE_IDLE_TIMEOUT,
    DEFAULT_SEND_WINDOW_BYTES, DEFAULT_SOCKET_BUFFER_BYTES, DEFAULT_STREAM_RECEIVE_WINDOW_BYTES,
    MAX_SOCKET_BUFFER_BYTES, MIN_SOCKET_BUFFER_BYTES, Plane, PlaneStats, QuicConfig, QuicTlsConfig,
    SEARCH_ALPN, SEGMENT_CHUNK_BYTES, TlsPolicy, TransportStats, test_support,
};
pub use fallback::{
    AdaptiveTransport, DEFAULT_FALLBACK_PROBE_TIMEOUT, SelectedTransport, TransportMode,
};
pub use mtls::{
    AllowlistClientCertVerifier, AllowlistServerCertVerifier, HotReloadTransportCerts,
    TransportCertReport, TransportDnAllowlist, sha256_fingerprint_hex,
};
pub use negotiation::{
    ClusterUuidCell, DEFAULT_ACTIVE_CLUSTER_VERSION, DEFAULT_FEATURE_BITS, DEFAULT_NODE_VERSION,
    DEFAULT_SCHEMA_VERSION, HelloCapabilities, HelloIdentity, MAX_WIRE_VERSION, MIN_WIRE_VERSION,
    NegotiatedCapabilities, WIRE_VERSION_V1, WIRE_VERSION_V2, features, negotiate_feature_bits,
    negotiate_link, negotiate_wire_version, validate_cluster_identity, validate_cluster_version,
    version_mismatch_error,
};
pub use network::{
    PeerCapabilities, QuorixNetwork, SearchStreamChunk, SearchStreamReceiver, SegmentChunkStream,
};
pub use node_call::{
    BodyReceiver, BodySender, CALL_CHUNK_BYTES, CALL_QUEUE_CHUNKS, CallAttemptError, CallBody,
    CallCancel, CallClass, CallPeer, ChunkReceiver, MAX_CALL_FRAME_PAYLOAD, MAX_CALL_HEADER_BYTES,
    MAX_CALL_METHOD_BYTES, MAX_CALL_TIMEOUT, NODE_UNREACHABLE_TYPE, NodeCallContext, NodeCallError,
    NodeCallRequest, NodeCallResponse, ResponseSender, TrySendError, body_channel,
};
pub use proto_codec::{
    ClusterStateDeltaProto, ControlRpcRequest, ControlRpcResponse, HelloRequest, HelloResponse,
    SegmentChunkResponse, SegmentFetchRequest, TransportSearchRequest, TransportSearchResponse,
    W3cTraceProto, decode_message, encode_message,
};
pub use quic::QuicServerHandler as TransportServerHandler;
pub use quic::{
    CancellableSearchStream, EchoServerHandler, PLANE2_METADATA_HEADER_LEN, QUIC_ERR_CANCELLED,
    QUIC_ERR_TIMEOUT, QuicServerHandler, QuicTransport,
};
pub use rkyv_codec::{
    BulkWalBatch, BulkWalOp, BulkWalOpKind, RKYV_BLOCK_HEADER_LEN, RKYV_SCHEMA_VERSION,
    SearchHitBlock, SegmentChunkBlock, TransportHit, decode_rkyv_block, encode_rkyv_block,
};
pub use sim::{
    PlaneFaultProfile, SIM_INITIAL_UNIX_MS, SIM_QUIC_ERR_CANCELLED_CODE, SIM_QUIC_ERR_TIMEOUT_CODE,
    SimEvent, SimEventKind, SimEventTrace, SimNetworkHub, SimQuorixNetwork,
};
pub use sim_turmoil::{
    TURMOIL_MAX_UDP_FRAME_BYTES, TurmoilSimLink, run_turmoil_frame_exchange,
    run_turmoil_frame_responder,
};
pub use tcp::TcpTransport;
pub use tcp_mux::{
    DEFAULT_MAX_DATA_FRAME_BYTES, DEFAULT_STREAM_WINDOW_BYTES, MAX_MUX_FRAME_PAYLOAD_LEN,
    MUX_ERR_CANCELLED, MUX_ERR_REFUSED, MUX_ERR_TIMEOUT, MUX_FRAME_HEADER_LEN,
    MUX_PROTOCOL_VERSION, MuxConfig, MuxConnection, MuxFrame, MuxFrameKind, MuxStream,
    StreamControl, decode_mux_frame, default_mux_config, encode_mux_frame, parse_mux_frame,
};
pub use timeout::RequestDeadline;
pub use upgrade_barrier::{
    BlockingNode, CLUSTER_VERSION_V2, ClusterUpgradeBarrier, ClusterVersionedFeatureGate,
    INITIAL_CLUSTER_VERSION, NodeRole, RegisteredNodeVersion, UpgradeEvaluation, UpgradeMode,
    UpgradeOutcome, default_feature_bits_for_version,
};
pub use wire::{
    FLAG_CODEC_RKYV, FLAG_COMPRESSED_LZ4, FLAG_HAS_TRACE_TLV, FLAG_IS_ERROR, FLAG_IS_RESPONSE,
    KNOWN_FLAGS_MASK, MAX_FRAME_PAYLOAD_LEN, RpcOpcode, TransportFrame, W3C_TRACE_TLV_LEN,
    W3cTraceContext, WIRE_HEADER_LEN, WIRE_MAGIC_V1, WIRE_SCHEMA_VERSION, WireHeader, decode_frame,
    decode_frame_header, encode_frame,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-transport";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME, quorix_storage::CRATE_NAME];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-transport");
    }
}
