//! `dyn`-compatible [`QuorixNetwork`] transport boundary.

use std::sync::Arc;

use quorix_common::{BoxFuture, NodeId, QuorixResult};

use crate::node_call::{NodeCallError, NodeCallRequest, NodeCallResponse};
use crate::proto_codec::{SegmentFetchRequest, TransportSearchRequest};
use crate::rkyv_codec::{BulkWalBatch, SearchHitBlock, SegmentChunkBlock};
use crate::wire::TransportFrame;

/// Alias for a streamed search hit block.
pub type SearchStreamChunk = SearchHitBlock;

/// Channel receiver yielding streamed search result blocks.
pub type SearchStreamReceiver = tokio::sync::mpsc::Receiver<QuorixResult<SearchHitBlock>>;

/// Channel receiver yielding segment file chunks.
pub type SegmentChunkStream = tokio::sync::mpsc::Receiver<QuorixResult<SegmentChunkBlock>>;

/// Negotiated peer transport capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerCapabilities {
    /// Remote node identifier.
    pub node_id: NodeId,
    /// Remote cluster name.
    pub cluster_name: String,
    /// Remote build/version string.
    pub version: String,
    /// Advertised feature capability names.
    pub capabilities: Vec<String>,
    /// Minimum supported wire protocol version.
    pub min_wire_version: u16,
    /// Maximum supported wire protocol version.
    pub max_wire_version: u16,
    /// Minimum supported schema version.
    pub min_schema_version: u16,
    /// Maximum supported schema version.
    pub max_schema_version: u16,
    /// Negotiated wire protocol version (`min(local_max, remote_max)` within both ranges).
    pub negotiated_wire_version: u16,
    /// Remote peer's advertised feature bitmask.
    pub feature_bits: u64,
    /// Intersection of local and remote feature bitmasks (`local & remote`).
    pub negotiated_features: u64,
    /// Remote peer's binary cluster version.
    pub node_version: u32,
    /// Minimum cluster version the remote peer can participate in.
    pub min_cluster_version: u32,
    /// Maximum cluster version the remote peer can participate in.
    pub max_cluster_version: u32,
    /// Node roles advertised by the remote peer.
    pub node_roles: Vec<String>,
}

impl PeerCapabilities {
    /// Returns `true` when the peer advertises `capability`.
    #[must_use]
    pub fn supports(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|c| c == capability)
    }

    /// Returns `true` when the negotiated feature bitmask includes `feature_bit`.
    #[must_use]
    pub const fn supports_feature(&self, feature_bit: u64) -> bool {
        self.negotiated_features & feature_bit != 0
    }

    /// Returns `true` when the negotiated link uses wire version 2 or newer.
    #[must_use]
    pub const fn negotiated_wire_v2(&self) -> bool {
        self.negotiated_wire_version >= crate::negotiation::WIRE_VERSION_V2
    }
}

/// Object-safe network boundary for the three transport planes (control, ingest, streaming).
///
/// Implementations return [`BoxFuture`] so the trait remains usable as `Arc<dyn QuorixNetwork>`.
pub trait QuorixNetwork: Send + Sync {
    /// Returns the negotiated handshake capabilities for `peer`.
    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>>;

    /// Sends a control-plane [`TransportFrame`] to `peer` and awaits its response frame.
    fn send_control(
        &self,
        peer: NodeId,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>>;

    /// Sends a replicated bulk WAL batch to `peer`.
    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>>;

    /// Opens a streamed shard-search response from `peer`.
    fn open_search_stream(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>>;

    /// Opens a segment-file chunk transfer from `peer`.
    fn fetch_segment_chunks(
        &self,
        peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>>;

    /// Makes a streamed call: opaque header, request body that may be large, answer that is a
    /// stream of chunks with an explicit end marker. The call has a deadline, is cancelled on
    /// both sides when one side is dropped and carries typed errors.
    ///
    /// The default implementation refuses the call, so mocks need not implement it.
    fn node_call(
        &self,
        peer: NodeId,
        request: NodeCallRequest,
    ) -> BoxFuture<'_, Result<NodeCallResponse, NodeCallError>> {
        let _ = (peer, request);
        Box::pin(async move {
            Err(NodeCallError::new(
                503,
                "service_unavailable_exception",
                "this network does not support node calls",
                false,
            ))
        })
    }
}

/// Compile-time assertion that [`QuorixNetwork`] is dyn-compatible.
fn _assert_object_safe(_: Arc<dyn QuorixNetwork>) {}
