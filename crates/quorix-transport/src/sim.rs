//! Deterministic sans-I/O simulation switch and [`QuorixNetwork`] adapter.
//!
//! [`SimNetworkHub`] is a single-threaded deterministic simulated network switch shared by
//! one or more [`SimQuorixNetwork`] nodes. It drives all simulated latency, jitter, loss,
//! reordering, duplication, partitions, stalls, node crashes, and cancellation timeouts from
//! [`SimClock`] and [`SimRng`] so identical seeds produce bit-identical [`SimEventTrace`]
//! histories and 64-bit state digests.
//!
//! Every delivered frame is round-tripped through the canonical 24-byte wire header
//! ([`crate::wire`]), Protobuf control/search envelopes ([`crate::proto_codec`]), and
//! version-pinned `rkyv` data-plane blocks ([`crate::rkyv_codec`]).

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{
    BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult, SimClock, SimRng,
    clock_rng::{QuorixClock, QuorixRng},
};
use tokio::sync::mpsc;

use crate::config::{Plane, QuicConfig, SEGMENT_CHUNK_BYTES};
use crate::negotiation::{
    HelloCapabilities, HelloIdentity, negotiate_link, validate_cluster_version,
};
use crate::network::{PeerCapabilities, QuorixNetwork, SearchStreamReceiver, SegmentChunkStream};
use crate::node_call::{
    CallRead, CallWrite, MAX_CALL_FRAME_PAYLOAD, NodeCallError, NodeCallRequest, NodeCallResponse,
    NodeCallServer, run_client_call, serve_node_call,
};
use crate::proto_codec::{
    HelloRequest, SegmentFetchRequest, TransportSearchRequest, decode_message, encode_message,
};
use crate::quic::{
    CancellableSearchStream, QUIC_ERR_CANCELLED, QUIC_ERR_TIMEOUT, QuicServerHandler,
    encode_plane2_payload, error_frame, parse_plane2_payload, remote_error,
};
use crate::rkyv_codec::{
    BulkWalBatch, SearchHitBlock, SegmentChunkBlock, decode_rkyv_block, encode_rkyv_block,
};
use crate::wire::{
    FLAG_CODEC_RKYV, FLAG_IS_ERROR, FLAG_IS_RESPONSE, RpcOpcode, TransportFrame, decode_frame,
    encode_frame,
};

/// Default Unix epoch anchor for deterministic [`SimClock`] instances.
pub const SIM_INITIAL_UNIX_MS: u64 = 1_700_000_000_000;

/// Numeric `QUIC_ERR_CANCELLED` stream reset code recorded in simulation traces.
pub const SIM_QUIC_ERR_CANCELLED_CODE: u32 = QUIC_ERR_CANCELLED.into_inner() as u32;

/// Numeric `QUIC_ERR_TIMEOUT` stream reset code recorded in simulation traces.
pub const SIM_QUIC_ERR_TIMEOUT_CODE: u32 = QUIC_ERR_TIMEOUT.into_inner() as u32;

const DETAIL_NODE_DOWN: u32 = 0x0001;
const DETAIL_PARTITION: u32 = 0x0002;
const DETAIL_STALLED: u32 = 0x0003;
const DETAIL_DROP_PROB: u32 = 0x0004;
const DETAIL_DUPLICATE: u32 = 0x0005;
const DETAIL_REORDER: u32 = 0x0006;

/// Per-plane (or per-directed-link) deterministic fault profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneFaultProfile {
    /// Minimum simulated one-way latency in milliseconds.
    pub min_latency_ms: u32,
    /// Maximum simulated one-way latency in milliseconds.
    pub max_latency_ms: u32,
    /// Packet drop probability in `[0.0, 1.0]`.
    pub drop_prob: f64,
    /// Packet reorder probability in `[0.0, 1.0]`.
    pub reorder_prob: f64,
    /// Packet duplicate probability in `[0.0, 1.0]`.
    pub duplicate_prob: f64,
    /// When `true`, messages on this plane/link stall and time out deterministically.
    pub stalled: bool,
}

impl PlaneFaultProfile {
    /// Creates a lossless, zero-latency fault profile.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_latency_ms: 0,
            max_latency_ms: 0,
            drop_prob: 0.0,
            reorder_prob: 0.0,
            duplicate_prob: 0.0,
            stalled: false,
        }
    }

    /// Sets inclusive latency bounds in milliseconds.
    #[must_use]
    pub const fn with_latency(mut self, min_latency_ms: u32, max_latency_ms: u32) -> Self {
        self.min_latency_ms = min_latency_ms;
        self.max_latency_ms = max_latency_ms;
        self
    }

    /// Sets the deterministic packet drop probability.
    #[must_use]
    pub const fn with_drop_prob(mut self, drop_prob: f64) -> Self {
        self.drop_prob = drop_prob;
        self
    }

    /// Sets the deterministic packet reorder probability.
    #[must_use]
    pub const fn with_reorder_prob(mut self, reorder_prob: f64) -> Self {
        self.reorder_prob = reorder_prob;
        self
    }

    /// Sets the deterministic packet duplicate probability.
    #[must_use]
    pub const fn with_duplicate_prob(mut self, duplicate_prob: f64) -> Self {
        self.duplicate_prob = duplicate_prob;
        self
    }

    /// Sets whether this plane/link is stalled.
    #[must_use]
    pub const fn with_stall(mut self, stalled: bool) -> Self {
        self.stalled = stalled;
        self
    }

    /// Returns a copy with a hard stall enabled.
    #[must_use]
    pub const fn stalled(self) -> Self {
        self.with_stall(true)
    }

    fn normalized(self) -> Self {
        let min_latency_ms = self.min_latency_ms;
        let max_latency_ms = self.max_latency_ms.max(min_latency_ms);
        Self {
            min_latency_ms,
            max_latency_ms,
            drop_prob: normalize_prob(self.drop_prob),
            reorder_prob: normalize_prob(self.reorder_prob),
            duplicate_prob: normalize_prob(self.duplicate_prob),
            stalled: self.stalled,
        }
    }
}

impl Default for PlaneFaultProfile {
    fn default() -> Self {
        Self::new()
    }
}

fn normalize_prob(prob: f64) -> f64 {
    if prob.is_finite() {
        prob.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic simulation event category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimEventKind {
    /// A frame was handed to the simulated switch.
    Send,
    /// A frame was delivered to its destination.
    Deliver,
    /// A frame was dropped by node-down, partition, or probabilistic loss.
    Drop,
    /// A directed partition blocked a frame.
    PartitionBlock,
    /// A plane/link stall timed out a frame.
    Stall,
    /// A frame was probabilistically duplicated (recorded as an extra trace observation).
    Duplicate,
    /// A frame was probabilistically reordered (recorded and delayed).
    Reorder,
    /// A Plane 1 search stream was opened.
    StreamOpen,
    /// A Plane 1 search stream was cancelled (`RESET_STREAM` / `STOP_SENDING`).
    StreamCancel,
    /// A Plane 1 search stream expired its deterministic timeout budget.
    StreamTimeout,
    /// A node crashed and its active streams were aborted.
    Crash,
    /// A crashed node was restarted with a fresh handler.
    Restart,
}

impl SimEventKind {
    /// Stable lowercase event name used by the deterministic trace digest.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Send => "send",
            Self::Deliver => "deliver",
            Self::Drop => "drop",
            Self::PartitionBlock => "partition_block",
            Self::Stall => "stall",
            Self::Duplicate => "duplicate",
            Self::Reorder => "reorder",
            Self::StreamOpen => "stream_open",
            Self::StreamCancel => "stream_cancel",
            Self::StreamTimeout => "stream_timeout",
            Self::Crash => "crash",
            Self::Restart => "restart",
        }
    }
}

impl PartialEq<&str> for SimEventKind {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<str> for SimEventKind {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

/// Single deterministic event trace record.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SimEvent {
    /// Deterministic simulated monotonic time in milliseconds.
    pub sim_time_ms: u64,
    /// Monotonic event sequence number within the trace.
    pub seq: u64,
    /// Originating node identifier.
    pub from: NodeId,
    /// Destination node identifier.
    pub to: NodeId,
    /// Transport plane involved in this event.
    pub plane: Plane,
    /// Event category.
    pub kind: SimEventKind,
    /// Deterministic detail code (opcode, error code, or fault reason).
    pub detail_code: u32,
}

/// Ordered deterministic trace of [`SimEvent`] records with a stable 64-bit digest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SimEventTrace {
    events: Vec<SimEvent>,
}

impl SimEventTrace {
    /// Creates an empty trace.
    #[must_use]
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Returns the recorded events in sequence order.
    #[must_use]
    pub fn events(&self) -> &[SimEvent] {
        &self.events
    }

    /// Consumes the trace and returns its events.
    #[must_use]
    pub fn into_events(self) -> Vec<SimEvent> {
        self.events
    }

    /// Returns the number of recorded events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` when no events were recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Returns a 100% reproducible 64-bit FNV-1a digest of the full ordered trace.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut hasher = 0xcbf2_9ce4_8422_2325u64;
        hash_u64(&mut hasher, self.events.len() as u64);
        for event in &self.events {
            hash_u64(&mut hasher, event.sim_time_ms);
            hash_u64(&mut hasher, event.seq);
            hash_bytes(&mut hasher, event.from.as_str().as_bytes());
            hash_bytes(&mut hasher, b"->");
            hash_bytes(&mut hasher, event.to.as_str().as_bytes());
            hash_u64(&mut hasher, event.plane as u64);
            hash_bytes(&mut hasher, event.kind.as_str().as_bytes());
            hash_u64(&mut hasher, u64::from(event.detail_code));
        }
        hasher
    }

    fn push(
        &mut self,
        sim_time_ms: u64,
        from: &NodeId,
        to: &NodeId,
        plane: Plane,
        kind: SimEventKind,
        detail_code: u32,
    ) {
        let seq = self.events.len() as u64;
        self.events.push(SimEvent {
            sim_time_ms,
            seq,
            from: from.clone(),
            to: to.clone(),
            plane,
            kind,
            detail_code,
        });
    }
}

impl std::ops::Deref for SimEventTrace {
    type Target = [SimEvent];

    fn deref(&self) -> &Self::Target {
        &self.events
    }
}

fn hash_bytes(hasher: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hasher ^= u64::from(byte);
        *hasher = hasher.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_u64(hasher: &mut u64, value: u64) {
    hash_bytes(hasher, &value.to_le_bytes());
}

struct NodeState {
    config: QuicConfig,
    identity: HelloIdentity,
    handler: Arc<dyn QuicServerHandler>,
    peer_addr: SocketAddr,
    crashed: bool,
    mapping_version: Arc<AtomicU64>,
}

struct OpenStreamState {
    from: NodeId,
    to: NodeId,
    remote_cancel: CancellationToken,
    abort: CancellationToken,
}

#[derive(Clone, Copy)]
enum StreamEndReason {
    Cancelled,
    TimedOut,
}

struct SimHubState {
    seed: u64,
    clock: Arc<SimClock>,
    rng: SimRng,
    nodes: HashMap<NodeId, NodeState>,
    next_node_index: usize,
    partitions: HashSet<(NodeId, NodeId)>,
    plane_faults: [PlaneFaultProfile; 3],
    link_faults: HashMap<(NodeId, NodeId, Plane), PlaneFaultProfile>,
    trace: SimEventTrace,
    next_stream_id: u64,
    open_streams: HashMap<u64, OpenStreamState>,
}

impl SimHubState {
    fn record(
        &mut self,
        from: &NodeId,
        to: &NodeId,
        plane: Plane,
        kind: SimEventKind,
        detail_code: u32,
    ) {
        let sim_time_ms = self.clock.monotonic_nanos() / 1_000_000;
        self.trace
            .push(sim_time_ms, from, to, plane, kind, detail_code);
    }

    fn advance_ms(&mut self, delta_ms: u32) {
        if delta_ms > 0 {
            self.clock.advance_ms(u64::from(delta_ms));
        }
    }

    fn node_is_up(&self, node_id: &NodeId) -> bool {
        self.nodes.get(node_id).is_some_and(|node| !node.crashed)
    }

    fn resolve_profile(&self, from: &NodeId, to: &NodeId, plane: Plane) -> PlaneFaultProfile {
        self.link_faults
            .get(&(from.clone(), to.clone(), plane))
            .copied()
            .unwrap_or(self.plane_faults[plane as usize])
            .normalized()
    }

    fn roll(&mut self, prob: f64) -> bool {
        let prob = normalize_prob(prob);
        if prob <= 0.0 {
            return false;
        }
        if prob >= 1.0 {
            return true;
        }
        let threshold = (prob * 1_000_000.0).round() as u64;
        self.rng.gen_range_u64(1_000_000) < threshold
    }

    fn sample_latency(&mut self, profile: PlaneFaultProfile) -> u32 {
        let min = profile.min_latency_ms;
        let max = profile.max_latency_ms.max(min);
        if max == min {
            return min;
        }
        let span = u64::from(max - min) + 1;
        let jitter = self.rng.gen_range_u64(span) as u32;
        min + jitter
    }

    fn route_frame(
        &mut self,
        plane: Plane,
        from: &NodeId,
        to: &NodeId,
        frame: &TransportFrame,
        is_response: bool,
    ) -> QuorixResult<TransportFrame> {
        let wire = encode_frame(frame)?;
        let opcode_code = u32::from(frame.header.opcode.as_u16());
        self.record(from, to, plane, SimEventKind::Send, opcode_code);

        if !self.node_is_up(from) || !self.node_is_up(to) {
            self.record(from, to, plane, SimEventKind::Drop, DETAIL_NODE_DOWN);
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "simulated node down on {} -> {} ({})",
                    from,
                    to,
                    plane.as_str()
                ),
            });
        }

        // Directed partitions gate new request traffic `from -> to`, while response
        // frames are allowed to traverse back so an RPC initiated in the allowed
        // direction (`to -> from`) can complete cleanly.
        if !is_response && self.partitions.contains(&(from.clone(), to.clone())) {
            self.record(
                from,
                to,
                plane,
                SimEventKind::PartitionBlock,
                DETAIL_PARTITION,
            );
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("simulated directed partition {} -> {}", from, to),
            });
        }

        let profile = self.resolve_profile(from, to, plane);
        if profile.stalled {
            self.advance_ms(profile.max_latency_ms);
            self.record(from, to, plane, SimEventKind::Stall, DETAIL_STALLED);
            return Err(QuorixError::Timeout {
                reason: format!(
                    "simulated {} stall on directed link {} -> {}",
                    plane.as_str(),
                    from,
                    to
                ),
            });
        }

        if self.roll(profile.drop_prob) {
            self.record(from, to, plane, SimEventKind::Drop, DETAIL_DROP_PROB);
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "simulated probabilistic drop on {} -> {} ({})",
                    from,
                    to,
                    plane.as_str()
                ),
            });
        }

        let duplicate = self.roll(profile.duplicate_prob);
        if duplicate {
            self.record(from, to, plane, SimEventKind::Duplicate, DETAIL_DUPLICATE);
        }

        let mut reorder_extra_ms = 0u32;
        if self.roll(profile.reorder_prob) {
            self.record(from, to, plane, SimEventKind::Reorder, DETAIL_REORDER);
            reorder_extra_ms = profile.min_latency_ms.max(1);
        }

        let latency_ms = self
            .sample_latency(profile)
            .saturating_add(reorder_extra_ms);
        self.advance_ms(latency_ms);
        self.record(from, to, plane, SimEventKind::Deliver, opcode_code);
        if duplicate {
            self.advance_ms(profile.min_latency_ms);
            self.record(from, to, plane, SimEventKind::Deliver, opcode_code);
        }

        decode_frame(&wire)
    }

    fn register_stream(
        &mut self,
        from: &NodeId,
        to: &NodeId,
    ) -> (u64, CancellationToken, CancellationToken) {
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.saturating_add(1);
        let remote_cancel = CancellationToken::new();
        let abort = CancellationToken::new();
        self.open_streams.insert(
            stream_id,
            OpenStreamState {
                from: from.clone(),
                to: to.clone(),
                remote_cancel: remote_cancel.clone(),
                abort: abort.clone(),
            },
        );
        (stream_id, remote_cancel, abort)
    }

    fn finish_stream(&mut self, stream_id: u64) {
        self.open_streams.remove(&stream_id);
    }

    fn cancel_stream(&mut self, stream_id: u64, reason: StreamEndReason) -> bool {
        let Some(stream) = self.open_streams.remove(&stream_id) else {
            return false;
        };
        stream.remote_cancel.cancel();
        stream.abort.cancel();
        let (kind, detail_code) = match reason {
            StreamEndReason::Cancelled => (SimEventKind::StreamCancel, SIM_QUIC_ERR_CANCELLED_CODE),
            StreamEndReason::TimedOut => (SimEventKind::StreamTimeout, SIM_QUIC_ERR_TIMEOUT_CODE),
        };
        self.record(&stream.from, &stream.to, Plane::Search, kind, detail_code);
        true
    }
}

/// Deterministic simulated network switch shared by [`SimQuorixNetwork`] nodes.
#[derive(Clone)]
pub struct SimNetworkHub {
    inner: Arc<Mutex<SimHubState>>,
}

impl std::fmt::Debug for SimNetworkHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock();
        f.debug_struct("SimNetworkHub")
            .field("seed", &state.seed)
            .field("nodes", &state.nodes.len())
            .field("events", &state.trace.len())
            .finish_non_exhaustive()
    }
}

impl SimNetworkHub {
    /// Creates a deterministic hub seeded with `seed` and a fresh [`SimClock`].
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_clock(seed, Arc::new(SimClock::new(SIM_INITIAL_UNIX_MS)))
    }

    /// Creates a deterministic hub backed by an explicit [`SimClock`].
    #[must_use]
    pub fn with_clock(seed: u64, clock: Arc<SimClock>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimHubState {
                seed,
                clock,
                rng: SimRng::from_seed(seed),
                nodes: HashMap::new(),
                next_node_index: 0,
                partitions: HashSet::new(),
                plane_faults: [PlaneFaultProfile::new(); 3],
                link_faults: HashMap::new(),
                trace: SimEventTrace::new(),
                next_stream_id: 0,
                open_streams: HashMap::new(),
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SimHubState> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Returns the deterministic seed for this hub.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.lock().seed
    }

    /// Returns the shared deterministic simulation clock.
    #[must_use]
    pub fn clock(&self) -> Arc<SimClock> {
        Arc::clone(&self.lock().clock)
    }

    /// Returns the current simulated monotonic time in milliseconds.
    #[must_use]
    pub fn sim_time_ms(&self) -> u64 {
        self.lock().clock.monotonic_nanos() / 1_000_000
    }

    /// Advances the deterministic simulation clock by `delta_ms` milliseconds.
    ///
    /// Useful for deterministically expiring search stream timeout budgets.
    pub fn advance_time_ms(&self, delta_ms: u64) {
        self.lock().clock.advance_ms(delta_ms);
    }

    /// Registers a node with default [`QuicConfig`] parameters and returns its network handle.
    #[must_use]
    pub fn register_node(
        &self,
        node_id: NodeId,
        handler: Arc<dyn QuicServerHandler>,
    ) -> SimQuorixNetwork {
        self.register_node_with_config(QuicConfig::new(node_id), handler)
    }

    /// Registers a node with an explicit [`QuicConfig`] and returns its network handle.
    #[must_use]
    pub fn register_node_with_config(
        &self,
        config: QuicConfig,
        handler: Arc<dyn QuicServerHandler>,
    ) -> SimQuorixNetwork {
        let identity = HelloIdentity::from_config(&config);
        let mapping_version = Arc::new(AtomicU64::new(config.mapping_version));
        let node_id = config.node_id.clone();
        {
            let mut state = self.lock();
            let index = state.next_node_index;
            state.next_node_index = state.next_node_index.saturating_add(1);
            let port = 9300u16.saturating_add((index % 60_000) as u16);
            let peer_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
            state.nodes.insert(
                node_id.clone(),
                NodeState {
                    config: config.clone(),
                    identity: identity.clone(),
                    handler,
                    peer_addr,
                    crashed: false,
                    mapping_version: Arc::clone(&mapping_version),
                },
            );
        }
        SimQuorixNetwork {
            node_id,
            config,
            identity,
            hub: self.clone(),
            mapping_version,
        }
    }

    /// Returns a network handle for an already-registered `node_id`, if present.
    #[must_use]
    pub fn node(&self, node_id: &NodeId) -> Option<SimQuorixNetwork> {
        let state = self.lock();
        let node = state.nodes.get(node_id)?;
        Some(SimQuorixNetwork {
            node_id: node_id.clone(),
            config: node.config.clone(),
            identity: node.identity.clone(),
            hub: self.clone(),
            mapping_version: Arc::clone(&node.mapping_version),
        })
    }

    /// Blocks messages from `from` to `to` while leaving `to -> from` intact.
    pub fn partition(&self, from: &NodeId, to: &NodeId) {
        self.lock().partitions.insert((from.clone(), to.clone()));
    }

    /// Repairs a previously installed directed partition `from -> to`.
    pub fn heal(&self, from: &NodeId, to: &NodeId) {
        self.lock().partitions.remove(&(from.clone(), to.clone()));
    }

    /// Removes all directed partitions.
    pub fn heal_all(&self) {
        self.lock().partitions.clear();
    }

    /// Returns `true` when `from -> to` is currently partitioned.
    #[must_use]
    pub fn is_partitioned(&self, from: &NodeId, to: &NodeId) -> bool {
        self.lock().partitions.contains(&(from.clone(), to.clone()))
    }

    /// Sets the default [`PlaneFaultProfile`] for every link on `plane`.
    pub fn set_plane_fault(&self, plane: Plane, profile: PlaneFaultProfile) {
        self.lock().plane_faults[plane as usize] = profile.normalized();
    }

    /// Returns the default [`PlaneFaultProfile`] for `plane`.
    #[must_use]
    pub fn plane_fault(&self, plane: Plane) -> PlaneFaultProfile {
        self.lock().plane_faults[plane as usize]
    }

    /// Sets a directed per-link, per-plane override profile for `from -> to` on `plane`.
    pub fn set_link_fault(
        &self,
        from: &NodeId,
        to: &NodeId,
        plane: Plane,
        profile: PlaneFaultProfile,
    ) {
        self.lock()
            .link_faults
            .insert((from.clone(), to.clone(), plane), profile.normalized());
    }

    /// Removes a directed per-link override on `plane`.
    pub fn clear_link_fault(&self, from: &NodeId, to: &NodeId, plane: Plane) {
        self.lock()
            .link_faults
            .remove(&(from.clone(), to.clone(), plane));
    }

    /// Resolves the effective fault profile for `from -> to` on `plane`.
    #[must_use]
    pub fn link_fault(&self, from: &NodeId, to: &NodeId, plane: Plane) -> PlaneFaultProfile {
        self.lock().resolve_profile(from, to, plane)
    }

    /// Immediately crashes `node_id`, cancels its active streams, and rejects its RPCs.
    pub fn crash_node(&self, node_id: &NodeId) {
        let mut state = self.lock();
        let Some(node) = state.nodes.get_mut(node_id) else {
            return;
        };
        if node.crashed {
            return;
        }
        node.crashed = true;
        let stream_ids: Vec<u64> = state
            .open_streams
            .iter()
            .filter_map(|(id, stream)| {
                (stream.from == *node_id || stream.to == *node_id).then_some(*id)
            })
            .collect();
        for stream_id in stream_ids {
            let _ = state.cancel_stream(stream_id, StreamEndReason::Cancelled);
        }
        state.record(node_id, node_id, Plane::Control, SimEventKind::Crash, 0);
    }

    /// Restarts a crashed node with `handler`, preserving its configuration and mapping version.
    pub fn restart_node(
        &self,
        node_id: &NodeId,
        handler: Arc<dyn QuicServerHandler>,
    ) -> QuorixResult<()> {
        let mut state = self.lock();
        let node = state
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("cannot restart unregistered simulation node {node_id}"),
            })?;
        node.crashed = false;
        node.handler = handler;
        state.record(node_id, node_id, Plane::Control, SimEventKind::Restart, 0);
        Ok(())
    }

    /// Returns `true` when `node_id` is registered and not crashed.
    #[must_use]
    pub fn is_node_up(&self, node_id: &NodeId) -> bool {
        self.lock().node_is_up(node_id)
    }

    /// Returns a snapshot of the deterministic event trace.
    #[must_use]
    pub fn trace(&self) -> SimEventTrace {
        self.lock().trace.clone()
    }

    /// Returns a snapshot of the events recorded so far.
    #[must_use]
    pub fn events(&self) -> Vec<SimEvent> {
        self.lock().trace.events().to_vec()
    }

    /// Computes the deterministic 64-bit digest of the current trace.
    #[must_use]
    pub fn digest(&self) -> u64 {
        self.lock().trace.digest()
    }

    /// Returns the number of currently open simulated Plane 1 search streams.
    #[must_use]
    pub fn active_stream_count(&self) -> usize {
        self.lock().open_streams.len()
    }

    fn route_frame(
        &self,
        plane: Plane,
        from: &NodeId,
        to: &NodeId,
        frame: &TransportFrame,
        is_response: bool,
    ) -> QuorixResult<TransportFrame> {
        self.lock().route_frame(plane, from, to, frame, is_response)
    }

    fn handler_and_addr(
        &self,
        node_id: &NodeId,
    ) -> QuorixResult<(Arc<dyn QuicServerHandler>, SocketAddr)> {
        let state = self.lock();
        let node = state
            .nodes
            .get(node_id)
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no simulated node registered as {node_id}"),
            })?;
        if node.crashed {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("simulated node {node_id} is crashed"),
            });
        }
        Ok((Arc::clone(&node.handler), node.peer_addr))
    }

    fn call_server(&self, node_id: &NodeId) -> QuorixResult<(Arc<NodeCallServer>, SocketAddr)> {
        let state = self.lock();
        let node = state
            .nodes
            .get(node_id)
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no simulated node registered as {node_id}"),
            })?;
        if node.crashed {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("simulated node {node_id} is crashed"),
            });
        }
        let server = NodeCallServer::new(
            Arc::clone(&node.handler),
            node.identity.clone(),
            false,
            node.config.max_control_calls_per_peer,
            node.config.max_bulk_calls_per_peer,
        );
        Ok((server, node.peer_addr))
    }

    fn mapping_version_of(&self, node_id: &NodeId) -> QuorixResult<u64> {
        let state = self.lock();
        let node = state
            .nodes
            .get(node_id)
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no simulated node registered as {node_id}"),
            })?;
        if node.crashed {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("simulated node {node_id} is crashed"),
            });
        }
        Ok(node.mapping_version.load(Ordering::Acquire))
    }

    fn remote_hello_response(
        &self,
        node_id: &NodeId,
        request: &TransportFrame,
    ) -> QuorixResult<TransportFrame> {
        let state = self.lock();
        let node = state
            .nodes
            .get(node_id)
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no simulated node registered as {node_id}"),
            })?;
        if node.crashed {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("simulated node {node_id} is crashed"),
            });
        }
        let hello: HelloRequest = decode_message(&request.payload)?;
        let remote = HelloCapabilities::from_request(&hello)?;
        let local = node.identity.to_capabilities();
        let active_cluster_version = node.identity.active_cluster_version();
        let _negotiated = negotiate_link(&local, &remote, active_cluster_version)?;
        let response = local.to_response()?;
        let payload = encode_message(&response)?;
        let mut frame = TransportFrame::new(RpcOpcode::Hello, payload);
        frame.header.set_flag(FLAG_IS_RESPONSE);
        Ok(frame)
    }

    fn register_stream(
        &self,
        from: &NodeId,
        to: &NodeId,
        detail_code: u32,
    ) -> (u64, CancellationToken, CancellationToken) {
        let mut state = self.lock();
        let (stream_id, remote_cancel, abort) = state.register_stream(from, to);
        state.record(
            from,
            to,
            Plane::Search,
            SimEventKind::StreamOpen,
            detail_code,
        );
        (stream_id, remote_cancel, abort)
    }

    fn finish_stream(&self, stream_id: u64) {
        self.lock().finish_stream(stream_id);
    }

    fn cancel_stream(&self, stream_id: u64, reason: StreamEndReason) -> bool {
        self.lock().cancel_stream(stream_id, reason)
    }
}

impl Default for SimNetworkHub {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Deterministic per-node [`QuorixNetwork`] implementation backed by [`SimNetworkHub`].
#[derive(Clone)]
pub struct SimQuorixNetwork {
    node_id: NodeId,
    config: QuicConfig,
    identity: HelloIdentity,
    hub: SimNetworkHub,
    mapping_version: Arc<AtomicU64>,
}

impl std::fmt::Debug for SimQuorixNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimQuorixNetwork")
            .field("node_id", &self.node_id)
            .field("mapping_version", &self.mapping_version())
            .finish_non_exhaustive()
    }
}

impl SimQuorixNetwork {
    /// Returns this node's identifier.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        &self.node_id
    }

    /// Returns the shared simulation hub.
    #[must_use]
    pub fn hub(&self) -> &SimNetworkHub {
        &self.hub
    }

    /// Returns this node's transport configuration.
    #[must_use]
    pub fn config(&self) -> &QuicConfig {
        &self.config
    }

    /// Returns the current Plane 2 mapping version metadata value.
    #[must_use]
    pub fn mapping_version(&self) -> u64 {
        self.mapping_version.load(Ordering::Acquire)
    }

    /// Updates the Plane 2 mapping version metadata value.
    pub fn set_mapping_version(&self, mapping_version: u64) {
        self.mapping_version
            .store(mapping_version, Ordering::Release);
    }

    /// Returns a snapshot of the deterministic event trace.
    #[must_use]
    pub fn trace(&self) -> SimEventTrace {
        self.hub.trace()
    }

    /// Returns the deterministic 64-bit digest of the current trace.
    #[must_use]
    pub fn digest(&self) -> u64 {
        self.hub.digest()
    }

    /// Opens a cancellable Plane 1 streamed search response from `peer`.
    ///
    /// Honours the local [`CancellationToken`], handle drops, and the deterministic
    /// `remaining_timeout_ms` budget anchored to [`SimClock`], transmitting
    /// `QUIC_ERR_CANCELLED` / `QUIC_ERR_TIMEOUT` resets without affecting sibling streams.
    pub async fn open_search_stream_with_cancel(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> QuorixResult<CancellableSearchStream> {
        self.open_search_stream_inner(peer, req, cancel, remaining_timeout_ms)
            .await
    }

    async fn open_search_stream_inner(
        &self,
        peer: NodeId,
        mut req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> QuorixResult<CancellableSearchStream> {
        if cancel.is_cancelled() {
            return Err(QuorixError::TaskCancelled {
                reason: "search stream cancelled before request dispatch".to_owned(),
            });
        }
        if remaining_timeout_ms == 0 {
            return Err(QuorixError::Timeout {
                reason: "search request timeout budget is zero".to_owned(),
            });
        }
        req.remaining_timeout_ms = remaining_timeout_ms;
        let deadline_mono_nanos = self
            .hub
            .clock()
            .monotonic_nanos()
            .saturating_add(u64::from(remaining_timeout_ms).saturating_mul(1_000_000));
        let payload = encode_message(&req)?;
        let request_frame = TransportFrame::new(RpcOpcode::SearchStream, payload)
            .with_timeout_ms(remaining_timeout_ms);
        let delivered_request =
            self.hub
                .route_frame(Plane::Search, &self.node_id, &peer, &request_frame, false)?;
        let (stream_id, remote_cancel, abort_cancel) =
            self.hub.register_stream(&self.node_id, &peer, req.shard_id);
        let (handler, peer_addr) = match self.hub.handler_and_addr(&peer) {
            Ok(parts) => parts,
            Err(err) => {
                let _ = self
                    .hub
                    .cancel_stream(stream_id, StreamEndReason::Cancelled);
                return Err(err);
            }
        };
        let decoded_req: TransportSearchRequest = decode_message(&delivered_request.payload)?;

        let (tx, rx) = mpsc::channel::<QuorixResult<SearchHitBlock>>(16);
        let (remote_tx, mut remote_rx) = mpsc::channel::<RemoteSearchMessage>(16);
        let drop_cancel = CancellationToken::new();
        let monitor_drop = drop_cancel.clone();
        let monitor_cancel = cancel;

        let hub_remote = self.hub.clone();
        let local_id = self.node_id.clone();
        let peer_id = peer.clone();
        tokio::spawn(async move {
            let result = handler
                .handle_search_stream_cancellable(
                    peer_addr,
                    decoded_req,
                    remote_cancel.clone(),
                    remaining_timeout_ms,
                )
                .await;
            match result {
                Ok(blocks) => {
                    for block in blocks {
                        if remote_cancel.is_cancelled() {
                            break;
                        }
                        let encoded = match encode_rkyv_block(&block) {
                            Ok(encoded) => encoded,
                            Err(err) => {
                                let _ = remote_tx.send(RemoteSearchMessage::Block(Err(err))).await;
                                break;
                            }
                        };
                        let mut frame = TransportFrame::new(RpcOpcode::SearchStream, encoded)
                            .with_timeout_ms(remaining_timeout_ms);
                        frame.header.set_flag(FLAG_CODEC_RKYV);
                        let delivered = match hub_remote.route_frame(
                            Plane::Search,
                            &peer_id,
                            &local_id,
                            &frame,
                            true,
                        ) {
                            Ok(delivered) => delivered,
                            Err(err) => {
                                let _ = remote_tx.send(RemoteSearchMessage::Block(Err(err))).await;
                                break;
                            }
                        };
                        let decoded = if delivered.header.has_flag(FLAG_CODEC_RKYV) {
                            decode_rkyv_block::<SearchHitBlock>(&delivered.payload)
                        } else {
                            Err(QuorixError::Parsing {
                                reason: "search response frame missing FLAG_CODEC_RKYV".to_owned(),
                                line: None,
                                col: None,
                                caused_by: None,
                            })
                        };
                        match decoded {
                            Ok(block) => {
                                if remote_tx
                                    .send(RemoteSearchMessage::Block(Ok(block)))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = remote_tx.send(RemoteSearchMessage::Block(Err(err))).await;
                                break;
                            }
                        }
                    }
                    let _ = remote_tx.send(RemoteSearchMessage::Done).await;
                }
                Err(err) => {
                    if !remote_cancel.is_cancelled() {
                        let frame = error_frame(&err);
                        let error = match hub_remote.route_frame(
                            Plane::Search,
                            &peer_id,
                            &local_id,
                            &frame,
                            true,
                        ) {
                            Ok(delivered) => remote_error(&delivered),
                            Err(route_err) => route_err,
                        };
                        let _ = remote_tx.send(RemoteSearchMessage::Block(Err(error))).await;
                    }
                    let _ = remote_tx.send(RemoteSearchMessage::Done).await;
                }
            }
        });

        let clock = self.hub.clock();
        let hub_monitor = self.hub.clone();
        tokio::spawn(async move {
            let tx = tx;
            loop {
                let event = tokio::select! {
                    biased;
                    signal = wait_for_stream_signal(
                        &monitor_cancel,
                        &monitor_drop,
                        &abort_cancel,
                        &clock,
                        deadline_mono_nanos,
                    ) => MonitorEvent::Signal(signal),
                    () = tx.closed() => MonitorEvent::ReceiverClosed,
                    message = remote_rx.recv() => MonitorEvent::Remote(message),
                };
                match event {
                    MonitorEvent::Signal(StreamSignal::Cancelled)
                    | MonitorEvent::ReceiverClosed => {
                        let _ = hub_monitor.cancel_stream(stream_id, StreamEndReason::Cancelled);
                        break;
                    }
                    MonitorEvent::Signal(StreamSignal::TimedOut) => {
                        let _ = hub_monitor.cancel_stream(stream_id, StreamEndReason::TimedOut);
                        break;
                    }
                    MonitorEvent::Remote(Some(RemoteSearchMessage::Block(result))) => {
                        if tx.send(result).await.is_err() {
                            let _ =
                                hub_monitor.cancel_stream(stream_id, StreamEndReason::Cancelled);
                            break;
                        }
                    }
                    MonitorEvent::Remote(Some(RemoteSearchMessage::Done))
                    | MonitorEvent::Remote(None) => {
                        hub_monitor.finish_stream(stream_id);
                        break;
                    }
                }
            }
        });

        Ok(CancellableSearchStream::from_parts(rx, drop_cancel))
    }

    fn run_search_handshake(&self, peer: &NodeId) -> QuorixResult<PeerCapabilities> {
        let local = self.identity.to_capabilities();
        let hello = local.to_request()?;
        let frame = TransportFrame::new(RpcOpcode::Hello, encode_message(&hello)?);
        let request = self
            .hub
            .route_frame(Plane::Control, &self.node_id, peer, &frame, false)?;
        let response_raw = self.hub.remote_hello_response(peer, &request)?;
        let response =
            self.hub
                .route_frame(Plane::Control, peer, &self.node_id, &response_raw, true)?;
        if response.header.opcode != RpcOpcode::Hello {
            return Err(QuorixError::Parsing {
                reason: format!(
                    "unexpected handshake response opcode {:?}",
                    response.header.opcode
                ),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        let hello_resp = decode_message(&response.payload)?;
        let remote = HelloCapabilities::from_response(&hello_resp)?;
        let active_cluster_version = self.identity.active_cluster_version();
        let negotiated = negotiate_link(&local, &remote, active_cluster_version)?;
        validate_cluster_version(
            Some(&remote.node_id),
            self.config.node_version,
            remote.node_version,
            active_cluster_version,
        )?;
        Ok(PeerCapabilities {
            node_id: remote.node_id,
            cluster_name: remote.cluster_name,
            version: remote.version,
            capabilities: remote.capabilities,
            min_wire_version: remote.min_wire_ver,
            max_wire_version: remote.max_wire_ver,
            min_schema_version: remote.min_schema_version,
            max_schema_version: remote.max_schema_version,
            negotiated_wire_version: negotiated.wire_version,
            feature_bits: remote.feature_bits,
            negotiated_features: negotiated.feature_bits,
            node_version: remote.node_version,
            min_cluster_version: remote.min_cluster_version,
            max_cluster_version: remote.max_cluster_version,
            node_roles: remote.node_roles,
        })
    }
}

enum RemoteSearchMessage {
    Block(QuorixResult<SearchHitBlock>),
    Done,
}

enum MonitorEvent {
    Signal(StreamSignal),
    ReceiverClosed,
    Remote(Option<RemoteSearchMessage>),
}

enum StreamSignal {
    Cancelled,
    TimedOut,
}

async fn wait_for_stream_signal(
    cancel: &CancellationToken,
    drop_cancel: &CancellationToken,
    abort: &CancellationToken,
    clock: &SimClock,
    deadline_mono_nanos: u64,
) -> StreamSignal {
    loop {
        if cancel.is_cancelled() || drop_cancel.is_cancelled() || abort.is_cancelled() {
            return StreamSignal::Cancelled;
        }
        if clock.monotonic_nanos() >= deadline_mono_nanos {
            return StreamSignal::TimedOut;
        }
        tokio::task::yield_now().await;
    }
}

fn sim_protocol_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

impl QuorixNetwork for SimQuorixNetwork {
    fn node_call(
        &self,
        peer: NodeId,
        request: NodeCallRequest,
    ) -> BoxFuture<'_, Result<NodeCallResponse, NodeCallError>> {
        Box::pin(async move {
            let deadline = request.validate()?;
            let plane = request.class.plane();
            // The opening of the call passes the fault model like any other frame.
            let marker = TransportFrame::new(RpcOpcode::NodeCall, Vec::new());
            self.hub
                .route_frame(plane, &self.node_id, &peer, &marker, false)
                .map_err(|err| {
                    NodeCallError::unreachable(NodeCallError::from_quorix(&err, false).reason)
                })?;
            let (server, peer_addr) = self.hub.call_server(&peer).map_err(|err| {
                NodeCallError::unreachable(NodeCallError::from_quorix(&err, false).reason)
            })?;
            let (client_io, server_io) = tokio::io::duplex(256 * 1024);
            let (client_read, client_write) = tokio::io::split(client_io);
            let (server_read, server_write) = tokio::io::split(server_io);
            tokio::spawn(async move {
                let mut read = CallRead::Mem(server_read);
                if let Ok(Some(head)) = read.read_frame(MAX_CALL_FRAME_PAYLOAD).await {
                    serve_node_call(
                        server,
                        plane,
                        head,
                        read,
                        CallWrite::Mem(server_write),
                        peer_addr,
                    )
                    .await;
                }
            });
            run_client_call(
                CallRead::Mem(client_read),
                CallWrite::Mem(client_write),
                &self.identity,
                &peer,
                request,
                deadline,
                Box::new(()),
            )
            .await
        })
    }

    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move { self.run_search_handshake(&peer) })
    }

    fn send_control(
        &self,
        peer: NodeId,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let request =
                self.hub
                    .route_frame(Plane::Control, &self.node_id, &peer, &frame, false)?;
            let response = if request.header.opcode == RpcOpcode::Hello {
                self.hub.remote_hello_response(&peer, &request)?
            } else if matches!(
                request.header.opcode,
                RpcOpcode::Ping
                    | RpcOpcode::Pong
                    | RpcOpcode::Upgrade
                    | RpcOpcode::Control
                    | RpcOpcode::Raft
                    | RpcOpcode::Cancel
            ) {
                let (handler, peer_addr) = self.hub.handler_and_addr(&peer)?;
                match handler.handle_control(peer_addr, request).await {
                    Ok(frame) => frame,
                    Err(err) => error_frame(&err),
                }
            } else {
                error_frame(&QuorixError::IllegalArgument {
                    reason: format!(
                        "opcode {:?} is not permitted on Plane 0 control connections",
                        request.header.opcode
                    ),
                })
            };
            let delivered =
                self.hub
                    .route_frame(Plane::Control, &peer, &self.node_id, &response, true)?;
            if delivered.header.has_flag(FLAG_IS_ERROR) {
                return Err(remote_error(&delivered));
            }
            Ok(delivered)
        })
    }

    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let mapping_version = self.mapping_version();
            let encoded = encode_rkyv_block(&batch)?;
            let payload = encode_plane2_payload(mapping_version, &encoded);
            let mut frame = TransportFrame::new(RpcOpcode::BulkWal, payload);
            frame.header.set_flag(FLAG_CODEC_RKYV);
            let delivered_request =
                self.hub
                    .route_frame(Plane::Bulk, &self.node_id, &peer, &frame, false)?;
            let (handler, peer_addr) = self.hub.handler_and_addr(&peer)?;
            let (remote_mapping_version, body) = parse_plane2_payload(&delivered_request.payload)?;
            let decoded_batch: BulkWalBatch = decode_rkyv_block(body)?;
            let response = match handler
                .handle_bulk_wal(peer_addr, remote_mapping_version, decoded_batch)
                .await
            {
                Ok(frame) => frame,
                Err(err) => error_frame(&err),
            };
            let delivered =
                self.hub
                    .route_frame(Plane::Bulk, &peer, &self.node_id, &response, true)?;
            if delivered.header.has_flag(FLAG_IS_ERROR) {
                return Err(remote_error(&delivered));
            }
            Ok(delivered)
        })
    }

    fn open_search_stream(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            let remaining_timeout_ms = req.remaining_timeout_ms;
            let stream = self
                .open_search_stream_inner(peer, req, CancellationToken::new(), remaining_timeout_ms)
                .await?;
            Ok(stream.into_receiver())
        })
    }

    fn fetch_segment_chunks(
        &self,
        peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        Box::pin(async move {
            let mapping_version = self.mapping_version();
            let encoded = encode_message(&req)?;
            let payload = encode_plane2_payload(mapping_version, &encoded);
            let frame = TransportFrame::new(RpcOpcode::SegmentChunk, payload);
            let delivered_request =
                self.hub
                    .route_frame(Plane::Bulk, &self.node_id, &peer, &frame, false)?;
            let (handler, peer_addr) = self.hub.handler_and_addr(&peer)?;
            let (remote_mapping_version, body) = parse_plane2_payload(&delivered_request.payload)?;
            let fetch_req: SegmentFetchRequest = decode_message(body)?;

            let (tx, rx) = mpsc::channel::<QuorixResult<SegmentChunkBlock>>(16);
            let hub = self.hub.clone();
            let local_id = self.node_id.clone();
            let peer_id = peer;
            tokio::spawn(async move {
                match handler
                    .handle_segment_fetch(peer_addr, fetch_req, remote_mapping_version)
                    .await
                {
                    Ok(blocks) => {
                        let response_mapping_version = hub
                            .mapping_version_of(&peer_id)
                            .unwrap_or(remote_mapping_version);
                        for block in blocks {
                            if block.payload.len() > SEGMENT_CHUNK_BYTES {
                                let err = QuorixError::IllegalArgument {
                                    reason: format!(
                                        "segment chunk payload ({} bytes) exceeds SEGMENT_CHUNK_BYTES ({SEGMENT_CHUNK_BYTES})",
                                        block.payload.len()
                                    ),
                                };
                                let _ = tx.send(Err(err)).await;
                                return;
                            }
                            let encoded = match encode_rkyv_block(&block) {
                                Ok(encoded) => encoded,
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    return;
                                }
                            };
                            let payload = encode_plane2_payload(response_mapping_version, &encoded);
                            let mut response_frame =
                                TransportFrame::new(RpcOpcode::SegmentChunk, payload);
                            response_frame.header.set_flag(FLAG_CODEC_RKYV);
                            let delivered = match hub.route_frame(
                                Plane::Bulk,
                                &peer_id,
                                &local_id,
                                &response_frame,
                                true,
                            ) {
                                Ok(delivered) => delivered,
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    return;
                                }
                            };
                            if !delivered.header.has_flag(FLAG_CODEC_RKYV) {
                                let _ = tx
                                    .send(Err(sim_protocol_error(
                                        "segment chunk frame missing FLAG_CODEC_RKYV",
                                    )))
                                    .await;
                                return;
                            }
                            let decoded = parse_plane2_payload(&delivered.payload)
                                .and_then(|(resp_mapping_version, body)| {
                                    if resp_mapping_version < mapping_version {
                                        return Err(sim_protocol_error(format!(
                                            "stale Plane 2 response mapping_version {resp_mapping_version} < {mapping_version}"
                                        )));
                                    }
                                    decode_rkyv_block::<SegmentChunkBlock>(body)
                                });
                            match decoded {
                                Ok(block) => {
                                    if tx.send(Ok(block)).await.is_err() {
                                        return;
                                    }
                                }
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    return;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let frame = error_frame(&err);
                        let error =
                            match hub.route_frame(Plane::Bulk, &peer_id, &local_id, &frame, true) {
                                Ok(delivered) => remote_error(&delivered),
                                Err(route_err) => route_err,
                            };
                        let _ = tx.send(Err(error)).await;
                    }
                }
            });
            Ok(rx)
        })
    }
}

/// Compile-time assertion that [`SimQuorixNetwork`] satisfies the `dyn` boundary.
const _: fn(Arc<dyn QuorixNetwork>) = |_| {};
