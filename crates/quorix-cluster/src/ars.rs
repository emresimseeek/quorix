//! Adaptive Replica Selection (ARS) using EWMA latency, queue depth, and in-flight tracking.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with deterministic [`QuorixClock`] and
//! [`QuorixRng`] support for DST simulation.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{NodeId, QuorixClock, QuorixRng};
use serde::{Deserialize, Serialize};

const NANOS_PER_MILLI: f64 = 1_000_000.0;

/// Tuning parameters for [`AdaptiveReplicaSelector`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArsConfig {
    /// EWMA smoothing factor in `(0.0, 1.0]` applied to new latency and queue-depth samples.
    pub ewma_alpha: f64,
    /// Weight converting queue depth into latency-equivalent rank penalty (ms per queued item).
    pub queue_weight: f64,
    /// Weight converting active outstanding requests into latency-equivalent rank penalty.
    pub inflight_weight: f64,
    /// Exploration probability in `[0.0, 1.0]` for sampling a random candidate so degraded nodes
    /// can be re-measured and recover once their latency normalizes.
    pub epsilon: f64,
    /// Half-life in milliseconds for time-decaying stale EWMA latency/queue metrics toward `0.0`.
    /// Set to `0.0` to disable time decay.
    pub recovery_half_life_ms: f64,
    /// Initial EWMA latency estimate (ms) for nodes with no recorded samples.
    pub initial_latency_ms: f64,
}

impl Default for ArsConfig {
    fn default() -> Self {
        Self {
            ewma_alpha: 0.3,
            queue_weight: 1.0,
            inflight_weight: 1.0,
            epsilon: 0.05,
            recovery_half_life_ms: 5_000.0,
            initial_latency_ms: 0.0,
        }
    }
}

/// Point-in-time snapshot of a node's ARS metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeArsSnapshot {
    /// Node identifier.
    pub node_id: NodeId,
    /// Current EWMA response latency in milliseconds.
    pub ewma_response_ms: f64,
    /// Current EWMA queue depth.
    pub ewma_queue_depth: f64,
    /// Active outstanding requests tracked via [`InFlightGuard`].
    pub outstanding_requests: u64,
    /// Total response samples recorded for this node.
    pub sample_count: u64,
    /// Computed ARS rank at snapshot time (lower is better).
    pub rank: f64,
}

#[derive(Debug)]
struct NodeEwmaState {
    ewma_response_ms: f64,
    ewma_queue_depth: f64,
    sample_count: u64,
    last_update_mono_ns: u64,
}

#[derive(Debug)]
struct NodeArsEntry {
    outstanding_requests: AtomicU64,
    ewma: Mutex<NodeEwmaState>,
}

impl NodeArsEntry {
    fn new(initial_latency_ms: f64, now_mono_ns: u64) -> Self {
        Self {
            outstanding_requests: AtomicU64::new(0),
            ewma: Mutex::new(NodeEwmaState {
                ewma_response_ms: initial_latency_ms.max(0.0),
                ewma_queue_depth: 0.0,
                sample_count: 0,
                last_update_mono_ns: now_mono_ns,
            }),
        }
    }

    fn effective_rank(&self, config: &ArsConfig, now_mono_ns: u64) -> (f64, NodeEwmaState) {
        let state = self.ewma.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed_ns = now_mono_ns.saturating_sub(state.last_update_mono_ns);
        let decay = if config.recovery_half_life_ms > 0.0 && elapsed_ns > 0 {
            let elapsed_ms = (elapsed_ns as f64) / NANOS_PER_MILLI;
            0.5_f64.powf(elapsed_ms / config.recovery_half_life_ms)
        } else {
            1.0
        };
        let decayed_response = state.ewma_response_ms * decay;
        let decayed_queue = state.ewma_queue_depth * decay;
        let outstanding = self.outstanding_requests.load(Ordering::Relaxed);
        let rank = decayed_response
            + config.queue_weight * decayed_queue
            + config.inflight_weight * (outstanding as f64);

        (
            rank,
            NodeEwmaState {
                ewma_response_ms: state.ewma_response_ms,
                ewma_queue_depth: state.ewma_queue_depth,
                sample_count: state.sample_count,
                last_update_mono_ns: state.last_update_mono_ns,
            },
        )
    }

    fn record_response(&self, alpha: f64, latency_ms: f64, queue_depth: f64, now_mono_ns: u64) {
        let latency = sanitize_non_negative(latency_ms);
        let queue = sanitize_non_negative(queue_depth);
        let mut state = self.ewma.lock().unwrap_or_else(|e| e.into_inner());
        if state.sample_count == 0 {
            state.ewma_response_ms = latency;
            state.ewma_queue_depth = queue;
        } else {
            state.ewma_response_ms = alpha * latency + (1.0 - alpha) * state.ewma_response_ms;
            state.ewma_queue_depth = alpha * queue + (1.0 - alpha) * state.ewma_queue_depth;
        }
        state.sample_count = state.sample_count.saturating_add(1);
        state.last_update_mono_ns = now_mono_ns;
    }
}

/// RAII guard tracking an active outstanding request against a node's ARS counter.
///
/// Automatically decrements `outstanding_requests` on drop, ensuring cancellation and error paths
/// never leak in-flight counts.
pub struct InFlightGuard {
    node_id: NodeId,
    entry: Arc<NodeArsEntry>,
    clock: Arc<dyn QuorixClock>,
    alpha: f64,
    start_mono_ns: u64,
    finished: bool,
}

impl InFlightGuard {
    /// Returns the target [`NodeId`] for this in-flight request.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        &self.node_id
    }

    /// Explicitly finishes the request, recording explicit `(latency_ms, queue_depth)` feedback
    /// and decrementing the outstanding counter immediately.
    pub fn finish(mut self, latency_ms: f64, queue_depth: f64) {
        let now = self.clock.monotonic_nanos();
        self.entry
            .record_response(self.alpha, latency_ms, queue_depth, now);
        self.entry
            .outstanding_requests
            .fetch_sub(1, Ordering::Relaxed);
        self.finished = true;
    }

    /// Finishes the request using elapsed time from the configured [`QuorixClock`].
    pub fn finish_with_clock(self, queue_depth: f64) {
        let elapsed_ns = self
            .clock
            .monotonic_nanos()
            .saturating_sub(self.start_mono_ns);
        let latency_ms = (elapsed_ns as f64) / NANOS_PER_MILLI;
        self.finish(latency_ms, queue_depth);
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.entry
                .outstanding_requests
                .fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// OpenSearch-style Adaptive Replica Selector tracking per-node EWMA latency, queue depth, and
/// active outstanding requests.
pub struct AdaptiveReplicaSelector {
    clock: Arc<dyn QuorixClock>,
    config: ArsConfig,
    nodes: Mutex<BTreeMap<NodeId, Arc<NodeArsEntry>>>,
}

impl AdaptiveReplicaSelector {
    /// Creates a new [`AdaptiveReplicaSelector`] with explicit clock and tuning configuration.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>, mut config: ArsConfig) -> Self {
        config.ewma_alpha = config.ewma_alpha.clamp(f64::EPSILON, 1.0);
        config.epsilon = config.epsilon.clamp(0.0, 1.0);
        config.queue_weight = sanitize_non_negative(config.queue_weight);
        config.inflight_weight = sanitize_non_negative(config.inflight_weight);
        config.recovery_half_life_ms = sanitize_non_negative(config.recovery_half_life_ms);
        config.initial_latency_ms = sanitize_non_negative(config.initial_latency_ms);
        Self {
            clock,
            config,
            nodes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Creates a new [`AdaptiveReplicaSelector`] using [`ArsConfig::default()`].
    #[must_use]
    pub fn with_defaults(clock: Arc<dyn QuorixClock>) -> Self {
        Self::new(clock, ArsConfig::default())
    }

    /// Returns the active [`ArsConfig`].
    #[must_use]
    pub const fn config(&self) -> &ArsConfig {
        &self.config
    }

    /// Selects the fastest healthy replica node from `candidates`.
    ///
    /// With probability `config.epsilon`, picks a candidate uniformly at random so previously
    /// degraded nodes continue to receive probe traffic and can recover once latency drops.
    /// Otherwise picks the candidate with the lowest ARS rank, breaking ties uniformly at random.
    pub fn select_replica(&self, candidates: &[NodeId], rng: &mut dyn QuorixRng) -> Option<NodeId> {
        match candidates.len() {
            0 => return None,
            1 => return Some(candidates[0].clone()),
            _ => {}
        }

        if self.config.epsilon > 0.0 {
            let draw = (rng.next_u64() as f64) / ((u64::MAX as f64) + 1.0);
            if draw < self.config.epsilon {
                let idx = rng.gen_range_u64(candidates.len() as u64) as usize;
                return Some(candidates[idx].clone());
            }
        }

        let now = self.clock.monotonic_nanos();
        let entries: Vec<(NodeId, Arc<NodeArsEntry>)> = {
            let mut map = self.nodes.lock().unwrap_or_else(|e| e.into_inner());
            candidates
                .iter()
                .map(|node_id| {
                    let entry = map
                        .entry(node_id.clone())
                        .or_insert_with(|| {
                            Arc::new(NodeArsEntry::new(self.config.initial_latency_ms, now))
                        })
                        .clone();
                    (node_id.clone(), entry)
                })
                .collect()
        };

        let mut best_rank = f64::INFINITY;
        let mut tied_indices: Vec<usize> = Vec::with_capacity(entries.len());

        for (idx, (_node_id, entry)) in entries.iter().enumerate() {
            let (rank, _) = entry.effective_rank(&self.config, now);
            let rank_cmp = rank.total_cmp(&best_rank);
            if rank_cmp.is_lt() {
                best_rank = rank;
                tied_indices.clear();
                tied_indices.push(idx);
            } else if rank_cmp.is_eq() || (rank - best_rank).abs() <= 0.05 {
                tied_indices.push(idx);
            }
        }

        if tied_indices.len() == 1 {
            Some(entries[tied_indices[0]].0.clone())
        } else {
            let pick = rng.gen_range_u64(tied_indices.len() as u64) as usize;
            Some(entries[tied_indices[pick]].0.clone())
        }
    }

    /// Records an observed response latency (ms) and queue depth for `node_id`.
    pub fn record_response(&self, node_id: &NodeId, latency_ms: f64, queue_depth: f64) {
        let now = self.clock.monotonic_nanos();
        let entry = self.get_or_insert_entry(node_id, now);
        entry.record_response(self.config.ewma_alpha, latency_ms, queue_depth, now);
    }

    /// Marks the start of an in-flight request to `node_id`, returning an RAII [`InFlightGuard`]
    /// that decrements `outstanding_requests` on drop or finish.
    #[must_use]
    pub fn begin_request(&self, node_id: &NodeId) -> InFlightGuard {
        let now = self.clock.monotonic_nanos();
        let entry = self.get_or_insert_entry(node_id, now);
        entry.outstanding_requests.fetch_add(1, Ordering::Relaxed);
        InFlightGuard {
            node_id: node_id.clone(),
            entry,
            clock: Arc::clone(&self.clock),
            alpha: self.config.ewma_alpha,
            start_mono_ns: now,
            finished: false,
        }
    }

    /// Returns a point-in-time [`NodeArsSnapshot`] for `node_id`.
    #[must_use]
    pub fn snapshot(&self, node_id: &NodeId) -> NodeArsSnapshot {
        let now = self.clock.monotonic_nanos();
        let entry = self.get_or_insert_entry(node_id, now);
        let (rank, state) = entry.effective_rank(&self.config, now);
        NodeArsSnapshot {
            node_id: node_id.clone(),
            ewma_response_ms: state.ewma_response_ms,
            ewma_queue_depth: state.ewma_queue_depth,
            outstanding_requests: entry.outstanding_requests.load(Ordering::Relaxed),
            sample_count: state.sample_count,
            rank,
        }
    }

    /// Returns snapshots for all tracked nodes in canonical `NodeId` order.
    #[must_use]
    pub fn all_snapshots(&self) -> Vec<NodeArsSnapshot> {
        let now = self.clock.monotonic_nanos();
        let entries: Vec<(NodeId, Arc<NodeArsEntry>)> = {
            let map = self.nodes.lock().unwrap_or_else(|e| e.into_inner());
            map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        entries
            .into_iter()
            .map(|(node_id, entry)| {
                let (rank, state) = entry.effective_rank(&self.config, now);
                NodeArsSnapshot {
                    node_id,
                    ewma_response_ms: state.ewma_response_ms,
                    ewma_queue_depth: state.ewma_queue_depth,
                    outstanding_requests: entry.outstanding_requests.load(Ordering::Relaxed),
                    sample_count: state.sample_count,
                    rank,
                }
            })
            .collect()
    }

    fn get_or_insert_entry(&self, node_id: &NodeId, now_mono_ns: u64) -> Arc<NodeArsEntry> {
        let mut map = self.nodes.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(node_id.clone())
            .or_insert_with(|| {
                Arc::new(NodeArsEntry::new(
                    self.config.initial_latency_ms,
                    now_mono_ns,
                ))
            })
            .clone()
    }
}

#[inline]
fn sanitize_non_negative(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}
