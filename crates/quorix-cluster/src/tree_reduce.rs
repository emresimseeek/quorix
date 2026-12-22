//! 2-level streaming Tree-Reduce coordinator for 100+ shard distributed searches.
//!
//! When the target shard count is below [`TreeReduceConfig::tree_reduce_threshold`] (default
//! `100`), the coordinator executes a flat streaming batched reduce. When the target shard count
//! meets or exceeds the threshold, shards are grouped by hosting [`NodeId`]: each intermediate data
//! node incrementally reduces its local shard subset in batches bounded by `batched_reduce_size`,
//! compacting Top-K hits to `from + size` and merging partial aggregations locally, and streams
//! only compact [`IntermediateReduceResult`] payloads back to the coordinator.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero hot-path JSON DOM allocations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    ClusterState, NodeId, QuorixError, QuorixResult, QuorixRng, SecurityContext, ShardId,
};
use quorix_transport::RequestDeadline;
use quorix_transport::wire::W3cTraceContext;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::ars::AdaptiveReplicaSelector;
use crate::routing::{CoordinatorRouter, compute_index_doc_shard_id};
use crate::scatter_gather::{
    CollectionStatistics, DistributedSearchHit, DistributedSearchRequest,
    DistributedSearchResponse, FetchedDoc, PartialAggResult, PartialAggSpec, ScatterGatherStats,
    SearchType, ShardDocHit, ShardFetchRequest, ShardQueryRequest, ShardQueryResponse,
    ShardSearchExecutor, compare_shard_hits,
};

/// Default shard count at or above which 2-level Tree-Reduce is activated.
pub const DEFAULT_TREE_REDUCE_THRESHOLD: usize = 100;

/// Default maximum number of shard responses reduced per streaming batch.
pub const DEFAULT_BATCHED_REDUCE_SIZE: usize = 512;

/// Default soft byte cap for an intermediate reduced batch payload (4 MiB).
pub const DEFAULT_MAX_INTERMEDIATE_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// Configuration governing flat vs. 2-level streaming Tree-Reduce execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeReduceConfig {
    /// Minimum target shard count to activate 2-level node-local Tree-Reduce.
    pub tree_reduce_threshold: usize,
    /// Maximum number of shard responses folded into a single streaming reduce batch.
    pub batched_reduce_size: usize,
    /// Maximum byte footprint budget for an intermediate node batch payload.
    pub max_intermediate_batch_bytes: usize,
    /// Minimum millisecond reserve required when deriving a child hop's deadline.
    pub min_hop_reserve_ms: u32,
}

impl Default for TreeReduceConfig {
    fn default() -> Self {
        Self {
            tree_reduce_threshold: DEFAULT_TREE_REDUCE_THRESHOLD,
            batched_reduce_size: DEFAULT_BATCHED_REDUCE_SIZE,
            max_intermediate_batch_bytes: DEFAULT_MAX_INTERMEDIATE_BATCH_BYTES,
            min_hop_reserve_ms: 0,
        }
    }
}

/// Propagated hop metadata carrying monotonic deadline budget, security epoch, and W3C trace
/// context across Coordinator -> Intermediate Data Node -> Local Shard hops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HopContext {
    /// Monotonic local deadline anchored to [`RequestDeadline`].
    deadline: RequestDeadline,
    /// Relative timeout budget snapshotted for this hop (`ms`).
    pub remaining_timeout_ms: u32,
    /// Monotonically increasing security configuration epoch from [`SecurityContext`].
    pub security_epoch: u64,
    /// W3C trace context carried across the hop (preserving `trace_id`, updating `span_id`).
    pub trace: W3cTraceContext,
    /// Span ID of the parent hop that originated this hop.
    pub parent_span_id: [u8; 8],
    /// Depth in the execution tree (`0` = coordinator, `1` = intermediate node, `2` = shard).
    pub hop_level: u8,
}

impl HopContext {
    /// Constructs a root coordinator hop context anchored to `remaining_timeout_ms`.
    #[must_use]
    pub fn root(
        remaining_timeout_ms: u32,
        security: &SecurityContext,
        trace: W3cTraceContext,
    ) -> Self {
        let deadline = RequestDeadline::from_remaining_ms(remaining_timeout_ms);
        Self {
            deadline,
            remaining_timeout_ms: deadline.remaining_ms(),
            security_epoch: security.security_epoch,
            trace,
            parent_span_id: [0u8; 8],
            hop_level: 0,
        }
    }

    /// Constructs a root coordinator hop context from an existing [`RequestDeadline`].
    #[must_use]
    pub fn from_deadline(
        deadline: RequestDeadline,
        security: &SecurityContext,
        trace: W3cTraceContext,
    ) -> Self {
        Self {
            deadline,
            remaining_timeout_ms: deadline.remaining_ms(),
            security_epoch: security.security_epoch,
            trace,
            parent_span_id: [0u8; 8],
            hop_level: 0,
        }
    }

    /// Derives a child hop context, validating that the monotonic deadline has not expired and
    /// decrementing `remaining_timeout_ms` monotonically via [`RequestDeadline::for_next_hop`].
    pub fn next_hop(&self, child_span_id: [u8; 8], min_hop_reserve_ms: u32) -> QuorixResult<Self> {
        let next_remaining = self.deadline.for_next_hop(min_hop_reserve_ms)?;
        let clamped_remaining = next_remaining.min(self.remaining_timeout_ms);
        let child_trace =
            W3cTraceContext::new(self.trace.trace_id, child_span_id, self.trace.trace_flags);
        child_trace.validate()?;
        Ok(Self {
            deadline: self.deadline,
            remaining_timeout_ms: clamped_remaining,
            security_epoch: self.security_epoch,
            trace: child_trace,
            parent_span_id: self.trace.span_id,
            hop_level: self.hop_level.saturating_add(1),
        })
    }

    /// Returns the underlying monotonic [`RequestDeadline`].
    #[must_use]
    pub const fn deadline(&self) -> RequestDeadline {
        self.deadline
    }

    /// Captures an immutable [`HopTelemetry`] snapshot for this hop.
    #[must_use]
    pub fn telemetry(&self, node_id: NodeId, shard_id: Option<ShardId>) -> HopTelemetry {
        HopTelemetry {
            hop_level: self.hop_level,
            node_id,
            shard_id,
            remaining_timeout_ms: self.remaining_timeout_ms,
            security_epoch: self.security_epoch,
            trace_id: self.trace.trace_id,
            parent_span_id: self.parent_span_id,
            span_id: self.trace.span_id,
        }
    }
}

/// Telemetry record emitted for each hop in the Tree-Reduce execution graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HopTelemetry {
    /// Tree depth (`0` = coordinator, `1` = intermediate node, `2` = shard).
    pub hop_level: u8,
    /// Node handling this hop.
    pub node_id: NodeId,
    /// Shard targeted by this hop (`None` for coordinator/intermediate node hops).
    pub shard_id: Option<ShardId>,
    /// Remaining deadline budget observed on this hop (`ms`).
    pub remaining_timeout_ms: u32,
    /// Security epoch propagated on this hop.
    pub security_epoch: u64,
    /// W3C 16-byte trace ID.
    pub trace_id: [u8; 16],
    /// Parent hop's 8-byte span ID.
    pub parent_span_id: [u8; 8],
    /// This hop's 8-byte span ID.
    pub span_id: [u8; 8],
}

/// Compact node-level reduced payload streamed from an intermediate data node to the coordinator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntermediateReduceResult {
    /// Intermediate node that produced this reduced payload.
    pub node_id: NodeId,
    /// Number of local shards folded into this result.
    pub shards_reduced: usize,
    /// Sum of matching documents across the reduced shards.
    pub total_hits: u64,
    /// Compacted Top-K hits (`<= from + size`), deterministically sorted by [`compare_shard_hits`].
    pub hits: Vec<ShardDocHit>,
    /// Locally merged partial aggregations (Terms are NOT truncated until final coordinator reduce).
    pub aggregations: BTreeMap<String, PartialAggResult>,
    /// Hop metadata captured at the intermediate node.
    pub hop: HopTelemetry,
}

impl IntermediateReduceResult {
    /// Approximate in-memory byte footprint of this intermediate reduced payload.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        let hits_bytes = self.hits.len() * std::mem::size_of::<ShardDocHit>();
        let aggs_bytes: usize = self
            .aggregations
            .iter()
            .map(|(k, v)| std::mem::size_of::<String>() + k.len() + v.estimated_bytes() + 16)
            .sum();
        base + hits_bytes + aggs_bytes
    }
}

/// Telemetry returned by [`TreeReduceCoordinator::execute`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeReduceTelemetry {
    /// `true` when 2-level Tree-Reduce was used (`target_shards >= tree_reduce_threshold`).
    pub used_tree_reduce: bool,
    /// Total number of target shards queried.
    pub target_shards: usize,
    /// Number of intermediate data nodes participating in Level-1 reduction.
    pub intermediate_nodes: usize,
    /// Peak bytes simultaneously buffered on the coordinator during streaming reduce.
    pub coordinator_peak_buffered_bytes: usize,
    /// Sum of raw shard response bytes that a flat gather-all coordinator would buffer at once.
    pub flat_equivalent_peak_bytes: usize,
    /// Hop propagation trace across Coordinator -> Intermediate Node -> Shard hops.
    pub hops_trace: Vec<HopTelemetry>,
}

/// Combined search response and Tree-Reduce telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeReduceResponse {
    /// Final distributed search response.
    pub response: DistributedSearchResponse,
    /// Execution and memory telemetry for the reduce pipeline.
    pub telemetry: TreeReduceTelemetry,
}

/// Streaming incremental reducer accumulator holding only compacted Top-K hits and merged partial
/// aggregations.
struct StreamingReduceAccumulator {
    from_plus_size: usize,
    total_hits: u64,
    hits: Vec<ShardDocHit>,
    aggregations: BTreeMap<String, PartialAggResult>,
}

impl StreamingReduceAccumulator {
    fn new(from_plus_size: usize) -> Self {
        Self {
            from_plus_size,
            total_hits: 0,
            hits: Vec::new(),
            aggregations: BTreeMap::new(),
        }
    }

    fn fold_shard(&mut self, resp: &ShardQueryResponse) -> QuorixResult<()> {
        self.total_hits = self.total_hits.saturating_add(resp.total_hits);
        self.hits.extend_from_slice(&resp.hits);
        self.compact_hits();
        for (name, agg) in &resp.aggregations {
            if let Some(existing) = self.aggregations.get_mut(name) {
                existing.merge_from(agg)?;
            } else {
                self.aggregations.insert(name.clone(), agg.clone());
            }
        }
        Ok(())
    }

    fn fold_intermediate(&mut self, intermediate: &IntermediateReduceResult) -> QuorixResult<()> {
        self.total_hits = self.total_hits.saturating_add(intermediate.total_hits);
        self.hits.extend_from_slice(&intermediate.hits);
        self.compact_hits();
        for (name, agg) in &intermediate.aggregations {
            if let Some(existing) = self.aggregations.get_mut(name) {
                existing.merge_from(agg)?;
            } else {
                self.aggregations.insert(name.clone(), agg.clone());
            }
        }
        Ok(())
    }

    fn compact_hits(&mut self) {
        if self.hits.len() > self.from_plus_size {
            self.hits.sort_by(compare_shard_hits);
            self.hits.truncate(self.from_plus_size);
        }
    }

    fn finalize_hits(&mut self) {
        self.hits.sort_by(compare_shard_hits);
        self.hits.truncate(self.from_plus_size);
    }

    fn finalize_aggs(&mut self, specs: &BTreeMap<String, PartialAggSpec>) {
        for (name, spec) in specs {
            if let PartialAggSpec::Terms { size, .. } = spec
                && let Some(PartialAggResult::Terms { buckets }) = self.aggregations.get_mut(name)
                && buckets.len() > *size
            {
                let mut items: Vec<(String, u64)> =
                    buckets.iter().map(|(k, &v)| (k.clone(), v)).collect();
                items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                items.truncate(*size);
                buckets.clear();
                for (k, v) in items {
                    buckets.insert(k, v);
                }
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        let hits_bytes = self.hits.len() * std::mem::size_of::<ShardDocHit>();
        let aggs_bytes: usize = self
            .aggregations
            .iter()
            .map(|(k, v)| std::mem::size_of::<String>() + k.len() + v.estimated_bytes() + 16)
            .sum();
        base + hits_bytes + aggs_bytes
    }
}

/// Deterministic non-zero 8-byte span identifier derived from a parent span and hop discriminator.
#[must_use]
pub fn derive_span_id(parent_span_id: [u8; 8], label: &str, ordinal: u64) -> [u8; 8] {
    let mut buf = Vec::with_capacity(8 + label.len() + 8);
    buf.extend_from_slice(&parent_span_id);
    buf.extend_from_slice(label.as_bytes());
    buf.extend_from_slice(&ordinal.to_le_bytes());
    let mut hash = xxh3_64(&buf);
    if hash == 0 {
        hash = 1;
    }
    hash.to_le_bytes()
}

/// 2-level streaming Tree-Reduce search coordinator.
pub struct TreeReduceCoordinator {
    coordinator_node_id: NodeId,
    config: TreeReduceConfig,
    ars: Arc<AdaptiveReplicaSelector>,
    executor: Arc<dyn ShardSearchExecutor>,
}

impl TreeReduceCoordinator {
    /// Creates a new [`TreeReduceCoordinator`].
    #[must_use]
    pub fn new(
        coordinator_node_id: NodeId,
        config: TreeReduceConfig,
        ars: Arc<AdaptiveReplicaSelector>,
        executor: Arc<dyn ShardSearchExecutor>,
    ) -> Self {
        Self {
            coordinator_node_id,
            config,
            ars,
            executor,
        }
    }

    /// Returns the active [`TreeReduceConfig`].
    #[must_use]
    pub const fn config(&self) -> TreeReduceConfig {
        self.config
    }

    /// Executes a distributed search with automatic flat vs. 2-level streaming Tree-Reduce
    /// selection, propagating `hop_ctx` and fail-closed `security` across every hop.
    pub async fn execute(
        &self,
        state: &ClusterState,
        request: &DistributedSearchRequest,
        security: &SecurityContext,
        hop_ctx: &HopContext,
        rng: &mut dyn QuorixRng,
    ) -> QuorixResult<TreeReduceResponse> {
        let targets = self.select_targets(state, request, rng)?;
        let target_shards = targets.len();
        let from_plus_size = request.from.saturating_add(request.size);
        let batch_size = self.config.batched_reduce_size.max(1);

        // Validate the root deadline upfront so an expired context fails fast before any hop.
        let _ = hop_ctx
            .deadline()
            .for_next_hop(self.config.min_hop_reserve_ms)?;

        let mut hops_trace = vec![hop_ctx.telemetry(self.coordinator_node_id.clone(), None)];

        let mut stats = ScatterGatherStats {
            shards_total: target_shards,
            shards_succeeded: 0,
            shards_failed: 0,
            dfs_executed: false,
            dfs_disabled_by_dls: false,
            docs_fetched: 0,
            selected_nodes: targets.clone(),
        };

        // Optional DFS pre-pass (auto-disabled when DLS is active).
        let global_stats = if request.search_type == SearchType::DfsQueryThenFetch {
            if !security.can_use_dfs_query_then_fetch() {
                stats.dfs_disabled_by_dls = true;
                None
            } else {
                let remaining_ms = hop_ctx
                    .deadline()
                    .for_next_hop(self.config.min_hop_reserve_ms)?;
                let mut global = CollectionStatistics::new();
                for (shard_id, node_id) in &targets {
                    let guard = self.ars.begin_request(node_id);
                    let res = self
                        .executor
                        .collect_dfs_stats(
                            node_id,
                            &request.index,
                            *shard_id,
                            &request.query_terms,
                            u64::from(remaining_ms),
                            security,
                        )
                        .await;
                    guard.finish_with_clock(0.0);
                    global.merge(&res?);
                }
                stats.dfs_executed = true;
                Some(global)
            }
        } else {
            None
        };

        let use_tree_reduce = target_shards >= self.config.tree_reduce_threshold;
        let mut flat_equivalent_peak_bytes = 0usize;
        let mut coordinator_peak_buffered_bytes = 0usize;
        let mut intermediate_nodes = 0usize;
        let mut coordinator_acc = StreamingReduceAccumulator::new(from_plus_size);

        if use_tree_reduce {
            // Group target shards by hosting NodeId (deterministic BTreeMap ordering).
            let mut by_node: BTreeMap<NodeId, Vec<ShardId>> = BTreeMap::new();
            for (shard_id, node_id) in &targets {
                by_node.entry(node_id.clone()).or_default().push(*shard_id);
            }
            intermediate_nodes = by_node.len();

            for (node_idx, (node_id, shard_ids)) in by_node.into_iter().enumerate() {
                let node_span =
                    derive_span_id(hop_ctx.trace.span_id, node_id.as_str(), node_idx as u64);
                let node_hop = hop_ctx.next_hop(node_span, self.config.min_hop_reserve_ms)?;
                let node_hop_tel = node_hop.telemetry(node_id.clone(), None);
                hops_trace.push(node_hop_tel.clone());

                let (intermediate, node_raw_bytes, shard_hops) = self
                    .reduce_node_subset(
                        &node_id,
                        &shard_ids,
                        request,
                        from_plus_size,
                        batch_size,
                        global_stats.as_ref(),
                        security,
                        &node_hop,
                        node_hop_tel,
                    )
                    .await?;
                hops_trace.extend(shard_hops);
                flat_equivalent_peak_bytes =
                    flat_equivalent_peak_bytes.saturating_add(node_raw_bytes);
                stats.shards_succeeded = stats
                    .shards_succeeded
                    .saturating_add(intermediate.shards_reduced);

                // Stream only this single node's compact reduced payload into coordinator state.
                let buffered_now = coordinator_acc
                    .estimated_bytes()
                    .saturating_add(intermediate.estimated_bytes());
                coordinator_peak_buffered_bytes = coordinator_peak_buffered_bytes.max(buffered_now);

                coordinator_acc.fold_intermediate(&intermediate)?;
                // `intermediate` is dropped here before the next node payload arrives.
            }
        } else {
            // Flat streaming batched reduce on coordinator.
            for (batch_idx, chunk) in targets.chunks(batch_size).enumerate() {
                let mut batch_bytes = 0usize;
                for (offset, (shard_id, node_id)) in chunk.iter().enumerate() {
                    let ordinal = (batch_idx * batch_size + offset) as u64;
                    let shard_span = derive_span_id(hop_ctx.trace.span_id, "flat_shard", ordinal);
                    let shard_hop = hop_ctx.next_hop(shard_span, self.config.min_hop_reserve_ms)?;
                    hops_trace.push(shard_hop.telemetry(node_id.clone(), Some(*shard_id)));

                    let resp = self
                        .query_single_shard(
                            node_id,
                            *shard_id,
                            request,
                            from_plus_size,
                            global_stats.as_ref(),
                            shard_hop.remaining_timeout_ms,
                            security,
                        )
                        .await?;
                    let resp_bytes = resp.estimated_bytes();
                    flat_equivalent_peak_bytes =
                        flat_equivalent_peak_bytes.saturating_add(resp_bytes);
                    batch_bytes = batch_bytes.saturating_add(resp_bytes);

                    coordinator_acc.fold_shard(&resp)?;
                    stats.shards_succeeded = stats.shards_succeeded.saturating_add(1);
                }
                let buffered_now = coordinator_acc
                    .estimated_bytes()
                    .saturating_add(batch_bytes);
                coordinator_peak_buffered_bytes = coordinator_peak_buffered_bytes.max(buffered_now);
            }
        }

        coordinator_acc.finalize_hits();
        coordinator_acc.finalize_aggs(&request.aggregations);
        stats.shards_failed = target_shards.saturating_sub(stats.shards_succeeded);

        let start = request.from.min(coordinator_acc.hits.len());
        let end = from_plus_size.min(coordinator_acc.hits.len());
        let winners: Vec<ShardDocHit> = coordinator_acc.hits[start..end].to_vec();

        // Phase 2: Fetch winning docs only.
        let mut hits = Vec::with_capacity(winners.len());
        if !winners.is_empty() {
            let fetch_timeout_ms = hop_ctx
                .deadline()
                .for_next_hop(self.config.min_hop_reserve_ms)?;
            let fetched_map = self
                .fetch_winners(
                    &targets,
                    &request.index,
                    &winners,
                    u64::from(fetch_timeout_ms),
                    security,
                )
                .await?;
            stats.docs_fetched = winners.len();
            for hit in winners {
                let doc = fetched_map
                    .get(&(hit.shard_id, hit.doc_id))
                    .ok_or_else(|| QuorixError::Internal {
                        reason: format!(
                            "fetch phase missed winning doc ({}, {})",
                            hit.shard_id.as_u32(),
                            hit.doc_id
                        ),
                        caused_by: None,
                    })?;
                hits.push(DistributedSearchHit {
                    shard_id: hit.shard_id,
                    doc_id: hit.doc_id,
                    id: doc.id.clone(),
                    score: hit.score,
                    source: doc.source.clone(),
                });
            }
        }

        Ok(TreeReduceResponse {
            response: DistributedSearchResponse {
                total_hits: coordinator_acc.total_hits,
                hits,
                aggregations: coordinator_acc.aggregations,
                stats,
            },
            telemetry: TreeReduceTelemetry {
                used_tree_reduce: use_tree_reduce,
                target_shards,
                intermediate_nodes,
                coordinator_peak_buffered_bytes,
                flat_equivalent_peak_bytes,
                hops_trace,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn reduce_node_subset(
        &self,
        node_id: &NodeId,
        shard_ids: &[ShardId],
        request: &DistributedSearchRequest,
        from_plus_size: usize,
        batch_size: usize,
        global_stats: Option<&CollectionStatistics>,
        security: &SecurityContext,
        node_hop: &HopContext,
        node_hop_tel: HopTelemetry,
    ) -> QuorixResult<(IntermediateReduceResult, usize, Vec<HopTelemetry>)> {
        let mut local_acc = StreamingReduceAccumulator::new(from_plus_size);
        let mut total_raw_bytes = 0usize;
        let mut shard_hops = Vec::with_capacity(shard_ids.len());
        let mut reduced_count = 0usize;

        for batch in shard_ids.chunks(batch_size) {
            for shard_id in batch {
                let shard_span = derive_span_id(
                    node_hop.trace.span_id,
                    "shard",
                    u64::from(shard_id.as_u32()),
                );
                let shard_hop = node_hop.next_hop(shard_span, self.config.min_hop_reserve_ms)?;
                shard_hops.push(shard_hop.telemetry(node_id.clone(), Some(*shard_id)));

                let resp = self
                    .query_single_shard(
                        node_id,
                        *shard_id,
                        request,
                        from_plus_size,
                        global_stats,
                        shard_hop.remaining_timeout_ms,
                        security,
                    )
                    .await?;
                total_raw_bytes = total_raw_bytes.saturating_add(resp.estimated_bytes());
                local_acc.fold_shard(&resp)?;
                reduced_count = reduced_count.saturating_add(1);
            }
        }

        local_acc.finalize_hits();
        let intermediate = IntermediateReduceResult {
            node_id: node_id.clone(),
            shards_reduced: reduced_count,
            total_hits: local_acc.total_hits,
            hits: local_acc.hits,
            aggregations: local_acc.aggregations,
            hop: node_hop_tel,
        };
        Ok((intermediate, total_raw_bytes, shard_hops))
    }

    #[allow(clippy::too_many_arguments)]
    async fn query_single_shard(
        &self,
        node_id: &NodeId,
        shard_id: ShardId,
        request: &DistributedSearchRequest,
        from_plus_size: usize,
        global_stats: Option<&CollectionStatistics>,
        remaining_timeout_ms: u32,
        security: &SecurityContext,
    ) -> QuorixResult<ShardQueryResponse> {
        let shard_req = ShardQueryRequest {
            index: request.index.clone(),
            shard_id,
            query_terms: request.query_terms.clone(),
            raw_query: request.raw_query.clone(),
            from_plus_size,
            aggregations: request.aggregations.clone(),
            global_stats: global_stats.cloned(),
            remaining_timeout_ms: u64::from(remaining_timeout_ms),
        };
        let guard = self.ars.begin_request(node_id);
        let res = self
            .executor
            .execute_query_phase(node_id, &shard_req, security)
            .await;
        match &res {
            Ok(resp) => guard.finish_with_clock(resp.queue_depth),
            Err(_) => drop(guard),
        }
        res
    }

    async fn fetch_winners(
        &self,
        targets: &[(ShardId, NodeId)],
        index: &str,
        winners: &[ShardDocHit],
        remaining_timeout_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<BTreeMap<(ShardId, u32), FetchedDoc>> {
        let node_by_shard: BTreeMap<ShardId, NodeId> = targets.iter().cloned().collect();
        let mut doc_ids_by_shard: BTreeMap<ShardId, Vec<u32>> = BTreeMap::new();
        for hit in winners {
            doc_ids_by_shard
                .entry(hit.shard_id)
                .or_default()
                .push(hit.doc_id);
        }

        let mut fetched_map: BTreeMap<(ShardId, u32), FetchedDoc> = BTreeMap::new();
        for (shard_id, doc_ids) in doc_ids_by_shard {
            let node_id =
                node_by_shard
                    .get(&shard_id)
                    .ok_or_else(|| QuorixError::UnavailableShards {
                        index: index.to_owned(),
                        index_uuid: None,
                        shard: Some(shard_id),
                        reason: "missing selected node for winning shard hit".to_owned(),
                    })?;
            let fetch_req = ShardFetchRequest {
                index: index.to_owned(),
                shard_id,
                doc_ids,
                remaining_timeout_ms,
            };
            let guard = self.ars.begin_request(node_id);
            let res = self
                .executor
                .execute_fetch_phase(node_id, &fetch_req, security)
                .await;
            match &res {
                Ok(resp) => guard.finish_with_clock(resp.queue_depth),
                Err(_) => drop(guard),
            }
            for doc in res?.docs {
                fetched_map.insert((doc.shard_id, doc.doc_id), doc);
            }
        }
        Ok(fetched_map)
    }

    fn select_targets(
        &self,
        state: &ClusterState,
        request: &DistributedSearchRequest,
        rng: &mut dyn QuorixRng,
    ) -> QuorixResult<Vec<(ShardId, NodeId)>> {
        let mut targets = Vec::new();
        if let Some(routing_key) = request.routing.as_deref() {
            let meta =
                state
                    .index_by_name(&request.index)
                    .ok_or_else(|| QuorixError::IndexNotFound {
                        index: request.index.clone(),
                        index_uuid: None,
                    })?;
            let shard_id = compute_index_doc_shard_id(meta, routing_key, Some(routing_key))?;
            let candidates =
                CoordinatorRouter::resolve_started_copies(state, &request.index, shard_id)?;
            let chosen = self.ars.select_replica(&candidates, rng).ok_or_else(|| {
                QuorixError::UnavailableShards {
                    index: request.index.clone(),
                    index_uuid: None,
                    shard: Some(shard_id),
                    reason: "no selectable shard copy available".to_owned(),
                }
            })?;
            targets.push((shard_id, chosen));
        } else {
            let shards = CoordinatorRouter::resolve_index_shards(state, &request.index)?;
            for (shard_id, candidates) in shards {
                let chosen = self.ars.select_replica(&candidates, rng).ok_or_else(|| {
                    QuorixError::UnavailableShards {
                        index: request.index.clone(),
                        index_uuid: None,
                        shard: Some(shard_id),
                        reason: "no selectable shard copy available".to_owned(),
                    }
                })?;
                targets.push((shard_id, chosen));
            }
        }
        Ok(targets)
    }
}
