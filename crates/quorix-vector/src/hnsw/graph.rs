//! Immutable lock-free HNSW graph structure, multi-threaded builder, and best-first searcher.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, RwLock};

use quorix_common::QuorixResult;

use crate::hnsw::config::{HnswBuildLimiter, HnswConfig, HnswQuantization, HnswSearchParams};
use crate::hnsw::store::{HnswPreparedQuery, HnswVectorStore};
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
};
use crate::{DistanceMetric, VectorError, validate_flat_len};

const GRAPH_MAGIC: [u8; 4] = *b"QHNG";
const INDEX_MAGIC: [u8; 4] = *b"QHNW";
const FORMAT_VERSION: u16 = 1;
const HEADER_LEN: usize = 64;
const UNUSED_EDGE: u32 = u32::MAX;
pub(crate) const CANCEL_POLL_INTERVAL: usize = 64;

#[derive(Clone, Copy)]
pub(crate) struct HeapItem {
    pub(crate) dist: f32,
    pub(crate) node: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node.cmp(&other.node))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MinHeapItem(pub(crate) HeapItem);

impl PartialEq for MinHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for MinHeapItem {}

impl PartialOrd for MinHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}

pub(crate) struct VisitedSet {
    stamps: Vec<u32>,
    stamp: u32,
}

impl VisitedSet {
    pub(crate) fn new(size: usize) -> Self {
        Self {
            stamps: vec![0u32; size],
            stamp: 1,
        }
    }

    pub(crate) fn reset(&mut self) {
        if self.stamp == u32::MAX {
            self.stamps.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    #[inline]
    pub(crate) fn visit(&mut self, node: u32) -> bool {
        let idx = node as usize;
        if self.stamps[idx] == self.stamp {
            return false;
        }
        self.stamps[idx] = self.stamp;
        true
    }
}

/// Immutable compact HNSW adjacency graph with fixed-stride Layer 0 and CSR upper layers.
#[derive(Debug, Clone)]
pub struct HnswGraph {
    num_nodes: usize,
    m: usize,
    m0: usize,
    max_level: u8,
    entry_point: u32,
    levels: Vec<u8>,
    l0_counts: Vec<u16>,
    l0_neighbors: Vec<u32>,
    upper_node_offsets: Vec<u32>,
    upper_layer_ranges: Vec<(u32, u16)>,
    upper_edges: Vec<u32>,
}

impl HnswGraph {
    /// Total node count in the graph.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Configured upper-layer max degree `m`.
    #[must_use]
    pub fn m(&self) -> usize {
        self.m
    }

    /// Layer-0 max degree `2 * m`.
    #[must_use]
    pub fn m0(&self) -> usize {
        self.m0
    }

    /// Maximum assigned node level.
    #[must_use]
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Search entry point node ID.
    #[must_use]
    pub fn entry_point(&self) -> u32 {
        self.entry_point
    }

    /// Highest layer assigned to `node`.
    #[must_use]
    pub fn node_level(&self, node: u32) -> u8 {
        self.levels[node as usize]
    }

    /// Zero-copy slice of Layer-0 neighbor IDs for `node`.
    #[must_use]
    pub fn neighbors_layer0(&self, node: u32) -> &[u32] {
        let idx = node as usize;
        let count = self.l0_counts[idx] as usize;
        let base = idx * self.m0;
        &self.l0_neighbors[base..base + count]
    }

    /// Zero-copy slice of neighbor IDs for `node` on `level`.
    #[must_use]
    pub fn neighbors(&self, node: u32, level: u8) -> &[u32] {
        if level == 0 {
            return self.neighbors_layer0(node);
        }
        let idx = node as usize;
        if level > self.levels[idx] {
            return &[];
        }
        let range_idx = self.upper_node_offsets[idx] as usize + (level as usize - 1);
        let (edge_off, edge_len) = self.upper_layer_ranges[range_idx];
        let start = edge_off as usize;
        &self.upper_edges[start..start + edge_len as usize]
    }

    /// Deterministic Little-Endian serialization of the graph topology.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_LEN];
        buf[0..4].copy_from_slice(&GRAPH_MAGIC);
        buf[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[6] = self.max_level;
        buf[8..12].copy_from_slice(&(self.num_nodes as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.m as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(self.m0 as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&self.entry_point.to_le_bytes());
        buf[24..28].copy_from_slice(&(self.upper_layer_ranges.len() as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(self.upper_edges.len() as u32).to_le_bytes());

        let levels_off = pad_append_bytes(&mut buf, &self.levels);
        let l0_counts_off = pad_append_u16(&mut buf, &self.l0_counts);
        let l0_nb_off = pad_append_u32(&mut buf, &self.l0_neighbors);
        let upper_node_off = pad_append_u32(&mut buf, &self.upper_node_offsets);
        let upper_range_off = pad64(&mut buf);
        for &(edge_off, edge_len) in &self.upper_layer_ranges {
            buf.extend_from_slice(&edge_off.to_le_bytes());
            buf.extend_from_slice(&edge_len.to_le_bytes());
        }
        let upper_edges_off = pad_append_u32(&mut buf, &self.upper_edges);

        buf[32..36].copy_from_slice(&(levels_off as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(l0_counts_off as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(l0_nb_off as u32).to_le_bytes());
        buf[44..48].copy_from_slice(&(upper_node_off as u32).to_le_bytes());
        buf[48..52].copy_from_slice(&(upper_range_off as u32).to_le_bytes());
        buf[52..56].copy_from_slice(&(upper_edges_off as u32).to_le_bytes());
        buf
    }

    /// Computes the heap bytes that [`Self::decode_bytes`] will allocate, reading only the header.
    pub fn encoded_heap_bytes(bytes: &[u8]) -> Result<usize, VectorError> {
        if bytes.len() < HEADER_LEN || bytes[0..4] != GRAPH_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW graph magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW graph version {version}"
            )));
        }
        let num_nodes = read_u32(bytes, 8)? as usize;
        let m0 = read_u32(bytes, 16)? as usize;
        let num_ranges = read_u32(bytes, 24)? as usize;
        let num_upper_edges = read_u32(bytes, 28)? as usize;

        let overflow =
            || VectorError::InvalidHnswFormat("HNSW graph heap size overflow".to_owned());
        let l0_counts = num_nodes.checked_mul(2).ok_or_else(overflow)?;
        let l0_neighbors = num_nodes
            .checked_mul(m0)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(overflow)?;
        let upper_offsets = num_nodes
            .checked_add(1)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(overflow)?;
        let upper_ranges = num_ranges
            .checked_mul(std::mem::size_of::<(u32, u16)>())
            .ok_or_else(overflow)?;
        let upper_edges = num_upper_edges.checked_mul(4).ok_or_else(overflow)?;
        num_nodes
            .checked_add(l0_counts)
            .and_then(|v| v.checked_add(l0_neighbors))
            .and_then(|v| v.checked_add(upper_offsets))
            .and_then(|v| v.checked_add(upper_ranges))
            .and_then(|v| v.checked_add(upper_edges))
            .ok_or_else(overflow)
    }

    /// Validates and decodes a graph emitted by [`Self::encode_bytes`].
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, VectorError> {
        if bytes.len() < HEADER_LEN || bytes[0..4] != GRAPH_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW graph magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW graph version {version}"
            )));
        }
        let max_level = bytes[6];
        let num_nodes = read_u32(bytes, 8)? as usize;
        let m = read_u32(bytes, 12)? as usize;
        let m0 = read_u32(bytes, 16)? as usize;
        let entry_point = read_u32(bytes, 20)?;
        let num_ranges = read_u32(bytes, 24)? as usize;
        let num_upper_edges = read_u32(bytes, 28)? as usize;

        let levels_off = read_u32(bytes, 32)? as usize;
        let l0_counts_off = read_u32(bytes, 36)? as usize;
        let l0_nb_off = read_u32(bytes, 40)? as usize;
        let upper_node_off = read_u32(bytes, 44)? as usize;
        let upper_range_off = read_u32(bytes, 48)? as usize;
        let upper_edges_off = read_u32(bytes, 52)? as usize;

        if num_nodes > 0 && entry_point as usize >= num_nodes {
            return Err(VectorError::InvalidHnswFormat(
                "entry_point out of bounds".to_owned(),
            ));
        }

        let levels = slice_checked(bytes, levels_off, num_nodes)?.to_vec();
        let l0_counts: Vec<u16> = slice_checked(bytes, l0_counts_off, num_nodes * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let l0_neighbors: Vec<u32> = slice_checked(bytes, l0_nb_off, num_nodes * m0 * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let upper_node_offsets: Vec<u32> =
            slice_checked(bytes, upper_node_off, (num_nodes + 1) * 4)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
        let upper_layer_ranges: Vec<(u32, u16)> =
            slice_checked(bytes, upper_range_off, num_ranges * 6)?
                .as_chunks::<6>()
                .0
                .iter()
                .map(|c| {
                    (
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        u16::from_le_bytes([c[4], c[5]]),
                    )
                })
                .collect();
        let upper_edges: Vec<u32> = slice_checked(bytes, upper_edges_off, num_upper_edges * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        // Bounds-validate all node adjacency pointers so lock-free search never panics.
        for i in 0..num_nodes {
            let count = l0_counts[i] as usize;
            if count > m0 {
                return Err(VectorError::InvalidHnswFormat(
                    "layer-0 degree exceeds m0".to_owned(),
                ));
            }
            for &nb in &l0_neighbors[i * m0..i * m0 + count] {
                if nb as usize >= num_nodes {
                    return Err(VectorError::InvalidHnswFormat(
                        "layer-0 edge target out of bounds".to_owned(),
                    ));
                }
            }
            let r_start = upper_node_offsets[i] as usize;
            let r_end = upper_node_offsets[i + 1] as usize;
            if r_end < r_start || r_end > upper_layer_ranges.len() {
                return Err(VectorError::InvalidHnswFormat(
                    "upper node range out of bounds".to_owned(),
                ));
            }
            if r_end - r_start != levels[i] as usize {
                return Err(VectorError::InvalidHnswFormat(
                    "upper range count does not match node level".to_owned(),
                ));
            }
            for &(edge_off, edge_len) in &upper_layer_ranges[r_start..r_end] {
                let s = edge_off as usize;
                let e = s.saturating_add(edge_len as usize);
                if e > upper_edges.len() {
                    return Err(VectorError::InvalidHnswFormat(
                        "upper layer edges out of bounds".to_owned(),
                    ));
                }
                for &nb in &upper_edges[s..e] {
                    if nb as usize >= num_nodes {
                        return Err(VectorError::InvalidHnswFormat(
                            "upper layer edge target out of bounds".to_owned(),
                        ));
                    }
                }
            }
        }

        Ok(Self {
            num_nodes,
            m,
            m0,
            max_level,
            entry_point,
            levels,
            l0_counts,
            l0_neighbors,
            upper_node_offsets,
            upper_layer_ranges,
            upper_edges,
        })
    }
}

/// Complete `in_memory` HNSW index combining immutable graph + zero-copy quantized vector store.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    config: HnswConfig,
    graph: HnswGraph,
    store: HnswVectorStore,
}

impl HnswIndex {
    /// Builds an HNSW index enforcing a [`HnswBuildLimiter`] concurrency cap.
    pub fn build_with_limiter(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
        limiter: &HnswBuildLimiter,
    ) -> Result<Self, VectorError> {
        let Some(_permit) = limiter.try_acquire() else {
            return Err(VectorError::BuildConcurrencyLimitReached {
                max_concurrent: limiter.max_concurrent(),
            });
        };
        Self::build_from_flat(flat, dim, config)
    }

    /// Builds an `in_memory` HNSW index from a flat row-major FP32 dataset.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
    ) -> Result<Self, VectorError> {
        Self::build_from_flat_cancellable(flat, dim, config, None)
    }

    /// Builds an `in_memory` HNSW index from a flat row-major FP32 dataset, aborting promptly
    /// with [`VectorError::Cancelled`] when `cancel` becomes `true`.
    pub fn build_from_flat_cancellable(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self, VectorError> {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return Err(VectorError::Cancelled);
        }
        let config = config.validate()?;
        let num_nodes = validate_flat_len(flat, dim)?;
        let store = HnswVectorStore::build_from_flat(flat, dim, config)?;
        Self::build_from_store(flat, dim, num_nodes, config, store, cancel)
    }

    /// Builds an `in_memory` HNSW index from a flat row-major FP32 dataset reusing a fixed
    /// rotation `centroid` and `config.seed`.
    pub fn build_from_flat_with_centroid(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
        centroid: &[f32],
    ) -> Result<Self, VectorError> {
        let config = config.validate()?;
        let num_nodes = validate_flat_len(flat, dim)?;
        let store = HnswVectorStore::build_from_flat_with_centroid(flat, dim, config, centroid)?;
        Self::build_from_store(flat, dim, num_nodes, config, store, None)
    }

    fn build_from_store(
        flat: &[f32],
        dim: usize,
        num_nodes: usize,
        config: HnswConfig,
        store: HnswVectorStore,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self, VectorError> {
        let graph = if num_nodes == 0 {
            HnswGraph {
                num_nodes: 0,
                m: config.m,
                m0: config.m0(),
                max_level: 0,
                entry_point: 0,
                levels: Vec::new(),
                l0_counts: Vec::new(),
                l0_neighbors: Vec::new(),
                upper_node_offsets: vec![0],
                upper_layer_ranges: Vec::new(),
                upper_edges: Vec::new(),
            }
        } else {
            let levels: Vec<u8> = (0..num_nodes)
                .map(|i| sample_level(config.seed, i as u64, config.m))
                .collect();
            let adj = if config.num_threads <= 1 {
                build_adjacency_single_threaded(flat, dim, &store, &levels, config, cancel)?
            } else {
                build_adjacency_parallel(flat, dim, &store, &levels, config, cancel)?
            };
            pack_graph(config.m, &levels, adj)
        };

        Ok(Self {
            config,
            graph,
            store,
        })
    }

    /// Index build configuration.
    #[must_use]
    pub fn config(&self) -> HnswConfig {
        self.config
    }

    /// Read-only access to the immutable HNSW graph topology (also used by ACORN-1).
    #[must_use]
    pub fn graph(&self) -> &HnswGraph {
        &self.graph
    }

    /// Read-only access to the zero-copy quantized vector store.
    #[must_use]
    pub fn store(&self) -> &HnswVectorStore {
        &self.store
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.store.dim()
    }

    /// Number of indexed vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.graph.num_nodes
    }

    /// Returns whether the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.graph.num_nodes == 0
    }

    /// Approximate hot RAM footprint of graph + quantized codes (bytes).
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> usize {
        self.store.memory_footprint_bytes()
            + self.graph.levels.capacity()
            + self.graph.l0_counts.capacity() * 2
            + self.graph.l0_neighbors.capacity() * 4
            + self.graph.upper_node_offsets.capacity() * 4
            + self.graph.upper_layer_ranges.capacity() * 8
            + self.graph.upper_edges.capacity() * 4
    }

    /// Performs lock-free best-first search over zero-copy quantized codes.
    pub fn search(
        &self,
        query: &[f32],
        params: &HnswSearchParams,
    ) -> QuorixResult<Vec<(u32, f32)>> {
        self.search_with_filter(query, params, |_| true)
    }

    /// Performs lock-free best-first search keeping only nodes satisfying `predicate`.
    pub fn search_with_filter<F>(
        &self,
        query: &[f32],
        params: &HnswSearchParams,
        predicate: F,
    ) -> QuorixResult<Vec<(u32, f32)>>
    where
        F: Fn(u32) -> bool,
    {
        if let Some(cancel) = &params.cancel {
            cancel.check()?;
        }
        let prepared = self.store.prepare_query(query).map_err(|err| {
            quorix_common::QuorixError::IllegalArgument {
                reason: err.to_string(),
            }
        })?;
        let limit = params.candidate_limit();
        if limit == 0 || self.is_empty() {
            return Ok(Vec::new());
        }

        let metric = self.config.metric;
        let mut curr = self.graph.entry_point;
        let mut curr_dist = prepared.distance(&self.store, curr as usize, metric);

        for level in (1..=self.graph.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in self.graph.neighbors(curr, level) {
                    let d = prepared.distance(&self.store, nb as usize, metric);
                    if d < curr_dist {
                        curr_dist = d;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }

        let ef = params.effective_ef();
        let mut visited = VisitedSet::new(self.graph.num_nodes);
        visited.visit(curr);

        let mut candidates = BinaryHeap::new();
        let mut best: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef + 1);
        candidates.push(MinHeapItem(HeapItem {
            dist: curr_dist,
            node: curr,
        }));
        if predicate(curr) {
            best.push(HeapItem {
                dist: curr_dist,
                node: curr,
            });
        }

        let mut popped = 0usize;
        while let Some(MinHeapItem(top)) = candidates.pop() {
            popped += 1;
            if popped.is_multiple_of(CANCEL_POLL_INTERVAL)
                && let Some(cancel) = &params.cancel
            {
                cancel.check()?;
            }
            if best.len() >= ef
                && let Some(worst) = best.peek()
                && top.dist > worst.dist
            {
                break;
            }
            for &nb in self.graph.neighbors_layer0(top.node) {
                if !visited.visit(nb) {
                    continue;
                }
                let nd = prepared.distance(&self.store, nb as usize, metric);
                let worst_dist = best.peek().map_or(f32::INFINITY, |w| w.dist);
                if best.len() < ef || nd < worst_dist {
                    candidates.push(MinHeapItem(HeapItem { dist: nd, node: nb }));
                    if predicate(nb) {
                        best.push(HeapItem { dist: nd, node: nb });
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
            }
        }

        let mut results: Vec<(u32, f32)> = best
            .into_vec()
            .into_iter()
            .map(|item| {
                let score = match metric {
                    DistanceMetric::L2 | DistanceMetric::InnerProduct => -item.dist,
                    DistanceMetric::Cosine => 1.0 - item.dist,
                };
                (item.node, score)
            })
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(limit);
        Ok(results)
    }

    /// Deterministic Little-Endian serialization of config + graph + quantized vector store.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let graph_bytes = self.graph.encode_bytes();
        let store_bytes = self.store.encode_bytes();
        let mut buf = vec![0u8; HEADER_LEN];
        buf[0..4].copy_from_slice(&INDEX_MAGIC);
        buf[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[6] = encode_metric(self.config.metric);
        buf[7] = self.config.quantization as u8;
        buf[8..12].copy_from_slice(&(self.config.m as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.config.ef_construction as u32).to_le_bytes());
        buf[16..18].copy_from_slice(&(self.config.block_size as u16).to_le_bytes());
        buf[24..32].copy_from_slice(&self.config.seed.to_le_bytes());
        buf[32..40].copy_from_slice(&(graph_bytes.len() as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(store_bytes.len() as u64).to_le_bytes());

        let graph_off = pad_append_bytes(&mut buf, &graph_bytes);
        let store_off = pad_append_bytes(&mut buf, &store_bytes);
        buf[48..56].copy_from_slice(&(graph_off as u64).to_le_bytes());
        buf[56..64].copy_from_slice(&(store_off as u64).to_le_bytes());
        buf
    }

    /// Computes the heap bytes that [`Self::decode_bytes`] will allocate, reading only headers.
    pub fn encoded_heap_bytes(bytes: &[u8]) -> Result<usize, VectorError> {
        if bytes.len() < HEADER_LEN || bytes[0..4] != INDEX_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW index magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW index version {version}"
            )));
        }
        let graph_len = read_u64(bytes, 32)? as usize;
        let store_len = read_u64(bytes, 40)? as usize;
        let graph_off = read_u64(bytes, 48)? as usize;
        let store_off = read_u64(bytes, 56)? as usize;
        let graph_bytes =
            HnswGraph::encoded_heap_bytes(slice_checked(bytes, graph_off, graph_len)?)?;
        let store_bytes =
            HnswVectorStore::encoded_heap_bytes(slice_checked(bytes, store_off, store_len)?)?;
        graph_bytes.checked_add(store_bytes).ok_or_else(|| {
            VectorError::InvalidHnswFormat("HNSW index heap size overflow".to_owned())
        })
    }

    /// Validates and decodes a complete HNSW index emitted by [`Self::encode_bytes`].
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, VectorError> {
        if bytes.len() < HEADER_LEN || bytes[0..4] != INDEX_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW index magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW index version {version}"
            )));
        }
        let metric = decode_metric(bytes[6])?;
        let quantization = HnswQuantization::from_tag(bytes[7])?;
        let m = read_u32(bytes, 8)? as usize;
        let ef_construction = read_u32(bytes, 12)? as usize;
        let block_size = read_u16(bytes, 16)? as usize;
        let seed = read_u64(bytes, 24)?;
        let graph_len = read_u64(bytes, 32)? as usize;
        let store_len = read_u64(bytes, 40)? as usize;
        let graph_off = read_u64(bytes, 48)? as usize;
        let store_off = read_u64(bytes, 56)? as usize;

        let graph = HnswGraph::decode_bytes(slice_checked(bytes, graph_off, graph_len)?)?;
        let store = HnswVectorStore::decode_bytes(slice_checked(bytes, store_off, store_len)?)?;
        let config = HnswConfig {
            m,
            ef_construction,
            metric,
            quantization,
            block_size,
            seed,
            num_threads: 1,
        }
        .validate()?;

        if graph.num_nodes != store.len() {
            return Err(VectorError::InvalidHnswFormat(format!(
                "graph node count ({}) does not match store count ({})",
                graph.num_nodes,
                store.len()
            )));
        }
        Ok(Self {
            config,
            graph,
            store,
        })
    }
}

fn sample_level(seed: u64, node_id: u64, m: usize) -> u8 {
    let mut z = seed
        .wrapping_add(node_id.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x6a09_e667_f3bc_c908);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
    let ml = 1.0 / (m as f64).ln();
    let clamped = u.clamp(1.0e-12, 1.0);
    (-clamped.ln() * ml).floor().min(15.0) as u8
}

#[inline]
fn exact_dist(
    flat: &[f32],
    dim: usize,
    a: u32,
    b: u32,
    metric: DistanceMetric,
    backend: ExactSimdBackend,
) -> f32 {
    let va = &flat[a as usize * dim..(a as usize + 1) * dim];
    let vb = &flat[b as usize * dim..(b as usize + 1) * dim];
    match metric {
        DistanceMetric::L2 => l2_squared_f32_simd(va, vb, backend),
        DistanceMetric::InnerProduct => -dot_f32_simd(va, vb, backend),
        DistanceMetric::Cosine => 1.0 - cosine_similarity_f32_simd(va, vb, backend),
    }
}

/// Algorithm 4 robust pruning heuristic (keeps angularly diverse neighbors, fills with pruned).
fn select_neighbors_heuristic(
    flat: &[f32],
    dim: usize,
    mut candidates: Vec<HeapItem>,
    max_neighbors: usize,
    metric: DistanceMetric,
    backend: ExactSimdBackend,
) -> Vec<u32> {
    if candidates.len() <= max_neighbors {
        candidates.sort();
        return candidates.into_iter().map(|c| c.node).collect();
    }
    candidates.sort();
    let mut selected: Vec<HeapItem> = Vec::with_capacity(max_neighbors);
    let mut discarded: Vec<u32> = Vec::new();

    for cand in candidates {
        if selected.len() >= max_neighbors {
            break;
        }
        let mut good = true;
        for prev in &selected {
            let d_pr = exact_dist(flat, dim, cand.node, prev.node, metric, backend);
            if d_pr < cand.dist {
                good = false;
                break;
            }
        }
        if good {
            selected.push(cand);
        } else {
            discarded.push(cand.node);
        }
    }

    let mut out: Vec<u32> = selected.into_iter().map(|s| s.node).collect();
    for node in discarded {
        if out.len() >= max_neighbors {
            break;
        }
        out.push(node);
    }
    out
}

type BuiltAdjacency = (u32, u8, Vec<Vec<Vec<u32>>>);

fn build_adjacency_single_threaded(
    flat: &[f32],
    dim: usize,
    store: &HnswVectorStore,
    levels: &[u8],
    config: HnswConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<BuiltAdjacency, VectorError> {
    let n = levels.len();
    let exact_backend = ExactSimdBackend::detect();
    let mut adj: Vec<Vec<Vec<u32>>> = levels
        .iter()
        .map(|&lvl| {
            (0..=lvl as usize)
                .map(|l| Vec::with_capacity(if l == 0 { config.m0() } else { config.m }))
                .collect()
        })
        .collect();

    let mut entry = 0u32;
    let mut max_level = levels[0];
    let mut visited = VisitedSet::new(n);

    for node_id in 1..n {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return Err(VectorError::Cancelled);
        }
        let q = &flat[node_id * dim..(node_id + 1) * dim];
        let pq = store.prepare_query(q)?;
        let node_lvl = levels[node_id];
        let mut curr = entry;
        let mut curr_dist = pq.distance(store, curr as usize, config.metric);

        if max_level > node_lvl {
            for lvl in ((node_lvl + 1)..=max_level).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    for &nb in &adj[curr as usize][lvl as usize] {
                        let d = pq.distance(store, nb as usize, config.metric);
                        if d < curr_dist {
                            curr_dist = d;
                            curr = nb;
                            changed = true;
                        }
                    }
                }
            }
        }

        let top_lvl = node_lvl.min(max_level);
        for lvl in (0..=top_lvl).rev() {
            visited.reset();
            let found = search_layer_build(
                store,
                &pq,
                curr,
                curr_dist,
                config.ef_construction,
                config.metric,
                &mut visited,
                |u| &adj[u as usize][lvl as usize],
            );
            if let Some(closest) = found.first() {
                curr = closest.node;
                curr_dist = closest.dist;
            }
            let max_m = if lvl == 0 { config.m0() } else { config.m };
            let chosen =
                select_neighbors_heuristic(flat, dim, found, max_m, config.metric, exact_backend);
            adj[node_id][lvl as usize].clone_from(&chosen);
            for nb in chosen {
                let nb_list = &mut adj[nb as usize][lvl as usize];
                nb_list.push(node_id as u32);
                if nb_list.len() > max_m {
                    let nb_cands: Vec<HeapItem> = nb_list
                        .iter()
                        .map(|&other| HeapItem {
                            dist: exact_dist(flat, dim, nb, other, config.metric, exact_backend),
                            node: other,
                        })
                        .collect();
                    *nb_list = select_neighbors_heuristic(
                        flat,
                        dim,
                        nb_cands,
                        max_m,
                        config.metric,
                        exact_backend,
                    );
                }
            }
        }

        if node_lvl > max_level {
            entry = node_id as u32;
            max_level = node_lvl;
        }
    }

    Ok((entry, max_level, adj))
}

fn build_adjacency_parallel(
    flat: &[f32],
    dim: usize,
    store: &HnswVectorStore,
    levels: &[u8],
    config: HnswConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<BuiltAdjacency, VectorError> {
    let n = levels.len();
    let exact_backend = ExactSimdBackend::detect();
    let node_locks: Vec<Mutex<Vec<Vec<u32>>>> = levels
        .iter()
        .map(|&lvl| {
            let layers = (0..=lvl as usize)
                .map(|l| Vec::with_capacity(if l == 0 { config.m0() } else { config.m }))
                .collect();
            Mutex::new(layers)
        })
        .collect();
    let entry_state = RwLock::new((0u32, levels[0]));
    let next_id = AtomicUsize::new(1);
    let workers = config.num_threads.min(n.saturating_sub(1)).max(1);

    let result: Mutex<Option<VectorError>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut visited = VisitedSet::new(n);
                loop {
                    if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                        let mut err = result.lock().expect("err mutex");
                        if err.is_none() {
                            *err = Some(VectorError::Cancelled);
                        }
                        break;
                    }
                    let node_id = next_id.fetch_add(1, AtomicOrdering::Relaxed);
                    if node_id >= n {
                        break;
                    }
                    let q = &flat[node_id * dim..(node_id + 1) * dim];
                    let pq = match store.prepare_query(q) {
                        Ok(p) => p,
                        Err(e) => {
                            *result.lock().expect("err mutex") = Some(e);
                            break;
                        }
                    };
                    let node_lvl = levels[node_id];
                    let (mut curr, max_level) = *entry_state.read().expect("entry rwlock");
                    let mut curr_dist = pq.distance(store, curr as usize, config.metric);

                    if max_level > node_lvl {
                        for lvl in ((node_lvl + 1)..=max_level).rev() {
                            let mut changed = true;
                            while changed {
                                changed = false;
                                let snapshot: Vec<u32> =
                                    node_locks[curr as usize].lock().expect("adj")[lvl as usize]
                                        .clone();
                                for nb in snapshot {
                                    let d = pq.distance(store, nb as usize, config.metric);
                                    if d < curr_dist {
                                        curr_dist = d;
                                        curr = nb;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }

                    let top_lvl = node_lvl.min(max_level);
                    for lvl in (0..=top_lvl).rev() {
                        visited.reset();
                        let found = search_layer_build_locked(
                            store,
                            &pq,
                            curr,
                            curr_dist,
                            config.ef_construction,
                            config.metric,
                            &mut visited,
                            &node_locks,
                            lvl as usize,
                        );
                        if let Some(closest) = found.first() {
                            curr = closest.node;
                            curr_dist = closest.dist;
                        }
                        let max_m = if lvl == 0 { config.m0() } else { config.m };
                        let chosen = select_neighbors_heuristic(
                            flat,
                            dim,
                            found,
                            max_m,
                            config.metric,
                            exact_backend,
                        );
                        {
                            let mut self_guard = node_locks[node_id].lock().expect("adj");
                            self_guard[lvl as usize].clone_from(&chosen);
                        }
                        for nb in chosen {
                            let mut nb_guard = node_locks[nb as usize].lock().expect("adj");
                            let nb_list = &mut nb_guard[lvl as usize];
                            nb_list.push(node_id as u32);
                            if nb_list.len() > max_m {
                                let nb_cands: Vec<HeapItem> = nb_list
                                    .iter()
                                    .map(|&other| HeapItem {
                                        dist: exact_dist(
                                            flat,
                                            dim,
                                            nb,
                                            other,
                                            config.metric,
                                            exact_backend,
                                        ),
                                        node: other,
                                    })
                                    .collect();
                                *nb_list = select_neighbors_heuristic(
                                    flat,
                                    dim,
                                    nb_cands,
                                    max_m,
                                    config.metric,
                                    exact_backend,
                                );
                            }
                        }
                    }

                    if node_lvl > max_level {
                        let mut guard = entry_state.write().expect("entry rwlock");
                        if node_lvl > guard.1 {
                            *guard = (node_id as u32, node_lvl);
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = result.into_inner().expect("err mutex") {
        return Err(err);
    }
    let (entry, max_level) = *entry_state.read().expect("entry rwlock");
    let adj = node_locks
        .into_iter()
        .map(|m| m.into_inner().expect("adj"))
        .collect();
    Ok((entry, max_level, adj))
}

#[allow(clippy::too_many_arguments)]
fn search_layer_build<'a, F>(
    store: &HnswVectorStore,
    pq: &HnswPreparedQuery,
    entry: u32,
    entry_dist: f32,
    ef: usize,
    metric: DistanceMetric,
    visited: &mut VisitedSet,
    neighbors: F,
) -> Vec<HeapItem>
where
    F: Fn(u32) -> &'a [u32],
{
    visited.visit(entry);
    let mut candidates = BinaryHeap::new();
    let mut best: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef + 1);
    let start = HeapItem {
        dist: entry_dist,
        node: entry,
    };
    candidates.push(MinHeapItem(start));
    best.push(start);

    while let Some(MinHeapItem(top)) = candidates.pop() {
        if best.len() >= ef
            && let Some(worst) = best.peek()
            && top.dist > worst.dist
        {
            break;
        }
        for &nb in neighbors(top.node) {
            if !visited.visit(nb) {
                continue;
            }
            let nd = pq.distance(store, nb as usize, metric);
            let worst_dist = best.peek().map_or(f32::INFINITY, |w| w.dist);
            if best.len() < ef || nd < worst_dist {
                let item = HeapItem { dist: nd, node: nb };
                candidates.push(MinHeapItem(item));
                best.push(item);
                if best.len() > ef {
                    best.pop();
                }
            }
        }
    }

    let mut out = best.into_vec();
    out.sort();
    out
}

#[allow(clippy::too_many_arguments)]
fn search_layer_build_locked(
    store: &HnswVectorStore,
    pq: &HnswPreparedQuery,
    entry: u32,
    entry_dist: f32,
    ef: usize,
    metric: DistanceMetric,
    visited: &mut VisitedSet,
    node_locks: &[Mutex<Vec<Vec<u32>>>],
    level: usize,
) -> Vec<HeapItem> {
    visited.visit(entry);
    let mut candidates = BinaryHeap::new();
    let mut best: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef + 1);
    let start = HeapItem {
        dist: entry_dist,
        node: entry,
    };
    candidates.push(MinHeapItem(start));
    best.push(start);

    while let Some(MinHeapItem(top)) = candidates.pop() {
        if best.len() >= ef
            && let Some(worst) = best.peek()
            && top.dist > worst.dist
        {
            break;
        }
        let snapshot: Vec<u32> = node_locks[top.node as usize].lock().expect("adj")[level].clone();
        for nb in snapshot {
            if !visited.visit(nb) {
                continue;
            }
            let nd = pq.distance(store, nb as usize, metric);
            let worst_dist = best.peek().map_or(f32::INFINITY, |w| w.dist);
            if best.len() < ef || nd < worst_dist {
                let item = HeapItem { dist: nd, node: nb };
                candidates.push(MinHeapItem(item));
                best.push(item);
                if best.len() > ef {
                    best.pop();
                }
            }
        }
    }

    let mut out = best.into_vec();
    out.sort();
    out
}

fn pack_graph(
    m: usize,
    levels: &[u8],
    (entry_point, max_level, adj): (u32, u8, Vec<Vec<Vec<u32>>>),
) -> HnswGraph {
    let num_nodes = levels.len();
    let m0 = m * 2;
    let mut l0_counts = Vec::with_capacity(num_nodes);
    let mut l0_neighbors = vec![UNUSED_EDGE; num_nodes * m0];
    let mut upper_node_offsets = Vec::with_capacity(num_nodes + 1);
    let mut upper_layer_ranges = Vec::new();
    let mut upper_edges = Vec::new();

    for (i, node_layers) in adj.into_iter().enumerate() {
        upper_node_offsets.push(upper_layer_ranges.len() as u32);
        let l0 = &node_layers[0];
        let count = l0.len().min(m0);
        l0_counts.push(count as u16);
        l0_neighbors[i * m0..i * m0 + count].copy_from_slice(&l0[..count]);

        for layer_edges in node_layers.into_iter().skip(1) {
            let off = upper_edges.len() as u32;
            let len = layer_edges.len().min(m);
            upper_edges.extend_from_slice(&layer_edges[..len]);
            upper_layer_ranges.push((off, len as u16));
        }
    }
    upper_node_offsets.push(upper_layer_ranges.len() as u32);

    HnswGraph {
        num_nodes,
        m,
        m0,
        max_level,
        entry_point,
        levels: levels.to_vec(),
        l0_counts,
        l0_neighbors,
        upper_node_offsets,
        upper_layer_ranges,
        upper_edges,
    }
}

fn encode_metric(metric: DistanceMetric) -> u8 {
    match metric {
        DistanceMetric::L2 => 0,
        DistanceMetric::InnerProduct => 1,
        DistanceMetric::Cosine => 2,
    }
}

fn decode_metric(tag: u8) -> Result<DistanceMetric, VectorError> {
    match tag {
        0 => Ok(DistanceMetric::L2),
        1 => Ok(DistanceMetric::InnerProduct),
        2 => Ok(DistanceMetric::Cosine),
        other => Err(VectorError::InvalidHnswFormat(format!(
            "unknown distance metric tag {other}"
        ))),
    }
}

fn pad64(buf: &mut Vec<u8>) -> usize {
    let rem = buf.len() % 64;
    if rem != 0 {
        buf.resize(buf.len() + (64 - rem), 0);
    }
    buf.len()
}

fn pad_append_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let off = pad64(buf);
    buf.extend_from_slice(bytes);
    off
}

fn pad_append_u16(buf: &mut Vec<u8>, vals: &[u16]) -> usize {
    let off = pad64(buf);
    buf.reserve(vals.len() * 2);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    off
}

fn pad_append_u32(buf: &mut Vec<u8>, vals: &[u32]) -> usize {
    let off = pad64(buf);
    buf.reserve(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    off
}

fn slice_checked(bytes: &[u8], off: usize, len: usize) -> Result<&[u8], VectorError> {
    bytes
        .get(off..off.saturating_add(len))
        .ok_or_else(|| VectorError::InvalidHnswFormat("HNSW slice out of bounds".to_owned()))
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, VectorError> {
    let s = slice_checked(bytes, off, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, VectorError> {
    let s = slice_checked(bytes, off, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, VectorError> {
    let s = slice_checked(bytes, off, 8)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}
