//! Deterministic DiskANN / Vamana graph builder with bounded-RAM chunked build and merge
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::path::Path;
use std::sync::Arc;

use quorix_common::{KnnCompressionLevel, QuorixError, QuorixResult};
use quorix_storage::{AlignedBufPool, StorageIo};

use crate::diskann::codes::{DiskAnnRamCodes, default_block_size_for_dim, exact_distance_f32};
use crate::hnsw::HnswBuildPermit;
use crate::qvec::{QvecFieldInput, QvecVectorEncoding, QvecWriteSummary, QvecWriter};
use crate::scoring::ScoreTransform;
use crate::{DistanceMetric, VectorError, validate_flat_len};

/// Default Vamana maximum out-degree (`R`).
pub const DEFAULT_VAMANA_MAX_DEGREE: usize = 64;
/// Default Vamana build-time greedy search list size (`L_build`).
pub const DEFAULT_VAMANA_SEARCH_LIST_SIZE: usize = 100;
/// Default Vamana occlusion pruning parameter (`alpha`).
pub const DEFAULT_VAMANA_ALPHA: f32 = 1.2;
/// Default DiskANN beam width (`W`).
pub const DEFAULT_DISKANN_BEAM_WIDTH: usize = 8;
/// Minimum supported DiskANN beam width.
pub const MIN_DISKANN_BEAM_WIDTH: usize = 4;
/// Maximum supported DiskANN beam width.
pub const MAX_DISKANN_BEAM_WIDTH: usize = 16;
/// Default bounded-RAM chunk size before multi-chunk Vamana merge triggers.
pub const DEFAULT_VAMANA_CHUNK_SIZE: usize = 50_000;

/// Configuration for deterministic Vamana graph construction and `.qvec` emission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VamanaConfig {
    /// Maximum out-degree (`R`, default `64`).
    pub max_degree: usize,
    /// Build-time candidate list size (`L_build`, default `100`).
    pub search_list_size: usize,
    /// RobustPrune occlusion parameter (`alpha >= 1.0`, default `1.2`).
    pub alpha: f32,
    /// Beam width for DiskANN search (`4..=16`, default `8`).
    pub beam_width: usize,
    /// In-RAM quantized code compression level (default `X32` / 1-bit RaBitQ).
    pub compression_level: KnnCompressionLevel,
    /// On-disk `.qvec` vector element encoding (default `Fp16`).
    pub qvec_encoding: QvecVectorEncoding,
    /// Distance metric used for graph construction and reranking.
    pub metric: DistanceMetric,
    /// Optional OpenSearch 3.10.1 score transform applied once at final output.
    pub score_transform: Option<ScoreTransform>,
    /// Maximum vectors per chunk in bounded-RAM chunked build + merge (default `50_000`).
    pub chunk_size: usize,
    /// Deterministic PRNG seed for initialization and insertion permutation.
    pub seed: u64,
}

impl Default for VamanaConfig {
    fn default() -> Self {
        Self {
            max_degree: DEFAULT_VAMANA_MAX_DEGREE,
            search_list_size: DEFAULT_VAMANA_SEARCH_LIST_SIZE,
            alpha: DEFAULT_VAMANA_ALPHA,
            beam_width: DEFAULT_DISKANN_BEAM_WIDTH,
            compression_level: KnnCompressionLevel::X32,
            qvec_encoding: QvecVectorEncoding::Fp16,
            metric: DistanceMetric::L2,
            score_transform: None,
            chunk_size: DEFAULT_VAMANA_CHUNK_SIZE,
            seed: 0xD15C_A110_0000_0106,
        }
    }
}

impl VamanaConfig {
    /// Validates Vamana construction and beam parameters.
    pub fn validate(&self) -> Result<(), VectorError> {
        if self.max_degree == 0 {
            return Err(VectorError::InvalidHnswConfig(
                "Vamana max_degree (R) must be >= 1".to_owned(),
            ));
        }
        if self.search_list_size == 0 {
            return Err(VectorError::InvalidHnswConfig(
                "Vamana search_list_size (L_build) must be >= 1".to_owned(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 1.0 {
            return Err(VectorError::InvalidHnswConfig(format!(
                "Vamana alpha must be finite and >= 1.0, got {}",
                self.alpha
            )));
        }
        if !(MIN_DISKANN_BEAM_WIDTH..=MAX_DISKANN_BEAM_WIDTH).contains(&self.beam_width) {
            return Err(VectorError::InvalidHnswConfig(format!(
                "DiskANN beam_width must be in {MIN_DISKANN_BEAM_WIDTH}..={MAX_DISKANN_BEAM_WIDTH}, got {}",
                self.beam_width
            )));
        }
        if self.chunk_size == 0 {
            return Err(VectorError::InvalidHnswConfig(
                "Vamana chunk_size must be >= 1".to_owned(),
            ));
        }
        if let Some(transform) = self.score_transform {
            transform
                .validate()
                .map_err(|e| VectorError::InvalidHnswConfig(e.to_string()))?;
            if transform.internal_metric() != Some(self.metric) {
                return Err(VectorError::InvalidHnswConfig(format!(
                    "score_transform space [{}] does not match metric [{:?}]",
                    transform.space_type.as_str(),
                    self.metric
                )));
            }
        }
        Ok(())
    }
}

/// Constructed Vamana single-layer proximity graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VamanaGraph {
    /// Vector dimension.
    pub dim: usize,
    /// Maximum out-degree (`R`).
    pub max_degree: usize,
    /// Deterministic medoid entry-point node ID (`0` when empty).
    pub medoid_node_id: u32,
    /// Per-node outgoing neighbor lists (each length `<= max_degree`).
    pub neighbors: Vec<Vec<u32>>,
    /// Number of independent chunks built (`1` for single-chunk build, `> 1` for chunked merge).
    pub chunk_count: usize,
}

impl VamanaGraph {
    /// Number of nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.neighbors.len()
    }
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn shuffle(&mut self, slice: &mut [u32]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Min-heap candidate ordered by `(distance, node_id)`.
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: f32,
    node_id: u32,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node_id == other.node_id
    }
}

impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for BinaryHeap (max-heap -> min-heap on distance, then node_id).
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

#[inline]
fn vec_slice(flat: &[f32], dim: usize, node_id: u32) -> &[f32] {
    let start = node_id as usize * dim;
    &flat[start..start + dim]
}

/// Deterministic medoid selection: computes the dataset centroid in `f64` and returns the
/// nearest node ID (ties broken by lowest `node_id`).
#[must_use]
pub fn select_medoid(flat: &[f32], dim: usize, metric: DistanceMetric) -> u32 {
    if dim == 0 || flat.is_empty() {
        return 0;
    }
    let count = flat.len() / dim;
    if count <= 1 {
        return 0;
    }
    let mut centroid_f64 = vec![0.0_f64; dim];
    for row in flat.chunks_exact(dim) {
        for (c, &v) in centroid_f64.iter_mut().zip(row.iter()) {
            *c += f64::from(v);
        }
    }
    let inv = 1.0_f64 / (count as f64);
    let centroid: Vec<f32> = centroid_f64.into_iter().map(|c| (c * inv) as f32).collect();

    let mut best_id = 0u32;
    let mut best_dist = f32::INFINITY;
    for (idx, row) in flat.chunks_exact(dim).enumerate() {
        let d = exact_distance_f32(row, &centroid, metric);
        if d < best_dist {
            best_dist = d;
            best_id = idx as u32;
        }
    }
    best_id
}

/// Deterministic greedy best-first search over an in-memory Vamana adjacency list.
///
/// Returns `(top_l_sorted, visited_nodes)`.
fn greedy_search(
    flat: &[f32],
    dim: usize,
    neighbors: &[Vec<u32>],
    entry_points: &[u32],
    query: &[f32],
    l_search: usize,
    metric: DistanceMetric,
) -> (Vec<(f32, u32)>, Vec<u32>) {
    let n = neighbors.len();
    if n == 0 || l_search == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut visited_set: HashSet<u32> = HashSet::with_capacity(l_search * 2);
    let mut visited_order: Vec<u32> = Vec::with_capacity(l_search * 2);
    let mut frontier: BinaryHeap<MinCandidate> = BinaryHeap::new();
    let mut top_l: Vec<(f32, u32)> = Vec::with_capacity(l_search + 1);

    for &ep in entry_points {
        if (ep as usize) < n && visited_set.insert(ep) {
            let d = exact_distance_f32(vec_slice(flat, dim, ep), query, metric);
            frontier.push(MinCandidate {
                dist: d,
                node_id: ep,
            });
            visited_order.push(ep);
            insert_sorted_bounded(&mut top_l, (d, ep), l_search);
        }
    }

    while let Some(cur) = frontier.pop() {
        if top_l.len() >= l_search {
            let worst_dist = top_l[top_l.len() - 1].0;
            if cur.dist > worst_dist {
                break;
            }
        }
        for &nbr in &neighbors[cur.node_id as usize] {
            if (nbr as usize) < n && visited_set.insert(nbr) {
                let d = exact_distance_f32(vec_slice(flat, dim, nbr), query, metric);
                visited_order.push(nbr);
                let accept = top_l.len() < l_search || d < top_l[top_l.len() - 1].0;
                if accept {
                    insert_sorted_bounded(&mut top_l, (d, nbr), l_search);
                    frontier.push(MinCandidate {
                        dist: d,
                        node_id: nbr,
                    });
                }
            }
        }
    }

    (top_l, visited_order)
}

#[inline]
fn insert_sorted_bounded(list: &mut Vec<(f32, u32)>, item: (f32, u32), limit: usize) {
    let pos = list.partition_point(|&(d, id)| d < item.0 || (d == item.0 && id < item.1));
    if pos < limit {
        list.insert(pos, item);
        if list.len() > limit {
            list.pop();
        }
    }
}

/// Vamana `RobustPrune(p, V, alpha, R)` occlusion pruning rule.
#[allow(clippy::too_many_arguments)]
fn robust_prune(
    p: u32,
    candidates: &[u32],
    existing: &[u32],
    flat: &[f32],
    dim: usize,
    alpha: f32,
    max_degree: usize,
    metric: DistanceMetric,
) -> Vec<u32> {
    let mut seen: HashSet<u32> = HashSet::with_capacity(candidates.len() + existing.len());
    seen.insert(p);

    let p_vec = vec_slice(flat, dim, p);
    let mut scored: Vec<(f32, u32)> = Vec::with_capacity(candidates.len() + existing.len());

    for &id in existing.iter().chain(candidates.iter()) {
        if seen.insert(id) {
            let d = exact_distance_f32(p_vec, vec_slice(flat, dim, id), metric);
            scored.push((d, id));
        }
    }

    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut out: Vec<u32> = Vec::with_capacity(max_degree.min(scored.len()));
    let mut active: Vec<(f32, u32)> = scored;

    while let Some((_dist_p_star, p_star)) = (!active.is_empty()).then(|| active.remove(0)) {
        out.push(p_star);
        if out.len() >= max_degree {
            break;
        }
        let p_star_vec = vec_slice(flat, dim, p_star);
        active.retain(|&(dist_p_q, q)| {
            let dist_star_q = exact_distance_f32(p_star_vec, vec_slice(flat, dim, q), metric);
            if metric == DistanceMetric::InnerProduct {
                // Non-metric IP distances can be negative; only prune when p* strictly dominates q.
                if dist_star_q >= 0.0 && dist_p_q >= 0.0 {
                    alpha * dist_star_q > dist_p_q
                } else {
                    dist_star_q > dist_p_q
                }
            } else {
                alpha * dist_star_q > dist_p_q
            }
        });
    }

    out
}

/// Builds a single-chunk deterministic Vamana graph over `flat` (`count * dim`).
fn build_single_chunk_vamana(
    flat: &[f32],
    dim: usize,
    config: &VamanaConfig,
    seed: u64,
) -> VamanaGraph {
    let n = flat.len() / dim;
    if n == 0 {
        return VamanaGraph {
            dim,
            max_degree: config.max_degree,
            medoid_node_id: 0,
            neighbors: Vec::new(),
            chunk_count: 1,
        };
    }
    if n == 1 {
        return VamanaGraph {
            dim,
            max_degree: config.max_degree,
            medoid_node_id: 0,
            neighbors: vec![Vec::new()],
            chunk_count: 1,
        };
    }

    let r = config.max_degree.min(n - 1);
    let l_build = config.search_list_size.max(r);
    let medoid = select_medoid(flat, dim, config.metric);
    let mut rng = SplitMix64::new(seed);

    // Deterministic random initial graph with out-degree up to R.
    let mut neighbors: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut picked: HashSet<u32> = HashSet::with_capacity(r);
    for i in 0..n {
        picked.clear();
        let mut row = Vec::with_capacity(r);
        let mut attempts = 0usize;
        let max_attempts = r * 4 + 8;
        while row.len() < r && attempts < max_attempts {
            let cand = rng.gen_range(n) as u32;
            attempts += 1;
            if cand != i as u32 && picked.insert(cand) {
                row.push(cand);
            }
        }
        if row.len() < r {
            for cand in 0..n as u32 {
                if row.len() >= r {
                    break;
                }
                if cand != i as u32 && picked.insert(cand) {
                    row.push(cand);
                }
            }
        }
        neighbors.push(row);
    }

    let mut order: Vec<u32> = (0..n as u32).collect();
    let passes = [1.0_f32, config.alpha];

    for pass_alpha in passes {
        rng.shuffle(&mut order);
        for &p in &order {
            let p_vec = vec_slice(flat, dim, p);
            let (_top_l, visited) = greedy_search(
                flat,
                dim,
                &neighbors,
                &[medoid],
                p_vec,
                l_build,
                config.metric,
            );
            let pruned = robust_prune(
                p,
                &visited,
                &neighbors[p as usize],
                flat,
                dim,
                pass_alpha,
                r,
                config.metric,
            );
            let new_out = pruned;
            neighbors[p as usize].clone_from(&new_out);

            for &q in &new_out {
                let q_nbrs = &mut neighbors[q as usize];
                if !q_nbrs.contains(&p) {
                    if q_nbrs.len() < r {
                        q_nbrs.push(p);
                    } else {
                        let mut expanded = q_nbrs.clone();
                        expanded.push(p);
                        *q_nbrs = robust_prune(
                            q,
                            &expanded,
                            &[],
                            flat,
                            dim,
                            pass_alpha,
                            r,
                            config.metric,
                        );
                    }
                }
            }
        }
    }

    VamanaGraph {
        dim,
        max_degree: config.max_degree,
        medoid_node_id: medoid,
        neighbors,
        chunk_count: 1,
    }
}

/// Builds a deterministic Vamana graph over `flat` (`len == count * dim`).
///
/// When `count > config.chunk_size`, automatically invokes bounded-RAM chunked build +
/// cross-chunk `RobustPrune` merge.
pub fn build_vamana(
    flat: &[f32],
    dim: usize,
    config: &VamanaConfig,
) -> Result<VamanaGraph, VectorError> {
    config.validate()?;
    let n = validate_flat_len(flat, dim)?;
    if n <= config.chunk_size {
        return Ok(build_single_chunk_vamana(flat, dim, config, config.seed));
    }
    build_vamana_chunked(flat, dim, config)
}

/// Bounded-RAM chunked Vamana build + multi-chunk cross-chunk `RobustPrune` merge.
///
/// Partitions vectors into chunks of at most `config.chunk_size`, builds independent chunk
/// graphs (remapping local IDs to global IDs), selects a global medoid, and stitches cross-chunk
/// edges using `GreedySearch` + `RobustPrune(p, V, alpha, R)`.
pub fn build_vamana_chunked(
    flat: &[f32],
    dim: usize,
    config: &VamanaConfig,
) -> Result<VamanaGraph, VectorError> {
    config.validate()?;
    let n = validate_flat_len(flat, dim)?;
    if n == 0 {
        return Ok(VamanaGraph {
            dim,
            max_degree: config.max_degree,
            medoid_node_id: 0,
            neighbors: Vec::new(),
            chunk_count: 0,
        });
    }

    let chunk_size = config.chunk_size.min(n);
    let r = config.max_degree.min(n - 1);
    let l_build = config.search_list_size.max(r);

    let mut global_neighbors: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut chunk_medoids: Vec<u32> = Vec::new();
    let mut chunk_ranges: Vec<(usize, usize)> = Vec::new();
    let mut chunk_idx = 0u64;
    let mut offset = 0usize;

    while offset < n {
        let end = (offset + chunk_size).min(n);
        let chunk_flat = &flat[offset * dim..end * dim];
        let chunk_seed = config
            .seed
            .wrapping_add(chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let chunk_graph = build_single_chunk_vamana(chunk_flat, dim, config, chunk_seed);
        let global_medoid = offset as u32 + chunk_graph.medoid_node_id;
        chunk_medoids.push(global_medoid);
        chunk_ranges.push((offset, end));

        for (local_id, nbrs) in chunk_graph.neighbors.into_iter().enumerate() {
            let global_id = offset + local_id;
            global_neighbors[global_id] = nbrs.into_iter().map(|nid| offset as u32 + nid).collect();
        }

        offset = end;
        chunk_idx += 1;
    }

    let chunk_count = chunk_ranges.len();
    if chunk_count == 1 {
        return Ok(VamanaGraph {
            dim,
            max_degree: config.max_degree,
            medoid_node_id: chunk_medoids[0],
            neighbors: global_neighbors,
            chunk_count: 1,
        });
    }

    let global_medoid = select_medoid(flat, dim, config.metric);

    // Cross-chunk merge: for every node, search into every other chunk from that chunk's medoid
    // and merge discovered candidates with local edges via RobustPrune(p, V, alpha, R).
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut rng = SplitMix64::new(config.seed ^ 0xA5A5_5A5A_C10C_4ED0);
    rng.shuffle(&mut order);

    let per_chunk_l = (l_build / chunk_count).max(r.min(16));
    let mut candidates: Vec<u32> = Vec::with_capacity(r * 2 + chunk_count * per_chunk_l);

    for &p in &order {
        let p_vec = vec_slice(flat, dim, p);
        candidates.clear();
        candidates.extend_from_slice(&global_neighbors[p as usize]);

        let (_top_l, visited) = greedy_search(
            flat,
            dim,
            &global_neighbors,
            &chunk_medoids,
            p_vec,
            l_build,
            config.metric,
        );
        candidates.extend_from_slice(&visited);

        for &c_medoid in &chunk_medoids {
            let (top_c, _vis_c) = greedy_search(
                flat,
                dim,
                &global_neighbors,
                &[c_medoid],
                p_vec,
                per_chunk_l,
                config.metric,
            );
            for (_d, nid) in top_c {
                candidates.push(nid);
            }
        }

        let pruned = robust_prune(
            p,
            &candidates,
            &[],
            flat,
            dim,
            config.alpha,
            r,
            config.metric,
        );
        let new_out = pruned;
        global_neighbors[p as usize].clone_from(&new_out);

        for &q in &new_out {
            let q_nbrs = &mut global_neighbors[q as usize];
            if !q_nbrs.contains(&p) {
                if q_nbrs.len() < r {
                    q_nbrs.push(p);
                } else {
                    let mut expanded = q_nbrs.clone();
                    expanded.push(p);
                    *q_nbrs =
                        robust_prune(q, &expanded, &[], flat, dim, config.alpha, r, config.metric);
                }
            }
        }
    }

    Ok(VamanaGraph {
        dim,
        max_degree: config.max_degree,
        medoid_node_id: global_medoid,
        neighbors: global_neighbors,
        chunk_count,
    })
}

/// Builds both the Vamana graph and the compact in-RAM quantized code store (`DiskAnnRamCodes`),
/// optionally holding a [`HnswBuildPermit`] for shared concurrency limiting.
pub fn build_diskann_artifacts(
    flat: &[f32],
    dim: usize,
    config: &VamanaConfig,
    _permit: Option<&HnswBuildPermit<'_>>,
) -> Result<(VamanaGraph, DiskAnnRamCodes), VectorError> {
    let graph = build_vamana(flat, dim, config)?;
    let block_size = default_block_size_for_dim(dim);
    let ram_codes = DiskAnnRamCodes::build_from_flat(
        flat,
        dim,
        config.compression_level,
        block_size,
        config.seed,
    )?;
    Ok((graph, ram_codes))
}

/// Builds Vamana + RAM quantized codes and writes the immutable `.qvec` file strictly via
/// [`QvecWriter`] (`StorageIo::open_direct` + 4KB [`AlignedBufPool`]).
#[allow(clippy::too_many_arguments)]
pub async fn write_diskann_segment<S: StorageIo>(
    io: &S,
    pool: &Arc<AlignedBufPool>,
    path: &Path,
    segment_ulid: [u8; 16],
    field_id: u32,
    doc_ids: Vec<u32>,
    flat: &[f32],
    dim: usize,
    config: &VamanaConfig,
    permit: Option<&HnswBuildPermit<'_>>,
) -> QuorixResult<(VamanaGraph, DiskAnnRamCodes, QvecWriteSummary)> {
    let (graph, ram_codes) = build_diskann_artifacts(flat, dim, config, permit).map_err(|e| {
        QuorixError::IllegalArgument {
            reason: e.to_string(),
        }
    })?;

    let mut writer = QvecWriter::new(segment_ulid);
    writer.add_field(QvecFieldInput {
        field_id,
        dim,
        max_degree: config.max_degree,
        encoding: config.qvec_encoding,
        metric: config.metric,
        score_transform: config.score_transform,
        medoid_node_id: graph.medoid_node_id,
        doc_ids,
        vectors: flat.to_vec(),
        neighbors: graph.neighbors.clone(),
    })?;
    let summary = writer.write_to_path(io, pool, path).await?;
    Ok((graph, ram_codes, summary))
}
