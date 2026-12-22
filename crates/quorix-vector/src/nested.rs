//! Parent-diversified nested k-NN collection via `quorix-common::ParentBitset`.
//!
//! Keeps `quorix-vector` strictly independent of `quorix-index` (zero crate cycle) while
//! deduplicating child chunk hits by their owning parent document ID (`next_set_bit`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::{BinaryHeap, HashMap};

use quorix_common::{ParentBitset, QuorixError, QuorixResult};
use roaring::RoaringBitmap;

use crate::fastscan::FastScanFlatStore;
use crate::hnsw::filtered::{
    DenseBitset, FilteredPlanStrategy, FilteredSearchParams, FilteredSearchStats, RadialConstraint,
    compile_and_validate_radial, count_in_bounds, radial_early_break_distance,
    score_matches_radial,
};
use crate::hnsw::graph::{CANCEL_POLL_INTERVAL, HeapItem, HnswIndex, MinHeapItem, VisitedSet};
use crate::simd_fastscan::FastScanBackend;
use crate::{DistanceMetric, VectorError};

const ACORN_EXTRA_SEEDS: usize = 8;
const ACORN_MAX_BRIDGES_PER_POP: usize = 4;
const BRUTE_FORCE_CANCEL_INTERVAL: usize = 1024;

/// Resolves the owning parent document ID for a child chunk via Block-Join `next_set_bit`.
///
/// Returns `None` if `child_doc_id` itself is marked as a parent or has no following parent bit.
#[inline]
#[must_use]
pub fn resolve_parent_doc(parent_bitset: ParentBitset<'_>, child_doc_id: u32) -> Option<u32> {
    let parent = parent_bitset.next_set_bit(child_doc_id)?;
    (parent != child_doc_id).then_some(parent)
}

/// Parent-diversified nested k-NN hit carrying its owning parent doc ID and best child chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct ParentDiversifiedHit {
    /// Owning parent document ID (`next_set_bit(child_doc_id)`).
    pub parent_doc_id: u32,
    /// Vector index of the best-scoring child chunk for this parent.
    pub best_child_vec_idx: u32,
    /// Segment-local document ID of the best-scoring child chunk.
    pub best_child_doc_id: u32,
    /// Highest similarity score among matching child chunks for this parent.
    pub best_score: f32,
    /// Top child chunk hits `(child_vec_idx, child_doc_id, score)` sorted descending by score.
    pub matched_children: Vec<(u32, u32, f32)>,
}

#[derive(Debug, Clone)]
struct ParentEntry {
    best_dist: f32,
    best_score: f32,
    best_child_vec_idx: u32,
    best_child_doc_id: u32,
    children: Vec<(u32, u32, f32)>,
}

impl ParentEntry {
    fn new(child_vec_idx: u32, child_doc_id: u32, dist: f32, score: f32) -> Self {
        Self {
            best_dist: dist,
            best_score: score,
            best_child_vec_idx: child_vec_idx,
            best_child_doc_id: child_doc_id,
            children: vec![(child_vec_idx, child_doc_id, score)],
        }
    }

    fn record_child(
        &mut self,
        child_vec_idx: u32,
        child_doc_id: u32,
        dist: f32,
        score: f32,
        cap: usize,
    ) -> bool {
        let mut improved = false;
        if dist.total_cmp(&self.best_dist) == std::cmp::Ordering::Less
            || (dist.to_bits() == self.best_dist.to_bits() && child_doc_id < self.best_child_doc_id)
        {
            self.best_dist = dist;
            self.best_score = score;
            self.best_child_vec_idx = child_vec_idx;
            self.best_child_doc_id = child_doc_id;
            improved = true;
        }
        if self.children.iter().any(|&(v, _, _)| v == child_vec_idx) {
            return improved;
        }
        self.children.push((child_vec_idx, child_doc_id, score));
        self.children
            .sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        self.children.truncate(cap);
        improved
    }
}

/// Reusable bounded parent-diversified collector shared by HNSW, ACORN-1, FastScan, and DiskANN.
#[derive(Debug, Clone)]
pub struct ParentDiversifiedCollector {
    capacity: usize,
    inner_hits_per_parent: usize,
    parents: HashMap<u32, ParentEntry>,
    worst_parent: Option<(u32, f32, u32)>,
}

impl ParentDiversifiedCollector {
    /// Creates a collector retaining up to `capacity` distinct parent documents and up to
    /// `inner_hits_per_parent` (`>= 1`) best-scoring child chunks per parent.
    #[must_use]
    pub fn new(capacity: usize, inner_hits_per_parent: usize) -> Self {
        Self {
            capacity,
            inner_hits_per_parent: inner_hits_per_parent.max(1),
            parents: HashMap::with_capacity(capacity.min(1024)),
            worst_parent: None,
        }
    }

    /// Number of distinct parent documents currently retained.
    #[must_use]
    pub fn distinct_parents(&self) -> usize {
        self.parents.len()
    }

    /// Worst retained parent's best distance (`f32::INFINITY` while under `capacity`).
    #[inline]
    #[must_use]
    pub fn worst_best_dist(&self) -> f32 {
        if self.parents.len() < self.capacity {
            f32::INFINITY
        } else {
            self.worst_parent.map_or(f32::INFINITY, |(_, d, _)| d)
        }
    }

    /// Inserts a child chunk hit attributed to `parent_doc_id`.
    ///
    /// Returns `true` if the parent was newly added or its best distance improved.
    pub fn insert(
        &mut self,
        parent_doc_id: u32,
        child_vec_idx: u32,
        child_doc_id: u32,
        dist: f32,
        score: f32,
    ) -> bool {
        if self.capacity == 0 {
            return false;
        }
        if let Some(entry) = self.parents.get_mut(&parent_doc_id) {
            let prev_was_worst = self
                .worst_parent
                .is_some_and(|(wp, _, _)| wp == parent_doc_id);
            let improved = entry.record_child(
                child_vec_idx,
                child_doc_id,
                dist,
                score,
                self.inner_hits_per_parent,
            );
            if improved && prev_was_worst {
                self.recompute_worst();
            }
            return improved;
        }

        if self.parents.len() < self.capacity {
            self.parents.insert(
                parent_doc_id,
                ParentEntry::new(child_vec_idx, child_doc_id, dist, score),
            );
            self.update_worst_if_worse(parent_doc_id, dist, child_doc_id);
            return true;
        }

        let Some((worst_pid, worst_dist, worst_child)) = self.worst_parent else {
            return false;
        };
        let is_better = dist.total_cmp(&worst_dist) == std::cmp::Ordering::Less
            || (dist.to_bits() == worst_dist.to_bits() && child_doc_id < worst_child);
        if !is_better {
            return false;
        }
        self.parents.remove(&worst_pid);
        self.parents.insert(
            parent_doc_id,
            ParentEntry::new(child_vec_idx, child_doc_id, dist, score),
        );
        self.recompute_worst();
        true
    }

    /// Consumes the collector and returns up to `limit` distinct parents sorted by descending
    /// `best_score` (ties broken by ascending `parent_doc_id`).
    #[must_use]
    pub fn into_sorted_hits(self, limit: usize) -> Vec<ParentDiversifiedHit> {
        let mut out: Vec<ParentDiversifiedHit> = self
            .parents
            .into_iter()
            .map(|(parent_doc_id, entry)| ParentDiversifiedHit {
                parent_doc_id,
                best_child_vec_idx: entry.best_child_vec_idx,
                best_child_doc_id: entry.best_child_doc_id,
                best_score: entry.best_score,
                matched_children: entry.children,
            })
            .collect();
        out.sort_by(|a, b| {
            b.best_score
                .total_cmp(&a.best_score)
                .then_with(|| a.parent_doc_id.cmp(&b.parent_doc_id))
        });
        out.truncate(limit);
        out
    }

    fn update_worst_if_worse(&mut self, parent_doc_id: u32, dist: f32, child_doc_id: u32) {
        let replace = match self.worst_parent {
            None => true,
            Some((_, wd, wc)) => {
                dist.total_cmp(&wd) == std::cmp::Ordering::Greater
                    || (dist.to_bits() == wd.to_bits() && child_doc_id > wc)
            }
        };
        if replace {
            self.worst_parent = Some((parent_doc_id, dist, child_doc_id));
        }
    }

    fn recompute_worst(&mut self) {
        self.worst_parent = None;
        for (&pid, entry) in &self.parents {
            let replace = match self.worst_parent {
                None => true,
                Some((_, wd, wc)) => {
                    entry.best_dist.total_cmp(&wd) == std::cmp::Ordering::Greater
                        || (entry.best_dist.to_bits() == wd.to_bits()
                            && entry.best_child_doc_id > wc)
                }
            };
            if replace {
                self.worst_parent = Some((pid, entry.best_dist, entry.best_child_doc_id));
            }
        }
    }
}

impl HnswIndex {
    /// Performs parent-diversified nested k-NN search over `in_memory` HNSW, returning up to `k`
    /// distinct parent documents resolved via `parent_bitset.next_set_bit(child_doc_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_parent_diversified(
        &self,
        query: &[f32],
        doc_ids: &[u32],
        parent_bitset: ParentBitset<'_>,
        allowed_vec_indices: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
        inner_hits_per_parent: usize,
    ) -> QuorixResult<(Vec<ParentDiversifiedHit>, FilteredSearchStats)> {
        if let Some(cancel) = &params.base.cancel {
            cancel.check()?;
        }
        if query.len() != self.dim() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "nested k-NN query dim mismatch: expected {}, got {}",
                    self.dim(),
                    query.len()
                ),
            });
        }
        if doc_ids.len() != self.len() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "nested k-NN doc_ids length mismatch: expected {}, got {}",
                    self.len(),
                    doc_ids.len()
                ),
            });
        }

        let num_nodes = self.len();
        let limit = params.final_limit();
        if limit == 0 || num_nodes == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: 0,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }

        let eligible =
            allowed_vec_indices.map_or(num_nodes as u64, |bm| count_in_bounds(bm, num_nodes));
        if eligible == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: 0,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }

        let prepared = self.prepare_query_quorix(query)?;
        let metric = self.config().metric;
        let compiled = compile_and_validate_radial(query, params, metric)?;
        let store = self.store();

        if eligible as usize <= params.brute_force_threshold {
            let mut collector = ParentDiversifiedCollector::new(limit, inner_hits_per_parent);
            let mut dist_comps = 0usize;
            let mut checked = 0usize;
            let mut visit_idx = |vec_idx: u32| -> QuorixResult<()> {
                checked += 1;
                if checked.is_multiple_of(BRUTE_FORCE_CANCEL_INTERVAL)
                    && let Some(cancel) = &params.base.cancel
                {
                    cancel.check()?;
                }
                let child_doc_id = doc_ids[vec_idx as usize];
                let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id) else {
                    return Ok(());
                };
                let score = prepared.score(store, vec_idx as usize, metric);
                dist_comps += 1;
                if !score_matches_radial(
                    score,
                    metric,
                    params.radial,
                    params.score_transform,
                    compiled,
                ) {
                    return Ok(());
                }
                let dist = RadialConstraint::distance_from_score(score, metric);
                collector.insert(parent_doc_id, vec_idx, child_doc_id, dist, score);
                Ok(())
            };
            if let Some(bm) = allowed_vec_indices {
                for vec_idx in bm.iter() {
                    if vec_idx as usize >= num_nodes {
                        break;
                    }
                    visit_idx(vec_idx)?;
                }
            } else {
                for vec_idx in 0..num_nodes as u32 {
                    visit_idx(vec_idx)?;
                }
            }
            let mut hits = collector.into_sorted_hits(limit);
            translate_nested_hits(&mut hits, params.score_transform);
            return Ok((
                hits,
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: eligible,
                    distance_computations: dist_comps,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }

        let is_unfiltered = allowed_vec_indices.is_none_or(|bm| {
            eligible as usize == num_nodes && bm.contains_range(0..num_nodes as u32)
        });
        let strategy = if is_unfiltered {
            FilteredPlanStrategy::UnfilteredHnsw
        } else {
            FilteredPlanStrategy::AdaptiveAcorn1
        };
        let allowed_bits = allowed_vec_indices
            .filter(|_| !is_unfiltered)
            .map(|bm| DenseBitset::from_roaring(bm, num_nodes));
        let graph = self.graph();

        let selectivity = (eligible as f64 / num_nodes.max(1) as f64).clamp(0.01, 1.0);
        let adaptive_floor = if selectivity < 0.25 {
            (params.base.ef_search as f64 * 1.5).ceil() as usize
        } else if selectivity < 0.80 {
            (params.base.ef_search as f64 / selectivity.max(0.5)).ceil() as usize
        } else {
            params.base.ef_search
        };
        let ef_parents = params.base.ef_search.max(limit).max(adaptive_floor);
        let two_hop_threshold = if selectivity < 0.15 {
            graph.m()
        } else {
            graph.m() / 2
        };

        let mut collector = ParentDiversifiedCollector::new(ef_parents, inner_hits_per_parent);
        let mut visited = VisitedSet::new(num_nodes);
        let mut candidates = BinaryHeap::new();
        let mut stats = FilteredSearchStats {
            strategy,
            eligible_cardinality: eligible,
            distance_computations: 0,
            one_hop_checked: 0,
            two_hop_expansions: 0,
        };

        let is_allowed =
            |node: u32| -> bool { allowed_bits.as_ref().is_none_or(|bits| bits.contains(node)) };

        let (entry, entry_dist) =
            self.greedy_upper_descent(&prepared, &mut stats.distance_computations);
        visited.visit(entry);
        candidates.push(MinHeapItem(HeapItem {
            dist: entry_dist,
            node: entry,
        }));
        if is_allowed(entry) {
            let child_doc_id = doc_ids[entry as usize];
            if let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id) {
                let score = prepared.score(store, entry as usize, metric);
                if score_matches_radial(
                    score,
                    metric,
                    params.radial,
                    params.score_transform,
                    compiled,
                ) {
                    collector.insert(parent_doc_id, entry, child_doc_id, entry_dist, score);
                }
            }
        } else if let Some(bm) = allowed_vec_indices {
            let seed_count = ACORN_EXTRA_SEEDS.min(eligible as usize);
            let step = (eligible / seed_count as u64).max(1);
            for i in 0..seed_count {
                let rank = ((i as u64) * step).min(eligible - 1) as u32;
                if let Some(seed_node) = bm.select(rank)
                    && (seed_node as usize) < num_nodes
                    && visited.visit(seed_node)
                {
                    let d = prepared.distance(store, seed_node as usize, metric);
                    let score = prepared.score(store, seed_node as usize, metric);
                    stats.distance_computations += 1;
                    candidates.push(MinHeapItem(HeapItem {
                        dist: d,
                        node: seed_node,
                    }));
                    let child_doc_id = doc_ids[seed_node as usize];
                    if let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id)
                        && score_matches_radial(
                            score,
                            metric,
                            params.radial,
                            params.score_transform,
                            compiled,
                        )
                    {
                        collector.insert(parent_doc_id, seed_node, child_doc_id, d, score);
                    }
                }
            }
        }

        let mut popped = 0usize;
        let mut non_matching_bridges: Vec<(f32, u32)> = Vec::with_capacity(graph.m0());

        while let Some(MinHeapItem(top)) = candidates.pop() {
            popped += 1;
            if popped.is_multiple_of(CANCEL_POLL_INTERVAL)
                && let Some(cancel) = &params.base.cancel
            {
                cancel.check()?;
            }
            if collector.distinct_parents() >= ef_parents && top.dist > collector.worst_best_dist()
            {
                break;
            }
            if let Some(max_d) = radial_early_break_distance(params, metric, compiled)
                && collector.distinct_parents() >= limit
                && top.dist > max_d
            {
                break;
            }

            let neighbors = graph.neighbors_layer0(top.node);
            stats.one_hop_checked += neighbors.len();
            let mut passing_1hop = 0usize;
            for &nb1 in neighbors {
                if is_allowed(nb1) {
                    passing_1hop += 1;
                    if visited.visit(nb1) {
                        let d = prepared.distance(store, nb1 as usize, metric);
                        let score = prepared.score(store, nb1 as usize, metric);
                        stats.distance_computations += 1;
                        let worst_dist = collector.worst_best_dist();
                        if collector.distinct_parents() < ef_parents || d < worst_dist {
                            candidates.push(MinHeapItem(HeapItem { dist: d, node: nb1 }));
                        }
                        let child_doc_id = doc_ids[nb1 as usize];
                        if let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id)
                            && score_matches_radial(
                                score,
                                metric,
                                params.radial,
                                params.score_transform,
                                compiled,
                            )
                        {
                            collector.insert(parent_doc_id, nb1, child_doc_id, d, score);
                        }
                    }
                }
            }

            if !is_unfiltered {
                if passing_1hop < two_hop_threshold {
                    stats.two_hop_expansions += 1;
                    let mut added_2hop = 0usize;
                    for &nb1 in neighbors {
                        for &nb2 in graph.neighbors_layer0(nb1) {
                            if is_allowed(nb2) && visited.visit(nb2) {
                                let d = prepared.distance(store, nb2 as usize, metric);
                                let score = prepared.score(store, nb2 as usize, metric);
                                stats.distance_computations += 1;
                                let worst_dist = collector.worst_best_dist();
                                if collector.distinct_parents() < ef_parents || d < worst_dist {
                                    candidates.push(MinHeapItem(HeapItem { dist: d, node: nb2 }));
                                    added_2hop += 1;
                                }
                                let child_doc_id = doc_ids[nb2 as usize];
                                if let Some(parent_doc_id) =
                                    resolve_parent_doc(parent_bitset, child_doc_id)
                                    && score_matches_radial(
                                        score,
                                        metric,
                                        params.radial,
                                        params.score_transform,
                                        compiled,
                                    )
                                {
                                    collector.insert(parent_doc_id, nb2, child_doc_id, d, score);
                                }
                            }
                        }
                    }
                    if passing_1hop == 0
                        && added_2hop == 0
                        && collector.distinct_parents() < ef_parents
                    {
                        non_matching_bridges.clear();
                        for &nb1 in neighbors {
                            if !is_allowed(nb1) && visited.visit(nb1) {
                                let d = prepared.distance(store, nb1 as usize, metric);
                                stats.distance_computations += 1;
                                non_matching_bridges.push((d, nb1));
                            }
                        }
                        non_matching_bridges
                            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        for &(d, bridge) in
                            non_matching_bridges.iter().take(ACORN_MAX_BRIDGES_PER_POP)
                        {
                            candidates.push(MinHeapItem(HeapItem {
                                dist: d,
                                node: bridge,
                            }));
                        }
                    }
                } else {
                    for &nb1 in neighbors {
                        if !is_allowed(nb1) && visited.visit(nb1) {
                            let d = prepared.distance(store, nb1 as usize, metric);
                            stats.distance_computations += 1;
                            if collector.distinct_parents() < ef_parents
                                || d < collector.worst_best_dist()
                            {
                                candidates.push(MinHeapItem(HeapItem { dist: d, node: nb1 }));
                            }
                        }
                    }
                }
            }
        }

        let mut hits = collector.into_sorted_hits(limit);
        translate_nested_hits(&mut hits, params.score_transform);
        Ok((hits, stats))
    }
}

#[inline]
fn translate_nested_hits(
    hits: &mut [ParentDiversifiedHit],
    transform: Option<crate::scoring::ScoreTransform>,
) {
    if let Some(t) = transform {
        for hit in hits {
            hit.best_score = t.score_from_internal(hit.best_score);
            for child in &mut hit.matched_children {
                child.2 = t.score_from_internal(child.2);
            }
        }
    }
}

impl FastScanFlatStore {
    /// Performs parent-diversified nested k-NN search over 32-vector transposed FastScan blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn search_parent_diversified<F>(
        &self,
        query: &[f32],
        doc_ids: &[u32],
        parent_bitset: ParentBitset<'_>,
        k: usize,
        metric: DistanceMetric,
        backend: FastScanBackend,
        predicate: F,
        inner_hits_per_parent: usize,
    ) -> Result<Vec<ParentDiversifiedHit>, VectorError>
    where
        F: Fn(usize) -> bool,
    {
        if doc_ids.len() != self.len() {
            return Err(VectorError::InvalidFastScanLayout {
                reason: format!(
                    "doc_ids length ({}) does not match FastScan store length ({})",
                    doc_ids.len(),
                    self.len()
                ),
            });
        }
        let prepared = self.prepare_query_with_backend(query, backend)?;
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let scores = self.score_all_blocks(&prepared, metric);
        let mut collector = ParentDiversifiedCollector::new(k, inner_hits_per_parent);
        for (vec_idx, score) in scores.into_iter().enumerate() {
            if !predicate(vec_idx) {
                continue;
            }
            let child_doc_id = doc_ids[vec_idx];
            let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id) else {
                continue;
            };
            let dist = RadialConstraint::distance_from_score(score, metric);
            collector.insert(parent_doc_id, vec_idx as u32, child_doc_id, dist, score);
        }
        Ok(collector.into_sorted_hits(k))
    }
}
