//! Cost-based filtered k-NN planner (`<= 25K` exact SIMD brute-force vs adaptive ACORN-1)
//! with radial `min_score`/`max_distance` constraints and safe post-filtering.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::BinaryHeap;

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use roaring::RoaringBitmap;

use crate::DistanceMetric;
use crate::hnsw::config::HnswSearchParams;
use crate::hnsw::graph::{CANCEL_POLL_INTERVAL, HeapItem, HnswIndex, MinHeapItem, VisitedSet};
use crate::hnsw::store::HnswPreparedQuery;
use crate::scoring::{
    CompiledRadialThreshold, KnnSpaceType, ScoreTransform, validate_non_zero_f32,
};
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
};

/// Default cardinality threshold below or at which filtered k-NN switches to RoaringBitmap
/// + Exact SIMD Brute-Force (`15_000..=25_000` band).
pub const DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD: usize = 20_000;

/// Default upper bound on results returned by radial-only (`min_score`/`max_distance`) queries.
pub const DEFAULT_MAX_RADIAL_RESULTS: usize = 10_000;

/// Default upper cap on automatically inflated `ef_search` under deletes.
pub const DEFAULT_MAX_EF_INFLATION: usize = 2048;

const BRUTE_FORCE_CANCEL_INTERVAL: usize = 1024;
const ACORN_EXTRA_SEEDS: usize = 8;
const ACORN_MAX_BRIDGES_PER_POP: usize = 4;

/// Inflates `ef_search` to compensate for deleted/tombstoned vectors: `ceil(ef_search / (1 - del_ratio))`.
///
/// Handles `del_ratio <= 0.0`, `>= 1.0`, and non-finite values safely without shrinking below
/// `ef_search` and caps the inflated value at `max_cap.max(ef_search)`.
#[must_use]
pub fn inflate_ef_search_for_deletes(ef_search: usize, del_ratio: f64, max_cap: usize) -> usize {
    if ef_search == 0 {
        return 0;
    }
    let effective_cap = max_cap.max(ef_search);
    if !del_ratio.is_finite() || del_ratio <= 0.0 {
        return ef_search;
    }
    if del_ratio >= 1.0 {
        return effective_cap;
    }
    let survival = (1.0 - del_ratio).max(f64::EPSILON);
    let inflated = (ef_search as f64 / survival).ceil();
    if !inflated.is_finite() || inflated >= effective_cap as f64 {
        effective_cap
    } else {
        (inflated as usize).max(ef_search).min(effective_cap)
    }
}

/// Execution strategy selected by the cost-based filtered k-NN planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilteredPlanStrategy {
    /// RoaringBitmap iteration + Exact SIMD Brute-Force (`<= brute_force_threshold`).
    ExactBruteForce,
    /// Adaptive ACORN-1 graph traversal expanding 2-hop neighbors when passing 1-hop `< M / 2`.
    AdaptiveAcorn1,
    /// Unfiltered HNSW traversal when every indexed vector is eligible.
    UnfilteredHnsw,
}

/// Radial filtering predicate matching OpenSearch 3.10.1 `min_score` / `max_distance` semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RadialConstraint {
    /// Keep hits whose similarity/score is `>= min_score`.
    MinScore(f32),
    /// Keep hits whose metric distance (`L2²`, `-IP`, or `1 - cosine`) is `<= max_distance`.
    MaxDistance(f32),
}

impl RadialConstraint {
    /// Evaluates whether a higher-is-better `score` under `metric` satisfies this constraint.
    #[inline]
    #[must_use]
    pub fn matches_score(self, score: f32, metric: DistanceMetric) -> bool {
        if !score.is_finite() {
            return false;
        }
        match self {
            Self::MinScore(min) => score >= min,
            Self::MaxDistance(max) => Self::distance_from_score(score, metric) <= max,
        }
    }

    /// Converts a higher-is-better `score` to the corresponding lower-is-better metric distance.
    #[inline]
    #[must_use]
    pub fn distance_from_score(score: f32, metric: DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::L2 | DistanceMetric::InnerProduct => -score,
            DistanceMetric::Cosine => 1.0 - score,
        }
    }
}

/// Filter evaluation timing for user-supplied k-NN predicates.
///
/// Mandatory `SecurityContext` DLS and `.del` tombstones are ALWAYS enforced as pre-filters
/// regardless of this mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterExecutionMode {
    /// Apply `user_filter` before graph candidate evaluation (default).
    #[default]
    PreFilter,
    /// Evaluate top candidates under mandatory live+DLS first, then filter by `user_filter`.
    PostFilter,
}

/// Parameters controlling filtered k-NN planning, radial filtering, and post-filtering.
#[derive(Debug, Clone)]
pub struct FilteredSearchParams {
    /// Base HNSW search parameters (`k`, `ef_search`, `oversample_factor`, `cancel`).
    pub base: HnswSearchParams,
    /// Maximum filtered cardinality handled by [`FilteredPlanStrategy::ExactBruteForce`].
    pub brute_force_threshold: usize,
    /// Optional radial `min_score` or `max_distance` constraint.
    pub radial: Option<RadialConstraint>,
    /// Pre-filter vs post-filter mode for user predicates (DLS is always pre-filtered).
    pub filter_mode: FilterExecutionMode,
    /// Maximum number of hits returned for radial-only searches (`k == 0` with `radial.is_some()`).
    pub max_radial_results: usize,
    /// Optional OpenSearch 3.10.1 engine-specific score transform and radial compiler.
    pub score_transform: Option<ScoreTransform>,
    /// Optional segment tombstone/delete ratio (`0.0..=1.0`) used for automatic `ef_search`
    /// inflation without conflating user filters with segment deletes.
    pub delete_ratio: Option<f64>,
    /// Optional explicit upper cap on automatically inflated `ef_search`.
    /// Defaults to `(4 * ef_search).min(num_nodes.min(DEFAULT_MAX_EF_INFLATION))`.
    pub max_ef_inflation: Option<usize>,
}

impl FilteredSearchParams {
    /// Creates default pre-filtered parameters for top-`k` search.
    #[must_use]
    pub fn new(k: usize) -> Self {
        Self {
            base: HnswSearchParams::new(k),
            brute_force_threshold: DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD,
            radial: None,
            filter_mode: FilterExecutionMode::PreFilter,
            max_radial_results: DEFAULT_MAX_RADIAL_RESULTS,
            score_transform: None,
            delete_ratio: None,
            max_ef_inflation: None,
        }
    }

    /// Creates parameters for a radial-only search bounded by [`DEFAULT_MAX_RADIAL_RESULTS`].
    #[must_use]
    pub fn radial_only(radial: RadialConstraint) -> Self {
        Self {
            base: HnswSearchParams::new(0).with_ef_search(256),
            brute_force_threshold: DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD,
            radial: Some(radial),
            filter_mode: FilterExecutionMode::PreFilter,
            max_radial_results: DEFAULT_MAX_RADIAL_RESULTS,
            score_transform: None,
            delete_ratio: None,
            max_ef_inflation: None,
        }
    }

    /// Overrides `ef_search`.
    #[must_use]
    pub fn with_ef_search(mut self, ef_search: usize) -> Self {
        self.base.ef_search = ef_search;
        self
    }

    /// Overrides `oversample_factor`.
    #[must_use]
    pub fn with_oversample_factor(mut self, oversample_factor: f32) -> Self {
        self.base.oversample_factor = oversample_factor;
        self
    }

    /// Overrides the exact brute-force cardinality switch threshold.
    #[must_use]
    pub fn with_brute_force_threshold(mut self, threshold: usize) -> Self {
        self.brute_force_threshold = threshold;
        self
    }

    /// Attaches a [`RadialConstraint`].
    #[must_use]
    pub fn with_radial(mut self, radial: RadialConstraint) -> Self {
        self.radial = Some(radial);
        self
    }

    /// Sets [`FilterExecutionMode`].
    #[must_use]
    pub fn with_filter_mode(mut self, filter_mode: FilterExecutionMode) -> Self {
        self.filter_mode = filter_mode;
        self
    }

    /// Sets the result cap for radial-only searches.
    #[must_use]
    pub fn with_max_radial_results(mut self, max_radial_results: usize) -> Self {
        self.max_radial_results = max_radial_results;
        self
    }

    /// Attaches a cooperative [`CancellationToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.base.cancel = Some(cancel);
        self
    }

    /// Attaches an OpenSearch 3.10.1 [`ScoreTransform`] for engine-parity scoring and radial
    /// threshold inversion.
    #[must_use]
    pub fn with_score_transform(mut self, transform: ScoreTransform) -> Self {
        self.score_transform = Some(transform);
        self
    }

    /// Sets the explicit segment tombstone/delete ratio (`0.0..=1.0`) for `ef_search` inflation.
    #[must_use]
    pub fn with_delete_ratio(mut self, delete_ratio: f64) -> Self {
        self.delete_ratio = Some(delete_ratio);
        self
    }

    /// Sets an explicit upper cap for automatic `ef_search` inflation under deletes.
    #[must_use]
    pub fn with_max_ef_inflation(mut self, max_ef_inflation: usize) -> Self {
        self.max_ef_inflation = Some(max_ef_inflation);
        self
    }

    /// Returns whether this query is radial-only (`k == 0 && radial.is_some()`).
    #[inline]
    #[must_use]
    pub const fn is_radial_only(&self) -> bool {
        self.base.k == 0 && self.radial.is_some()
    }

    /// Final hit count requested by the caller (before Stage-2 oversampling).
    #[inline]
    #[must_use]
    pub fn final_limit(&self) -> usize {
        if self.is_radial_only() {
            self.max_radial_results
        } else {
            self.base.k
        }
    }

    /// Stage-1 candidate limit (`>= final_limit` when oversampling).
    #[inline]
    #[must_use]
    pub fn stage1_candidates(&self) -> usize {
        if self.is_radial_only() {
            self.max_radial_results
        } else {
            self.base.candidate_limit()
        }
    }
}

/// Execution telemetry emitted by filtered k-NN planners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilteredSearchStats {
    /// Selected execution strategy.
    pub strategy: FilteredPlanStrategy,
    /// Number of eligible vectors passing the pre-filter bitmap.
    pub eligible_cardinality: u64,
    /// Distance/score evaluations executed.
    pub distance_computations: usize,
    /// Number of 1-hop adjacency slots inspected during ACORN-1 / HNSW traversal.
    pub one_hop_checked: usize,
    /// Number of nodes that triggered adaptive 2-hop ACORN-1 expansion.
    pub two_hop_expansions: usize,
}

impl FilteredSearchStats {
    #[inline]
    const fn empty(strategy: FilteredPlanStrategy, eligible_cardinality: u64) -> Self {
        Self {
            strategy,
            eligible_cardinality,
            distance_computations: 0,
            one_hop_checked: 0,
            two_hop_expansions: 0,
        }
    }
}

pub(crate) struct DenseBitset {
    words: Vec<u64>,
}

impl DenseBitset {
    pub(crate) fn from_roaring(bitmap: &RoaringBitmap, num_nodes: usize) -> Self {
        let mut words = vec![0u64; num_nodes.div_ceil(64)];
        for id in bitmap.iter() {
            let idx = id as usize;
            if idx >= num_nodes {
                break;
            }
            words[idx / 64] |= 1u64 << (idx % 64);
        }
        Self { words }
    }

    #[inline]
    pub(crate) fn contains(&self, node: u32) -> bool {
        let idx = node as usize;
        let word_idx = idx / 64;
        if word_idx >= self.words.len() {
            return false;
        }
        (self.words[word_idx] & (1u64 << (idx % 64))) != 0
    }
}

impl HnswIndex {
    /// Runs cost-based pre-filtered k-NN search over the hot quantized store.
    ///
    /// - `allowed_vec_indices.len() <= brute_force_threshold` -> [`FilteredPlanStrategy::ExactBruteForce`]
    /// - all vectors eligible -> [`FilteredPlanStrategy::UnfilteredHnsw`]
    /// - otherwise -> [`FilteredPlanStrategy::AdaptiveAcorn1`]
    pub fn search_filtered(
        &self,
        query: &[f32],
        allowed_vec_indices: &RoaringBitmap,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        self.search_filtered_with_raw_fp32(query, allowed_vec_indices, None, params)
    }

    /// Scores a single graph node directly against `query` without traversing the HNSW graph.
    pub fn score_node(
        &self,
        query: &[f32],
        vec_idx: u32,
        score_transform: Option<ScoreTransform>,
    ) -> QuorixResult<Option<f32>> {
        if vec_idx as usize >= self.len() {
            return Ok(None);
        }
        if query.len() != self.dim() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "k-NN query dim mismatch: expected {}, got {}",
                    self.dim(),
                    query.len()
                ),
            });
        }
        let metric = self.config().metric;
        if let Some(t) = score_transform {
            t.validate()?;
            if t.space_type == KnnSpaceType::CosineSimil {
                validate_non_zero_f32(query, "query")?;
            }
        }
        let internal =
            self.prepare_query_quorix(query)?
                .score(self.store(), vec_idx as usize, metric);
        Ok(Some(
            score_transform.map_or(internal, |t| t.score_from_internal(internal)),
        ))
    }

    /// Runs cost-based pre-filtered k-NN search, optionally scoring `raw_fp32` directly in
    /// exact FP32 SIMD for brute-force and Stage-2 rescoring of ACORN-1 / HNSW candidates.
    pub fn search_filtered_with_raw_fp32(
        &self,
        query: &[f32],
        allowed_vec_indices: &RoaringBitmap,
        raw_fp32: Option<&[f32]>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        if let Some(cancel) = &params.base.cancel {
            cancel.check()?;
        }
        if query.len() != self.dim() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "filtered k-NN query dim mismatch: expected {}, got {}",
                    self.dim(),
                    query.len()
                ),
            });
        }
        if let Some(flat) = raw_fp32 {
            let expected = self.len().saturating_mul(self.dim());
            if flat.len() != expected {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "raw_fp32 length mismatch: expected {expected}, got {}",
                        flat.len()
                    ),
                });
            }
        }

        let metric = self.config().metric;
        let compiled = compile_and_validate_radial(query, params, metric)?;

        let num_nodes = self.len();
        let target = params.stage1_candidates();
        if target == 0 || num_nodes == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats::empty(FilteredPlanStrategy::ExactBruteForce, 0),
            ));
        }

        let eligible = count_in_bounds(allowed_vec_indices, num_nodes);
        if eligible == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats::empty(FilteredPlanStrategy::ExactBruteForce, 0),
            ));
        }

        if eligible as usize <= params.brute_force_threshold {
            return self.exec_exact_brute_force(
                query,
                allowed_vec_indices,
                eligible,
                raw_fp32,
                target,
                params,
                compiled,
            );
        }

        let allow_early_radial_break = raw_fp32.is_none();
        let is_unfiltered = eligible as usize == num_nodes
            && allowed_vec_indices.contains_range(0..num_nodes as u32);
        let (mut hits, stats) = if is_unfiltered {
            self.exec_unfiltered_hnsw(
                query,
                eligible,
                target,
                params,
                compiled,
                allow_early_radial_break,
            )?
        } else {
            self.exec_adaptive_acorn1(
                query,
                allowed_vec_indices,
                eligible,
                target,
                params,
                compiled,
                allow_early_radial_break,
            )?
        };

        if let Some(flat) = raw_fp32 {
            hits = rescore_in_memory_fp32(
                query,
                &hits,
                flat,
                self.dim(),
                metric,
                params.radial,
                params.score_transform,
                compiled,
                params.final_limit(),
            );
        } else {
            apply_radial_and_sort(
                &mut hits,
                metric,
                params.radial,
                params.score_transform,
                compiled,
                target,
            );
        }

        translate_hit_scores(&mut hits, params.score_transform);
        Ok((hits, stats))
    }

    /// Executes post-filtered k-NN search while strictly preserving `mandatory_live_and_dls`
    /// as a hard pre-filter (DLS and tombstones are NEVER bypassed).
    pub fn search_post_filtered(
        &self,
        query: &[f32],
        mandatory_live_and_dls: &RoaringBitmap,
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        let metric = self.config().metric;
        let compiled = compile_and_validate_radial(query, params, metric)?;
        // Fetch candidates in untransformed internal score space without applying radial
        // filtering prematurely, so scores are translated strictly once after post-filtering.
        let mut pre_params = params.clone();
        pre_params.filter_mode = FilterExecutionMode::PreFilter;
        pre_params.score_transform = None;
        pre_params.radial = None;
        let (mut candidates, stats) =
            self.search_filtered(query, mandatory_live_and_dls, &pre_params)?;
        if let Some(filter) = user_filter {
            candidates.retain(|&(vec_idx, _)| filter.contains(vec_idx));
        }
        apply_radial_and_sort(
            &mut candidates,
            metric,
            params.radial,
            params.score_transform,
            compiled,
            params.final_limit(),
        );
        translate_hit_scores(&mut candidates, params.score_transform);
        Ok((candidates, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_exact_brute_force(
        &self,
        query: &[f32],
        allowed: &RoaringBitmap,
        eligible: u64,
        raw_fp32: Option<&[f32]>,
        target: usize,
        params: &FilteredSearchParams,
        compiled: Option<CompiledRadialThreshold>,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        let num_nodes = self.len() as u32;
        let metric = self.config().metric;
        let dim = self.dim();
        let exact_backend = ExactSimdBackend::detect();
        let prepared = if raw_fp32.is_none() {
            Some(self.prepare_query_quorix(query)?)
        } else {
            None
        };
        let keep_cap = if raw_fp32.is_some() {
            params.final_limit()
        } else {
            target
        };

        let mut heap: BinaryHeap<MinHeapItem> = BinaryHeap::with_capacity(keep_cap.min(4096) + 1);
        let mut stats = FilteredSearchStats::empty(FilteredPlanStrategy::ExactBruteForce, eligible);
        let mut checked = 0usize;

        for vec_idx in allowed.iter() {
            if vec_idx >= num_nodes {
                break;
            }
            checked += 1;
            if checked.is_multiple_of(BRUTE_FORCE_CANCEL_INTERVAL)
                && let Some(cancel) = &params.base.cancel
            {
                cancel.check()?;
            }
            let score = if let Some(flat) = raw_fp32 {
                let row = &flat[vec_idx as usize * dim..(vec_idx as usize + 1) * dim];
                exact_score_f32(query, row, metric, exact_backend)
            } else {
                prepared
                    .as_ref()
                    .expect("prepared query initialized when raw_fp32 is None")
                    .score(self.store(), vec_idx as usize, metric)
            };
            stats.distance_computations += 1;
            if !score_matches_radial(
                score,
                metric,
                params.radial,
                params.score_transform,
                compiled,
            ) {
                continue;
            }
            // MinHeapItem pops the largest `dist` first; here `dist = score` so popping removes
            // the worst (lowest-score) entry while retaining the highest `keep_cap` scores.
            let item = MinHeapItem(HeapItem {
                dist: score,
                node: vec_idx,
            });
            if heap.len() < keep_cap {
                heap.push(item);
            } else if let Some(worst) = heap.peek()
                && compare_score_desc(item.0, worst.0)
            {
                heap.pop();
                heap.push(item);
            }
        }

        let mut out: Vec<(u32, f32)> = heap
            .into_iter()
            .map(|MinHeapItem(it)| (it.node, it.dist))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(keep_cap);
        translate_hit_scores(&mut out, params.score_transform);
        Ok((out, stats))
    }

    fn exec_unfiltered_hnsw(
        &self,
        query: &[f32],
        eligible: u64,
        target: usize,
        params: &FilteredSearchParams,
        compiled: Option<CompiledRadialThreshold>,
        allow_early_radial_break: bool,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        let prepared = self.prepare_query_quorix(query)?;
        let metric = self.config().metric;
        let graph = self.graph();
        let store = self.store();
        let mut stats = FilteredSearchStats::empty(FilteredPlanStrategy::UnfilteredHnsw, eligible);

        let (mut curr, mut curr_dist) =
            self.greedy_upper_descent(&prepared, &mut stats.distance_computations);
        let base_ef = if let Some(del_ratio) = params.delete_ratio {
            let default_cap = params
                .base
                .ef_search
                .saturating_mul(4)
                .min(self.len().min(DEFAULT_MAX_EF_INFLATION))
                .max(params.base.ef_search);
            inflate_ef_search_for_deletes(
                params.base.ef_search,
                del_ratio,
                params.max_ef_inflation.unwrap_or(default_cap),
            )
        } else {
            params.base.ef_search
        };
        let ef = base_ef.max(target);
        let mut visited = VisitedSet::new(self.len());
        visited.visit(curr);

        let mut candidates = BinaryHeap::new();
        let mut best: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef + 1);
        candidates.push(MinHeapItem(HeapItem {
            dist: curr_dist,
            node: curr,
        }));
        best.push(HeapItem {
            dist: curr_dist,
            node: curr,
        });

        let mut popped = 0usize;
        while let Some(MinHeapItem(top)) = candidates.pop() {
            popped += 1;
            if popped.is_multiple_of(CANCEL_POLL_INTERVAL)
                && let Some(cancel) = &params.base.cancel
            {
                cancel.check()?;
            }
            if best.len() >= ef
                && let Some(worst) = best.peek()
                && top.dist > worst.dist
            {
                break;
            }
            if allow_early_radial_break
                && let Some(max_d) = radial_early_break_distance(params, metric, compiled)
                && best.len() >= target
                && top.dist > max_d
            {
                break;
            }
            let nbs = graph.neighbors_layer0(top.node);
            stats.one_hop_checked += nbs.len();
            for &nb in nbs {
                if !visited.visit(nb) {
                    continue;
                }
                curr = nb;
                curr_dist = prepared.distance(store, curr as usize, metric);
                stats.distance_computations += 1;
                let worst_dist = best.peek().map_or(f32::INFINITY, |w| w.dist);
                if best.len() < ef || curr_dist < worst_dist {
                    candidates.push(MinHeapItem(HeapItem {
                        dist: curr_dist,
                        node: curr,
                    }));
                    best.push(HeapItem {
                        dist: curr_dist,
                        node: curr,
                    });
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }

        let out: Vec<(u32, f32)> = best
            .into_iter()
            .map(|it| (it.node, prepared.score(store, it.node as usize, metric)))
            .collect();
        Ok((out, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_adaptive_acorn1(
        &self,
        query: &[f32],
        allowed: &RoaringBitmap,
        eligible: u64,
        target: usize,
        params: &FilteredSearchParams,
        compiled: Option<CompiledRadialThreshold>,
        allow_early_radial_break: bool,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        let num_nodes = self.len();
        let metric = self.config().metric;
        let graph = self.graph();
        let store = self.store();
        let prepared = self.prepare_query_quorix(query)?;
        let allowed_bits = DenseBitset::from_roaring(allowed, num_nodes);
        let mut stats = FilteredSearchStats::empty(FilteredPlanStrategy::AdaptiveAcorn1, eligible);

        let selectivity = (eligible as f64 / num_nodes.max(1) as f64).clamp(0.01, 1.0);
        let effective_del_ratio = params
            .delete_ratio
            .unwrap_or_else(|| 1.0 - (eligible as f64 / num_nodes.max(1) as f64));
        let default_cap = params
            .base
            .ef_search
            .saturating_mul(4)
            .min(num_nodes.min(DEFAULT_MAX_EF_INFLATION))
            .max(params.base.ef_search);
        let inflated_ef = inflate_ef_search_for_deletes(
            params.base.ef_search,
            effective_del_ratio,
            params.max_ef_inflation.unwrap_or(default_cap),
        );
        let adaptive_floor = if selectivity < 0.25 {
            (params.base.ef_search as f64 * 1.5).ceil() as usize
        } else if selectivity < 0.80 {
            (params.base.ef_search as f64 / selectivity.max(0.5)).ceil() as usize
        } else {
            params.base.ef_search
        };
        let ef_eff = inflated_ef.max(target).max(adaptive_floor);
        let two_hop_threshold = if selectivity < 0.15 {
            graph.m()
        } else {
            graph.m() / 2
        };

        let mut visited = VisitedSet::new(num_nodes);
        let mut candidates = BinaryHeap::new();
        let mut results: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef_eff + 1);

        let (entry, entry_dist) =
            self.greedy_upper_descent(&prepared, &mut stats.distance_computations);
        visited.visit(entry);
        candidates.push(MinHeapItem(HeapItem {
            dist: entry_dist,
            node: entry,
        }));
        if allowed_bits.contains(entry) {
            results.push(HeapItem {
                dist: entry_dist,
                node: entry,
            });
        } else {
            // Seed evenly spaced eligible nodes so traversal never stalls in a non-matching basin.
            let seed_count = ACORN_EXTRA_SEEDS.min(eligible as usize);
            let step = (eligible / seed_count as u64).max(1);
            for i in 0..seed_count {
                let rank = ((i as u64) * step).min(eligible - 1) as u32;
                if let Some(seed_node) = allowed.select(rank)
                    && (seed_node as usize) < num_nodes
                    && visited.visit(seed_node)
                {
                    let d = prepared.distance(store, seed_node as usize, metric);
                    stats.distance_computations += 1;
                    let item = HeapItem {
                        dist: d,
                        node: seed_node,
                    };
                    candidates.push(MinHeapItem(item));
                    push_bounded_max(&mut results, item, ef_eff);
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
            if results.len() >= ef_eff
                && let Some(worst) = results.peek()
                && top.dist > worst.dist
            {
                break;
            }
            if allow_early_radial_break
                && let Some(max_d) = radial_early_break_distance(params, metric, compiled)
                && results.len() >= target
                && top.dist > max_d
            {
                break;
            }

            let neighbors = graph.neighbors_layer0(top.node);
            stats.one_hop_checked += neighbors.len();
            let mut passing_1hop = 0usize;
            for &nb1 in neighbors {
                if allowed_bits.contains(nb1) {
                    passing_1hop += 1;
                    if visited.visit(nb1) {
                        let d = prepared.distance(store, nb1 as usize, metric);
                        stats.distance_computations += 1;
                        let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                        if results.len() < ef_eff || d < worst_dist {
                            let item = HeapItem { dist: d, node: nb1 };
                            candidates.push(MinHeapItem(item));
                            push_bounded_max(&mut results, item, ef_eff);
                        }
                    }
                }
            }

            if passing_1hop < two_hop_threshold {
                stats.two_hop_expansions += 1;
                let mut added_2hop = 0usize;
                for &nb1 in neighbors {
                    for &nb2 in graph.neighbors_layer0(nb1) {
                        if allowed_bits.contains(nb2) && visited.visit(nb2) {
                            let d = prepared.distance(store, nb2 as usize, metric);
                            stats.distance_computations += 1;
                            let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                            if results.len() < ef_eff || d < worst_dist {
                                let item = HeapItem { dist: d, node: nb2 };
                                candidates.push(MinHeapItem(item));
                                push_bounded_max(&mut results, item, ef_eff);
                                added_2hop += 1;
                            }
                        }
                    }
                }

                // Disconnection fallback: enqueue closest unvisited non-matching 1-hop bridges
                // strictly into `candidates` (NEVER into `results`).
                if passing_1hop == 0 && added_2hop == 0 && results.len() < ef_eff {
                    non_matching_bridges.clear();
                    for &nb1 in neighbors {
                        if !allowed_bits.contains(nb1) && visited.visit(nb1) {
                            let d = prepared.distance(store, nb1 as usize, metric);
                            stats.distance_computations += 1;
                            non_matching_bridges.push((d, nb1));
                        }
                    }
                    non_matching_bridges
                        .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    for &(d, bridge) in non_matching_bridges.iter().take(ACORN_MAX_BRIDGES_PER_POP)
                    {
                        candidates.push(MinHeapItem(HeapItem {
                            dist: d,
                            node: bridge,
                        }));
                    }
                }
            } else {
                // High-selectivity path: walk through closer non-matching 1-hop highway nodes
                // strictly in `candidates` (NEVER inserting them into `results`) so graph
                // connectivity is not halved when 2-hop expansion does not fire.
                for &nb1 in neighbors {
                    if !allowed_bits.contains(nb1) && visited.visit(nb1) {
                        let d = prepared.distance(store, nb1 as usize, metric);
                        stats.distance_computations += 1;
                        let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                        if results.len() < ef_eff || d < worst_dist {
                            candidates.push(MinHeapItem(HeapItem { dist: d, node: nb1 }));
                        }
                    }
                }
            }
        }

        let out: Vec<(u32, f32)> = results
            .into_iter()
            .map(|it| (it.node, prepared.score(store, it.node as usize, metric)))
            .collect();
        Ok((out, stats))
    }

    pub(crate) fn prepare_query_quorix(&self, query: &[f32]) -> QuorixResult<HnswPreparedQuery> {
        self.store()
            .prepare_query(query)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: err.to_string(),
            })
    }

    pub(crate) fn greedy_upper_descent(
        &self,
        prepared: &HnswPreparedQuery,
        dist_counter: &mut usize,
    ) -> (u32, f32) {
        let graph = self.graph();
        let store = self.store();
        let metric = self.config().metric;
        let mut curr = graph.entry_point();
        let mut curr_dist = prepared.distance(store, curr as usize, metric);
        *dist_counter += 1;

        for level in (1..=graph.max_level()).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in graph.neighbors(curr, level) {
                    let d = prepared.distance(store, nb as usize, metric);
                    *dist_counter += 1;
                    if d < curr_dist {
                        curr_dist = d;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }
        (curr, curr_dist)
    }
}

#[inline]
pub(crate) fn count_in_bounds(bitmap: &RoaringBitmap, num_nodes: usize) -> u64 {
    if num_nodes == 0 {
        return 0;
    }
    let last = num_nodes as u32;
    if bitmap.max().is_none_or(|m| m < last) {
        bitmap.len()
    } else {
        bitmap.range_cardinality(0..last)
    }
}

#[inline]
fn push_bounded_max(heap: &mut BinaryHeap<HeapItem>, item: HeapItem, cap: usize) {
    heap.push(item);
    if heap.len() > cap {
        heap.pop();
    }
}

#[inline]
fn compare_score_desc(candidate: HeapItem, worst: HeapItem) -> bool {
    match candidate.dist.total_cmp(&worst.dist) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Equal => candidate.node < worst.node,
        std::cmp::Ordering::Less => false,
    }
}

#[inline]
fn exact_score_f32(
    query: &[f32],
    row: &[f32],
    metric: DistanceMetric,
    backend: ExactSimdBackend,
) -> f32 {
    match metric {
        DistanceMetric::L2 => -l2_squared_f32_simd(query, row, backend),
        DistanceMetric::InnerProduct => dot_f32_simd(query, row, backend),
        DistanceMetric::Cosine => cosine_similarity_f32_simd(query, row, backend),
    }
}

#[allow(clippy::too_many_arguments)]
fn rescore_in_memory_fp32(
    query: &[f32],
    candidates: &[(u32, f32)],
    raw_fp32: &[f32],
    dim: usize,
    metric: DistanceMetric,
    radial: Option<RadialConstraint>,
    transform: Option<ScoreTransform>,
    compiled: Option<CompiledRadialThreshold>,
    limit: usize,
) -> Vec<(u32, f32)> {
    let backend = ExactSimdBackend::detect();
    let mut out = Vec::with_capacity(candidates.len());
    for &(vec_idx, _) in candidates {
        let row = &raw_fp32[vec_idx as usize * dim..(vec_idx as usize + 1) * dim];
        let score = exact_score_f32(query, row, metric, backend);
        if score_matches_radial(score, metric, radial, transform, compiled) {
            out.push((vec_idx, score));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(limit);
    out
}

fn apply_radial_and_sort(
    hits: &mut Vec<(u32, f32)>,
    metric: DistanceMetric,
    radial: Option<RadialConstraint>,
    transform: Option<ScoreTransform>,
    compiled: Option<CompiledRadialThreshold>,
    limit: usize,
) {
    if radial.is_some() {
        hits.retain(|&(_, score)| score_matches_radial(score, metric, radial, transform, compiled));
    }
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hits.truncate(limit);
}

pub(crate) fn compile_and_validate_radial(
    query: &[f32],
    params: &FilteredSearchParams,
    metric: DistanceMetric,
) -> QuorixResult<Option<CompiledRadialThreshold>> {
    let Some(transform) = params.score_transform else {
        return Ok(None);
    };
    transform.validate()?;
    if transform.internal_metric() != Some(metric) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "score_transform space type [{}] does not match vector index metric [{metric:?}]",
                transform.space_type.as_str()
            ),
        });
    }
    if transform.space_type == KnnSpaceType::CosineSimil {
        validate_non_zero_f32(query, "query")?;
    }
    match params.radial {
        Some(radial) => transform.compile_radial(radial).map(Some),
        None => Ok(None),
    }
}

#[inline]
pub(crate) fn score_matches_radial(
    internal_score: f32,
    metric: DistanceMetric,
    radial: Option<RadialConstraint>,
    transform: Option<ScoreTransform>,
    compiled: Option<CompiledRadialThreshold>,
) -> bool {
    match (compiled, transform, radial) {
        (Some(c), Some(t), _) => c.matches_internal_score(internal_score, t),
        (None, _, Some(r)) => r.matches_score(internal_score, metric),
        _ => true,
    }
}

#[inline]
pub(crate) fn radial_early_break_distance(
    params: &FilteredSearchParams,
    metric: DistanceMetric,
    compiled: Option<CompiledRadialThreshold>,
) -> Option<f32> {
    if let Some(c) = compiled {
        return Some(c.max_internal_graph_distance(metric));
    }
    if params.score_transform.is_none()
        && let Some(RadialConstraint::MaxDistance(max_d)) = params.radial
    {
        return Some(max_d);
    }
    None
}

#[inline]
fn translate_hit_scores(hits: &mut [(u32, f32)], transform: Option<ScoreTransform>) {
    if let Some(t) = transform {
        for &mut (_, ref mut score) in hits {
            *score = t.score_from_internal(*score);
        }
    }
}
