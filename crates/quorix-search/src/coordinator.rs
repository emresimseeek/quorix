//! Concurrent single-shard search coordinator.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Instant;

use bytes::Bytes;
use quorix_common::{
    BitsetView, BoxFuture, CancellationToken, InternalSystemPrivilege, MemoryReservation, PoolKind,
    QuorixError, QuorixResult, SecurityContext, SegmentUlid, ThreadPoolRegistry,
};
use quorix_index::{BkdKeyKind, BkdRangeQuery, ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::parallel::{InFlightSearchGuard, adaptive_worker_count, parallel_run_workers};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, HybridDocHit, HybridFusionConfig, HybridQuery, MICRO_BATCH_DOCS,
    MICRO_BATCH_WORDS, PARALLEL_MIN_SEGMENT_DOCS, PreparedShardPlan, Query, QueryExecOptions,
    RangeQuery, ScorePruning, TopKSearchOptions, TotalHits, TotalHitsRelation, TrackTotalHits,
    WindowGate, execute_query_to_bitset, execute_top_k_on_shard, fuse_subquery_hits,
    normalize_range_for_segment, numeric_term_to_bkd_exact, parallel_map_indices,
    parallel_worker_count, query_can_match_segment,
};

use crate::collapse::{GroupedHits, group_key, keep_first_of_group};
use crate::explain::explain_hit;
use crate::numeric_type::NumericCast;
use crate::request::{CountRequest, SearchRequest, SortField, SortMissing, SortOrder, SortSpec};
use crate::response::{CountResponse, SearchHitDocument, SearchResponse, SortValue};
use crate::sort::{
    RescoreStep, SegmentIdResolver, SortCandidate, apply_missing_sort_sentinels,
    cast_custom_missing, compare_candidates, compare_id_to_key, compare_key_prefix,
    compare_sort_value, effective_sort_specs, effective_sort_specs_with_shard_doc,
    extract_docvalue_fields, extract_script_fields_with_source_sec,
    extract_window_sort_keys_deferring_ids, is_after_cursor, is_fast_score_only_sort,
    is_id_sort_spec, normalize_search_after_missing_sentinels, sort_needs_score,
    validate_search_after,
};
use crate::source_filter::SourceProjector;
use crate::tasks::{ACTION_SEARCH, TASK_TYPE_TRANSPORT, TaskRegistry, TaskSpec};

/// Outcome of the borrowed `_id` check for one document.
enum IdVerdict {
    BeforeCursor,
    NotCompetitive,
    Resolve(String),
}

/// One index of a search: the segments it owns and the request adapted to its mapping.
#[derive(Debug, Clone)]
pub struct SearchGroup {
    /// Range of the index inside the segment list of the search.
    pub segments: Range<usize>,
    /// Request to run over these segments.
    pub request: SearchRequest,
}

/// Where a hit is, in terms that hold on the node that found it: the index by its position in the
/// search, the segment by its id, and the document number in that segment. It stays valid as long
/// as the segments of the query step are held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocRef {
    /// Position of the index among the [`SearchGroup`]s of the search.
    pub group: u32,
    /// Segment that holds the document.
    pub segment: SegmentUlid,
    /// Document number inside the segment.
    pub doc_id: u32,
}

/// One hit of the query step: what a merge orders it by, and what the fetch step needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The document.
    pub doc: DocRef,
    /// Relevance score.
    pub score: f32,
    /// Sort values, aligned with the sort of the request.
    pub sort_keys: Vec<SortValue>,
    /// What each `rescore` clause did to the score; recorded only for `explain`.
    pub rescore_trace: Option<Box<[RescoreStep]>>,
}

/// Result of the query step: the best `from + size` hits in order and what is known about all
/// matches.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryAnswer {
    /// Hits, best first.
    pub hits: Vec<Candidate>,
    /// Number of matches.
    pub total_hits: TotalHits,
    /// Best score of all matches, when it was computed.
    pub max_score: Option<f32>,
    /// A segment stopped at the deadline of the request; the answer is the partial result.
    pub timed_out: bool,
}

/// One sub-query hit returned by [`LocalSearchCoordinator::query_hybrid`] before global
/// normalization and fusion across nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridSubqueryHit {
    /// Position of the index among the [`SearchGroup`]s of this node.
    pub group: u32,
    /// Slot in the returned `candidates` vector (deduplication key within this node).
    pub candidate: u32,
    /// Raw sub-query relevance score.
    pub score: f64,
}

/// What the query step keeps for the fetch step and cannot leave the node.
#[derive(Default)]
pub struct QueryState {
    explain_plans: Vec<Option<Arc<PreparedShardPlan>>>,
    rescore_plans: Vec<Vec<Arc<PreparedShardPlan>>>,
    resolved_queries: Vec<Option<Query>>,
    hybrid_total_hits: Option<TotalHits>,
}

impl QueryState {
    /// Shard-rewritten query per group (when the request contained a `knn` clause), so
    /// `inner_hits` reuses the exact resolved query and explain metadata without re-searching.
    #[must_use]
    pub fn resolved_queries(&self) -> &[Option<Query>] {
        &self.resolved_queries
    }
    /// True union match count computed during [`LocalSearchCoordinator::query_hybrid`].
    #[must_use]
    pub const fn hybrid_total_hits(&self) -> Option<TotalHits> {
        self.hybrid_total_hits
    }
}

/// Best candidates of one index, before the hits are read.
struct QueryPhase {
    winners: Vec<SortCandidate>,
    total_hits: TotalHits,
    max_score: Option<f32>,
    explain_plan: Option<Arc<PreparedShardPlan>>,
    rescore_plans: Vec<Arc<PreparedShardPlan>>,
    resolved_query: Option<Query>,
    /// A segment stopped at the deadline of the request; the candidates are the partial result.
    timed_out: bool,
}

/// Best score first; equal scores keep the segment and document order.
fn compare_by_score(a: &SortCandidate, b: &SortCandidate) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.segment_index.cmp(&b.segment_index))
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

/// Error text for a page that ends behind `index.max_result_window`.
pub fn result_window_message(limit: usize, end: usize) -> String {
    format!(
        "Result window is too large, from + size must be less than or equal to: [{limit}] but was \
         [{end}]. See the scroll api for a more efficient way to request large data sets. This \
         limit can be set by changing the [index.max_result_window] index level setting."
    )
}

/// Adds up the totals of several indices under one `track_total_hits` limit.
fn sum_total_hits(totals: impl Iterator<Item = TotalHits>, track: TrackTotalHits) -> TotalHits {
    let mut out = TotalHits {
        value: 0,
        relation: TotalHitsRelation::Eq,
    };
    for total in totals {
        out.value = out.value.saturating_add(total.value);
        if total.relation == TotalHitsRelation::Gte {
            out.relation = TotalHitsRelation::Gte;
        }
    }
    if let TrackTotalHits::Count(cap) = track
        && out.value > cap
    {
        out.value = cap;
        out.relation = TotalHitsRelation::Gte;
    }
    out
}

/// Heap wrapper placing the *worst* candidate at the root of a `BinaryHeap` (bounded Top-K).
pub(crate) struct WorstFirst<'a> {
    pub(crate) cand: SortCandidate,
    pub(crate) sort_specs: &'a [SortSpec],
}

/// Best hits of one segment: all hits, or one hit per group of a collapse field.
enum TopHits<'a> {
    Plain(BinaryHeap<WorstFirst<'a>>),
    Grouped(GroupedHits<'a>),
}

impl<'a> TopHits<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Plain(heap) => heap.len(),
            Self::Grouped(groups) => groups.len(),
        }
    }

    fn worst(&self) -> Option<&SortCandidate> {
        match self {
            Self::Plain(heap) => heap.peek().map(|w| &w.cand),
            Self::Grouped(groups) => groups.worst(),
        }
    }

    fn push(&mut self, cand: SortCandidate, sort_specs: &'a [SortSpec], k: usize) {
        match self {
            Self::Plain(heap) => push_bounded(heap, cand, sort_specs, k),
            Self::Grouped(groups) => groups.push(cand, sort_specs, k),
        }
    }

    fn into_hits(self) -> QuorixResult<Vec<SortCandidate>> {
        match self {
            Self::Plain(heap) => Ok(heap.into_iter().map(|w| w.cand).collect()),
            Self::Grouped(groups) => groups.into_hits(),
        }
    }
}

impl PartialEq for WorstFirst<'_> {
    fn eq(&self, other: &Self) -> bool {
        compare_candidates(&self.cand, &other.cand, self.sort_specs) == Ordering::Equal
    }
}

impl Eq for WorstFirst<'_> {}

impl PartialOrd for WorstFirst<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstFirst<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_candidates(&self.cand, &other.cand, self.sort_specs)
    }
}

/// Owned version of `WorstFirst` for returning across worker threads without borrowing `sort_specs`.
struct SegmentHeapResult {
    hits: Vec<SortCandidate>,
    matched_count: u64,
    max_score: Option<f32>,
}

/// Primitive single-field numeric/date sort key (avoids `[SortValue; 1024]` enum matrices).
#[derive(Debug, Clone, Copy, PartialEq)]
enum PrimitiveKey {
    Missing,
    I64(i64),
    U64(u64),
    F64(f64),
}

impl PrimitiveKey {
    fn to_sort_value(self) -> SortValue {
        match self {
            Self::Missing => SortValue::Missing,
            Self::I64(v) => SortValue::I64(v),
            Self::U64(v) => SortValue::U64(v),
            Self::F64(v) => SortValue::F64(v),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PrimitiveCandidate {
    segment_index: usize,
    doc_id: u32,
    key: PrimitiveKey,
}

struct PrimitiveWorst<'a> {
    cand: PrimitiveCandidate,
    spec: &'a SortSpec,
}

fn compare_primitive_key(a: PrimitiveKey, b: PrimitiveKey, spec: &SortSpec) -> Ordering {
    match (a, b) {
        (PrimitiveKey::Missing, PrimitiveKey::Missing) => return Ordering::Equal,
        (PrimitiveKey::Missing, _) => {
            return match spec.missing {
                SortMissing::First => Ordering::Less,
                SortMissing::Last | SortMissing::Custom(_) => Ordering::Greater,
            };
        }
        (_, PrimitiveKey::Missing) => {
            return match spec.missing {
                SortMissing::First => Ordering::Greater,
                SortMissing::Last | SortMissing::Custom(_) => Ordering::Less,
            };
        }
        _ => {}
    }
    let raw = match (a, b) {
        (PrimitiveKey::I64(x), PrimitiveKey::I64(y)) => x.cmp(&y),
        (PrimitiveKey::U64(x), PrimitiveKey::U64(y)) => x.cmp(&y),
        (PrimitiveKey::F64(x), PrimitiveKey::F64(y)) => x.total_cmp(&y),
        _ => Ordering::Equal,
    };
    match spec.order {
        SortOrder::Asc => raw,
        SortOrder::Desc => raw.reverse(),
    }
}

fn compare_primitive_candidates(
    a: &PrimitiveCandidate,
    b: &PrimitiveCandidate,
    spec: &SortSpec,
) -> Ordering {
    compare_primitive_key(a.key, b.key, spec)
        .then_with(|| a.segment_index.cmp(&b.segment_index))
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

impl PartialEq for PrimitiveWorst<'_> {
    fn eq(&self, other: &Self) -> bool {
        compare_primitive_candidates(&self.cand, &other.cand, self.spec) == Ordering::Equal
    }
}

impl Eq for PrimitiveWorst<'_> {}

impl PartialOrd for PrimitiveWorst<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrimitiveWorst<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_primitive_candidates(&self.cand, &other.cand, self.spec)
    }
}

#[inline]
const fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = v.to_bits();
    if (bits & (1_u64 << 63)) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

#[inline]
const fn i64_to_sortable_u64(v: i64) -> u64 {
    (v as u64) ^ (1_u64 << 63)
}

#[inline]
fn primitive_key_sortable(key: PrimitiveKey) -> Option<u64> {
    match key {
        PrimitiveKey::Missing => None,
        PrimitiveKey::I64(v) => Some(i64_to_sortable_u64(v)),
        PrimitiveKey::U64(v) => Some(v),
        PrimitiveKey::F64(v) => Some(f64_to_sortable_u64(v)),
    }
}

#[inline]
fn is_strictly_better_bottom(desc: bool, new: (u64, usize, u32), cur: (u64, usize, u32)) -> bool {
    let val_ord = if desc {
        new.0.cmp(&cur.0)
    } else {
        cur.0.cmp(&new.0)
    };
    match val_ord {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => (new.1, new.2) < (cur.1, cur.2),
    }
}

#[inline]
fn candidate_can_beat_bottom(
    desc: bool,
    sortable: u64,
    seg_idx: usize,
    doc_id: u32,
    bottom: (u64, usize, u32),
) -> bool {
    let val_ord = if desc {
        sortable.cmp(&bottom.0)
    } else {
        bottom.0.cmp(&sortable)
    };
    match val_ord {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => (seg_idx, doc_id) < (bottom.1, bottom.2),
    }
}

/// Shared cross-segment / cross-worker competitive bottom and hit counter for single-field
/// numeric/date Top-K sorts.
///
/// Tracks the monotonically tightening K-th best non-missing `(sortable_key, seg_idx, doc_id)`
/// bottom so non-competitive 1024-doc windows (and individual values) are pruned tie-aware
/// before decoding Doc Values or touching the heap.
struct SharedSortThreshold {
    desc: bool,
    active: AtomicBool,
    value: AtomicU64,
    bottom: Mutex<Option<(u64, usize, u32)>>,
    global_hits: AtomicU64,
    total_hits_cap: Option<u64>,
}

impl SharedSortThreshold {
    fn new(order: SortOrder, track_total_hits: TrackTotalHits) -> Self {
        let desc = matches!(order, SortOrder::Desc);
        let total_hits_cap = match track_total_hits {
            TrackTotalHits::Accurate => None,
            TrackTotalHits::Count(cap) => Some(cap),
        };
        Self {
            desc,
            active: AtomicBool::new(false),
            value: AtomicU64::new(if desc { u64::MIN } else { u64::MAX }),
            bottom: Mutex::new(None),
            global_hits: AtomicU64::new(0),
            total_hits_cap,
        }
    }

    #[inline]
    fn record_hits(&self, count: u64) {
        if self.total_hits_cap.is_some() && count > 0 {
            self.global_hits.fetch_add(count, AtomicOrdering::Relaxed);
        }
    }

    #[inline]
    fn can_skip_uncounted(&self) -> bool {
        match self.total_hits_cap {
            Some(cap) => self.global_hits.load(AtomicOrdering::Relaxed) > cap,
            None => false,
        }
    }

    #[inline]
    fn load_bottom(&self) -> Option<(u64, usize, u32)> {
        if !self.active.load(AtomicOrdering::Acquire) {
            return None;
        }
        self.bottom.lock().ok().and_then(|guard| *guard)
    }

    #[inline]
    fn tighten(&self, sortable: u64, seg_idx: usize, doc_id: u32) {
        if self.active.load(AtomicOrdering::Acquire) {
            let cur_val = self.value.load(AtomicOrdering::Relaxed);
            if if self.desc {
                sortable < cur_val
            } else {
                sortable > cur_val
            } {
                return;
            }
        }
        let candidate = (sortable, seg_idx, doc_id);
        if let Ok(mut guard) = self.bottom.lock() {
            let replace = match *guard {
                None => true,
                Some(cur) => is_strictly_better_bottom(self.desc, candidate, cur),
            };
            if replace {
                *guard = Some(candidate);
                self.value.store(sortable, AtomicOrdering::Relaxed);
                self.active.store(true, AtomicOrdering::Release);
            }
        }
    }
}

#[inline]
fn push_primitive_bounded<'a>(
    heap: &mut BinaryHeap<PrimitiveWorst<'a>>,
    cand: PrimitiveCandidate,
    spec: &'a SortSpec,
    k: usize,
) {
    if k == 0 {
        return;
    }
    let entry = PrimitiveWorst { cand, spec };
    if heap.len() < k {
        heap.push(entry);
    } else if let Some(worst) = heap.peek()
        && compare_primitive_candidates(&cand, &worst.cand, spec) == Ordering::Less
        && let Some(mut slot) = heap.peek_mut()
    {
        *slot = entry;
    }
}

/// Single-shard search coordinator dispatching per-segment work onto `PoolKind::Search`.
#[derive(Debug, Clone)]
pub struct LocalSearchCoordinator {
    pools: Arc<ThreadPoolRegistry>,
    breakers: Arc<std::sync::RwLock<Option<quorix_common::CircuitBreakerRegistry>>>,
}

impl LocalSearchCoordinator {
    /// Creates a new coordinator backed by `pools` (must contain `PoolKind::Search`).
    #[must_use]
    pub fn new(pools: Arc<ThreadPoolRegistry>) -> Self {
        Self {
            pools,
            breakers: Arc::new(std::sync::RwLock::new(None)),
        }
    }

    /// Attaches or replaces the request circuit-breaker registry (used by shard-level k-NN
    /// rewrites).
    pub fn set_breakers(&self, breakers: quorix_common::CircuitBreakerRegistry) {
        *self.breakers.write().unwrap_or_else(|e| e.into_inner()) = Some(breakers);
    }

    fn breakers_snapshot(&self) -> Option<quorix_common::CircuitBreakerRegistry> {
        self.breakers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the underlying [`ThreadPoolRegistry`].
    #[must_use]
    pub fn pools(&self) -> &Arc<ThreadPoolRegistry> {
        &self.pools
    }

    /// Executes a single-shard search request across `segments` using `PoolKind::Search`.
    pub fn search(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
    ) -> QuorixResult<SearchResponse> {
        let force_shard_doc = request.pit.is_some();
        self.search_with_tiebreaker(segments, request, analyzers, sec, cancel, force_shard_doc)
    }

    /// Executes a single-shard search request registered in `tasks` so `GET /_tasks` observes it
    /// and `POST /_tasks/{task_id}/_cancel` immediately aborts the 1024-doc search loop.
    ///
    /// Any attached `memory_reservation` is released immediately when the task completes, errors,
    /// or is cancelled via the RAII [`crate::tasks::TaskGuard`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_tracked(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        tasks: &Arc<TaskRegistry>,
        description: impl Into<String>,
        parent_task_id: Option<String>,
        memory_reservation: Option<MemoryReservation>,
    ) -> QuorixResult<SearchResponse> {
        let mut spec = TaskSpec::new(ACTION_SEARCH)
            .with_type(TASK_TYPE_TRANSPORT)
            .with_description(description)
            .with_parent_task_id(parent_task_id)
            .with_target_indices(vec![request.index_name.clone()]);
        if !request.index_name.is_empty() {
            spec = spec.with_header("indices", request.index_name.clone());
        }
        let mut guard = tasks.register(spec, sec);
        if let Some(reservation) = memory_reservation {
            guard.attach_memory_reservation(reservation);
        }
        let cancel = guard.token().clone();
        self.search(segments, request, analyzers, sec, cancel)
    }

    /// Executes one search over several indices. Every index runs its own request with its own term
    /// statistics, the best candidates are merged, and only the final page is read.
    pub fn search_groups(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        groups: &[SearchGroup],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        force_shard_doc: bool,
    ) -> QuorixResult<SearchResponse> {
        let shards = shards_of(groups);
        self.search_shards(segments, &shards, analyzers, sec, cancel, force_shard_doc)
    }

    /// Executes a search request, optionally forcing the `_shard_doc` tie-breaker sort key
    /// required for deterministic PIT and Scroll `search_after` pagination.
    pub(crate) fn search_with_tiebreaker(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        force_shard_doc: bool,
    ) -> QuorixResult<SearchResponse> {
        self.search_shards(
            segments,
            &[(0..segments.len(), request)],
            analyzers,
            sec,
            cancel,
            force_shard_doc,
        )
    }

    /// The query step: finds the best `from + size` hits of all `groups` without reading them.
    /// The answer and the state belong to these `segments`; the caller holds on to them until
    /// the fetch step ran, so a merge or refresh in between changes nothing.
    pub fn query(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        groups: &[SearchGroup],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        force_shard_doc: bool,
    ) -> QuorixResult<(QueryAnswer, QueryState)> {
        let shards = shards_of(groups);
        self.query_shards(segments, &shards, analyzers, sec, cancel, force_shard_doc)
    }

    /// The fetch step: reads `hits` of a query step over the same `segments` and `groups`, in the
    /// order given.
    #[allow(clippy::too_many_arguments)]
    pub fn fetch(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        groups: &[SearchGroup],
        state: &QueryState,
        hits: Vec<Candidate>,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<Vec<SearchHitDocument>> {
        let shards = shards_of(groups);
        self.fetch_shards(
            segments,
            &shards,
            state,
            hits,
            analyzers,
            sec,
            force_shard_doc,
            None,
        )
    }

    fn query_shards(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        shards: &[(Range<usize>, &SearchRequest)],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        force_shard_doc: bool,
    ) -> QuorixResult<(QueryAnswer, QueryState)> {
        let Some(&(_, request)) = shards.first() else {
            return Err(QuorixError::Internal {
                reason: "a search needs at least one index".to_owned(),
                caused_by: None,
            });
        };
        let eff_cancel = effective_cancel(cancel, request.timeout);
        if let Err(err) = eff_cancel.check() {
            return if is_timeout(&err) {
                Ok((QueryAnswer::timed_out(), QueryState::default()))
            } else {
                Err(err)
            };
        }

        // Validate pagination window (`from + size <= max_result_window`).
        let k = request.from.saturating_add(request.size);
        if k > request.max_result_window {
            return Err(QuorixError::IllegalArgument {
                reason: result_window_message(request.max_result_window, k),
            });
        }

        if force_shard_doc {
            validate_search_after(
                &effective_sort_specs_with_shard_doc(&request.sort),
                request.search_after.as_deref(),
            )?;
        } else {
            validate_search_after(&request.sort, request.search_after.as_deref())?;
        }

        // First document number of every segment, unique across all indices.
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
        let mut offsets = Vec::with_capacity(segments.len());
        let mut total_docs = 0_u32;
        for seg in segments {
            offsets.push(total_docs);
            total_docs = total_docs.saturating_add(seg.doc_count_internal(&priv_token));
        }

        let mut phase = if unwrap_hybrid_query(&request.query).is_some() {
            self.hybrid_query_phase(segments, shards, analyzers, sec, &eff_cancel)?
        } else {
            // Scores that use the statistics of all indices read the segments of every index
            // unless cluster-wide DFS statistics were already supplied.
            let all_segments: Vec<&dyn SegmentReader> =
                if request.dfs_statistics && request.global_stats.is_none() {
                    segments
                        .iter()
                        .chain(&request.counted_segments.0)
                        .map(Arc::as_ref)
                        .collect()
                } else {
                    Vec::new()
                };
            let cross_shard_threshold =
                shared_threshold_for_shards(segments, shards, sec, force_shard_doc);
            let run = |idx: usize| {
                let (range, request) = &shards[idx];
                let stats = (request.dfs_statistics && request.global_stats.is_none())
                    .then_some(all_segments.as_slice());
                self.query_phase(
                    &segments[range.clone()],
                    &offsets[range.clone()],
                    request,
                    stats,
                    k,
                    analyzers,
                    sec,
                    &eff_cancel,
                    force_shard_doc,
                    cross_shard_threshold.clone(),
                    range.start,
                )
            };
            let phases: Vec<QuorixResult<QueryPhase>> = if u64::from(total_docs)
                >= PARALLEL_MIN_SEGMENT_DOCS
                && parallel_worker_count(shards.len()) > 1
            {
                parallel_map_indices(shards.len(), run)
            } else {
                (0..shards.len()).map(run).collect()
            };
            let mut merged = Vec::with_capacity(shards.len());
            for ((range, shard_request), phase) in shards.iter().zip(phases) {
                let mut phase = phase?;
                for winner in &mut phase.winners {
                    winner.segment_index += range.start;
                }
                if shards.len() > 1 {
                    unscale_sort_keys(&mut phase.winners, shard_request);
                }
                merged.push(phase);
            }
            merge_query_phases(merged, request, force_shard_doc)
        };

        check_not_cancelled(&eff_cancel)?;
        if request.collapse.is_some() {
            // The same value can be the best of a group in several indices.
            phase.winners = keep_first_of_group(
                phase.winners,
                segments,
                |segment| {
                    let shard = shards.partition_point(|(r, _)| r.end <= segment);
                    shards.get(shard)?.1.collapse.as_deref()
                },
                sec,
            )?;
        }
        // Every index brings its own best ones.
        phase.winners.truncate(k);
        let hits = phase
            .winners
            .into_iter()
            .map(|winner| {
                let group = shards.partition_point(|(r, _)| r.end <= winner.segment_index);
                Candidate {
                    doc: DocRef {
                        group: u32::try_from(group).unwrap_or(u32::MAX),
                        segment: segments[winner.segment_index].segment_ulid(),
                        doc_id: winner.doc_id,
                    },
                    score: winner.score,
                    sort_keys: winner.sort_keys,
                    rescore_trace: winner.rescore_trace,
                }
            })
            .collect();
        Ok((
            QueryAnswer {
                hits,
                total_hits: phase.total_hits,
                max_score: phase.max_score,
                timed_out: phase.timed_out,
            },
            QueryState {
                explain_plans: phase.explain_plans,
                rescore_plans: phase.rescore_plans,
                resolved_queries: phase.resolved_queries,
                hybrid_total_hits: None,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_shards(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        shards: &[(Range<usize>, &SearchRequest)],
        state: &QueryState,
        hits: Vec<Candidate>,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        force_shard_doc: bool,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Vec<SearchHitDocument>> {
        // Bound concurrent pre-projection buffers (compressed block + raw `_source`) to ordinary
        // pages across at most `PARALLEL_MAX_THREADS` shards.
        const PARALLEL_FETCH_MAX_HITS: usize = 100;

        if hits.is_empty() {
            return Ok(Vec::new());
        }
        let page = hits
            .into_iter()
            .map(|hit| winner_of(segments, shards, hit))
            .collect::<QuorixResult<Vec<SortCandidate>>>()?;
        let hits = if let [(_, request)] = shards {
            if let Some(token) = cancel {
                check_not_cancelled(token)?;
            }
            fetch_hits(
                segments,
                request,
                page,
                state.explain_plans.first().and_then(Option::as_deref),
                state
                    .rescore_plans
                    .first()
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                FetchMode::root(force_shard_doc),
                analyzers,
                sec,
            )?
        } else {
            let total_hits = page.len();
            // Every hit is read with the request of its own index.
            let mut by_shard: Vec<(Vec<usize>, Vec<SortCandidate>)> =
                shards.iter().map(|_| (Vec::new(), Vec::new())).collect();
            let mut slots: Vec<Option<SearchHitDocument>> = page.iter().map(|_| None).collect();
            for (pos, winner) in page.into_iter().enumerate() {
                let shard = shards.partition_point(|(r, _)| r.end <= winner.segment_index);
                if let Some((positions, winners)) = by_shard.get_mut(shard) {
                    positions.push(pos);
                    winners.push(winner);
                }
            }
            let non_empty_shards = by_shard.iter().filter(|(_, w)| !w.is_empty()).count();
            if non_empty_shards == 0 {
                return Ok(Vec::new());
            }
            // Avoid job/mutex/pool overhead when only one shard has winning hits (e.g. `size: 1`).
            if non_empty_shards == 1 {
                if let Some(token) = cancel {
                    check_not_cancelled(token)?;
                }
                if let Some((idx, (positions, winners))) = by_shard
                    .into_iter()
                    .enumerate()
                    .find(|(_, (_, w))| !w.is_empty())
                {
                    let hits = fetch_hits(
                        segments,
                        shards[idx].1,
                        winners,
                        state.explain_plans.get(idx).and_then(Option::as_deref),
                        state
                            .rescore_plans
                            .get(idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        FetchMode::root(force_shard_doc),
                        analyzers,
                        sec,
                    )?;
                    for (pos, hit) in positions.into_iter().zip(hits) {
                        slots[pos] = Some(hit);
                    }
                }
                return Ok(slots.into_iter().flatten().collect());
            }
            if total_hits > PARALLEL_FETCH_MAX_HITS || parallel_worker_count(non_empty_shards) <= 1
            {
                for (idx, (positions, winners)) in by_shard.into_iter().enumerate() {
                    if winners.is_empty() {
                        continue;
                    }
                    if let Some(token) = cancel {
                        check_not_cancelled(token)?;
                    }
                    let hits = fetch_hits(
                        segments,
                        shards[idx].1,
                        winners,
                        state.explain_plans.get(idx).and_then(Option::as_deref),
                        state
                            .rescore_plans
                            .get(idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        FetchMode::root(force_shard_doc),
                        analyzers,
                        sec,
                    )?;
                    for (pos, hit) in positions.into_iter().zip(hits) {
                        slots[pos] = Some(hit);
                    }
                }
                return Ok(slots.into_iter().flatten().collect());
            }

            struct StopOnDrop<'a>(&'a AtomicBool, bool);
            impl Drop for StopOnDrop<'_> {
                fn drop(&mut self) {
                    if !self.1 {
                        self.0.store(true, AtomicOrdering::Release);
                    }
                }
            }

            let jobs: Vec<(usize, Vec<usize>, std::sync::Mutex<Vec<SortCandidate>>)> = by_shard
                .into_iter()
                .enumerate()
                .filter(|(_, (_, winners))| !winners.is_empty())
                .map(|(idx, (positions, winners))| (idx, positions, std::sync::Mutex::new(winners)))
                .collect();
            let stop = AtomicBool::new(false);
            let fetch_one = |job_idx: usize| -> QuorixResult<Vec<SearchHitDocument>> {
                if stop.load(AtomicOrdering::Acquire) {
                    return Ok(Vec::new());
                }
                if let Some(token) = cancel
                    && let Err(err) = check_not_cancelled(token)
                {
                    stop.store(true, AtomicOrdering::Release);
                    return Err(err);
                }
                let mut guard = StopOnDrop(&stop, false);
                let (idx, _, ref winners_cell) = jobs[job_idx];
                let winners = std::mem::take(
                    &mut *winners_cell
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
                let res = fetch_hits(
                    segments,
                    shards[idx].1,
                    winners,
                    state.explain_plans.get(idx).and_then(Option::as_deref),
                    state
                        .rescore_plans
                        .get(idx)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                    FetchMode::root(force_shard_doc),
                    analyzers,
                    sec,
                )?;
                guard.1 = true;
                Ok(res)
            };
            let results = parallel_map_indices(jobs.len(), fetch_one);
            // Scan in ascending shard order so the lowest failing shard's error always wins.
            for ((_, positions, _), res) in jobs.into_iter().zip(results) {
                let hits = res?;
                for (pos, hit) in positions.into_iter().zip(hits) {
                    slots[pos] = Some(hit);
                }
            }
            slots.into_iter().flatten().collect()
        };

        Ok(hits)
    }

    fn search_shards(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        shards: &[(Range<usize>, &SearchRequest)],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        force_shard_doc: bool,
    ) -> QuorixResult<SearchResponse> {
        let start = Instant::now();
        let Some(&(_, request)) = shards.first() else {
            return Err(no_index());
        };
        let fetch_cancel = cancel.clone();
        let (mut answer, state) =
            self.query_shards(segments, shards, analyzers, sec, cancel, force_shard_doc)?;
        let page: Vec<Candidate> = answer
            .hits
            .drain(..)
            .skip(request.from)
            .take(request.size)
            .collect();
        let hits = self.fetch_shards(
            segments,
            shards,
            &state,
            page,
            analyzers,
            sec,
            force_shard_doc,
            Some(&fetch_cancel),
        )?;

        let max_score = request.shown_max_score(answer.max_score);

        Ok(SearchResponse {
            took_ms: start.elapsed().as_millis() as u64,
            timed_out: answer.timed_out,
            total_hits: answer.total_hits,
            max_score,
            hits,
            rag_answer: None,
        })
    }

    /// Finds the best `k` candidates of one index. `offsets` holds the first document number of
    /// each segment for the `_doc` sort.
    #[allow(clippy::too_many_arguments)]
    fn query_phase(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        offsets: &[u32],
        request: &SearchRequest,
        stats_segments: Option<&[&dyn SegmentReader]>,
        k: usize,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        eff_cancel: &CancellationToken,
        force_shard_doc: bool,
        shared_override: Option<Arc<SharedSortThreshold>>,
        seg_base: usize,
    ) -> QuorixResult<QueryPhase> {
        let graph_request;
        let request = match quorix_query::graph_match::expand_graph_queries(
            &request.query,
            analyzers,
            &|field| {
                segments.iter().find_map(|seg| {
                    let fid = seg.field_id_by_name(field, sec)?;
                    seg.field_info(fid, sec)?.analyzer.clone()
                })
            },
        ) {
            Some(query) => {
                graph_request = SearchRequest {
                    query,
                    ..request.clone()
                };
                &graph_request
            }
            None => request,
        };
        let k = request
            .rescore
            .iter()
            .fold(k, |acc, clause| acc.max(clause.window_size));
        let mut effective_sort = if force_shard_doc {
            effective_sort_specs_with_shard_doc(&request.sort)
        } else {
            effective_sort_specs(&request.sort)
        };
        cast_custom_missing(segments, &mut effective_sort, sec);

        let fast_path = !force_shard_doc
            && is_fast_score_only_sort(&request.sort)
            && request.collapse.is_none()
            && request.search_after.is_none()
            && request.min_score.is_none()
            && !request.explain;

        let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();

        // Two-phase `derived` field query rewrite: evaluate the derived Painless script
        // per segment and rewrite to `ids` so sort, pagination, scoring (1.0), and field
        // extraction proceed identically through the standard shard execution path.
        let rewritten_query = if !request.derived.is_empty()
            && let Some(field_name) =
                crate::derived::derived_query_field(&request.query, &request.derived)
            && let Some(spec) = request.derived.get(field_name)
        {
            let mut matching_ids = Vec::new();
            for seg in segments {
                let res = crate::derived::execute_derived_query_on_segment(
                    seg.as_ref(),
                    field_name,
                    spec,
                    &request.query,
                    sec,
                    analyzers,
                )?;
                for doc_id in res.matching_docs {
                    matching_ids.push(resolve_doc_id(seg.as_ref(), doc_id, sec));
                }
            }
            Some(quorix_query::Query::Ids(quorix_query::IdsQuery {
                values: matching_ids,
                boost: 1.0,
            }))
        } else {
            None
        };
        let base_query = rewritten_query.as_ref().unwrap_or(&request.query);
        let breakers = self.breakers_snapshot();
        let knn_rewritten = quorix_query::rewrite_knn_if_needed(
            base_query,
            &quorix_query::KnnRewriteContext {
                segments: &seg_refs,
                sec,
                analyzers,
                cancel: eff_cancel,
                breakers: breakers.as_ref(),
                keep_explain_meta: request.explain,
                index_ef_search: None,
            },
        )?;
        let active_query = knn_rewritten.as_ref().unwrap_or(base_query);

        // Fast Score-Only Path: delegate directly to Block-Max WAND / MaxScoreBulkScorer.
        let mut phase = if fast_path {
            let mut opts = TopKSearchOptions::new(analyzers, sec);
            opts.from = 0;
            opts.size = k;
            opts.track_total_hits = request.track_total_hits;
            opts.bm25 = request.bm25;
            opts.enable_cbo = request.enable_cbo;
            opts.cancel = Some(eff_cancel);
            opts.stats_segments = stats_segments;
            opts.global_stats = request.global_stats.as_deref();
            opts.breakers = breakers.as_ref();
            opts.knn_checked = true;

            let res = match execute_top_k_on_shard(active_query, &seg_refs, opts) {
                Ok(res) => res,
                Err(err) if is_timeout(&err) => {
                    return Ok(QueryPhase {
                        winners: Vec::new(),
                        total_hits: TotalHits {
                            value: 0,
                            relation: TotalHitsRelation::Eq,
                        },
                        max_score: None,
                        explain_plan: None,
                        rescore_plans: Vec::new(),
                        resolved_query: knn_rewritten,
                        timed_out: true,
                    });
                }
                Err(err) => return Err(err),
            };
            let winners: Vec<SortCandidate> = res
                .hits
                .into_iter()
                .map(|h| SortCandidate {
                    segment_index: h.segment_index,
                    doc_id: h.doc_id,
                    score: h.score,
                    sort_keys: if request.sort.is_empty() {
                        Vec::new()
                    } else {
                        vec![SortValue::Score(h.score)]
                    },
                    rescore_trace: None,
                })
                .collect();
            QueryPhase {
                winners,
                total_hits: res.total_hits,
                max_score: res.max_score,
                explain_plan: None,
                rescore_plans: Vec::new(),
                resolved_query: knn_rewritten,
                timed_out: false,
            }
        } else {
            // Concurrent Multi-Segment Path: prepare once, fan out per segment on PoolKind::Search.
            let plan = Arc::new(
                match request.global_stats.as_deref() {
                    Some(global) => PreparedShardPlan::prepare_with_global_stats(
                        active_query,
                        &seg_refs,
                        global,
                        sec,
                        analyzers,
                        QueryExecOptions {
                            bm25: request.bm25,
                            enable_cbo: request.enable_cbo,
                            knn_checked: true,
                        },
                    )?,
                    None => PreparedShardPlan::prepare_with_stats(
                        active_query,
                        &seg_refs,
                        stats_segments.unwrap_or(&seg_refs),
                        sec,
                        analyzers,
                        QueryExecOptions {
                            bm25: request.bm25,
                            enable_cbo: request.enable_cbo,
                            knn_checked: true,
                        },
                    )?,
                }
                .with_breakers(breakers.clone()),
            );

            // An explanation shows the clauses as the request has them.
            let explain_plan = if request.explain {
                Some(Arc::new(match request.global_stats.as_deref() {
                    Some(global) => PreparedShardPlan::prepare_unfolded_with_global_stats(
                        active_query,
                        &seg_refs,
                        global,
                        sec,
                        analyzers,
                        request.bm25,
                    )?,
                    None => PreparedShardPlan::prepare_unfolded(
                        active_query,
                        &seg_refs,
                        stats_segments.unwrap_or(&seg_refs),
                        sec,
                        analyzers,
                        request.bm25,
                    )?,
                }))
            } else {
                None
            };

            let sort_specs = Arc::new(effective_sort);
            let needs_score = sort_needs_score(&request.sort)
                || request.track_scores
                || request.min_score.is_some()
                || request.explain;
            let search_after = request.search_after.clone().map(|mut cursor| {
                normalize_search_after_missing_sentinels(segments, &sort_specs, sec, &mut cursor);
                Arc::new(cursor)
            });
            let min_score = request.min_score;

            let priv_token =
                InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
            let mut total_docs = 0_u64;
            let mut max_seg_docs = 0_u64;
            for seg in segments {
                let d = u64::from(seg.doc_count_internal(&priv_token));
                total_docs = total_docs.saturating_add(d);
                if d > max_seg_docs {
                    max_seg_docs = d;
                }
            }

            let track_total_hits = request.track_total_hits;
            let group_base_offset = offsets.first().copied().unwrap_or(0);
            let shard_ordinal = request.shard_ordinal;
            let const_score = plan.constant_score();
            let monotonic_mode = if request.collapse.is_none()
                && !request.explain
                && request.derived.is_empty()
                && request.rescore.is_empty()
                && (const_score.is_some() || (!needs_score && min_score.is_none()))
            {
                classify_monotonic_forward_sort(&sort_specs, const_score)
            } else {
                None
            };
            if let Some(mode) = monotonic_mode {
                let mut timed_out = false;
                let (winners, total_matched, max_score) = match eval_monotonic_doc_order(
                    segments,
                    offsets,
                    group_base_offset,
                    shard_ordinal,
                    &plan,
                    &sort_specs,
                    mode,
                    search_after.as_deref().map(Vec::as_slice),
                    min_score,
                    needs_score,
                    k,
                    track_total_hits,
                    sec,
                    analyzers,
                    eff_cancel,
                ) {
                    Ok(res) => res,
                    Err(err) if is_timeout(&err) => {
                        timed_out = true;
                        (Vec::new(), 0, None)
                    }
                    Err(err) => return Err(err),
                };
                check_not_cancelled(eff_cancel)?;
                let total_hits = match request.track_total_hits {
                    TrackTotalHits::Accurate => TotalHits {
                        value: total_matched,
                        relation: TotalHitsRelation::Eq,
                    },
                    TrackTotalHits::Count(cap) => {
                        if total_matched > cap {
                            TotalHits {
                                value: cap,
                                relation: TotalHitsRelation::Gte,
                            }
                        } else {
                            TotalHits {
                                value: total_matched,
                                relation: TotalHitsRelation::Eq,
                            }
                        }
                    }
                };
                return Ok(QueryPhase {
                    winners,
                    total_hits,
                    max_score,
                    explain_plan: None,
                    rescore_plans: Vec::new(),
                    resolved_query: knn_rewritten,
                    timed_out,
                });
            }
            let shared_threshold = if let Some(shared) = shared_override {
                Some(shared)
            } else {
                (sort_specs.len() == 1
                    && request.collapse.is_none()
                    && !needs_score
                    && search_after.is_none()
                    && min_score.is_none()
                    && matches!(
                        sort_specs[0].missing,
                        SortMissing::First | SortMissing::Last
                    ))
                .then(|| {
                    Arc::new(SharedSortThreshold::new(
                        sort_specs[0].order,
                        track_total_hits,
                    ))
                })
            };

            let score_order = sort_specs
                .first()
                .is_none_or(|s| s.field == SortField::Score && s.order == SortOrder::Desc);
            let max_over_all = needs_score && (search_after.is_none() || !score_order);
            let skip_counts_and_max = request.collapse.is_none()
                && track_total_hits == TrackTotalHits::Count(0)
                && !max_over_all;
            let lead_cursor_spec = if search_after.is_some()
                && request.collapse.is_none()
                && !needs_score
                && sort_specs
                    .first()
                    .is_some_and(|s| matches!(s.missing, SortMissing::First | SortMissing::Last))
            {
                sort_specs.first()
            } else {
                None
            };

            // Skip segments whose BKD bounds prove zero matches, and order remaining segments
            // by sort-field extreme so the most competitive segments tighten the shared threshold
            // and hit `track_total_hits` caps earliest.
            let mut active_indices: Vec<usize> = (0..segments.len())
                .filter(|&i| {
                    query_can_match_segment(plan.optimized_query(), segments[i].as_ref(), sec)
                })
                .collect();
            if let Some(spec) = lead_cursor_spec
                && let Some(cursor) = search_after.as_deref()
                && let Some(cursor_val) = cursor.first()
                && skip_counts_and_max
            {
                active_indices.retain(|&i| {
                    segment_can_follow_cursor(segments[i].as_ref(), spec, cursor_val, sec)
                });
            }
            let order_by_extreme = active_indices.len() > 1
                && !sort_specs.is_empty()
                && ((sort_specs.len() == 1 && shared_threshold.is_some())
                    || (lead_cursor_spec.is_some() && skip_counts_and_max));
            if order_by_extreme {
                let spec = &sort_specs[0];
                let desc = matches!(spec.order, SortOrder::Desc);
                let extremes: Vec<(usize, Option<u64>)> = active_indices
                    .iter()
                    .map(|&i| {
                        let ext = if search_after.is_some() {
                            segment_sort_start_extreme(segments[i].as_ref(), spec, sec)
                        } else {
                            segment_sort_extreme(segments[i].as_ref(), spec, sec)
                        };
                        (i, ext)
                    })
                    .collect();
                let mut ordered = extremes;
                ordered.sort_by(|&(ia, ea), &(ib, eb)| match (ea, eb) {
                    (None, None) => ia.cmp(&ib),
                    (None, Some(_)) => Ordering::Less,
                    (Some(_), None) => Ordering::Greater,
                    (Some(a), Some(b)) => {
                        let ord = if desc { b.cmp(&a) } else { a.cmp(&b) };
                        ord.then_with(|| ia.cmp(&ib))
                    }
                });
                active_indices = ordered.into_iter().map(|(i, _)| i).collect();
            }

            let score_pruning = if skip_counts_and_max
                && score_order
                && search_after.is_some()
                && k > 0
                && sort_specs[1..].iter().all(|s| {
                    matches!(s.field, SortField::Doc | SortField::ShardDoc)
                        && s.order == SortOrder::Asc
                }) {
                let max_docs: Vec<u32> = active_indices
                    .iter()
                    .map(|&i| segments[i].doc_count_internal(&priv_token))
                    .collect();
                Some(ScorePruning::for_segments(0, &max_docs))
            } else {
                None
            };

            let seg_refs_all: Vec<&dyn SegmentReader> =
                segments.iter().map(|s| s.as_ref()).collect();
            let sort_specs_cow = crate::sort::rewrite_sort_nested_filters(
                &sort_specs,
                &seg_refs_all,
                sec,
                Some(eff_cancel),
                breakers.as_ref(),
            )?;
            let sort_specs = match sort_specs_cow {
                std::borrow::Cow::Borrowed(_) => Arc::clone(&sort_specs),
                std::borrow::Cow::Owned(v) => Arc::new(v),
            };
            let mut timed_out = false;
            let non_largest_docs = total_docs.saturating_sub(max_seg_docs);
            let run_inline_for_cursor = search_after.is_some()
                && skip_counts_and_max
                && (score_pruning.is_some() || lead_cursor_spec.is_some());
            let per_seg_results = if active_indices.is_empty() {
                Vec::new()
            } else if !run_inline_for_cursor
                && active_indices.len() > 1
                && total_docs >= PARALLEL_MIN_SEGMENT_DOCS
                && non_largest_docs >= PARALLEL_MIN_SEGMENT_DOCS / 2
                && parallel_worker_count(active_indices.len()) > 1
            {
                let shared_ref = shared_threshold.as_deref();
                let seed_first = order_by_extreme
                    && sort_specs.len() == 1
                    && !needs_score
                    && search_after.is_none()
                    && shared_ref
                        .is_some_and(|sh| sh.total_hits_cap.is_some() && !sh.can_skip_uncounted())
                    && can_seed_sorted_range_walk(
                        segments[active_indices[0]].as_ref(),
                        &sort_specs[0],
                        plan.optimized_query(),
                        sec,
                    );
                let eval_pos = |pos: usize| {
                    let seg_idx = active_indices[pos];
                    eval_single_segment_sorted(
                        seg_idx,
                        seg_base,
                        offsets[seg_idx],
                        group_base_offset,
                        shard_ordinal,
                        segments[seg_idx].as_ref(),
                        &plan,
                        &sort_specs,
                        request.collapse.as_deref(),
                        search_after.as_deref().map(Vec::as_slice),
                        min_score,
                        needs_score,
                        k,
                        track_total_hits,
                        shared_ref,
                        false,
                        None,
                        0,
                        None,
                        sec,
                        analyzers,
                        eff_cancel,
                    )
                };
                let mut collected = Vec::with_capacity(active_indices.len());
                if seed_first {
                    match eval_pos(0) {
                        Ok(seg_res) => collected.push(seg_res),
                        Err(err) if is_timeout(&err) => timed_out = true,
                        Err(err) => return Err(err),
                    }
                    let rest = if active_indices.len() == 2 {
                        vec![eval_pos(1)]
                    } else {
                        parallel_map_indices(active_indices.len() - 1, |i| eval_pos(i + 1))
                    };
                    for result in rest {
                        match result {
                            Ok(seg_res) => collected.push(seg_res),
                            Err(err) if is_timeout(&err) => timed_out = true,
                            Err(err) => return Err(err),
                        }
                    }
                } else {
                    let results = parallel_map_indices(active_indices.len(), eval_pos);
                    for result in results {
                        match result {
                            Ok(seg_res) => collected.push(seg_res),
                            Err(err) if is_timeout(&err) => timed_out = true,
                            Err(err) => return Err(err),
                        }
                    }
                }
                collected
            } else {
                // Keep small or heavily skewed segment sets inline so tiny pieces do not pay
                // thread-pool dispatch overhead and segments tighten the shared bound in order.
                let single_segment = segments.len() == 1;
                let mut out = Vec::with_capacity(active_indices.len());
                let mut running_heap: BinaryHeap<WorstFirst<'_>> =
                    if run_inline_for_cursor && lead_cursor_spec.is_some() && k > 0 {
                        BinaryHeap::with_capacity(k.min(4096).saturating_add(1))
                    } else {
                        BinaryHeap::new()
                    };
                for (pos, &seg_idx) in active_indices.iter().enumerate() {
                    let global_lead_bottom = if run_inline_for_cursor
                        && let Some(spec) = lead_cursor_spec
                        && running_heap.len() >= k
                        && let Some(worst) = running_heap.peek()
                    {
                        if let Some(fid) =
                            segment_lead_field_id(segments[seg_idx].as_ref(), spec, sec)
                            && let Some(dv) = segments[seg_idx].doc_values(fid, sec)
                            && let Some(bottom_u64) = worst
                                .cand
                                .sort_keys
                                .first()
                                .and_then(|v| lead_sortable(dv.raw_column_kind(), v))
                        {
                            if !segment_can_beat_bottom(
                                segments[seg_idx].as_ref(),
                                fid,
                                dv.raw_column_kind(),
                                spec,
                                0,
                                (bottom_u64, usize::MAX, u32::MAX),
                                sec,
                            ) {
                                continue;
                            }
                            Some(bottom_u64)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let result = eval_single_segment_sorted(
                        seg_idx,
                        seg_base,
                        offsets[seg_idx],
                        group_base_offset,
                        shard_ordinal,
                        segments[seg_idx].as_ref(),
                        &plan,
                        &sort_specs,
                        request.collapse.as_deref(),
                        search_after.as_deref().map(Vec::as_slice),
                        min_score,
                        needs_score,
                        k,
                        track_total_hits,
                        shared_threshold.as_deref(),
                        single_segment,
                        score_pruning.as_ref(),
                        pos,
                        global_lead_bottom,
                        sec,
                        analyzers,
                        eff_cancel,
                    );
                    match result {
                        Ok(seg_res) => {
                            if run_inline_for_cursor && lead_cursor_spec.is_some() && k > 0 {
                                for cand in &seg_res.hits {
                                    push_bounded(&mut running_heap, cand.clone(), &sort_specs, k);
                                }
                            }
                            out.push(seg_res);
                        }
                        Err(err) if is_timeout(&err) => {
                            timed_out = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                out
            };

            check_not_cancelled(eff_cancel)?;

            // Merge per-segment bounded Top-K heaps into global Top-K.
            let mut total_matched = 0_u64;
            let mut global_max_score: Option<f32> = None;
            let mut global_heap: BinaryHeap<WorstFirst<'_>> =
                BinaryHeap::with_capacity(k.min(4096).saturating_add(1));

            let mut grouped = Vec::new();
            for seg_res in per_seg_results {
                total_matched = total_matched.saturating_add(seg_res.matched_count);
                if let Some(ms) = seg_res.max_score {
                    global_max_score = Some(global_max_score.map_or(ms, |cur| cur.max(ms)));
                }
                if request.collapse.is_some() {
                    grouped.extend(seg_res.hits);
                } else if k > 0 {
                    for cand in seg_res.hits {
                        push_bounded(&mut global_heap, cand, &sort_specs, k);
                    }
                }
            }

            let mut sorted: Vec<SortCandidate> = if request.collapse.is_some() {
                grouped
            } else {
                global_heap.into_iter().map(|w| w.cand).collect()
            };
            sorted.sort_by(|a, b| compare_candidates(a, b, &sort_specs));
            if let Some(field) = request.collapse.as_deref() {
                sorted = keep_first_of_group(sorted, segments, |_| Some(field), sec)?;
                sorted.truncate(k);
            }

            if search_after.is_some()
                && skip_counts_and_max
                && total_matched == 0
                && sorted.is_empty()
                && !timed_out
                && has_any_match_in_segments(segments, &plan, sec, analyzers, eff_cancel)?
            {
                total_matched = 1;
            }
            let total_hits = match request.track_total_hits {
                TrackTotalHits::Accurate => TotalHits {
                    value: total_matched,
                    relation: TotalHitsRelation::Eq,
                },
                TrackTotalHits::Count(cap) => {
                    if total_matched > cap {
                        TotalHits {
                            value: cap,
                            relation: TotalHitsRelation::Gte,
                        }
                    } else {
                        TotalHits {
                            value: total_matched,
                            relation: TotalHitsRelation::Eq,
                        }
                    }
                }
            };

            QueryPhase {
                winners: sorted,
                total_hits,
                max_score: global_max_score,
                explain_plan,
                rescore_plans: Vec::new(),
                resolved_query: knn_rewritten,
                timed_out,
            }
        };
        self.apply_rescore(&mut phase, segments, request, analyzers, sec, eff_cancel)?;
        Ok(phase)
    }

    /// Rescores the best candidates of one index with every `rescore` clause in turn.
    fn apply_rescore(
        &self,
        phase: &mut QueryPhase,
        segments: &[Arc<dyn SegmentReader>],
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: &CancellationToken,
    ) -> QuorixResult<()> {
        if request.rescore.is_empty() || phase.winners.is_empty() {
            return Ok(());
        }
        for clause in &request.rescore {
            let window = clause.window_size.min(phase.winners.len());
            let (head, tail) = phase.winners.split_at_mut(window);
            let docs: Vec<(usize, u32)> =
                head.iter().map(|w| (w.segment_index, w.doc_id)).collect();
            let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
            let breakers = self.breakers_snapshot();
            let rewritten_opt = quorix_query::rewrite_knn_if_needed(
                &clause.query,
                &quorix_query::KnnRewriteContext {
                    segments: &seg_refs,
                    sec,
                    analyzers,
                    cancel,
                    breakers: breakers.as_ref(),
                    keep_explain_meta: request.explain,
                    index_ef_search: None,
                },
            )?;
            let effective_clause = rewritten_opt.as_ref().unwrap_or(&clause.query);
            let scores = self.score_docs(
                segments,
                effective_clause,
                &docs,
                analyzers,
                sec,
                cancel.clone(),
            )?;
            let tracing = request.explain;
            if tracing {
                let unfolded = PreparedShardPlan::prepare_unfolded(
                    effective_clause,
                    &seg_refs,
                    &seg_refs,
                    sec,
                    analyzers,
                    quorix_query::Bm25Params::default(),
                )?;
                phase.rescore_plans.push(Arc::new(unfolded));
            }
            for (winner, second) in head.iter_mut().zip(scores) {
                if tracing {
                    push_rescore_step(winner, true, second);
                }
                winner.score = clause.combine(winner.score, second);
            }
            for winner in tail {
                if tracing {
                    push_rescore_step(winner, false, None);
                }
                winner.score *= clause.query_weight;
            }
            phase.winners.sort_by(compare_by_score);
        }
        for winner in &mut phase.winners {
            if let Some(key) = winner.sort_keys.first_mut() {
                *key = SortValue::Score(winner.score);
            }
        }
        phase.max_score = phase.winners.first().map(|w| w.score);
        Ok(())
    }

    /// Scores `docs` (segment position and document number) with `query`; `None` marks documents
    /// the query does not match.
    pub fn score_docs(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        query: &Query,
        docs: &[(usize, u32)],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
    ) -> QuorixResult<Vec<Option<f32>>> {
        let mut out = vec![None; docs.len()];
        if docs.is_empty() {
            return Ok(out);
        }
        let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
        let breakers = self.breakers_snapshot();
        let rewritten_opt = quorix_query::rewrite_knn_if_needed(
            query,
            &quorix_query::KnnRewriteContext {
                segments: &seg_refs,
                sec,
                analyzers,
                cancel: &cancel,
                breakers: breakers.as_ref(),
                keep_explain_meta: false,
                index_ef_search: None,
            },
        )?;
        let effective_query = rewritten_opt.as_ref().unwrap_or(query);
        let plan = PreparedShardPlan::prepare(
            effective_query,
            &seg_refs,
            sec,
            analyzers,
            QueryExecOptions {
                knn_checked: true,
                ..QueryExecOptions::default()
            },
        )?
        .with_breakers(breakers.clone());
        let mut windows: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (pos, &(seg_idx, doc_id)) in docs.iter().enumerate() {
            windows
                .entry((seg_idx, doc_id as usize / MICRO_BATCH_DOCS))
                .or_default()
                .push(pos);
        }
        for ((seg_idx, window), positions) in windows {
            let Some(segment) = segments.get(seg_idx) else {
                continue;
            };
            plan.eval_segment_window_range_public(
                segment.as_ref(),
                seg_idx,
                window,
                window + 1,
                sec,
                analyzers,
                &cancel,
                true,
                |_base_doc, mask, scores| {
                    for &pos in &positions {
                        let rel = docs[pos].1 as usize % MICRO_BATCH_DOCS;
                        if mask.is_set(rel) {
                            out[pos] = Some(scores.0[rel]);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        Ok(out)
    }

    /// Executes a concurrent multi-segment `_count` query without materializing hits.
    pub fn count(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        request: &CountRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
    ) -> QuorixResult<CountResponse> {
        let eff_cancel = effective_cancel(cancel, request.timeout);
        eff_cancel.check()?;
        if segments.is_empty() {
            return Ok(CountResponse {
                count: 0,
                timed_out: false,
            });
        }

        let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
        let breakers = self.breakers_snapshot();
        let rewritten_opt = quorix_query::rewrite_knn_if_needed(
            &request.query,
            &quorix_query::KnnRewriteContext {
                segments: &seg_refs,
                sec,
                analyzers,
                cancel: &eff_cancel,
                breakers: breakers.as_ref(),
                keep_explain_meta: false,
                index_ef_search: None,
            },
        )?;
        let effective_query = rewritten_opt.as_ref().unwrap_or(&request.query);
        let plan = Arc::new(
            PreparedShardPlan::prepare(
                effective_query,
                &seg_refs,
                sec,
                analyzers,
                QueryExecOptions {
                    bm25: quorix_query::Bm25Params::default(),
                    enable_cbo: request.enable_cbo,
                    knn_checked: true,
                },
            )?
            .with_breakers(breakers.clone()),
        );

        let active_segments: Vec<&Arc<dyn SegmentReader>> = segments
            .iter()
            .filter(|seg| query_can_match_segment(plan.optimized_query(), seg.as_ref(), sec))
            .collect();
        if active_segments.is_empty() {
            return Ok(CountResponse {
                count: 0,
                timed_out: false,
            });
        }
        if active_segments.len() == 1 {
            let count =
                if let Some(exact) = plan.fast_filter_count(active_segments[0].as_ref(), sec)? {
                    exact
                } else {
                    let mut count = 0_u64;
                    plan.eval_segment_windows(
                        active_segments[0].as_ref(),
                        sec,
                        analyzers,
                        false,
                        Some(&eff_cancel),
                        |_base_doc, out_mask, _scores| {
                            count = count.saturating_add(u64::from(out_mask.count_ones()));
                            Ok(())
                        },
                    )?;
                    count
                };
            return Ok(CountResponse {
                count,
                timed_out: false,
            });
        }

        let search_pool = self.pools.pool(PoolKind::Search);
        let mut handles = Vec::with_capacity(active_segments.len());
        for seg in active_segments {
            let seg_arc = Arc::clone(seg);
            let plan_arc = Arc::clone(&plan);
            let sec_clone = sec.clone();
            let analyzers_clone = analyzers.clone();
            let cancel_clone = eff_cancel.clone();

            let handle = search_pool.try_execute(move || {
                if let Some(exact) = plan_arc.fast_filter_count(seg_arc.as_ref(), &sec_clone)? {
                    return Ok::<u64, QuorixError>(exact);
                }
                let mut seg_count = 0_u64;
                plan_arc.eval_segment_windows(
                    seg_arc.as_ref(),
                    &sec_clone,
                    &analyzers_clone,
                    false,
                    Some(&cancel_clone),
                    |_base_doc, out_mask, _scores| {
                        seg_count = seg_count.saturating_add(u64::from(out_mask.count_ones()));
                        Ok(())
                    },
                )?;
                Ok::<u64, QuorixError>(seg_count)
            });

            match handle {
                Ok(h) => handles.push(h),
                Err(err) => {
                    eff_cancel.cancel();
                    for h in handles {
                        let _ = h.wait();
                    }
                    return Err(err);
                }
            }
        }

        let mut total = 0_u64;
        let mut first_err: Option<QuorixError> = None;
        for h in handles {
            match h.wait() {
                Ok(Ok(c)) => total = total.saturating_add(c),
                Ok(Err(e)) => {
                    eff_cancel.cancel();
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(e) => {
                    eff_cancel.cancel();
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(CountResponse {
            count: total,
            timed_out: false,
        })
    }

    /// Records the fields and `(field, term)` pairs whose statistics `request` needs on
    /// `segments` during `dfs_query_then_fetch`.
    pub fn collect_dfs_needs(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_query::exec::DfsNeeds> {
        let graph_request;
        let request = match quorix_query::graph_match::expand_graph_queries(
            &request.query,
            analyzers,
            &|field| {
                segments.iter().find_map(|seg| {
                    let fid = seg.field_id_by_name(field, sec)?;
                    seg.field_info(fid, sec)?.analyzer.clone()
                })
            },
        ) {
            Some(query) => {
                graph_request = SearchRequest {
                    query,
                    ..request.clone()
                };
                &graph_request
            }
            None => request,
        };
        if !request.derived.is_empty()
            && crate::derived::derived_query_field(&request.query, &request.derived).is_some()
        {
            // Derived queries rewrite to `IdsQuery`, which reads no BM25 statistics.
            return Ok((Vec::new(), Vec::new()));
        }
        let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
        quorix_query::collect_dfs_needs(
            &request.query,
            &seg_refs,
            sec,
            analyzers,
            QueryExecOptions {
                bm25: request.bm25,
                enable_cbo: request.enable_cbo,
                knn_checked: false,
            },
            request.explain,
        )
    }

    /// Runs each sub-query of a `hybrid` query independently on this node without normalizing or
    /// fusing, returning deduplicated candidates and per-sub-query hit lists for the coordinating
    /// node to normalize and fuse across all indices.
    pub fn query_hybrid(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        groups: &[SearchGroup],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
        fetch_depth: usize,
    ) -> QuorixResult<(Vec<Candidate>, Vec<Vec<HybridSubqueryHit>>, QueryState)> {
        let shards = shards_of(groups);
        let mut parts = Vec::with_capacity(shards.len());
        for (range, request) in &shards {
            if let Some((hybrid, wrapper_filters)) = unwrap_hybrid_query(&request.query) {
                hybrid.validate()?;
                let shared_filter = combine_filters(hybrid.filter.as_deref(), &wrapper_filters);
                parts.push((range.clone(), *request, hybrid, shared_filter));
            }
        }
        let Some(&(_, first_request, first_hybrid, _)) = parts.first() else {
            return Err(QuorixError::Internal {
                reason: "a hybrid search needs a hybrid query for every index".to_owned(),
                caused_by: None,
            });
        };
        validate_hybrid_request(first_request, first_hybrid)?;
        let num_queries = parts
            .iter()
            .map(|(_, _, h, _)| h.queries.len())
            .max()
            .unwrap_or(0);
        let depth = fetch_depth.max(1);
        let has_sort = !first_request.sort.is_empty();
        let is_score_primary = first_request.sort.is_empty()
            || matches!(first_request.sort[0].field, SortField::Score);
        let use_field_sort = has_sort && !is_score_primary;
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
        let mut offsets = Vec::with_capacity(segments.len());
        if use_field_sort {
            let mut total_docs = 0_u32;
            for seg in segments {
                offsets.push(total_docs);
                total_docs = total_docs.saturating_add(seg.doc_count_internal(&priv_token));
            }
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut cand_map: hashbrown::HashMap<(usize, u32), u32> = hashbrown::HashMap::new();
        let mut subqueries: Vec<Vec<HybridSubqueryHit>> = Vec::with_capacity(num_queries);
        let mut shard_needs_exact = vec![false; parts.len()];
        let mut shard_doc_sets: Vec<hashbrown::HashSet<(usize, u32)>> = (0..parts.len())
            .map(|_| hashbrown::HashSet::new())
            .collect();

        let mut rewritten_subs: Vec<Vec<Option<Query>>> = parts
            .iter()
            .map(|(_, _, h, _)| vec![None; h.queries.len()])
            .collect();
        #[allow(clippy::needless_range_loop)]
        for position in 0..num_queries {
            let mut hits: Vec<HybridSubqueryHit> = Vec::new();
            for (group_idx, (range, request, hybrid, shared_filter)) in parts.iter().enumerate() {
                cancel.check()?;
                let Some(sub_query) = hybrid.queries.get(position) else {
                    continue;
                };
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                let breakers = self.breakers_snapshot();
                let pushed = quorix_query::rewrite_knn_on_shard(
                    push_down_hybrid_filter(sub_query, shared_filter.as_ref()),
                    &quorix_query::KnnRewriteContext {
                        segments: &seg_refs,
                        sec,
                        analyzers,
                        cancel: &cancel,
                        breakers: breakers.as_ref(),
                        keep_explain_meta: request.explain,
                        index_ef_search: None,
                    },
                )?;
                rewritten_subs[group_idx][position] = Some(pushed.clone());
                if use_field_sort {
                    let mut sub_req = (*request).clone();
                    sub_req.query = pushed;
                    sub_req.from = 0;
                    sub_req.size = depth;
                    sub_req.track_scores = true;
                    sub_req.min_score = None;
                    sub_req.track_total_hits = TrackTotalHits::Count(depth as u64);
                    let mut phase = self.query_phase(
                        &segments[range.clone()],
                        &offsets[range.clone()],
                        &sub_req,
                        None,
                        depth,
                        analyzers,
                        sec,
                        &cancel,
                        false,
                        None,
                        0,
                    )?;
                    if parts.len() > 1 {
                        unscale_sort_keys(&mut phase.winners, &sub_req);
                    }
                    if phase.total_hits.relation == TotalHitsRelation::Gte
                        || phase.total_hits.value > phase.winners.len() as u64
                    {
                        shard_needs_exact[group_idx] = true;
                    }
                    for w in phase.winners {
                        let global_seg = w.segment_index + range.start;
                        let key = (global_seg, w.doc_id);
                        shard_doc_sets[group_idx].insert(key);
                        let candidate = match cand_map.get(&key) {
                            Some(&id) => id,
                            None => {
                                let id = u32::try_from(candidates.len()).unwrap_or(u32::MAX);
                                candidates.push(Candidate {
                                    doc: DocRef {
                                        group: u32::try_from(group_idx).unwrap_or(u32::MAX),
                                        segment: segments[global_seg].segment_ulid(),
                                        doc_id: w.doc_id,
                                    },
                                    score: w.score,
                                    sort_keys: w.sort_keys,
                                    rescore_trace: None,
                                });
                                cand_map.insert(key, id);
                                id
                            }
                        };
                        hits.push(HybridSubqueryHit {
                            group: u32::try_from(group_idx).unwrap_or(u32::MAX),
                            candidate,
                            score: f64::from(w.score),
                        });
                    }
                } else {
                    let seg_refs: Vec<&dyn SegmentReader> =
                        segments[range.clone()].iter().map(Arc::as_ref).collect();
                    let mut opts = TopKSearchOptions::new(analyzers, sec);
                    opts.from = 0;
                    opts.size = depth;
                    opts.track_total_hits = TrackTotalHits::Count(depth as u64);
                    opts.bm25 = request.bm25;
                    opts.enable_cbo = request.enable_cbo;
                    opts.cancel = Some(&cancel);
                    opts.breakers = breakers.as_ref();
                    let res = execute_top_k_on_shard(&pushed, &seg_refs, opts)?;
                    if res.total_hits.relation == TotalHitsRelation::Gte
                        || res.total_hits.value > res.hits.len() as u64
                    {
                        shard_needs_exact[group_idx] = true;
                    }
                    for h in res.hits {
                        let global_seg = h.segment_index + range.start;
                        let key = (global_seg, h.doc_id);
                        shard_doc_sets[group_idx].insert(key);
                        let candidate = match cand_map.get(&key) {
                            Some(&id) => id,
                            None => {
                                let id = u32::try_from(candidates.len()).unwrap_or(u32::MAX);
                                candidates.push(Candidate {
                                    doc: DocRef {
                                        group: u32::try_from(group_idx).unwrap_or(u32::MAX),
                                        segment: segments[global_seg].segment_ulid(),
                                        doc_id: h.doc_id,
                                    },
                                    score: h.score,
                                    sort_keys: if has_sort {
                                        vec![SortValue::Score(h.score)]
                                    } else {
                                        Vec::new()
                                    },
                                    rescore_trace: None,
                                });
                                cand_map.insert(key, id);
                                id
                            }
                        };
                        hits.push(HybridSubqueryHit {
                            group: u32::try_from(group_idx).unwrap_or(u32::MAX),
                            candidate,
                            score: f64::from(h.score),
                        });
                    }
                }
            }
            hits.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.group.cmp(&b.group))
                    .then_with(|| a.candidate.cmp(&b.candidate))
            });
            // Keep per-shard top-`depth` hits so local co-located shards are not truncated before
            // the coordinator fuses all shards together.
            subqueries.push(hits);
        }

        // Populate full sort keys (including tie-breakers) when sorting by `_score` with extras.
        if has_sort && !use_field_sort && first_request.sort.len() > 1 {
            let mut by_group: Vec<Vec<(usize, InnerDoc)>> = vec![Vec::new(); parts.len()];
            for (cand_idx, cand) in candidates.iter().enumerate() {
                let g = cand.doc.group as usize;
                let range = &parts[g].0;
                if let Some(rel_seg) = segments[range.clone()]
                    .iter()
                    .position(|s| s.segment_ulid() == cand.doc.segment)
                {
                    by_group[g].push((
                        cand_idx,
                        InnerDoc {
                            segment_index: rel_seg,
                            doc_id: cand.doc.doc_id,
                            score: cand.score,
                        },
                    ));
                }
            }
            for (g, entries) in by_group.into_iter().enumerate() {
                if entries.is_empty() {
                    continue;
                }
                let range = &parts[g].0;
                let request = parts[g].1;
                let docs: Vec<InnerDoc> = entries.iter().map(|&(_, d)| d).collect();
                let ranked =
                    rank_inner_docs(&segments[range.clone()], request, &docs, analyzers, sec)?;
                let mut key_map: hashbrown::HashMap<(usize, u32), Vec<SortValue>> =
                    hashbrown::HashMap::with_capacity(ranked.len());
                for r in ranked {
                    key_map.insert((r.segment_index, r.doc_id), r.sort_keys);
                }
                for (cand_idx, doc) in entries {
                    if let Some(keys) = key_map.remove(&(doc.segment_index, doc.doc_id)) {
                        candidates[cand_idx].sort_keys = keys;
                    }
                }
            }
        }

        let mut total_count = 0_u64;
        for (group_idx, (range, _request, hybrid, shared_filter)) in parts.iter().enumerate() {
            if shard_needs_exact[group_idx] {
                total_count = total_count.saturating_add(count_hybrid_shard_matches_rewritten(
                    &segments[range.clone()],
                    &rewritten_subs[group_idx],
                    hybrid,
                    shared_filter.as_ref(),
                    analyzers,
                    sec,
                )?);
            } else {
                total_count = total_count.saturating_add(shard_doc_sets[group_idx].len() as u64);
            }
        }
        let total_hits = TotalHits {
            value: total_count,
            relation: TotalHitsRelation::Eq,
        };

        let mut explain_plans = Vec::with_capacity(shards.len());
        for (group_idx, (range, request)) in shards.iter().enumerate() {
            explain_plans.push(if request.explain && !candidates.is_empty() {
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                let explain_query = if let Some((_, _, hybrid, _)) = parts.get(group_idx) {
                    Query::Hybrid(HybridQuery {
                        queries: rewritten_subs[group_idx]
                            .iter()
                            .filter_map(Clone::clone)
                            .collect(),
                        pagination_depth: hybrid.pagination_depth,
                        filter: None,
                        boost: hybrid.boost,
                        name: hybrid.name.clone(),
                    })
                } else {
                    request.query.clone()
                };
                Some(Arc::new(PreparedShardPlan::prepare_unfolded(
                    &explain_query,
                    &seg_refs,
                    &seg_refs,
                    sec,
                    analyzers,
                    request.bm25,
                )?))
            } else {
                None
            });
        }
        Ok((
            candidates,
            subqueries,
            QueryState {
                explain_plans,
                rescore_plans: Vec::new(),
                resolved_queries: Vec::new(),
                hybrid_total_hits: Some(total_hits),
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn hybrid_query_phase(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        shards: &[(Range<usize>, &SearchRequest)],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        eff_cancel: &CancellationToken,
    ) -> QuorixResult<MergedPhase> {
        let mut parts = Vec::with_capacity(shards.len());
        for (range, request) in shards {
            if let Some((hybrid, wrapper_filters)) = unwrap_hybrid_query(&request.query) {
                hybrid.validate()?;
                // Combine `hybrid.filter` with the outer filters (alias filter, `post_filter`).
                let shared_filter = combine_filters(hybrid.filter.as_deref(), &wrapper_filters);
                parts.push((range.clone(), hybrid, shared_filter));
            }
        }
        let (Some(&(_, request)), Some((_, hybrid, _))) = (shards.first(), parts.first()) else {
            return Err(QuorixError::Internal {
                reason: "a hybrid search needs a hybrid query for every index".to_owned(),
                caused_by: None,
            });
        };
        let hybrid = *hybrid;
        validate_hybrid_request(request, hybrid)?;
        let fusion_cfg = request.hybrid_fusion.clone().unwrap_or_default();
        let mut fetch_depth = hybrid.pagination_depth.unwrap_or(request.size).max(1);
        if let HybridFusionConfig::Rrf(ref rrf) = fusion_cfg
            && let Some(ws) = rrf.window_size
        {
            fetch_depth = fetch_depth.max(ws);
        }

        let is_score_primary =
            request.sort.is_empty() || matches!(request.sort[0].field, SortField::Score);
        let use_field_sort = !request.sort.is_empty() && !is_score_primary;
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
        let mut offsets = Vec::with_capacity(segments.len());
        if use_field_sort {
            let mut total_docs = 0_u32;
            for seg in segments {
                offsets.push(total_docs);
                total_docs = total_docs.saturating_add(seg.doc_count_internal(&priv_token));
            }
        }

        // Every sub-query runs on its own, with the shared filter pushed down into lexical and k-NN
        // sub-queries. The hits of all indices are ranked together before the fusion.
        let mut subquery_hits: Vec<Vec<HybridDocHit>> = Vec::with_capacity(hybrid.queries.len());
        let mut shard_needs_exact = vec![false; parts.len()];
        let mut shard_doc_sets: Vec<hashbrown::HashSet<(usize, u32)>> = (0..parts.len())
            .map(|_| hashbrown::HashSet::new())
            .collect();

        let mut rewritten_subs: Vec<Vec<Option<Query>>> = parts
            .iter()
            .map(|(_, h, _)| vec![None; h.queries.len()])
            .collect();
        #[allow(clippy::needless_range_loop)]
        for position in 0..hybrid.queries.len() {
            let mut hits: Vec<HybridDocHit> = Vec::new();
            for (part_idx, (range, hybrid, shared_filter)) in parts.iter().enumerate() {
                eff_cancel.check()?;
                let Some(sub_query) = hybrid.queries.get(position) else {
                    continue;
                };
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                let breakers = self.breakers_snapshot();
                let pushed = quorix_query::rewrite_knn_on_shard(
                    push_down_hybrid_filter(sub_query, shared_filter.as_ref()),
                    &quorix_query::KnnRewriteContext {
                        segments: &seg_refs,
                        sec,
                        analyzers,
                        cancel: eff_cancel,
                        breakers: breakers.as_ref(),
                        keep_explain_meta: shards[part_idx].1.explain,
                        index_ef_search: None,
                    },
                )?;
                rewritten_subs[part_idx][position] = Some(pushed.clone());
                if use_field_sort {
                    let mut sub_req = shards[part_idx].1.clone();
                    sub_req.query = pushed;
                    sub_req.from = 0;
                    sub_req.size = fetch_depth;
                    sub_req.track_scores = true;
                    sub_req.min_score = None;
                    sub_req.track_total_hits = TrackTotalHits::Count(fetch_depth as u64);
                    let phase = self.query_phase(
                        &segments[range.clone()],
                        &offsets[range.clone()],
                        &sub_req,
                        None,
                        fetch_depth,
                        analyzers,
                        sec,
                        eff_cancel,
                        false,
                        None,
                        0,
                    )?;
                    if phase.total_hits.relation == TotalHitsRelation::Gte
                        || phase.total_hits.value > phase.winners.len() as u64
                    {
                        shard_needs_exact[part_idx] = true;
                    }
                    for w in phase.winners {
                        let global_seg = w.segment_index + range.start;
                        shard_doc_sets[part_idx].insert((global_seg, w.doc_id));
                        hits.push(HybridDocHit {
                            segment_index: global_seg,
                            doc_id: w.doc_id,
                            score: f64::from(w.score),
                        });
                    }
                } else {
                    let seg_refs: Vec<&dyn SegmentReader> =
                        segments[range.clone()].iter().map(Arc::as_ref).collect();
                    let mut opts = TopKSearchOptions::new(analyzers, sec);
                    opts.from = 0;
                    opts.size = fetch_depth;
                    opts.track_total_hits = TrackTotalHits::Count(fetch_depth as u64);
                    opts.bm25 = request.bm25;
                    opts.enable_cbo = request.enable_cbo;
                    opts.cancel = Some(eff_cancel);
                    opts.breakers = breakers.as_ref();
                    let res = execute_top_k_on_shard(&pushed, &seg_refs, opts)?;
                    if res.total_hits.relation == TotalHitsRelation::Gte
                        || res.total_hits.value > res.hits.len() as u64
                    {
                        shard_needs_exact[part_idx] = true;
                    }
                    for h in res.hits {
                        let global_seg = h.segment_index + range.start;
                        shard_doc_sets[part_idx].insert((global_seg, h.doc_id));
                        hits.push(HybridDocHit {
                            segment_index: global_seg,
                            doc_id: h.doc_id,
                            score: f64::from(h.score),
                        });
                    }
                }
            }
            if parts.len() > 1 {
                hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
            subquery_hits.push(hits);
        }

        let mut fused = fuse_subquery_hits(&subquery_hits, &fusion_cfg, hybrid.boost)?;
        let original_len = fused.len();
        if request.from > original_len {
            return Err(QuorixError::IllegalArgument {
                reason: "Reached end of search result, increase pagination_depth value to see more results".to_owned(),
            });
        }
        let use_min_score = request.min_score.is_some() && is_score_primary;
        if let Some(min_score) = request.min_score
            && is_score_primary
        {
            fused.retain(|h| (h.score as f32) >= min_score);
        }

        let mut union_count = 0_u64;
        for (part_idx, (range, hybrid, shared_filter)) in parts.iter().enumerate() {
            if shard_needs_exact[part_idx] {
                union_count = union_count.saturating_add(count_hybrid_shard_matches_rewritten(
                    &segments[range.clone()],
                    &rewritten_subs[part_idx],
                    hybrid,
                    shared_filter.as_ref(),
                    analyzers,
                    sec,
                )?);
            } else {
                union_count = union_count.saturating_add(shard_doc_sets[part_idx].len() as u64);
            }
        }
        let raw_max_score = if use_field_sort {
            None
        } else if fused.is_empty() {
            Some(0.0_f32)
        } else {
            fused.first().map(|h| h.score as f32)
        };
        let total_hits = if use_min_score {
            TotalHits {
                value: fused.len() as u64,
                relation: TotalHitsRelation::Eq,
            }
        } else {
            match request.track_total_hits {
                TrackTotalHits::Accurate => TotalHits {
                    value: union_count,
                    relation: TotalHitsRelation::Eq,
                },
                TrackTotalHits::Count(cap) => {
                    if union_count > cap {
                        TotalHits {
                            value: cap,
                            relation: TotalHitsRelation::Gte,
                        }
                    } else {
                        TotalHits {
                            value: union_count,
                            relation: TotalHitsRelation::Eq,
                        }
                    }
                }
            }
        };

        let mut explain_plans = Vec::with_capacity(shards.len());
        for (part_idx, (range, request)) in shards.iter().enumerate() {
            explain_plans.push(if request.explain && !fused.is_empty() {
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                let explain_query = if let Some((_, hybrid, _)) = parts.get(part_idx) {
                    Query::Hybrid(HybridQuery {
                        queries: rewritten_subs[part_idx]
                            .iter()
                            .filter_map(Clone::clone)
                            .collect(),
                        pagination_depth: hybrid.pagination_depth,
                        filter: None,
                        boost: hybrid.boost,
                        name: hybrid.name.clone(),
                    })
                } else {
                    request.query.clone()
                };
                Some(Arc::new(PreparedShardPlan::prepare_unfolded(
                    &explain_query,
                    &seg_refs,
                    &seg_refs,
                    sec,
                    analyzers,
                    request.bm25,
                )?))
            } else {
                None
            });
        }
        let has_sort = !request.sort.is_empty();
        let winners = if has_sort {
            let docs: Vec<InnerDoc> = fused
                .into_iter()
                .map(|h| InnerDoc {
                    segment_index: h.segment_index,
                    doc_id: h.doc_id,
                    score: h.score as f32,
                })
                .collect();
            rank_inner_docs(segments, request, &docs, analyzers, sec)?
        } else {
            fused
                .into_iter()
                .map(|h| SortCandidate {
                    segment_index: h.segment_index,
                    doc_id: h.doc_id,
                    score: h.score as f32,
                    sort_keys: Vec::new(),
                    rescore_trace: None,
                })
                .collect()
        };
        Ok(MergedPhase {
            winners,
            total_hits,
            max_score: raw_max_score,
            explain_plans,
            rescore_plans: Vec::new(),
            resolved_queries: Vec::new(),
            timed_out: false,
        })
    }
}

/// Reads the hits of the final page: `_source`, `_id`, requested fields and explanations.
/// How the winners of a phase are read.
#[derive(Clone, Copy)]
struct FetchMode<'a> {
    /// Point in time and scroll searches carry the `_shard_doc` tie-breaker.
    force_shard_doc: bool,
    /// Path of nested documents: they have no `_id` of their own.
    nested_path: Option<&'a [String]>,
}

impl FetchMode<'static> {
    fn root(force_shard_doc: bool) -> Self {
        Self {
            force_shard_doc,
            nested_path: None,
        }
    }
}

fn push_rescore_step(winner: &mut SortCandidate, in_window: bool, second: Option<f32>) {
    let mut steps = winner.rescore_trace.take().map_or_else(Vec::new, Vec::from);
    steps.push(RescoreStep {
        first: winner.score,
        in_window,
        second,
    });
    winner.rescore_trace = Some(steps.into_boxed_slice());
}

#[allow(clippy::too_many_arguments)]
fn fetch_hits(
    segments: &[Arc<dyn SegmentReader>],
    request: &SearchRequest,
    winners: Vec<SortCandidate>,
    explain_plan: Option<&PreparedShardPlan>,
    precomputed_rescore_plans: &[Arc<PreparedShardPlan>],
    mode: FetchMode<'_>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SearchHitDocument>> {
    let FetchMode {
        force_shard_doc,
        nested_path,
    } = mode;
    let resolve_ids = nested_path.is_none();
    let rescore_plans: Vec<(&crate::RescoreClause, Arc<PreparedShardPlan>)> =
        if explain_plan.is_some() && !request.rescore.is_empty() {
            if precomputed_rescore_plans.len() == request.rescore.len() {
                request
                    .rescore
                    .iter()
                    .zip(precomputed_rescore_plans.iter().cloned())
                    .collect()
            } else {
                let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
                let mut plans = Vec::with_capacity(request.rescore.len());
                for clause in &request.rescore {
                    let plan = PreparedShardPlan::prepare_unfolded(
                        &clause.query,
                        &seg_refs,
                        &seg_refs,
                        sec,
                        analyzers,
                        quorix_query::Bm25Params::default(),
                    )?;
                    plans.push((clause, Arc::new(plan)));
                }
                plans
            }
        } else {
            Vec::new()
        };
    let return_scores =
        request.sort.is_empty() || sort_needs_score(&request.sort) || request.track_scores;
    let omit_source = request.should_omit_source();
    let projector = SourceProjector::compile(request.shown_source(), sec)?;

    // Group winning doc_ids by segment for single batched `fetch_stored_sources` per segment.
    let need_raw_source = !request.script_fields.is_empty()
        && request
            .script_fields
            .values()
            .any(|s| s.source.contains("_source"));
    let mut fetched_sources: Vec<Option<Bytes>> = vec![None; winners.len()];
    let mut raw_sources_buf: Vec<Option<Bytes>> = vec![None; winners.len()];
    let hl_projector = if request.keep_full_source {
        Some(SourceProjector::compile(&crate::SourceFilter::All, sec)?)
    } else {
        None
    };
    let raw_projector =
        if hl_projector.is_none() && need_raw_source && (sec.has_fls() || sec.has_masking()) {
            Some(SourceProjector::compile(&crate::SourceFilter::All, sec)?)
        } else {
            None
        };
    let script_source_sec = if sec.has_fls() || sec.has_masking() {
        fetch_sec_for_projection(sec)
    } else {
        sec.clone()
    };
    let mut full_sources: Vec<Option<Bytes>> = vec![None; winners.len()];
    if (!omit_source || need_raw_source || hl_projector.is_some()) && !winners.is_empty() {
        let mut by_seg: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
        for (pos, w) in winners.iter().enumerate() {
            by_seg
                .entry(w.segment_index)
                .or_default()
                .push((pos, w.doc_id));
        }

        for (seg_idx, entries) in by_seg {
            let doc_ids: Vec<u32> = entries.iter().map(|&(_, d)| d).collect();
            let raw_sources = block_on_fetch(
                segments[seg_idx].fetch_stored_sources(&doc_ids, &script_source_sec),
            )?;
            for ((winner_pos, _), maybe_raw) in entries.into_iter().zip(raw_sources) {
                if let Some(raw) = maybe_raw {
                    // A nested document is projected inside the path that leads to it, so that
                    // patterns and field rules name its fields the way the root document does.
                    let doc = match nested_path {
                        Some(path) => wrap_in_path(path, &raw),
                        None => raw.clone(),
                    };
                    let full_projected = if let Some(hp) = &hl_projector {
                        hp.project(&doc)?
                    } else if let Some(rp) = &raw_projector {
                        rp.project(&doc)?
                    } else {
                        None
                    };
                    if need_raw_source {
                        raw_sources_buf[winner_pos] = match (full_projected.as_ref(), nested_path) {
                            (Some(projected), Some(path)) => {
                                Some(unwrap_from_path(path, projected.clone()))
                            }
                            (Some(projected), None) => Some(projected.clone()),
                            (None, _) => Some(raw),
                        };
                    }
                    if !omit_source {
                        fetched_sources[winner_pos] = match (projector.project(&doc)?, nested_path)
                        {
                            (Some(projected), Some(path)) => {
                                Some(unwrap_from_path(path, projected))
                            }
                            (projected, _) => projected,
                        };
                    }
                    if hl_projector.is_some() {
                        full_sources[winner_pos] = full_projected;
                    }
                }
            }
        }
    }

    // Resolve `_id`, `docvalue_fields`, and optional `explain` for each winning hit.
    let mut batched_ids: Vec<Option<String>> = vec![None; winners.len()];
    if resolve_ids && !winners.is_empty() {
        let mut by_seg: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
        for (pos, w) in winners.iter().enumerate() {
            by_seg
                .entry(w.segment_index)
                .or_default()
                .push((pos, w.doc_id));
        }
        for (seg_idx, entries) in by_seg {
            let doc_ids: Vec<u32> = entries.iter().map(|&(_, d)| d).collect();
            let resolved = segments[seg_idx].primary_ids_for_docs(&doc_ids, sec);
            for ((winner_pos, _), maybe_id) in entries.into_iter().zip(resolved) {
                if let Some(id) = maybe_id {
                    batched_ids[winner_pos] = Some(id.to_owned());
                }
            }
        }
    }
    let mut hits = Vec::with_capacity(winners.len());
    let mut id_cache: BTreeMap<(usize, u32), String> = BTreeMap::new();
    for (pos, w) in winners.into_iter().enumerate() {
        let seg = segments[w.segment_index].as_ref();
        let id = if !resolve_ids {
            String::new()
        } else if let Some(resolved) = batched_ids[pos].take() {
            resolved
        } else if let Some(cached) = id_cache.get(&(w.segment_index, w.doc_id)) {
            cached.clone()
        } else {
            let resolved = resolve_doc_id(seg, w.doc_id, sec);
            id_cache.insert((w.segment_index, w.doc_id), resolved.clone());
            resolved
        };

        let mut fields = BTreeMap::new();
        if !request.docvalue_fields.is_empty() {
            extract_docvalue_fields(seg, w.doc_id, &request.docvalue_fields, sec, &mut fields)?;
        }
        if !request.script_fields.is_empty() {
            extract_script_fields_with_source_sec(
                seg,
                w.doc_id,
                w.score,
                &request.script_fields,
                raw_sources_buf[pos].as_deref(),
                sec,
                &script_source_sec,
                &mut fields,
            )?;
        }
        if !request.derived.is_empty() && !request.fields.is_empty() {
            let wanted: Vec<String> = request
                .derived
                .keys()
                .filter(|name| {
                    request
                        .fields
                        .iter()
                        .any(|pattern| crate::sort::wildcard_field_match(pattern, name))
                })
                .cloned()
                .collect();
            crate::derived::extract_derived_fields(
                seg,
                w.doc_id,
                &request.derived,
                &wanted,
                sec,
                &mut fields,
            )?;
        }

        let explanation = explain_plan.map(|p| {
            let steps = w.rescore_trace.as_deref().unwrap_or(&[]);
            let first_pass = steps.first().map_or(w.score, |step| step.first);
            let mut explanation = explain_hit(p, seg, w.doc_id, first_pass, sec, analyzers);
            for (step, (clause, plan)) in steps.iter().zip(&rescore_plans) {
                let second = step
                    .second
                    .map(|score| explain_hit(plan, seg, w.doc_id, score, sec, analyzers));
                explanation = crate::rescore_explain::wrap(explanation, clause, step, second);
            }
            explanation
        });

        hits.push(SearchHitDocument {
            index: request.index_name.clone(),
            id,
            score: return_scores.then_some(w.score),
            segment_index: w.segment_index,
            doc_id: w.doc_id,
            source: fetched_sources[pos].take(),
            full_source: full_sources[pos].take(),
            sort: if request.sort.is_empty() && !force_shard_doc {
                Vec::new()
            } else {
                let mut keys = w.sort_keys;
                if !request.sort.is_empty() {
                    apply_missing_sort_sentinels(seg, &request.sort, sec, &mut keys);
                }
                keys
            },
            fields,
            explanation,
        });
    }
    Ok(hits)
}

/// A document of an inner hits group, with the score of the inner query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InnerDoc {
    /// Segment ordinal in the searched segments.
    pub segment_index: usize,
    /// Segment-local document ID.
    pub doc_id: u32,
    /// Score of the inner query.
    pub score: f32,
}

/// Orders the documents of an inner hits group by `request.sort` (`_score` descending without
/// one) the way a search orders its hits, with the sort values in each candidate.
pub fn rank_inner_docs(
    segments: &[Arc<dyn SegmentReader>],
    request: &SearchRequest,
    docs: &[InnerDoc],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SortCandidate>> {
    let mut specs = effective_sort_specs(&request.sort);
    cast_custom_missing(segments, &mut specs, sec);
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
    let mut offsets = Vec::with_capacity(segments.len());
    let mut total_docs = 0_u32;
    for seg in segments {
        offsets.push(total_docs);
        total_docs = total_docs.saturating_add(seg.doc_count_internal(&priv_token));
    }
    let mut windows: BTreeMap<(usize, u32), Vec<usize>> = BTreeMap::new();
    for (pos, doc) in docs.iter().enumerate() {
        windows
            .entry((doc.segment_index, doc.doc_id / MICRO_BATCH_DOCS as u32))
            .or_default()
            .push(pos);
    }
    let mut candidates: Vec<SortCandidate> = docs
        .iter()
        .map(|doc| SortCandidate {
            segment_index: doc.segment_index,
            doc_id: doc.doc_id,
            score: doc.score,
            sort_keys: Vec::new(),
            rescore_trace: None,
        })
        .collect();
    let mut nested_filter_cache = crate::sort::NestedSortFilterCache::default();
    let all_seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(|s| s.as_ref()).collect();
    nested_filter_cache.rewrite_nested_filters(&specs, &all_seg_refs, sec, None)?;
    for ((segment_index, window), positions) in windows {
        let Some(segment) = segments.get(segment_index) else {
            continue;
        };
        let base_doc = window * MICRO_BATCH_DOCS as u32;
        let mut mask = quorix_query::SelectionMask::new_empty();
        let mut scores = [0.0_f32; MICRO_BATCH_DOCS];
        for &pos in &positions {
            let rel = (docs[pos].doc_id - base_doc) as usize;
            mask.set(rel);
            scores[rel] = docs[pos].score;
        }
        let mut columns = Vec::new();
        crate::sort::extract_window_sort_keys_with_cache(
            segment.as_ref(),
            offsets[segment_index],
            base_doc,
            &mask,
            &specs,
            &scores,
            sec,
            analyzers,
            Some(&mut nested_filter_cache),
            &mut columns,
        )?;
        for &pos in &positions {
            let rel = (docs[pos].doc_id - base_doc) as usize;
            candidates[pos].sort_keys = columns.iter().map(|column| column[rel].clone()).collect();
        }
    }
    candidates.sort_by(|a, b| compare_candidates(a, b, &specs));
    Ok(candidates)
}

/// Reads the winners of an inner hits group like a search reads its hits (`_source`,
/// `docvalue_fields`, `script_fields`, sort values and an explanation when `explain_plan` is
/// given). `nested_path` names the path of nested documents: their `_source` is the object at
/// that path, filtered as if it sat inside the root document. Nested documents have no `_id` of
/// their own, so `resolve_ids` is off for them.
pub fn fetch_inner_hits(
    segments: &[Arc<dyn SegmentReader>],
    request: &SearchRequest,
    winners: Vec<SortCandidate>,
    explain_plan: Option<&PreparedShardPlan>,
    nested_path: Option<&[String]>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SearchHitDocument>> {
    fetch_hits(
        segments,
        request,
        winners,
        explain_plan,
        &[],
        FetchMode {
            force_shard_doc: false,
            nested_path,
        },
        analyzers,
        sec,
    )
}

/// `{"a":{"b":<doc>}}` for the path `["a", "b"]`, with JSON-escaped field names.
pub(crate) fn wrap_in_path(path: &[String], doc: &Bytes) -> Bytes {
    let mut out = Vec::with_capacity(doc.len() + path.len() * 8);
    for segment in path {
        out.push(b'{');
        crate::source_filter::write_json_string(segment, &mut out);
        out.push(b':');
    }
    out.extend_from_slice(doc);
    out.extend(std::iter::repeat_n(b'}', path.len()));
    Bytes::from(out)
}

/// The object at `path` of a projected wrapped document; `{}` when the projection removed it.
pub(crate) fn unwrap_from_path(path: &[String], projected: Bytes) -> Bytes {
    let inner = std::str::from_utf8(&projected)
        .ok()
        .and_then(|text| sonic_rs::get(text, path.iter().map(String::as_str)).ok())
        .map(|value| value.as_raw_str().to_owned());
    inner.map_or_else(
        || Bytes::from_static(b"{}"),
        |raw| Bytes::from(raw.into_bytes()),
    )
}

/// Merged candidates of all indices with the explain plan of each.
struct MergedPhase {
    winners: Vec<SortCandidate>,
    total_hits: TotalHits,
    max_score: Option<f32>,
    explain_plans: Vec<Option<Arc<PreparedShardPlan>>>,
    rescore_plans: Vec<Vec<Arc<PreparedShardPlan>>>,
    resolved_queries: Vec<Option<Query>>,
    timed_out: bool,
}

/// Turns the sort keys of `scaled_float` fields into their values, so that indices with different
/// scaling factors compare by value.
fn unscale_sort_keys(winners: &mut [SortCandidate], request: &SearchRequest) {
    for (position, spec) in request.sort.iter().enumerate() {
        let Some(factor) = spec.scaled_float_factor else {
            continue;
        };
        // Read as another type, the keys are decoded already.
        if NumericCast::of(spec, "scaled_float").is_some() {
            continue;
        }
        for winner in winners.iter_mut() {
            if let Some(key @ SortValue::I64(_)) = winner.sort_keys.get_mut(position)
                && let SortValue::I64(scaled) = *key
            {
                *key = SortValue::F64(quorix_index::decode_scaled_float(scaled, factor));
            }
        }
    }
}

/// Shows `scaled_float` sort values as floats. A node that searches only one of the indices of
/// a search does this itself, as the merge over several indices would.
pub fn unscale_candidates(hits: &mut [Candidate], request: &SearchRequest) {
    for (position, spec) in request.sort.iter().enumerate() {
        let Some(factor) = spec.scaled_float_factor else {
            continue;
        };
        // Read as another type, the keys are decoded already.
        if NumericCast::of(spec, "scaled_float").is_some() {
            continue;
        }
        for hit in hits.iter_mut() {
            if let Some(key @ SortValue::I64(_)) = hit.sort_keys.get_mut(position)
                && let SortValue::I64(scaled) = *key
            {
                *key = SortValue::F64(quorix_index::decode_scaled_float(scaled, factor));
            }
        }
    }
}

/// The collapse group of a hit, as bytes that are equal for equal values on every node.
///
/// # Errors
///
/// The document has several values, or the segment is not one of `segments`.
pub fn collapse_group(
    segments: &[Arc<dyn SegmentReader>],
    doc: &DocRef,
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<Vec<u8>> {
    let segment = segments
        .iter()
        .find(|segment| segment.segment_ulid() == doc.segment)
        .ok_or_else(|| QuorixError::Internal {
            reason: "a hit names a segment that this search does not hold".to_owned(),
            caused_by: None,
        })?;
    Ok(group_key(segment.as_ref(), field, doc.doc_id, sec)?.to_bytes())
}

/// The collapse group of one document in `segment`, as canonical bytes.
///
/// # Errors
///
/// Returns an error if the document has several values or doc values cannot be read.
pub fn collapse_group_for_doc(
    segment: &dyn SegmentReader,
    field: &str,
    doc_id: u32,
    sec: &SecurityContext,
) -> QuorixResult<Vec<u8>> {
    Ok(group_key(segment, field, doc_id, sec)?.to_bytes())
}

fn merge_query_phases(
    mut phases: Vec<QueryPhase>,
    request: &SearchRequest,
    force_shard_doc: bool,
) -> MergedPhase {
    let explain_plans = phases
        .iter_mut()
        .map(|phase| phase.explain_plan.take())
        .collect();
    let rescore_plans = phases
        .iter_mut()
        .map(|phase| std::mem::take(&mut phase.rescore_plans))
        .collect();
    let resolved_queries = phases
        .iter_mut()
        .map(|phase| phase.resolved_query.take())
        .collect();
    if phases.len() == 1
        && let Some(phase) = phases.pop()
    {
        return MergedPhase {
            winners: phase.winners,
            total_hits: phase.total_hits,
            max_score: phase.max_score,
            explain_plans,
            rescore_plans,
            resolved_queries,
            timed_out: phase.timed_out,
        };
    }
    let total_hits = sum_total_hits(
        phases.iter().map(|p| p.total_hits),
        request.track_total_hits,
    );
    let max_score = phases
        .iter()
        .filter_map(|p| p.max_score)
        .reduce(|a, b| if b > a { b } else { a });
    let timed_out = phases.iter().any(|p| p.timed_out);
    let mut winners: Vec<SortCandidate> = phases.into_iter().flat_map(|p| p.winners).collect();
    if request.rescore.is_empty() && !(request.sort.is_empty() && !force_shard_doc) {
        let sort_specs = if force_shard_doc {
            effective_sort_specs_with_shard_doc(&request.sort)
        } else {
            effective_sort_specs(&request.sort)
        };
        winners.sort_by(|a, b| compare_candidates(a, b, &sort_specs));
    } else {
        winners.sort_by(compare_by_score);
    }
    MergedPhase {
        winners,
        total_hits,
        max_score,
        explain_plans,
        rescore_plans,
        resolved_queries,
        timed_out,
    }
}

fn validate_hybrid_request(request: &SearchRequest, hybrid: &HybridQuery) -> QuorixResult<()> {
    if request.from > 0 && hybrid.pagination_depth.is_none() {
        return Err(QuorixError::IllegalArgument {
            reason: "pagination_depth param is missing in the search request".to_owned(),
        });
    }
    if request.sort.len() > 1
        && request
            .sort
            .iter()
            .any(|s| matches!(s.field, SortField::Score))
        && !(request.collapse.is_some()
            && matches!(request.sort[0].field, SortField::Score)
            && request.sort[0].order == SortOrder::Desc)
    {
        return Err(QuorixError::IllegalArgument {
            reason: "_score sort criteria cannot be applied with any other criteria unless the query uses collapse with _score as the primary, descending key. Please select one sort criteria out of them.".to_owned(),
        });
    }
    Ok(())
}

fn count_hybrid_shard_matches_rewritten(
    segments: &[Arc<dyn SegmentReader>],
    rewritten_subs: &[Option<Query>],
    hybrid: &HybridQuery,
    shared_filter: Option<&Query>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<u64> {
    let pushed_queries: Vec<Query> = hybrid
        .queries
        .iter()
        .enumerate()
        .map(|(i, sub)| {
            rewritten_subs
                .get(i)
                .and_then(Clone::clone)
                .unwrap_or_else(|| push_down_hybrid_filter(sub, shared_filter))
        })
        .collect();
    let union_query = Query::Hybrid(HybridQuery {
        queries: pushed_queries,
        pagination_depth: None,
        filter: None,
        boost: 1.0,
        name: None,
    });
    let union_query = quorix_query::rewrite_multi_terms_on_shard(
        &union_query,
        &segments.iter().map(|s| s.as_ref()).collect::<Vec<_>>(),
        sec,
        None,
        None,
    )?;
    let mut total = 0_u64;
    for seg in segments {
        let (bits, _) = execute_query_to_bitset(
            &union_query,
            seg.as_ref(),
            sec,
            analyzers,
            QueryExecOptions::default(),
        )?;
        total = total.saturating_add(bits.count_ones() as u64);
    }
    Ok(total)
}

/// Extracts a `HybridQuery` directly or when wrapped in a simple `bool.must` + `bool.filter`
/// (e.g., `post_filter` or alias filter wrapper).
pub fn unwrap_hybrid_query(query: &Query) -> Option<(&HybridQuery, Vec<Query>)> {
    match query {
        Query::Hybrid(h) => Some((h, Vec::new())),
        Query::Bool(b)
            if b.must.len() == 1
                && b.should.is_empty()
                && b.must_not.is_empty()
                && matches!(b.must[0], Query::Hybrid(_)) =>
        {
            if let Query::Hybrid(ref h) = b.must[0] {
                Some((h, b.filter.clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// When `query` is a `hybrid` query (optionally wrapped in outer `bool.filter` clauses such as
/// alias filters), pushes the combined `hybrid.filter` and wrapper filters into every sub-query
/// and clears `hybrid.filter`. Returns other queries unchanged.
pub fn push_hybrid_filters(query: Query) -> Query {
    let Some((hybrid, wrapper_filters)) = unwrap_hybrid_query(&query) else {
        return query;
    };
    let shared_filter = combine_filters(hybrid.filter.as_deref(), &wrapper_filters);
    let queries = hybrid
        .queries
        .iter()
        .map(|sub| push_down_hybrid_filter(sub, shared_filter.as_ref()))
        .collect();
    Query::Hybrid(HybridQuery {
        queries,
        pagination_depth: hybrid.pagination_depth,
        filter: None,
        boost: hybrid.boost,
        name: hybrid.name.clone(),
    })
}

fn combine_filters(hybrid_filter: Option<&Query>, wrapper_filters: &[Query]) -> Option<Query> {
    let mut clauses: Vec<Query> = Vec::with_capacity(
        usize::from(hybrid_filter.is_some()).saturating_add(wrapper_filters.len()),
    );
    if let Some(hf) = hybrid_filter {
        clauses.push(hf.clone());
    }
    clauses.extend(wrapper_filters.iter().cloned());
    match clauses.len() {
        0 => None,
        1 => clauses.pop(),
        _ => Some(Query::Bool(BoolQuery {
            must: Vec::new(),
            filter: clauses,
            should: Vec::new(),
            must_not: Vec::new(),
            minimum_should_match: None,
            boost: 1.0,
        })),
    }
}

/// Pushes a shared `hybrid.filter` down into both k-NN (`knn.filter`) and lexical (`bool.filter`)
/// sub-queries.
fn push_down_hybrid_filter(sub_query: &Query, shared_filter: Option<&Query>) -> Query {
    let Some(filter) = shared_filter else {
        return sub_query.clone();
    };
    match sub_query {
        Query::Knn(knn) => {
            let mut out = knn.clone();
            out.filter = Some(Box::new(match out.filter.take() {
                None => filter.clone(),
                Some(existing) => Query::Bool(BoolQuery {
                    must: Vec::new(),
                    filter: vec![*existing, filter.clone()],
                    should: Vec::new(),
                    must_not: Vec::new(),
                    minimum_should_match: None,
                    boost: 1.0,
                }),
            }));
            Query::Knn(out)
        }
        Query::Neural(neural) => {
            let mut out = neural.clone();
            out.filter = Some(Box::new(match out.filter.take() {
                None => filter.clone(),
                Some(existing) => Query::Bool(BoolQuery {
                    must: Vec::new(),
                    filter: vec![*existing, filter.clone()],
                    should: Vec::new(),
                    must_not: Vec::new(),
                    minimum_should_match: None,
                    boost: 1.0,
                }),
            }));
            Query::Neural(out)
        }
        other => Query::Bool(BoolQuery {
            must: vec![other.clone()],
            filter: vec![filter.clone()],
            should: Vec::new(),
            must_not: Vec::new(),
            minimum_should_match: None,
            boost: 1.0,
        }),
    }
}

/// Generic monomorphized window loop keeping a single 8 KiB value buffer on the stack
/// (instead of 24 KiB across f64/i64/u64) with tie-aware per-1024-doc-window bounds pruning.
#[allow(clippy::too_many_arguments)]
fn eval_primitive_window_typed<'a, T: Copy + Default>(
    seg_idx: usize,
    seg_base: usize,
    dv: &quorix_index::ScopedDocValues<'_>,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    spec: &'a SortSpec,
    k: usize,
    start_win: usize,
    end_win: usize,
    shared_threshold: Option<&SharedSortThreshold>,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
    mut extract_batch: impl FnMut(
        &quorix_index::ScopedDocValues<'_>,
        u32,
        &[u64; MICRO_BATCH_WORDS],
        &mut [u64; MICRO_BATCH_WORDS],
        &mut [T; MICRO_BATCH_DOCS],
    ) -> QuorixResult<u32>,
    to_sortable: impl Fn(T) -> u64,
    to_key: impl Fn(T) -> PrimitiveKey,
) -> QuorixResult<(BinaryHeap<PrimitiveWorst<'a>>, u64)> {
    let global_seg = seg_base + seg_idx;
    let mut heap: BinaryHeap<PrimitiveWorst<'a>> =
        BinaryHeap::with_capacity(k.min(4096).saturating_add(1));
    let desc = matches!(spec.order, SortOrder::Desc);
    let missing_first = matches!(spec.missing, SortMissing::First);
    let mut matched_count = 0_u64;
    let local_bottom: Cell<Option<(u64, usize, u32)>> =
        Cell::new(shared_threshold.and_then(SharedSortThreshold::load_bottom));

    let mut presence = [0_u64; MICRO_BATCH_WORDS];
    let mut values = [T::default(); MICRO_BATCH_DOCS];

    // With a hit cap, a per-window gate runs before any posting or filter of a window is touched:
    // once the shared hit counter has passed the cap, a window that cannot beat the competitive
    // bottom is skipped (the total is already known to be above the cap, so it stays limit/gte).
    // Without a cap there is never a reason to skip filter evaluation, so no gate is installed.
    let gate_verdict: Cell<Option<(u32, bool)>> = Cell::new(None);
    let mut gate = |base_doc: u32| -> WindowGate {
        let Some(shared) = shared_threshold else {
            return WindowGate::Run;
        };
        if !shared.can_skip_uncounted() {
            return WindowGate::Run;
        }
        if let Some(sb) = shared.load_bottom() {
            local_bottom.set(Some(match local_bottom.get() {
                Some(lb) if !is_strictly_better_bottom(desc, sb, lb) => lb,
                _ => sb,
            }));
        }
        let can_beat = match local_bottom.get() {
            Some((b_val, b_seg, b_doc)) => dv.window_can_beat_sort_bottom(
                base_doc,
                desc,
                missing_first,
                b_val,
                global_seg,
                b_seg,
                b_doc,
            ),
            None => true,
        };
        // Remembered so `on_window` reuses this verdict instead of evaluating the window again.
        gate_verdict.set(Some((base_doc, can_beat)));
        if can_beat {
            WindowGate::Run
        } else {
            WindowGate::Skip
        }
    };
    let gate_ref: Option<&mut dyn FnMut(u32) -> WindowGate> =
        if shared_threshold.is_some_and(|s| s.total_hits_cap.is_some()) {
            Some(&mut gate)
        } else {
            None
        };
    {
        plan.eval_segment_window_range_gated(
            segment,
            seg_idx,
            start_win,
            end_win,
            sec,
            analyzers,
            cancel,
            false,
            gate_ref,
            |base_doc, out_mask, _out_scores| {
                if out_mask.is_empty() {
                    return Ok(());
                }
                let active_count = u64::from(out_mask.count_ones());
                matched_count = matched_count.saturating_add(active_count);
                if let Some(shared) = shared_threshold {
                    shared.record_hits(active_count);
                    if let Some(sb) = shared.load_bottom() {
                        local_bottom.set(Some(match local_bottom.get() {
                            Some(lb) if !is_strictly_better_bottom(desc, sb, lb) => lb,
                            _ => sb,
                        }));
                    }
                }
                // Skip decoding Doc Values entirely when this window cannot beat the current bottom.
                // `matched_count` has already been updated, so `track_total_hits` remains exact.
                // The gate verdict predates this window's filter evaluation; a bottom another
                // worker tightened meanwhile can only turn a "can beat" into "cannot", so only
                // a positive verdict is re-checked against the refreshed bottom.
                let gated = match gate_verdict.take() {
                    Some((gated_base, verdict)) if gated_base == base_doc => Some(verdict),
                    _ => None,
                };
                let window_can_beat = gated != Some(false)
                    && match local_bottom.get() {
                        Some((b_val, b_seg, b_doc)) => dv.window_can_beat_sort_bottom(
                            base_doc,
                            desc,
                            missing_first,
                            b_val,
                            global_seg,
                            b_seg,
                            b_doc,
                        ),
                        None => true,
                    };
                if !window_can_beat {
                    return Ok(());
                }

                let present_count = u64::from(extract_batch(
                    dv,
                    base_doc,
                    out_mask.as_words(),
                    &mut presence,
                    &mut values,
                )?);
                for (wi, &bits) in presence.iter().enumerate() {
                    if bits == 0 {
                        continue;
                    }
                    let base = wi << 6;
                    if bits == u64::MAX {
                        for off in 0..64 {
                            let rel = base + off;
                            let doc_id = base_doc + rel as u32;
                            let value = values[rel];
                            if let Some(bottom) = local_bottom.get()
                                && !candidate_can_beat_bottom(
                                    desc,
                                    to_sortable(value),
                                    global_seg,
                                    doc_id,
                                    bottom,
                                )
                            {
                                continue;
                            }
                            push_primitive_bounded(
                                &mut heap,
                                PrimitiveCandidate {
                                    segment_index: seg_idx,
                                    doc_id,
                                    key: to_key(value),
                                },
                                spec,
                                k,
                            );
                        }
                    } else {
                        let mut w = bits;
                        while w != 0 {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let rel = base + bit;
                            let doc_id = base_doc + rel as u32;
                            let value = values[rel];
                            if let Some(bottom) = local_bottom.get()
                                && !candidate_can_beat_bottom(
                                    desc,
                                    to_sortable(value),
                                    global_seg,
                                    doc_id,
                                    bottom,
                                )
                            {
                                continue;
                            }
                            push_primitive_bounded(
                                &mut heap,
                                PrimitiveCandidate {
                                    segment_index: seg_idx,
                                    doc_id,
                                    key: to_key(value),
                                },
                                spec,
                                k,
                            );
                        }
                    }
                }
                // Tighten local and shared tie-aware bottom when heap is full with a non-missing root.
                if heap.len() == k
                    && let Some(worst) = heap.peek()
                    && let Some(s) = primitive_key_sortable(worst.cand.key)
                {
                    let cand_bottom = (s, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                    local_bottom.set(Some(match local_bottom.get() {
                        Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                        _ => cand_bottom,
                    }));
                    if let Some(shared) = shared_threshold {
                        shared.tighten(s, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                    }
                }
                let missing_could_matter =
                    missing_first || (heap.len() < k && local_bottom.get().is_none());
                if missing_could_matter && present_count < active_count {
                    for (word_idx, &active_word) in out_mask.as_words().iter().enumerate() {
                        let mut missing = active_word & !presence[word_idx];
                        while missing != 0 {
                            let bit = missing.trailing_zeros();
                            missing &= missing - 1;
                            let rel = (word_idx << 6) + bit as usize;
                            push_primitive_bounded(
                                &mut heap,
                                PrimitiveCandidate {
                                    segment_index: seg_idx,
                                    doc_id: base_doc + rel as u32,
                                    key: PrimitiveKey::Missing,
                                },
                                spec,
                                k,
                            );
                        }
                    }
                }
                Ok(())
            },
        )?;
    }

    Ok((heap, matched_count))
}

/// Evaluates a contiguous window range `[start_win..end_win)` for the single-field primitive
/// numeric/date Top-K sort fast-path.
#[allow(clippy::too_many_arguments)]
fn eval_primitive_window_range<'a>(
    seg_idx: usize,
    seg_base: usize,
    segment: &dyn SegmentReader,
    fid: quorix_common::FieldId,
    kind: ColumnKind,
    plan: &PreparedShardPlan,
    spec: &'a SortSpec,
    k: usize,
    start_win: usize,
    end_win: usize,
    shared_threshold: Option<&SharedSortThreshold>,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<(BinaryHeap<PrimitiveWorst<'a>>, u64)> {
    if k == 0 {
        let mut matched_count = 0_u64;
        plan.eval_segment_window_range_public(
            segment,
            seg_idx,
            start_win,
            end_win,
            sec,
            analyzers,
            cancel,
            false,
            |_base_doc, out_mask, _out_scores| {
                if !out_mask.is_empty() {
                    let active_count = u64::from(out_mask.count_ones());
                    matched_count = matched_count.saturating_add(active_count);
                    if let Some(shared) = shared_threshold {
                        shared.record_hits(active_count);
                    }
                }
                Ok(())
            },
        )?;
        return Ok((BinaryHeap::new(), matched_count));
    }
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok((BinaryHeap::new(), 0));
    };
    match kind {
        ColumnKind::NumericF64 => eval_primitive_window_typed(
            seg_idx,
            seg_base,
            &dv,
            plan,
            segment,
            spec,
            k,
            start_win,
            end_win,
            shared_threshold,
            sec,
            analyzers,
            cancel,
            |dv, base_doc, mask, pres, out| {
                Ok(dv.extract_batch_1024_f64(base_doc, mask, pres, out)?)
            },
            f64_to_sortable_u64,
            PrimitiveKey::F64,
        ),
        ColumnKind::NumericI64 | ColumnKind::DateMillis => eval_primitive_window_typed(
            seg_idx,
            seg_base,
            &dv,
            plan,
            segment,
            spec,
            k,
            start_win,
            end_win,
            shared_threshold,
            sec,
            analyzers,
            cancel,
            |dv, base_doc, mask, pres, out| {
                Ok(dv.extract_batch_1024_i64(base_doc, mask, pres, out)?)
            },
            i64_to_sortable_u64,
            PrimitiveKey::I64,
        ),
        ColumnKind::NumericU64 => eval_primitive_window_typed(
            seg_idx,
            seg_base,
            &dv,
            plan,
            segment,
            spec,
            k,
            start_win,
            end_win,
            shared_threshold,
            sec,
            analyzers,
            cancel,
            |dv, base_doc, mask, pres, out| {
                Ok(dv.extract_batch_1024_u64(base_doc, mask, pres, out)?)
            },
            |v| v,
            PrimitiveKey::U64,
        ),
        _ => Ok((BinaryHeap::new(), 0)),
    }
}

/// Maximum number of BKD points one value-order walk may read before it gives up.
const BKD_WALK_MAX_POINTS: u64 = 8192;

/// Sortable key of `+0.0`, the single key the BKD stores for both zeros.
const SORTABLE_POS_ZERO: u64 = f64_to_sortable_u64(0.0);
/// Sortable key of `-0.0`.
const SORTABLE_NEG_ZERO: u64 = f64_to_sortable_u64(-0.0);

/// `true` when `key` sorts strictly behind `bound` for the sort direction.
#[inline]
const fn key_strictly_worse(desc: bool, key: u64, bound: u64) -> bool {
    if desc { key < bound } else { key > bound }
}

/// Reads the single doc value of `doc_id` as `(sortable, key)`, `None` when the document has no
/// value or the column is not the expected numeric kind.
fn read_primitive_point(
    dv: &quorix_index::ScopedDocValues<'_>,
    kind: ColumnKind,
    doc_id: u32,
) -> QuorixResult<Option<(u64, PrimitiveKey)>> {
    Ok(match kind {
        ColumnKind::NumericF64 => dv
            .iter_doc_values_f64(doc_id)?
            .next()
            .map(|v| (f64_to_sortable_u64(v), PrimitiveKey::F64(v))),
        ColumnKind::NumericI64 | ColumnKind::DateMillis => dv
            .iter_doc_values_i64(doc_id)?
            .next()
            .map(|v| (i64_to_sortable_u64(v), PrimitiveKey::I64(v))),
        ColumnKind::NumericU64 => dv
            .iter_doc_values_u64(doc_id)?
            .next()
            .map(|v| (v, PrimitiveKey::U64(v))),
        _ => None,
    })
}

/// Top-K of a single-field numeric/date sort by walking the 1D BKD leaves in value order
/// (ascending from the first leaf, descending from the last) and testing every point against the
/// whole-segment match bitset, instead of decoding the sort column of every window.
///
/// The walk keeps the best `k` hits with the comparator of the window path and stops once the
/// next leaf only holds keys strictly behind the heap bottom (or the shared cross-segment bottom),
/// so all documents tying with the boundary value are still visited. `matched_count` is the
/// popcount of the match bitset, which makes the total exact for every `track_total_hits`.
///
/// Returns `Ok(None)` before producing any output when the shape is not covered exactly: the plan
/// is not a pure filter combination, the field has no single-valued 1D tree of the column's
/// kind, a doc value disagrees with its tree key, documents lacking the field could enter the
/// result (they sort last), or more than [`BKD_WALK_MAX_POINTS`] points would be read.
#[allow(clippy::too_many_arguments)]
fn eval_sorted_bkd_walk<'a>(
    seg_idx: usize,
    seg_base: usize,
    segment: &dyn SegmentReader,
    fid: quorix_common::FieldId,
    kind: ColumnKind,
    plan: &PreparedShardPlan,
    spec: &'a SortSpec,
    k: usize,
    shared_threshold: Option<&SharedSortThreshold>,
    sec: &SecurityContext,
    cancel: &CancellationToken,
) -> QuorixResult<Option<(BinaryHeap<PrimitiveWorst<'a>>, u64)>> {
    let global_seg = seg_base + seg_idx;
    if k == 0
        || (k as u64).saturating_mul(4) > BKD_WALK_MAX_POINTS
        || !matches!(spec.missing, SortMissing::Last)
        || spec.scaled_float_factor.is_some()
        || spec.nested.is_some()
    {
        return Ok(None);
    }
    let Some(bkd) = segment.bkd_tree(fid, sec) else {
        return Ok(None);
    };
    let key_kind_ok = matches!(
        (kind, bkd.key_kind()),
        (ColumnKind::NumericF64, quorix_index::BkdKeyKind::F64)
            | (
                ColumnKind::NumericI64 | ColumnKind::DateMillis,
                quorix_index::BkdKeyKind::I64 | quorix_index::BkdKeyKind::DateMillis
            )
            | (ColumnKind::NumericU64, quorix_index::BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd.is_single_valued() || bkd.leaf_count() == 0 {
        return Ok(None);
    }
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(None);
    };
    if dv.is_multi_valued() {
        return Ok(None);
    }
    cancel.check()?;
    // Errors of the filter clauses are left to the window path, which reports them.
    let Ok(Some(matches)) = plan.segment_match_bitset(segment, sec) else {
        return Ok(None);
    };
    let matched = u64::from(matches.count_ones());
    if matched == 0 {
        return Ok(Some((BinaryHeap::new(), 0)));
    }
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-search::bkd_sort_walk");
    let max_doc = u64::from(segment.doc_count_internal(&priv_token));
    // Matches spread evenly over the value order need about `k * max_doc / matched` points.
    if (k as u64).saturating_mul(max_doc) / matched > BKD_WALK_MAX_POINTS {
        return Ok(None);
    }

    let desc = matches!(spec.order, SortOrder::Desc);
    let is_f64 = matches!(kind, ColumnKind::NumericF64);
    let words = matches.as_words();
    let canonical = |sortable: u64| -> u64 {
        if is_f64 && sortable == SORTABLE_NEG_ZERO {
            SORTABLE_POS_ZERO
        } else {
            sortable
        }
    };
    let leaf_count = bkd.leaf_count();
    let mut heap: BinaryHeap<PrimitiveWorst<'a>> =
        BinaryHeap::with_capacity(k.min(4096).saturating_add(1));
    let mut bottom: Option<(u64, usize, u32)> = shared_threshold.and_then(|s| s.load_bottom());
    let mut shared_bottom_used = bottom.is_some();
    let mut walked = 0_u64;
    let mut docs: Vec<u32> = Vec::new();
    let mut keys: Vec<u64> = Vec::new();

    for step in 0..leaf_count {
        cancel.check()?;
        if walked >= BKD_WALK_MAX_POINTS {
            return Ok(None);
        }
        let leaf_idx = if desc { leaf_count - 1 - step } else { step };
        walked = walked
            .saturating_add(bkd.read_live_leaf_points(leaf_idx, &mut docs, &mut keys)? as u64);
        if let Some(sb) = shared_threshold.and_then(SharedSortThreshold::load_bottom) {
            shared_bottom_used = true;
            bottom = Some(match bottom {
                Some(lb) if !is_strictly_better_bottom(desc, sb, lb) => lb,
                _ => sb,
            });
        }
        let Some(extreme) = (if desc {
            keys.iter().copied().max()
        } else {
            keys.iter().copied().min()
        }) else {
            continue;
        };
        if let Some((b_val, _, _)) = bottom
            && key_strictly_worse(desc, extreme, canonical(b_val))
        {
            break;
        }
        for (&doc_id, &key) in docs.iter().zip(keys.iter()) {
            let word = words.get((doc_id >> 6) as usize).copied().unwrap_or(0);
            if (word >> (doc_id & 63)) & 1 == 0 {
                continue;
            }
            if let Some(b) = bottom {
                if key_strictly_worse(desc, key, canonical(b.0)) {
                    continue;
                }
                if !is_f64 && !candidate_can_beat_bottom(desc, key, global_seg, doc_id, b) {
                    continue;
                }
            }
            let Some((sortable, pkey)) = read_primitive_point(&dv, kind, doc_id)? else {
                return Ok(None);
            };
            if canonical(sortable) != key {
                return Ok(None);
            }
            if let Some(b) = bottom
                && !candidate_can_beat_bottom(desc, sortable, global_seg, doc_id, b)
            {
                continue;
            }
            push_primitive_bounded(
                &mut heap,
                PrimitiveCandidate {
                    segment_index: seg_idx,
                    doc_id,
                    key: pkey,
                },
                spec,
                k,
            );
            if heap.len() == k
                && let Some(worst) = heap.peek()
                && let Some(s) = primitive_key_sortable(worst.cand.key)
            {
                let cand_bottom = (s, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                bottom = Some(match bottom {
                    Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                    _ => cand_bottom,
                });
            }
        }
    }

    // The shared bound is tightened only below, once the walk is certain to succeed: a walk that
    // falls back to the window path must not leave a bound its own bottom doc cannot pass.
    // Matching documents without a value sort last: they only matter when the heap could not be
    // filled from the tree and no other segment already holds `k` better hits.
    if heap.len() < k && heap.len() as u64 != matched && !shared_bottom_used {
        return Ok(None);
    }
    if let Some(shared) = shared_threshold {
        if heap.len() == k
            && let Some(worst) = heap.peek()
            && let Some(s) = primitive_key_sortable(worst.cand.key)
        {
            shared.tighten(s, seg_base + worst.cand.segment_index, worst.cand.doc_id);
        }
        shared.record_hits(matched);
    }
    Ok(Some((heap, matched)))
}

/// Hard cap on points visited by a sort-order BKD walk before switching to filter-first or the
/// bulk window evaluator when a cost estimate is wrong (e.g. correlated filters).
const ADAPTIVE_WALK_HARD_LIMIT: u64 = 2_000_000;
/// Bounded per-worker buffer for collecting and sorting `doc_id`s in filter-first execution (1 MiB).
const FILTER_FIRST_DOC_BUF_CAP: usize = 262_144;
/// Fallback walk limit when exact point counts are unavailable (deletions or DLS active).
const ADAPTIVE_WALK_FALLBACK_LIMIT: u64 = 65_536;

#[inline]
fn sortable_to_primitive_key(kind: ColumnKind, sortable: u64) -> PrimitiveKey {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            PrimitiveKey::I64((sortable ^ (1_u64 << 63)) as i64)
        }
        ColumnKind::NumericU64 => PrimitiveKey::U64(sortable),
        _ => PrimitiveKey::Missing,
    }
}

/// Returns a shared [`SharedSortThreshold`] when every shard uses the same single numeric/date
/// sort without scoring, cursor, or collapse.
fn shared_threshold_for_shards(
    segments: &[Arc<dyn SegmentReader>],
    shards: &[(Range<usize>, &SearchRequest)],
    sec: &SecurityContext,
    force_shard_doc: bool,
) -> Option<Arc<SharedSortThreshold>> {
    if shards.len() <= 1 || force_shard_doc {
        return None;
    }
    let (_, first) = shards.first()?;
    if first.sort.len() != 1
        || first.collapse.is_some()
        || !first.derived.is_empty()
        || sort_needs_score(&first.sort)
        || first.track_scores
        || first.min_score.is_some()
        || first.explain
        || first.search_after.is_some()
        || unwrap_hybrid_query(&first.query).is_some()
    {
        return None;
    }
    let spec = &first.sort[0];
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || spec.scaled_float_factor.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return None;
    }
    let SortField::Field(name) = &spec.field else {
        return None;
    };
    let mut common_type: Option<String> = None;
    for (range, req) in shards {
        if req.sort.len() != 1
            || req.collapse.is_some()
            || !req.derived.is_empty()
            || req.track_scores
            || req.min_score.is_some()
            || req.explain
            || req.search_after.is_some()
            || req.track_total_hits != first.track_total_hits
            || unwrap_hybrid_query(&req.query).is_some()
        {
            return None;
        }
        let other = &req.sort[0];
        if other.field != spec.field
            || other.order != spec.order
            || other.missing != spec.missing
            || other.nested.is_some()
            || other.numeric_type.is_some()
            || other.scaled_float_factor.is_some()
        {
            return None;
        }
        for seg in &segments[range.clone()] {
            let Some(fid) = seg.field_id_by_name(name, sec) else {
                continue;
            };
            let Some(fi) = seg.field_info(fid, sec) else {
                continue;
            };
            if !matches!(
                fi.field_type.as_str(),
                "byte"
                    | "short"
                    | "integer"
                    | "long"
                    | "unsigned_long"
                    | "date"
                    | "float"
                    | "half_float"
                    | "double"
            ) {
                return None;
            }
            match &common_type {
                None => common_type = Some(fi.field_type.clone()),
                Some(t) if t != &fi.field_type => return None,
                Some(_) => {}
            }
            break;
        }
    }
    common_type?;
    Some(Arc::new(SharedSortThreshold::new(
        spec.order,
        first.track_total_hits,
    )))
}

/// Conservative segment sort extreme (`max` for `desc`, `min` for `asc`) from DLS-scoped BKD
/// metadata, or `None` when unknown or unsafe.
fn segment_sort_extreme(
    segment: &dyn SegmentReader,
    spec: &SortSpec,
    sec: &SecurityContext,
) -> Option<u64> {
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || spec.scaled_float_factor.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return None;
    }
    let SortField::Field(name) = &spec.field else {
        return None;
    };
    let fid = segment.field_id_by_name(name, sec)?;
    if is_cast(segment, fid, spec, sec)
        || segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "date_nanos")
    {
        return None;
    }
    let dv = segment.doc_values(fid, sec)?;
    if dv.is_multi_valued() {
        return None;
    }
    let kind = dv.raw_column_kind();
    drop(dv);
    let bkd = segment.bkd_tree(fid, sec)?;
    let key_kind_ok = matches!(
        (kind, bkd.key_kind()),
        (ColumnKind::NumericF64, BkdKeyKind::F64)
            | (
                ColumnKind::NumericI64 | ColumnKind::DateMillis,
                BkdKeyKind::I64 | BkdKeyKind::DateMillis
            )
            | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd.is_single_valued() {
        return None;
    }
    if matches!(spec.missing, SortMissing::First) {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::seg_sort_bound");
        if bkd.doc_count_shortcut() != Some(segment.doc_count_internal(&priv_token)) {
            return None;
        }
    }
    let packed = if matches!(spec.order, SortOrder::Desc) {
        bkd.max_packed()?
    } else {
        bkd.min_packed()?
    };
    Some(u64::from_be_bytes(packed))
}

fn segment_can_beat_bottom(
    segment: &dyn SegmentReader,
    fid: quorix_common::FieldId,
    kind: ColumnKind,
    spec: &SortSpec,
    global_seg: usize,
    bottom: (u64, usize, u32),
    sec: &SecurityContext,
) -> bool {
    let Some(bkd) = segment.bkd_tree(fid, sec) else {
        return true;
    };
    let is_f64 = matches!(kind, ColumnKind::NumericF64);
    let key_kind_ok = matches!(
        (kind, bkd.key_kind()),
        (ColumnKind::NumericF64, BkdKeyKind::F64)
            | (
                ColumnKind::NumericI64 | ColumnKind::DateMillis,
                BkdKeyKind::I64 | BkdKeyKind::DateMillis
            )
            | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd.is_single_valued() {
        return true;
    }
    if matches!(spec.missing, SortMissing::First) {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::seg_sort_skip");
        if bkd.doc_count_shortcut() != Some(segment.doc_count_internal(&priv_token)) {
            return true;
        }
    }
    let desc = matches!(spec.order, SortOrder::Desc);
    let Some(packed) = (if desc {
        bkd.max_packed()
    } else {
        bkd.min_packed()
    }) else {
        return true;
    };
    let extreme = u64::from_be_bytes(packed);
    let bound = if is_f64 && bottom.0 == SORTABLE_NEG_ZERO {
        SORTABLE_POS_ZERO
    } else {
        bottom.0
    };
    if key_strictly_worse(desc, extreme, bound) {
        return false;
    }
    if extreme == bound {
        if is_f64 {
            return true;
        }
        return global_seg <= bottom.1;
    }
    true
}

/// Single-valued exact integer/date `term` filter compiled for O(1) doc-values probes and
/// zero-allocation BKD leaf streaming.
enum ExactNumericTerm<'a> {
    Empty,
    I64 {
        dv: ScopedDocValues<'a>,
        bkd: quorix_index::ScopedBkdReader<'a>,
        target: i64,
        bkd_q: BkdRangeQuery,
    },
    U64 {
        dv: ScopedDocValues<'a>,
        bkd: quorix_index::ScopedBkdReader<'a>,
        target: u64,
        bkd_q: BkdRangeQuery,
    },
}

impl ExactNumericTerm<'_> {
    fn exact_count(&self) -> Option<u64> {
        match self {
            Self::Empty => Some(0),
            Self::I64 { bkd, bkd_q, .. } | Self::U64 { bkd, bkd_q, .. } => {
                bkd.point_count_shortcut()?;
                bkd.count_range(bkd_q).ok()
            }
        }
    }

    fn matches_doc(&self, doc_id: u32) -> QuorixResult<bool> {
        Ok(match self {
            Self::Empty => false,
            Self::I64 { dv, target, .. } => dv.iter_doc_values_i64(doc_id)?.next() == Some(*target),
            Self::U64 { dv, target, .. } => dv.iter_doc_values_u64(doc_id)?.next() == Some(*target),
        })
    }

    fn for_each_live_doc(&self, on_doc: impl FnMut(u32)) -> QuorixResult<()> {
        match self {
            Self::Empty => Ok(()),
            Self::I64 { bkd, bkd_q, .. } | Self::U64 { bkd, bkd_q, .. } => {
                Ok(bkd.for_each_live_doc_in_range(bkd_q, on_doc)?)
            }
        }
    }
}

fn compile_exact_numeric_term<'a>(
    term: &quorix_query::TermQuery,
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
) -> Option<ExactNumericTerm<'a>> {
    let Some(fid) = segment.field_id_by_name(&term.field, sec) else {
        return Some(ExactNumericTerm::Empty);
    };
    let field_type = segment.field_info(fid, sec)?.field_type.as_str();
    if field_type == "date_nanos"
        || (field_type == "date"
            && !matches!(
                term.value,
                quorix_query::TermValue::Int(_) | quorix_query::TermValue::Uint(_)
            ))
    {
        return None;
    }
    let dv = segment.doc_values(fid, sec)?;
    if dv.is_multi_valued() {
        return None;
    }
    let bkd = segment.bkd_tree(fid, sec)?;
    if !bkd.is_single_valued() {
        return None;
    }
    let bkd_q = numeric_term_to_bkd_exact(&term.value, bkd.key_kind())?;
    let (lo, hi) = bkd_q.to_inclusive_u64()?;
    if lo != hi {
        return None;
    }
    match (dv.raw_column_kind(), bkd.key_kind()) {
        (ColumnKind::NumericI64, BkdKeyKind::I64)
        | (ColumnKind::DateMillis, BkdKeyKind::DateMillis) => Some(ExactNumericTerm::I64 {
            dv,
            bkd,
            target: (lo ^ (1_u64 << 63)) as i64,
            bkd_q,
        }),
        (ColumnKind::NumericU64, BkdKeyKind::U64) => Some(ExactNumericTerm::U64 {
            dv,
            bkd,
            target: lo,
            bkd_q,
        }),
        _ => None,
    }
}

fn extract_sorted_range_clauses<'q>(
    query: &'q Query,
    sort_field: &str,
    sort_ranges: &mut Vec<&'q RangeQuery>,
    terms: &mut Vec<&'q quorix_query::TermQuery>,
    always_empty: &mut bool,
) -> bool {
    match query {
        Query::MatchAll(_) => true,
        Query::MatchNone(_) => {
            *always_empty = true;
            true
        }
        Query::ConstantScore(cs) => {
            extract_sorted_range_clauses(&cs.filter, sort_field, sort_ranges, terms, always_empty)
        }
        Query::Range(r) if r.field == sort_field => {
            sort_ranges.push(r);
            true
        }
        Query::Term(t) => {
            terms.push(t);
            true
        }
        Query::Bool(b) if b.should.is_empty() && b.must_not.is_empty() => {
            b.must.iter().chain(&b.filter).all(|c| {
                extract_sorted_range_clauses(c, sort_field, sort_ranges, terms, always_empty)
            })
        }
        _ => false,
    }
}

fn sortable_bounds_to_bkd_query(kind: BkdKeyKind, lo: u64, hi: u64) -> BkdRangeQuery {
    match kind {
        BkdKeyKind::I64 => BkdRangeQuery::from_i64(
            std::ops::Bound::Included((lo ^ (1_u64 << 63)) as i64),
            std::ops::Bound::Included((hi ^ (1_u64 << 63)) as i64),
        ),
        BkdKeyKind::DateMillis => BkdRangeQuery::from_date_millis(
            std::ops::Bound::Included((lo ^ (1_u64 << 63)) as i64),
            std::ops::Bound::Included((hi ^ (1_u64 << 63)) as i64),
        ),
        BkdKeyKind::U64 => {
            BkdRangeQuery::from_u64(std::ops::Bound::Included(lo), std::ops::Bound::Included(hi))
        }
        BkdKeyKind::F64 => unreachable!("float sorts use the bulk window evaluator"),
    }
}

/// Returns `true` when `segment` can execute the bounded BKD range sort walk for `spec` and
/// `query`, making it worthwhile to seed `shared_threshold` before parallelizing sibling segments.
fn can_seed_sorted_range_walk(
    segment: &dyn SegmentReader,
    spec: &SortSpec,
    query: &Query,
    sec: &SecurityContext,
) -> bool {
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || spec.scaled_float_factor.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return false;
    }
    let SortField::Field(sort_field_name) = &spec.field else {
        return false;
    };
    let Some(sort_fid) = segment.field_id_by_name(sort_field_name, sec) else {
        return false;
    };
    if segment
        .field_info(sort_fid, sec)
        .is_some_and(|fi| fi.field_type == "date_nanos")
    {
        return false;
    }
    let Some(dv_sort) = segment.doc_values(sort_fid, sec) else {
        return false;
    };
    if dv_sort.is_multi_valued() {
        return false;
    }
    let sort_kind = dv_sort.raw_column_kind();
    if !matches!(
        sort_kind,
        ColumnKind::NumericI64 | ColumnKind::DateMillis | ColumnKind::NumericU64
    ) {
        return false;
    }
    let Some(bkd_sort) = segment.bkd_tree(sort_fid, sec) else {
        return false;
    };
    let key_kind_ok = matches!(
        (sort_kind, bkd_sort.key_kind()),
        (
            ColumnKind::NumericI64 | ColumnKind::DateMillis,
            BkdKeyKind::I64 | BkdKeyKind::DateMillis
        ) | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd_sort.is_single_valued() || bkd_sort.leaf_count() == 0 {
        return false;
    }
    let mut sort_ranges = Vec::new();
    let mut raw_terms = Vec::new();
    let mut always_empty = false;
    extract_sorted_range_clauses(
        query,
        sort_field_name,
        &mut sort_ranges,
        &mut raw_terms,
        &mut always_empty,
    ) && !sort_ranges.is_empty()
}

/// Adaptive cost-based executor for single-field integer/date sorts combined with a `range` filter
/// on the sort field and optional exact numeric/date `term` filters:
/// - **Plan 1 (`ts-walk`)**: jumps to the starting leaf of `[walk_lo, walk_hi]` in the sort
///   field's 1D BKD tree, walks leaves in sort order, checks filters via O(1) doc-values point
///   reads, commits exact hit counts at strict inner-tree split boundaries, and stops early once
///   the heap bottom and `track_total_hits` cap allow.
/// - **Plan 2 (`filter-first`)**: when the rarest filter is cheaper than the estimated walk (or
///   when Plan 1 exceeds its visited-points limit due to correlation), streams live `doc_id`s from
///   that filter in bounded 1 MiB sorted chunks and checks the sort column sequentially through
///   cached 4096-doc blocks.
/// - When Plan 1 exceeds its limit and no sparse filter exists, returns `Ok(None)` without
///   mutating `shared_threshold` so `eval_single_segment_sorted_primitive` finishes with SIMD
///   doc-values scanning.
#[allow(clippy::too_many_arguments)]
fn eval_adaptive_sorted_range_filter<'a>(
    seg_idx: usize,
    seg_base: usize,
    segment: &'a dyn SegmentReader,
    plan: &PreparedShardPlan,
    sort_specs: &'a [SortSpec],
    search_after: Option<&[SortValue]>,
    min_score: Option<f32>,
    needs_score: bool,
    k: usize,
    track_total_hits: TrackTotalHits,
    shared_threshold: Option<&SharedSortThreshold>,
    sec: &'a SecurityContext,
    cancel: &CancellationToken,
) -> QuorixResult<Option<SegmentHeapResult>> {
    if k == 0
        || needs_score
        || search_after.is_some()
        || min_score.is_some()
        || sort_specs.len() != 1
    {
        return Ok(None);
    }
    let spec = &sort_specs[0];
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || spec.scaled_float_factor.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return Ok(None);
    }
    let SortField::Field(sort_field_name) = &spec.field else {
        return Ok(None);
    };
    let Some(sort_fid) = segment.field_id_by_name(sort_field_name, sec) else {
        return Ok(None);
    };
    if segment
        .field_info(sort_fid, sec)
        .is_some_and(|fi| fi.field_type == "date_nanos")
    {
        return Ok(None);
    }
    let Some(dv_sort) = segment.doc_values(sort_fid, sec) else {
        return Ok(None);
    };
    if dv_sort.is_multi_valued() {
        return Ok(None);
    }
    let sort_kind = dv_sort.raw_column_kind();
    if !matches!(
        sort_kind,
        ColumnKind::NumericI64 | ColumnKind::DateMillis | ColumnKind::NumericU64
    ) {
        return Ok(None);
    }
    let Some(bkd_sort) = segment.bkd_tree(sort_fid, sec) else {
        return Ok(None);
    };
    let key_kind_ok = matches!(
        (sort_kind, bkd_sort.key_kind()),
        (
            ColumnKind::NumericI64 | ColumnKind::DateMillis,
            BkdKeyKind::I64 | BkdKeyKind::DateMillis
        ) | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd_sort.is_single_valued() || bkd_sort.leaf_count() == 0 {
        return Ok(None);
    }

    let mut sort_ranges = Vec::new();
    let mut raw_terms = Vec::new();
    let mut always_empty = false;
    if !extract_sorted_range_clauses(
        plan.optimized_query(),
        sort_field_name,
        &mut sort_ranges,
        &mut raw_terms,
        &mut always_empty,
    ) || sort_ranges.is_empty()
    {
        return Ok(None);
    }

    let mut walk_lo = 0_u64;
    let mut walk_hi = u64::MAX;
    for r in sort_ranges {
        let Some((norm, touches_zero)) = normalize_range_for_segment(r, sort_fid, segment, sec)
        else {
            return Ok(None);
        };
        if touches_zero {
            return Ok(None);
        }
        let Some(bq) = norm.to_bkd_query(bkd_sort.key_kind()) else {
            return Ok(None);
        };
        match bq.to_inclusive_u64() {
            Some((lo, hi)) => {
                walk_lo = walk_lo.max(lo);
                walk_hi = walk_hi.min(hi);
            }
            None => {
                walk_lo = 1;
                walk_hi = 0;
            }
        }
    }

    let mut extra_filters = Vec::with_capacity(raw_terms.len());
    for term in raw_terms {
        let Some(f) = compile_exact_numeric_term(term, segment, sec) else {
            return Ok(None);
        };
        if matches!(f, ExactNumericTerm::Empty) {
            always_empty = true;
            continue;
        }
        extra_filters.push(f);
    }
    if always_empty || walk_lo > walk_hi {
        return Ok(Some(SegmentHeapResult {
            hits: Vec::new(),
            matched_count: 0,
            max_score: None,
        }));
    }
    if let (Some(min_p), Some(max_p)) = (bkd_sort.min_packed(), bkd_sort.max_packed()) {
        walk_lo = walk_lo.max(u64::from_be_bytes(min_p));
        walk_hi = walk_hi.min(u64::from_be_bytes(max_p));
        if walk_lo > walk_hi {
            return Ok(Some(SegmentHeapResult {
                hits: Vec::new(),
                matched_count: 0,
                max_score: None,
            }));
        }
    }

    let desc = matches!(spec.order, SortOrder::Desc);
    let global_seg = seg_base + seg_idx;
    let total_hits_cap = match track_total_hits {
        TrackTotalHits::Accurate => None,
        TrackTotalHits::Count(c) => Some(c),
    };
    let can_skip_now = shared_threshold.map_or(
        total_hits_cap == Some(0),
        SharedSortThreshold::can_skip_uncounted,
    );
    if can_skip_now && let Some(b) = shared_threshold.and_then(SharedSortThreshold::load_bottom) {
        // A range filter on the sort field already excludes missing values, so the clamped
        // range extreme is exact for skipping non-competitive segments.
        let eff_extreme = if desc { walk_hi } else { walk_lo };
        if key_strictly_worse(desc, eff_extreme, b.0) || (eff_extreme == b.0 && global_seg > b.1) {
            return Ok(Some(SegmentHeapResult {
                hits: Vec::new(),
                matched_count: 0,
                max_score: None,
            }));
        }
        // Only hits that can beat `bottom` matter when the total-hit cap is already exceeded.
        if desc {
            walk_lo = walk_lo.max(b.0);
        } else {
            walk_hi = walk_hi.min(b.0);
        }
        if walk_lo > walk_hi {
            return Ok(Some(SegmentHeapResult {
                hits: Vec::new(),
                matched_count: 0,
                max_score: None,
            }));
        }
    }

    let shortcut_max_doc = bkd_sort.point_count_shortcut();
    let seg_max_doc = if shortcut_max_doc.is_some() {
        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-search::adaptive_sorted_range",
        );
        Some(u64::from(segment.doc_count_internal(&priv_token)))
    } else {
        None
    };
    let range_est = if shortcut_max_doc.is_some() {
        let sort_bkd_q = sortable_bounds_to_bkd_query(bkd_sort.key_kind(), walk_lo, walk_hi);
        let cnt = bkd_sort.count_range(&sort_bkd_q)?;
        if cnt == 0 {
            return Ok(Some(SegmentHeapResult {
                hits: Vec::new(),
                matched_count: 0,
                max_score: None,
            }));
        }
        Some(cnt)
    } else {
        None
    };

    let mut rarest_idx: Option<usize> = None;
    let mut min_f_est: u64 = u64::MAX;
    let mut p_others: f64 = 1.0;
    if let Some(max_doc) = seg_max_doc {
        let denom = max_doc.max(1) as f64;
        let mut kept = Vec::with_capacity(extra_filters.len());
        for f in extra_filters {
            if let Some(cnt) = f.exact_count() {
                if cnt == 0 {
                    return Ok(Some(SegmentHeapResult {
                        hits: Vec::new(),
                        matched_count: 0,
                        max_score: None,
                    }));
                }
                // Under `AllLive`, compare against the segment's total document count (not
                // `point_count`, which omits docs lacking the sort field) before dropping a filter.
                if cnt == max_doc {
                    continue;
                }
                if cnt < min_f_est {
                    min_f_est = cnt;
                    rarest_idx = Some(kept.len());
                }
                p_others *= (cnt as f64 / denom).clamp(1.0 / denom, 1.0);
            }
            kept.push(f);
        }
        extra_filters = kept;
    }

    let exact_total_override = if extra_filters.is_empty() {
        range_est
    } else {
        None
    };
    let plan2_eligible =
        shortcut_max_doc.is_some_and(|max_doc| rarest_idx.is_some() && min_f_est <= max_doc / 4);

    let (choose_plan1, walk_limit) = if let (Some(max_doc), Some(r_est)) =
        (shortcut_max_doc, range_est)
    {
        if extra_filters.is_empty() {
            (true, u64::MAX)
        } else {
            let need_hits = if can_skip_now {
                0
            } else {
                match total_hits_cap {
                    None => r_est,
                    Some(cap) => {
                        let already = shared_threshold
                            .map_or(0, |s| s.global_hits.load(AtomicOrdering::Relaxed));
                        if already > cap {
                            0
                        } else {
                            cap.saturating_add(1).saturating_sub(already)
                        }
                    }
                }
            };
            let est_walk = if total_hits_cap.is_none() && !can_skip_now {
                r_est
            } else {
                // Count only what the bounded walk does: `k` results when the cap is already
                // exceeded, otherwise `max(k, need_hits)` divided by estimated filter selectivity.
                let target_hits = if need_hits == 0 {
                    k as u64
                } else {
                    need_hits.max(k as u64)
                } as f64;
                ((target_hits / p_others.max(1.0 / max_doc.max(1) as f64)).ceil() as u64).min(r_est)
            };
            // Plan 2 collects all `min_f_est` doc IDs, sorts them, and performs random DV lookups,
            // while Plan 1 reads sequential BKD leaves with zero sort/allocation overhead.
            if est_walk <= min_f_est.saturating_mul(2) && est_walk <= ADAPTIVE_WALK_HARD_LIMIT {
                let floor = ADAPTIVE_WALK_FALLBACK_LIMIT.min(min_f_est.saturating_mul(4).max(1));
                let limit = est_walk
                    .saturating_mul(2)
                    .max(floor)
                    .min(r_est)
                    .min(ADAPTIVE_WALK_HARD_LIMIT);
                (true, limit)
            } else if plan2_eligible {
                (false, 0)
            } else {
                return Ok(None);
            }
        }
    } else {
        (true, ADAPTIVE_WALK_FALLBACK_LIMIT)
    };
    // Defer `shared_threshold` writes when Plan 1 may fall back to the bulk evaluator so counts
    // are never double-reported on a switch.
    let live_shared = if plan2_eligible {
        shared_threshold
    } else {
        None
    };
    let mut heap: BinaryHeap<PrimitiveWorst<'a>> =
        BinaryHeap::with_capacity(k.min(4096).saturating_add(1));
    let mut bottom: Option<(u64, usize, u32)> =
        shared_threshold.and_then(SharedSortThreshold::load_bottom);
    let mut committed_hits = 0_u64;
    let mut held_hits = 0_u64;
    let mut committed_bound: Option<u64> = None;

    let can_skip_hits = |local_total: u64| -> bool {
        if let Some(sh) = shared_threshold {
            if live_shared.is_some() {
                sh.can_skip_uncounted()
            } else if let Some(cap) = sh.total_hits_cap {
                sh.global_hits
                    .load(AtomicOrdering::Relaxed)
                    .saturating_add(local_total)
                    > cap
            } else {
                false
            }
        } else if let Some(cap) = total_hits_cap {
            local_total > cap
        } else {
            false
        }
    };

    let mut switched_range: Option<(u64, u64)> = None;
    if choose_plan1 {
        let leaf_count = bkd_sort.leaf_count();
        let start_leaf = if desc {
            bkd_sort.find_last_leaf_le(walk_hi)
        } else {
            bkd_sort.find_first_leaf_ge(walk_lo)
        };
        let end_leaf = if desc {
            bkd_sort.find_first_leaf_ge(walk_lo)
        } else {
            bkd_sort.find_last_leaf_le(walk_hi)
        };
        let mut docs: Vec<u32> = Vec::new();
        let mut keys: Vec<u64> = Vec::new();
        let mut walked = 0_u64;
        let mut cur_leaf = start_leaf;

        loop {
            cancel.check()?;
            if (desc && cur_leaf < end_leaf) || (!desc && cur_leaf > end_leaf) {
                if held_hits > 0 {
                    committed_hits = committed_hits.saturating_add(held_hits);
                    if exact_total_override.is_none()
                        && let Some(sh) = live_shared
                    {
                        sh.record_hits(held_hits);
                    }
                }
                break;
            }
            if cur_leaf >= leaf_count {
                break;
            }
            walked = walked.saturating_add(
                bkd_sort.read_live_leaf_points(cur_leaf, &mut docs, &mut keys)? as u64,
            );
            if let Some(sb) = shared_threshold.and_then(SharedSortThreshold::load_bottom) {
                bottom = Some(match bottom {
                    Some(lb) if !is_strictly_better_bottom(desc, sb, lb) => lb,
                    _ => sb,
                });
            }
            let skip_uncounted = exact_total_override.is_some()
                || can_skip_hits(committed_hits.saturating_add(held_hits));
            let leaf_extreme = if desc {
                keys.iter().copied().max()
            } else {
                keys.iter().copied().min()
            };
            if skip_uncounted
                && let (Some(ext), Some(b)) = (leaf_extreme, bottom)
                && (key_strictly_worse(desc, ext, b.0) || (ext == b.0 && global_seg > b.1))
            {
                if held_hits > 0 {
                    committed_hits = committed_hits.saturating_add(held_hits);
                    if exact_total_override.is_none()
                        && let Some(sh) = live_shared
                    {
                        sh.record_hits(held_hits);
                    }
                }
                break;
            }

            let raw_split = if desc {
                if cur_leaf > end_leaf {
                    bkd_sort.find_split_between(cur_leaf - 1)
                } else {
                    None
                }
            } else if cur_leaf < end_leaf {
                bkd_sort.find_split_between(cur_leaf)
            } else {
                None
            };
            let split = raw_split.filter(|&s| if desc { s >= walk_lo } else { s <= walk_hi });
            let mut beyond_split = 0_u64;
            let mut eq_split = 0_u64;

            for (&doc_id, &key) in docs.iter().zip(keys.iter()) {
                if key < walk_lo || key > walk_hi {
                    continue;
                }
                if skip_uncounted
                    && let Some(b) = bottom
                    && !candidate_can_beat_bottom(desc, key, global_seg, doc_id, b)
                {
                    continue;
                }
                let mut ok = true;
                for f in &extra_filters {
                    if !f.matches_doc(doc_id)? {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                match split {
                    Some(s) if key == s => eq_split = eq_split.saturating_add(1),
                    _ => beyond_split = beyond_split.saturating_add(1),
                }
                if heap.len() == k
                    && let Some(b) = bottom
                    && !candidate_can_beat_bottom(desc, key, global_seg, doc_id, b)
                {
                    continue;
                }
                push_primitive_bounded(
                    &mut heap,
                    PrimitiveCandidate {
                        segment_index: seg_idx,
                        doc_id,
                        key: sortable_to_primitive_key(sort_kind, key),
                    },
                    spec,
                    k,
                );
                if heap.len() == k
                    && let Some(worst) = heap.peek()
                    && let Some(ws) = primitive_key_sortable(worst.cand.key)
                {
                    let cand_bottom = (ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                    bottom = Some(match bottom {
                        Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                        _ => cand_bottom,
                    });
                }
            }

            match split {
                None => {
                    let flush = held_hits
                        .saturating_add(beyond_split)
                        .saturating_add(eq_split);
                    committed_hits = committed_hits.saturating_add(flush);
                    if exact_total_override.is_none()
                        && let Some(sh) = live_shared
                    {
                        sh.record_hits(flush);
                    }
                    break;
                }
                Some(s) => {
                    let advances = committed_bound.is_none_or(|c| if desc { s < c } else { s > c });
                    if advances {
                        let flush = held_hits.saturating_add(beyond_split);
                        committed_hits = committed_hits.saturating_add(flush);
                        held_hits = eq_split;
                        committed_bound = Some(s);
                        if exact_total_override.is_none()
                            && let Some(sh) = live_shared
                        {
                            sh.record_hits(flush);
                        }
                    } else {
                        held_hits = held_hits.saturating_add(eq_split);
                    }
                }
            }

            if heap.len() == k
                && let Some(sh) = live_shared
                && let Some(c) = committed_bound
                && let Some(worst) = heap.peek()
                && let Some(ws) = primitive_key_sortable(worst.cand.key)
                && if desc { ws > c } else { ws < c }
            {
                sh.tighten(ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
            }

            if walked >= walk_limit {
                let skip_after = exact_total_override.is_some()
                    || can_skip_hits(committed_hits.saturating_add(held_hits));
                if skip_after
                    && let (Some(s), Some(b)) = (split, bottom)
                    && (key_strictly_worse(desc, s, b.0) || (s == b.0 && global_seg > b.1))
                {
                    if held_hits > 0 {
                        committed_hits = committed_hits.saturating_add(held_hits);
                        if exact_total_override.is_none()
                            && let Some(sh) = live_shared
                        {
                            sh.record_hits(held_hits);
                        }
                    }
                    break;
                }
                if !plan2_eligible {
                    return Ok(None);
                }
                if let Some(c) = committed_bound {
                    heap.retain(|w| {
                        primitive_key_sortable(w.cand.key)
                            .is_some_and(|ws| if desc { ws > c } else { ws < c })
                    });
                    let (rem_lo, rem_hi) = if desc {
                        (walk_lo, c.min(walk_hi))
                    } else {
                        (c.max(walk_lo), walk_hi)
                    };
                    if rem_lo <= rem_hi {
                        switched_range = Some((rem_lo, rem_hi));
                    }
                } else {
                    heap.clear();
                    switched_range = Some((walk_lo, walk_hi));
                }
                bottom = shared_threshold.and_then(SharedSortThreshold::load_bottom);
                if heap.len() == k
                    && let Some(worst) = heap.peek()
                    && let Some(ws) = primitive_key_sortable(worst.cand.key)
                {
                    let cand_bottom = (ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                    bottom = Some(match bottom {
                        Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                        _ => cand_bottom,
                    });
                }
                break;
            }

            if desc {
                if cur_leaf == 0 {
                    if held_hits > 0 {
                        committed_hits = committed_hits.saturating_add(held_hits);
                        if exact_total_override.is_none()
                            && let Some(sh) = live_shared
                        {
                            sh.record_hits(held_hits);
                        }
                    }
                    break;
                }
                cur_leaf -= 1;
            } else {
                cur_leaf += 1;
            }
        }

        if let Some(exact) = exact_total_override {
            if let Some(sh) = shared_threshold {
                if heap.len() == k
                    && let Some(worst) = heap.peek()
                    && let Some(ws) = primitive_key_sortable(worst.cand.key)
                {
                    sh.tighten(ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                }
                sh.record_hits(exact);
            }
            return Ok(Some(primitive_heap_result(heap, exact)));
        }
        if switched_range.is_none() {
            if live_shared.is_none()
                && let Some(sh) = shared_threshold
            {
                if heap.len() == k
                    && let Some(worst) = heap.peek()
                    && let Some(ws) = primitive_key_sortable(worst.cand.key)
                {
                    sh.tighten(ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                }
                sh.record_hits(committed_hits);
            }
            return Ok(Some(primitive_heap_result(heap, committed_hits)));
        }
    }

    let (rem_lo, rem_hi) = switched_range.unwrap_or((walk_lo, walk_hi));
    let Some(driver_idx) = rarest_idx else {
        return Ok(None);
    };
    let driver = &extra_filters[driver_idx];
    let mut doc_buf: Vec<u32> =
        Vec::with_capacity((min_f_est as usize).min(FILTER_FIRST_DOC_BUF_CAP));
    let mut rem_hits = 0_u64;
    let mut pending_shared = 0_u64;
    let mut flush_err: Option<QuorixError> = None;

    let mut process_batch = |buf: &mut Vec<u32>| -> QuorixResult<()> {
        cancel.check()?;
        buf.sort_unstable();
        for &doc_id in buf.iter() {
            let maybe_sort = match sort_kind {
                ColumnKind::NumericI64 | ColumnKind::DateMillis => dv_sort
                    .iter_doc_values_i64(doc_id)?
                    .next()
                    .map(|v| (i64_to_sortable_u64(v), PrimitiveKey::I64(v))),
                ColumnKind::NumericU64 => dv_sort
                    .iter_doc_values_u64(doc_id)?
                    .next()
                    .map(|v| (v, PrimitiveKey::U64(v))),
                _ => None,
            };
            let Some((sortable, pkey)) = maybe_sort else {
                continue;
            };
            if sortable < rem_lo || sortable > rem_hi {
                continue;
            }
            let mut ok = true;
            for (i, f) in extra_filters.iter().enumerate() {
                if i == driver_idx {
                    continue;
                }
                if !f.matches_doc(doc_id)? {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            rem_hits = rem_hits.saturating_add(1);
            pending_shared = pending_shared.saturating_add(1);
            if pending_shared >= 64 {
                if let Some(sh) = shared_threshold {
                    sh.record_hits(pending_shared);
                }
                pending_shared = 0;
            }
            if let Some(sb) = shared_threshold.and_then(SharedSortThreshold::load_bottom) {
                bottom = Some(match bottom {
                    Some(lb) if !is_strictly_better_bottom(desc, sb, lb) => lb,
                    _ => sb,
                });
            }
            if heap.len() == k
                && let Some(b) = bottom
                && !candidate_can_beat_bottom(desc, sortable, global_seg, doc_id, b)
            {
                continue;
            }
            push_primitive_bounded(
                &mut heap,
                PrimitiveCandidate {
                    segment_index: seg_idx,
                    doc_id,
                    key: pkey,
                },
                spec,
                k,
            );
            if heap.len() == k
                && let Some(worst) = heap.peek()
                && let Some(ws) = primitive_key_sortable(worst.cand.key)
            {
                let cand_bottom = (ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                bottom = Some(match bottom {
                    Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                    _ => cand_bottom,
                });
                if let Some(sh) = shared_threshold {
                    sh.tighten(ws, seg_base + worst.cand.segment_index, worst.cand.doc_id);
                }
            }
        }
        buf.clear();
        Ok(())
    };

    driver.for_each_live_doc(|doc_id| {
        if flush_err.is_some() {
            return;
        }
        doc_buf.push(doc_id);
        if doc_buf.len() >= FILTER_FIRST_DOC_BUF_CAP
            && let Err(e) = process_batch(&mut doc_buf)
        {
            flush_err = Some(e);
        }
    })?;
    if let Some(e) = flush_err {
        if pending_shared > 0
            && let Some(sh) = shared_threshold
        {
            sh.record_hits(pending_shared);
        }
        return Err(e);
    }
    if !doc_buf.is_empty() {
        process_batch(&mut doc_buf)?;
    }
    if pending_shared > 0
        && let Some(sh) = shared_threshold
    {
        sh.record_hits(pending_shared);
    }
    Ok(Some(primitive_heap_result(
        heap,
        committed_hits.saturating_add(rem_hits),
    )))
}

/// Whether `numeric_type` of `spec` changes the values of the field before they are compared.
fn is_cast(
    segment: &dyn SegmentReader,
    fid: quorix_common::FieldId,
    spec: &SortSpec,
    sec: &SecurityContext,
) -> bool {
    spec.numeric_type.is_some()
        && segment
            .field_info(fid, sec)
            .is_some_and(|info| NumericCast::of(spec, &info.field_type).is_some())
}

/// Tight single-field primitive numeric/date Top-K path with dynamic tie-aware competitive
/// pruning across 1024-doc windows and persistent-pool intra-segment parallelism via
/// `quorix_query::parallel` when `single_segment && max_doc >= 65_536`.
///
/// Returns `Ok(None)` when the sort shape is not eligible (multi-field, string/script/geo sort,
/// `search_after`, `min_score`, or missing-custom sorts), letting the generic extractor handle it.
#[allow(clippy::too_many_arguments)]
fn eval_single_segment_sorted_primitive(
    seg_idx: usize,
    seg_base: usize,
    segment: &dyn SegmentReader,
    plan: &PreparedShardPlan,
    sort_specs: &[SortSpec],
    search_after: Option<&[SortValue]>,
    min_score: Option<f32>,
    needs_score: bool,
    k: usize,
    track_total_hits: TrackTotalHits,
    shared_threshold: Option<&SharedSortThreshold>,
    single_segment: bool,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<Option<SegmentHeapResult>> {
    if sort_specs.len() != 1
        || needs_score
        || search_after.is_some()
        || min_score.is_some()
        || sort_specs[0].nested.is_some()
        || sort_specs[0].numeric_type.is_some()
        || !matches!(
            sort_specs[0].missing,
            SortMissing::First | SortMissing::Last
        )
    {
        return Ok(None);
    }
    let spec = &sort_specs[0];
    let SortField::Field(field_name) = &spec.field else {
        return Ok(None);
    };
    let Some(fid) = segment.field_id_by_name(field_name, sec) else {
        return Ok(None);
    };
    // This path compares the stored values.
    if is_cast(segment, fid, spec, sec) {
        return Ok(None);
    }
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(None);
    };
    if dv.is_multi_valued() {
        return Ok(None);
    }
    let kind = dv.raw_column_kind();
    drop(dv);
    if !matches!(
        kind,
        ColumnKind::NumericF64
            | ColumnKind::NumericI64
            | ColumnKind::DateMillis
            | ColumnKind::NumericU64
    ) {
        return Ok(None);
    }

    // Segment-level bound skip once the shared hit cap is passed.
    if let Some(shared) = shared_threshold
        && shared.can_skip_uncounted()
        && let Some(bottom) = shared.load_bottom()
        && !segment_can_beat_bottom(segment, fid, kind, spec, seg_base + seg_idx, bottom, sec)
    {
        return Ok(Some(SegmentHeapResult {
            hits: Vec::new(),
            matched_count: 0,
            max_score: None,
        }));
    }

    // Value-order walk over the 1D tree on the calling thread, before any window fan-out.
    let walked = eval_sorted_bkd_walk(
        seg_idx,
        seg_base,
        segment,
        fid,
        kind,
        plan,
        spec,
        k,
        shared_threshold,
        sec,
        cancel,
    )?;
    if let Some((heap, matched_count)) = walked {
        return Ok(Some(primitive_heap_result(heap, matched_count)));
    }

    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-search::intraseg_sort");
    let max_doc = segment.doc_count_internal(&priv_token);
    let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
    let (_in_flight_guard, in_flight) = InFlightSearchGuard::enter();
    let workers = if single_segment && max_doc >= 65_536 && !cfg!(miri) {
        adaptive_worker_count(window_count, 4, in_flight)
    } else {
        1
    };

    // One threshold object serves every shape (one worker, several workers, sequential and
    // parallel segments): window bound skipping and the total-hits early stop need it even when
    // a single worker scans a single segment.
    let local_shared;
    let active_shared = if let Some(s) = shared_threshold {
        s
    } else {
        local_shared = SharedSortThreshold::new(spec.order, track_total_hits);
        &local_shared
    };
    let (heap, matched_count) = if workers > 1 {
        let chunk_wins = window_count.div_ceil(workers);
        let worker_results = parallel_run_workers(workers, |worker_idx| {
            let start_win = worker_idx.saturating_mul(chunk_wins);
            if start_win >= window_count {
                return Ok((BinaryHeap::new(), 0));
            }
            let end_win = start_win.saturating_add(chunk_wins).min(window_count);
            eval_primitive_window_range(
                seg_idx,
                seg_base,
                segment,
                fid,
                kind,
                plan,
                spec,
                k,
                start_win,
                end_win,
                Some(active_shared),
                sec,
                analyzers,
                cancel,
            )
        });

        let mut merged_heap: BinaryHeap<PrimitiveWorst<'_>> =
            BinaryHeap::with_capacity(k.min(4096).saturating_add(1));
        let mut total_matched = 0_u64;
        for result in worker_results {
            let (worker_heap, worker_matched) = result?;
            total_matched = total_matched.saturating_add(worker_matched);
            for worst in worker_heap {
                push_primitive_bounded(&mut merged_heap, worst.cand, spec, k);
            }
        }
        (merged_heap, total_matched)
    } else {
        eval_primitive_window_range(
            seg_idx,
            seg_base,
            segment,
            fid,
            kind,
            plan,
            spec,
            k,
            0,
            window_count,
            Some(active_shared),
            sec,
            analyzers,
            cancel,
        )?
    };

    Ok(Some(primitive_heap_result(heap, matched_count)))
}

/// Converts a primitive Top-K heap into the per-segment result.
fn primitive_heap_result(
    heap: BinaryHeap<PrimitiveWorst<'_>>,
    matched_count: u64,
) -> SegmentHeapResult {
    let hits = heap
        .into_iter()
        .map(|worst| SortCandidate {
            segment_index: worst.cand.segment_index,
            doc_id: worst.cand.doc_id,
            score: 0.0,
            sort_keys: vec![worst.cand.key.to_sort_value()],
            rescore_trace: None,
        })
        .collect();
    SegmentHeapResult {
        hits,
        matched_count,
        max_score: None,
    }
}

#[derive(Clone, Copy)]
enum MonotonicDocKey {
    None,
    Doc,
    DocAndShardDoc,
    ShardDoc,
}

#[derive(Clone, Copy)]
enum MonotonicForwardMode {
    Doc {
        const_score: Option<f32>,
        has_shard_doc: bool,
    },
    ShardDoc {
        const_score: Option<f32>,
    },
    ConstScore {
        const_score: f32,
        doc_key: MonotonicDocKey,
    },
}

#[derive(Clone, Copy)]
enum ShardCursor {
    All,
    None,
    FromLocalDoc(u32),
}

fn classify_monotonic_forward_sort(
    sort_specs: &[SortSpec],
    const_score: Option<f32>,
) -> Option<MonotonicForwardMode> {
    match sort_specs {
        [s0] if s0.field == SortField::Doc && s0.order == SortOrder::Asc => {
            Some(MonotonicForwardMode::Doc {
                const_score,
                has_shard_doc: false,
            })
        }
        [s0, s1]
            if s0.field == SortField::Doc
                && s0.order == SortOrder::Asc
                && s1.field == SortField::ShardDoc
                && s1.order == SortOrder::Asc =>
        {
            Some(MonotonicForwardMode::Doc {
                const_score,
                has_shard_doc: true,
            })
        }
        [s0] if s0.field == SortField::ShardDoc && s0.order == SortOrder::Asc => {
            Some(MonotonicForwardMode::ShardDoc { const_score })
        }
        [s0] if s0.field == SortField::Score && s0.order == SortOrder::Desc => {
            Some(MonotonicForwardMode::ConstScore {
                const_score: const_score?,
                doc_key: MonotonicDocKey::None,
            })
        }
        [s0, s1]
            if s0.field == SortField::Score
                && s0.order == SortOrder::Desc
                && s1.field == SortField::ShardDoc
                && s1.order == SortOrder::Asc =>
        {
            Some(MonotonicForwardMode::ConstScore {
                const_score: const_score?,
                doc_key: MonotonicDocKey::ShardDoc,
            })
        }
        [s0, s1]
            if s0.field == SortField::Score
                && s0.order == SortOrder::Desc
                && s1.field == SortField::Doc
                && s1.order == SortOrder::Asc =>
        {
            Some(MonotonicForwardMode::ConstScore {
                const_score: const_score?,
                doc_key: MonotonicDocKey::Doc,
            })
        }
        [s0, s1, s2]
            if s0.field == SortField::Score
                && s0.order == SortOrder::Desc
                && s1.field == SortField::Doc
                && s1.order == SortOrder::Asc
                && s2.field == SortField::ShardDoc
                && s2.order == SortOrder::Asc =>
        {
            Some(MonotonicForwardMode::ConstScore {
                const_score: const_score?,
                doc_key: MonotonicDocKey::DocAndShardDoc,
            })
        }
        _ => None,
    }
}

fn shard_doc_cursor(cursor_val: &SortValue, shard_ordinal: u32) -> Option<ShardCursor> {
    let (cs, cd) = match cursor_val {
        SortValue::ShardDoc(v) | SortValue::I64(v) => {
            if *v < 0 {
                return Some(ShardCursor::All);
            }
            let raw = *v as u64;
            (raw >> 32, raw as u32)
        }
        SortValue::U64(raw) => (*raw >> 32, *raw as u32),
        _ => return None,
    };
    let ord = u64::from(shard_ordinal);
    if ord < cs {
        Some(ShardCursor::None)
    } else if ord > cs {
        Some(ShardCursor::All)
    } else {
        Some(
            cd.checked_add(1)
                .map_or(ShardCursor::None, ShardCursor::FromLocalDoc),
        )
    }
}

fn doc_cursor(cursor_val: &SortValue) -> Option<ShardCursor> {
    let doc = match cursor_val {
        SortValue::Doc(d) => *d,
        SortValue::I64(v) => {
            if *v < 0 {
                return Some(ShardCursor::All);
            }
            if *v >= i64::from(u32::MAX) {
                return Some(ShardCursor::None);
            }
            *v as u32
        }
        SortValue::U64(v) => {
            if *v >= u64::from(u32::MAX) {
                return Some(ShardCursor::None);
            }
            *v as u32
        }
        _ => return None,
    };
    Some(
        doc.checked_add(1)
            .map_or(ShardCursor::None, ShardCursor::FromLocalDoc),
    )
}

fn doc_and_shard_doc_cursor(
    doc_val: &SortValue,
    shard_doc_val: &SortValue,
    shard_ordinal: u32,
) -> Option<ShardCursor> {
    let base = doc_cursor(doc_val)?;
    let ShardCursor::FromLocalDoc(next_doc) = base else {
        return Some(base);
    };
    let cursor_doc = next_doc - 1;
    let here = SortValue::ShardDoc((i64::from(shard_ordinal) << 32) | i64::from(cursor_doc));
    match compare_sort_value(&here, shard_doc_val, &SortSpec::shard_doc_asc()) {
        Ordering::Greater => Some(ShardCursor::FromLocalDoc(cursor_doc)),
        Ordering::Less | Ordering::Equal => Some(base),
    }
}

fn resolve_monotonic_cursor(
    mode: MonotonicForwardMode,
    search_after: Option<&[SortValue]>,
    shard_ordinal: u32,
    sort_specs: &[SortSpec],
) -> Option<ShardCursor> {
    let Some(cursor) = search_after else {
        return Some(ShardCursor::All);
    };
    match mode {
        MonotonicForwardMode::Doc {
            has_shard_doc: false,
            ..
        } => doc_cursor(cursor.first()?),
        MonotonicForwardMode::Doc {
            has_shard_doc: true,
            ..
        } => doc_and_shard_doc_cursor(cursor.first()?, cursor.get(1)?, shard_ordinal),
        MonotonicForwardMode::ShardDoc { .. } => shard_doc_cursor(cursor.first()?, shard_ordinal),
        MonotonicForwardMode::ConstScore {
            const_score,
            doc_key,
        } => {
            let ord = compare_sort_value(
                &SortValue::Score(const_score),
                cursor.first()?,
                &sort_specs[0],
            );
            match ord {
                Ordering::Greater => Some(ShardCursor::All),
                Ordering::Less => Some(ShardCursor::None),
                Ordering::Equal => match doc_key {
                    MonotonicDocKey::None => Some(ShardCursor::None),
                    MonotonicDocKey::Doc => doc_cursor(cursor.get(1)?),
                    MonotonicDocKey::ShardDoc => shard_doc_cursor(cursor.get(1)?, shard_ordinal),
                    MonotonicDocKey::DocAndShardDoc => {
                        doc_and_shard_doc_cursor(cursor.get(1)?, cursor.get(2)?, shard_ordinal)
                    }
                },
            }
        }
    }
}

fn build_monotonic_candidate(
    mode: MonotonicForwardMode,
    seg_idx: usize,
    doc_id: u32,
    local_doc: u32,
    shard_ordinal: u32,
    needs_score: bool,
) -> SortCandidate {
    let score = match mode {
        MonotonicForwardMode::ConstScore { const_score, .. } => const_score,
        MonotonicForwardMode::Doc { const_score, .. }
        | MonotonicForwardMode::ShardDoc { const_score } => {
            if needs_score {
                const_score.unwrap_or(0.0)
            } else {
                0.0
            }
        }
    };
    let shard_doc = (i64::from(shard_ordinal) << 32) | i64::from(local_doc);
    let sort_keys = match mode {
        MonotonicForwardMode::Doc {
            has_shard_doc: false,
            ..
        } => vec![SortValue::Doc(local_doc)],
        MonotonicForwardMode::Doc {
            has_shard_doc: true,
            ..
        } => vec![SortValue::Doc(local_doc), SortValue::ShardDoc(shard_doc)],
        MonotonicForwardMode::ShardDoc { .. } => vec![SortValue::ShardDoc(shard_doc)],
        MonotonicForwardMode::ConstScore {
            const_score,
            doc_key: MonotonicDocKey::None,
        } => vec![SortValue::Score(const_score)],
        MonotonicForwardMode::ConstScore {
            const_score,
            doc_key: MonotonicDocKey::Doc,
        } => vec![SortValue::Score(const_score), SortValue::Doc(local_doc)],
        MonotonicForwardMode::ConstScore {
            const_score,
            doc_key: MonotonicDocKey::ShardDoc,
        } => vec![
            SortValue::Score(const_score),
            SortValue::ShardDoc(shard_doc),
        ],
        MonotonicForwardMode::ConstScore {
            const_score,
            doc_key: MonotonicDocKey::DocAndShardDoc,
        } => vec![
            SortValue::Score(const_score),
            SortValue::Doc(local_doc),
            SortValue::ShardDoc(shard_doc),
        ],
    };
    SortCandidate {
        segment_index: seg_idx,
        doc_id,
        score,
        sort_keys,
        rescore_trace: None,
    }
}

fn has_any_match_in_segments(
    segments: &[Arc<dyn SegmentReader>],
    plan: &PreparedShardPlan,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<bool> {
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-search::cursor_probe");
    for seg in segments {
        cancel.check()?;
        if !query_can_match_segment(plan.optimized_query(), seg.as_ref(), sec) {
            continue;
        }
        if plan.unfiltered_match_all_boost().is_some() {
            let live = seg.effective_live_docs(sec);
            if live.next_live(0).is_some() {
                return Ok(true);
            }
            continue;
        }
        let max_doc = seg.doc_count_internal(&priv_token);
        let win_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
        let found = Cell::new(false);
        let _ = plan.eval_segment_window_range_gated(
            seg.as_ref(),
            0,
            0,
            win_count,
            sec,
            analyzers,
            cancel,
            false,
            Some(&mut |_| {
                if found.get() {
                    WindowGate::Stop
                } else {
                    WindowGate::Run
                }
            }),
            |_, out_mask, _| {
                if !out_mask.is_empty() {
                    found.set(true);
                }
                Ok(())
            },
        )?;
        if found.get() {
            return Ok(true);
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn eval_monotonic_doc_order(
    segments: &[Arc<dyn SegmentReader>],
    offsets: &[u32],
    group_base_offset: u32,
    shard_ordinal: u32,
    plan: &PreparedShardPlan,
    sort_specs: &[SortSpec],
    mode: MonotonicForwardMode,
    search_after: Option<&[SortValue]>,
    min_score: Option<f32>,
    needs_score: bool,
    k: usize,
    track_total_hits: TrackTotalHits,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<(Vec<SortCandidate>, u64, Option<f32>)> {
    let const_score = match mode {
        MonotonicForwardMode::ConstScore { const_score, .. } => Some(const_score),
        MonotonicForwardMode::Doc { const_score, .. }
        | MonotonicForwardMode::ShardDoc { const_score } => const_score,
    };
    if let Some(threshold) = min_score
        && let Some(cs) = const_score
        && cs < threshold
    {
        return Ok((Vec::new(), 0, None));
    }

    let Some(cursor) = resolve_monotonic_cursor(mode, search_after, shard_ordinal, sort_specs)
    else {
        // Unexpected cursor value type: fall back cleanly to the generic path.
        let seg_refs_all: Vec<&dyn SegmentReader> = segments.iter().map(|s| s.as_ref()).collect();
        let sort_specs_cow = crate::sort::rewrite_sort_nested_filters(
            sort_specs,
            &seg_refs_all,
            sec,
            Some(cancel),
            None,
        )?;
        let sort_specs: &[SortSpec] = &sort_specs_cow;
        let mut total_matched = 0_u64;
        let mut max_score: Option<f32> = None;
        let mut global_heap: BinaryHeap<WorstFirst<'_>> =
            BinaryHeap::with_capacity(k.min(4096).saturating_add(1));
        for (seg_idx, seg) in segments.iter().enumerate() {
            if !query_can_match_segment(plan.optimized_query(), seg.as_ref(), sec) {
                continue;
            }
            let res = eval_single_segment_sorted(
                seg_idx,
                0,
                offsets[seg_idx],
                group_base_offset,
                shard_ordinal,
                seg.as_ref(),
                plan,
                sort_specs,
                None,
                search_after,
                min_score,
                needs_score,
                k,
                track_total_hits,
                None,
                segments.len() == 1,
                None,
                0,
                None,
                sec,
                analyzers,
                cancel,
            )?;
            total_matched = total_matched.saturating_add(res.matched_count);
            if let Some(ms) = res.max_score {
                max_score = Some(max_score.map_or(ms, |cur| cur.max(ms)));
            }
            for cand in res.hits {
                push_bounded(&mut global_heap, cand, sort_specs, k);
            }
        }
        let mut winners: Vec<SortCandidate> = global_heap.into_iter().map(|w| w.cand).collect();
        winners.sort_by(|a, b| compare_candidates(a, b, sort_specs));
        return Ok((winners, total_matched, max_score));
    };

    let stop_cap = match track_total_hits {
        TrackTotalHits::Count(cap) => Some(cap),
        TrackTotalHits::Accurate => None,
    };
    let need_exact_total = stop_cap != Some(0);
    let score_order = matches!(mode, MonotonicForwardMode::ConstScore { .. });
    let max_over_all = needs_score && (search_after.is_none() || !score_order);
    let is_match_all = plan.unfiltered_match_all_boost().is_some();

    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-search::doc_offsets");
    let mut hits: Vec<SortCandidate> = Vec::with_capacity(k.min(4096));
    let mut total_matched = 0_u64;
    let mut skipped_any = false;
    let mut matched_after_cursor = false;

    for (seg_idx, seg) in segments.iter().enumerate() {
        cancel.check()?;
        let done_hits = hits.len() >= k;
        let done_count = if need_exact_total {
            stop_cap.is_some_and(|cap| total_matched > cap)
        } else {
            (k > 0 && done_hits) || total_matched > 0
        };
        if done_hits && done_count {
            break;
        }
        let doc_count = seg.doc_count_internal(&priv_token);
        if doc_count == 0 {
            continue;
        }
        let local_seg_offset = offsets[seg_idx].saturating_sub(group_base_offset);
        let seg_end = local_seg_offset.saturating_add(doc_count);
        let seg_start_doc = match cursor {
            ShardCursor::None => None,
            ShardCursor::All => Some(0_u32),
            ShardCursor::FromLocalDoc(d) => {
                if d >= seg_end {
                    None
                } else {
                    Some(d.saturating_sub(local_seg_offset))
                }
            }
        };
        if seg_start_doc.is_none_or(|d| d > 0) {
            skipped_any = true;
        }

        if is_match_all {
            let live_docs = seg.effective_live_docs(sec);
            if let Some(mut from_doc) = seg_start_doc
                && hits.len() < k
            {
                let mut taken_here = 0_u64;
                while hits.len() < k {
                    if (taken_here & 1023) == 0 {
                        cancel.check()?;
                    }
                    let Some(doc_id) = live_docs.next_live(from_doc) else {
                        break;
                    };
                    let local_doc = local_seg_offset.saturating_add(doc_id);
                    hits.push(build_monotonic_candidate(
                        mode,
                        seg_idx,
                        doc_id,
                        local_doc,
                        shard_ordinal,
                        needs_score,
                    ));
                    matched_after_cursor = true;
                    if !need_exact_total {
                        total_matched = total_matched.saturating_add(1);
                    }
                    taken_here = taken_here.saturating_add(1);
                    match doc_id.checked_add(1) {
                        Some(next) => from_doc = next,
                        None => break,
                    }
                }
            }
            if need_exact_total || (!matched_after_cursor && total_matched == 0) {
                total_matched = total_matched.saturating_add(u64::from(live_docs.count_ones()));
            }
            continue;
        }

        if !query_can_match_segment(plan.optimized_query(), seg.as_ref(), sec) {
            continue;
        }
        let win_count = (doc_count as usize).div_ceil(MICRO_BATCH_DOCS);

        let count_range = |start_win: usize, end_win: usize, count: &mut u64| -> QuorixResult<()> {
            if start_win >= end_win {
                return Ok(());
            }
            let cur = Cell::new(*count);
            let _ = plan.eval_segment_window_range_gated(
                seg.as_ref(),
                seg_idx,
                start_win,
                end_win,
                sec,
                analyzers,
                cancel,
                false,
                Some(&mut |_| {
                    if need_exact_total {
                        if stop_cap.is_some_and(|cap| cur.get() > cap) {
                            WindowGate::Stop
                        } else {
                            WindowGate::Run
                        }
                    } else if cur.get() > 0 {
                        WindowGate::Stop
                    } else {
                        WindowGate::Run
                    }
                }),
                |_, out_mask, _| {
                    cur.set(cur.get().saturating_add(u64::from(out_mask.count_ones())));
                    Ok(())
                },
            )?;
            *count = cur.get();
            Ok(())
        };

        let Some(first_doc) = seg_start_doc else {
            if need_exact_total && stop_cap.is_none_or(|cap| total_matched <= cap) {
                count_range(0, win_count, &mut total_matched)?;
            }
            continue;
        };

        if hits.len() < k {
            let start_win = first_doc as usize / MICRO_BATCH_DOCS;
            if need_exact_total && start_win > 0 && stop_cap.is_none_or(|cap| total_matched <= cap)
            {
                count_range(0, start_win, &mut total_matched)?;
            }
            let cur_matched = Cell::new(total_matched);
            let cur_hits = Cell::new(hits.len());
            let _ = plan.eval_segment_window_range_gated(
                seg.as_ref(),
                seg_idx,
                start_win,
                win_count,
                sec,
                analyzers,
                cancel,
                false,
                Some(&mut |_| {
                    let hits_done = cur_hits.get() >= k;
                    let count_done = if need_exact_total {
                        stop_cap.is_some_and(|cap| cur_matched.get() > cap)
                    } else {
                        (k > 0 && hits_done) || cur_matched.get() > 0
                    };
                    if hits_done && count_done {
                        WindowGate::Stop
                    } else {
                        WindowGate::Run
                    }
                }),
                |base_doc, out_mask, _| {
                    if out_mask.is_empty() {
                        return Ok(());
                    }
                    if need_exact_total {
                        cur_matched.set(
                            cur_matched
                                .get()
                                .saturating_add(u64::from(out_mask.count_ones())),
                        );
                    }
                    if hits.len() >= k {
                        return Ok(());
                    }
                    out_mask.for_each_active(|rel| {
                        let doc_id = base_doc + u32::from(rel);
                        if doc_id < first_doc {
                            return;
                        }
                        matched_after_cursor = true;
                        if !need_exact_total {
                            cur_matched.set(cur_matched.get().saturating_add(1));
                        }
                        if hits.len() < k {
                            let local_doc = local_seg_offset.saturating_add(doc_id);
                            hits.push(build_monotonic_candidate(
                                mode,
                                seg_idx,
                                doc_id,
                                local_doc,
                                shard_ordinal,
                                needs_score,
                            ));
                            cur_hits.set(hits.len());
                        }
                    });
                    Ok(())
                },
            )?;
            total_matched = cur_matched.get();
        } else if need_exact_total && stop_cap.is_none_or(|cap| total_matched <= cap) {
            count_range(0, win_count, &mut total_matched)?;
        }
    }

    if !need_exact_total
        && hits.is_empty()
        && total_matched == 0
        && skipped_any
        && has_any_match_in_segments(segments, plan, sec, analyzers, cancel)?
    {
        total_matched = 1;
    }

    let max_score = if needs_score {
        let cs = const_score.unwrap_or(0.0);
        if max_over_all {
            (total_matched > 0).then_some(cs)
        } else {
            matched_after_cursor.then_some(cs)
        }
    } else {
        None
    };

    Ok((hits, total_matched, max_score))
}

fn segment_lead_field_id(
    segment: &dyn SegmentReader,
    spec: &SortSpec,
    sec: &SecurityContext,
) -> Option<quorix_common::FieldId> {
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || spec.scaled_float_factor.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return None;
    }
    let SortField::Field(name) = &spec.field else {
        return None;
    };
    let fid = segment.field_id_by_name(name, sec)?;
    if is_cast(segment, fid, spec, sec)
        || segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "date_nanos")
    {
        return None;
    }
    let dv = segment.doc_values(fid, sec)?;
    if dv.is_multi_valued() {
        return None;
    }
    matches!(
        dv.raw_column_kind(),
        ColumnKind::NumericI64 | ColumnKind::DateMillis | ColumnKind::NumericU64
    )
    .then_some(fid)
}

fn segment_sort_start_extreme(
    segment: &dyn SegmentReader,
    spec: &SortSpec,
    sec: &SecurityContext,
) -> Option<u64> {
    let fid = segment_lead_field_id(segment, spec, sec)?;
    let dv = segment.doc_values(fid, sec)?;
    let kind = dv.raw_column_kind();
    drop(dv);
    let bkd = segment.bkd_tree(fid, sec)?;
    let key_kind_ok = matches!(
        (kind, bkd.key_kind()),
        (
            ColumnKind::NumericI64 | ColumnKind::DateMillis,
            BkdKeyKind::I64 | BkdKeyKind::DateMillis
        ) | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd.is_single_valued() {
        return None;
    }
    if matches!(spec.missing, SortMissing::First) {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::seg_sort_start");
        if bkd.doc_count_shortcut() != Some(segment.doc_count_internal(&priv_token)) {
            return None;
        }
    }
    let packed = if matches!(spec.order, SortOrder::Desc) {
        bkd.max_packed()?
    } else {
        bkd.min_packed()?
    };
    Some(u64::from_be_bytes(packed))
}

fn segment_can_follow_cursor(
    segment: &dyn SegmentReader,
    spec: &SortSpec,
    cursor_val: &SortValue,
    sec: &SecurityContext,
) -> bool {
    let Some(fid) = segment_lead_field_id(segment, spec, sec) else {
        return true;
    };
    let Some(dv) = segment.doc_values(fid, sec) else {
        return true;
    };
    let kind = dv.raw_column_kind();
    drop(dv);
    let Some(cursor_key) = lead_cursor_sortable(kind, cursor_val) else {
        return true;
    };
    let Some(bkd) = segment.bkd_tree(fid, sec) else {
        return true;
    };
    let key_kind_ok = matches!(
        (kind, bkd.key_kind()),
        (
            ColumnKind::NumericI64 | ColumnKind::DateMillis,
            BkdKeyKind::I64 | BkdKeyKind::DateMillis
        ) | (ColumnKind::NumericU64, BkdKeyKind::U64)
    );
    if !key_kind_ok || !bkd.is_single_valued() {
        return true;
    }
    let missing_first = matches!(spec.missing, SortMissing::First);
    let Some(cursor_u64) = cursor_key else {
        if missing_first {
            return true;
        }
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::seg_cursor_miss");
        return bkd.doc_count_shortcut() != Some(segment.doc_count_internal(&priv_token));
    };
    if !missing_first {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-search::seg_cursor_miss");
        if bkd.doc_count_shortcut() != Some(segment.doc_count_internal(&priv_token)) {
            return true;
        }
    }
    if matches!(spec.order, SortOrder::Desc) {
        bkd.min_packed()
            .is_none_or(|p| u64::from_be_bytes(p) <= cursor_u64)
    } else {
        bkd.max_packed()
            .is_none_or(|p| u64::from_be_bytes(p) >= cursor_u64)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_single_segment_sorted<'a>(
    seg_idx: usize,
    seg_base: usize,
    seg_doc_offset: u32,
    group_base_offset: u32,
    shard_ordinal: u32,
    segment: &'a dyn SegmentReader,
    plan: &PreparedShardPlan,
    sort_specs: &'a [SortSpec],
    collapse: Option<&'a str>,
    search_after: Option<&[SortValue]>,
    min_score: Option<f32>,
    needs_score: bool,
    k: usize,
    track_total_hits: TrackTotalHits,
    shared_threshold: Option<&SharedSortThreshold>,
    single_segment: bool,
    score_pruning: Option<&ScorePruning>,
    pruning_seg_idx: usize,
    global_lead_bottom: Option<u64>,
    sec: &'a SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<SegmentHeapResult> {
    if collapse.is_none()
        && let Some(result) = eval_adaptive_sorted_range_filter(
            seg_idx,
            seg_base,
            segment,
            plan,
            sort_specs,
            search_after,
            min_score,
            needs_score,
            k,
            track_total_hits,
            shared_threshold,
            sec,
            cancel,
        )?
    {
        return Ok(result);
    }
    if collapse.is_none()
        && let Some(result) = eval_single_segment_sorted_primitive(
            seg_idx,
            seg_base,
            segment,
            plan,
            sort_specs,
            search_after,
            min_score,
            needs_score,
            k,
            track_total_hits,
            shared_threshold,
            single_segment,
            sec,
            analyzers,
            cancel,
        )?
    {
        return Ok(result);
    }
    let mut top = match collapse {
        Some(field) => TopHits::Grouped(GroupedHits::new(segment, field, sec)),
        None => TopHits::Plain(BinaryHeap::with_capacity(k.min(4096).saturating_add(1))),
    };
    let mut matched_count = 0_u64;
    let mut max_score: Option<f32> = None;
    let mut col_scratch: Vec<[SortValue; MICRO_BATCH_DOCS]> = Vec::new();
    let mut key_buf: Vec<SortValue> = Vec::with_capacity(sort_specs.len());
    let id_pos = sort_specs.iter().position(is_id_sort_spec);
    let mut id_resolver = SegmentIdResolver::new(segment, sec);
    // Behind a cursor, the best score of a result in score order is that of the page; in any other
    // order it is that of all matches.
    let score_order = sort_specs
        .first()
        .is_none_or(|s| s.field == SortField::Score && s.order == SortOrder::Desc);
    let max_over_all = needs_score && (search_after.is_none() || !score_order);

    // Cheap lead-key bound: when the first sort key is a single-valued integer/date column, a
    // window whose stored min/max cannot reach the current K-th best lead key is counted but its
    // sort keys are never extracted. Ties on the lead key still count as competitive because
    // later keys, the segment and the doc id may break them.
    let lead_spec = sort_specs.first();
    let lead_dv = match lead_spec {
        Some(spec) if k > 0 && !needs_score => lead_bound_doc_values(segment, spec, sec),
        _ => None,
    };
    let lead_desc = lead_spec.is_some_and(|s| matches!(s.order, SortOrder::Desc));
    let lead_missing_first = lead_spec.is_some_and(|s| matches!(s.missing, SortMissing::First));
    let lead_cursor = match (&lead_dv, search_after) {
        (Some((_, kind)), Some(cursor)) => {
            cursor.first().and_then(|v| lead_cursor_sortable(*kind, v))
        }
        _ => None,
    };
    let skip_counts_and_max =
        collapse.is_none() && track_total_hits == TrackTotalHits::Count(0) && !max_over_all;
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-query::prepared_windows");
    let win_count = (segment.doc_count_internal(&priv_token) as usize).div_ceil(MICRO_BATCH_DOCS);
    let local_bottom_cell = Cell::new(None::<u64>);
    let mut gate = |base_doc: u32| -> WindowGate {
        if skip_counts_and_max
            && k > 0
            && let Some((dv, _)) = &lead_dv
        {
            if let Some(cursor_key) = lead_cursor
                && !dv.window_can_follow_cursor(base_doc, lead_desc, lead_missing_first, cursor_key)
            {
                return WindowGate::Skip;
            }
            let effective_bottom = match (local_bottom_cell.get(), global_lead_bottom) {
                (Some(local_b), Some(global_b)) => {
                    if lead_desc {
                        Some(local_b.max(global_b))
                    } else {
                        Some(local_b.min(global_b))
                    }
                }
                (Some(b), None) | (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(bottom) = effective_bottom
                && !dv.window_can_beat_sort_bottom(
                    base_doc,
                    lead_desc,
                    lead_missing_first,
                    bottom,
                    0,
                    usize::MAX,
                    u32::MAX,
                )
            {
                return WindowGate::Skip;
            }
        }
        WindowGate::Run
    };

    let mut nested_filter_cache = crate::sort::NestedSortFilterCache::default();
    plan.eval_segment_window_range_gated_pruned(
        segment,
        pruning_seg_idx,
        0,
        win_count,
        sec,
        analyzers,
        cancel,
        needs_score,
        score_pruning,
        Some(&mut gate),
        |base_doc, out_mask, out_scores| {
            // Apply optional `min_score` filter before sorting/counting.
            let effective_mask = if let Some(threshold) = min_score {
                let mut filtered = *out_mask;
                out_mask.for_each_active(|rel| {
                    if out_scores.0[rel as usize] < threshold {
                        filtered.clear(rel as usize);
                    }
                });
                filtered
            } else {
                *out_mask
            };

            if effective_mask.is_empty() {
                return Ok(());
            }

            if let Some((dv, kind)) = &lead_dv
                && k > 0
            {
                if let Some(cursor_key) = lead_cursor
                    && !dv.window_can_follow_cursor(
                        base_doc,
                        lead_desc,
                        lead_missing_first,
                        cursor_key,
                    )
                {
                    matched_count =
                        matched_count.saturating_add(u64::from(effective_mask.count_ones()));
                    return Ok(());
                }
                if top.len() >= k
                    && let Some(worst) = top.worst()
                    && let Some(bottom) = worst
                        .sort_keys
                        .first()
                        .and_then(|v| lead_sortable(*kind, v))
                    && !dv.window_can_beat_sort_bottom(
                        base_doc,
                        lead_desc,
                        lead_missing_first,
                        bottom,
                        0,
                        usize::MAX,
                        u32::MAX,
                    )
                {
                    matched_count =
                        matched_count.saturating_add(u64::from(effective_mask.count_ones()));
                    return Ok(());
                }
            }

            extract_window_sort_keys_deferring_ids(
                segment,
                seg_doc_offset,
                group_base_offset,
                shard_ordinal,
                base_doc,
                &effective_mask,
                sort_specs,
                &out_scores.0,
                sec,
                analyzers,
                Some(&mut nested_filter_cache),
                Some(cancel),
                &mut col_scratch,
            )?;

            effective_mask.for_each_active(|rel| {
                let rel_usize = rel as usize;
                let doc_id = base_doc + u32::from(rel);
                let score = out_scores.0[rel_usize];

                matched_count = matched_count.saturating_add(1);

                if max_over_all {
                    max_score = Some(max_score.map_or(score, |cur| cur.max(score)));
                }
                if k == 0 {
                    return;
                }

                key_buf.clear();
                for col in &col_scratch {
                    key_buf.push(col[rel_usize].clone());
                }

                // `_id` keys are resolved lazily and compared as borrowed strings: the id is
                // read only when every earlier key ties with the cursor or the current bottom,
                // and it is copied only when the document can still enter the heap.
                let mut id_resolved = id_pos.is_none();
                if let Some(ip) = id_pos {
                    let spec = &sort_specs[ip];
                    let cursor_prefix = search_after
                        .map(|cursor| compare_key_prefix(&key_buf, cursor, sort_specs, ip));
                    if cursor_prefix == Some(Ordering::Less) {
                        return;
                    }
                    let prefix_tie = cursor_prefix == Some(Ordering::Equal);
                    let bottom_prefix = if top.len() < k {
                        None
                    } else {
                        top.worst().map(|worst| {
                            compare_key_prefix(&key_buf, &worst.sort_keys, sort_specs, ip)
                        })
                    };
                    let verdict = id_resolver.with_id(doc_id, |id| {
                        let cursor_id = if prefix_tie {
                            search_after.map(|c| compare_id_to_key(id, c.get(ip), spec))
                        } else {
                            None
                        };
                        if cursor_id == Some(Ordering::Less) {
                            return IdVerdict::BeforeCursor;
                        }
                        let competitive = match bottom_prefix {
                            None | Some(Ordering::Less) => true,
                            Some(Ordering::Greater) => false,
                            Some(Ordering::Equal) => top.worst().is_none_or(|worst| {
                                compare_id_to_key(id, worst.sort_keys.get(ip), spec)
                                    != Ordering::Greater
                            }),
                        };
                        // A cursor id tie cannot be decided from the id alone: resolve fully.
                        if competitive || cursor_id == Some(Ordering::Equal) {
                            IdVerdict::Resolve(id.to_owned())
                        } else {
                            IdVerdict::NotCompetitive
                        }
                    });
                    match verdict {
                        IdVerdict::BeforeCursor => return,
                        IdVerdict::Resolve(id) => {
                            for (key, spec) in key_buf.iter_mut().zip(sort_specs.iter()) {
                                if is_id_sort_spec(spec) {
                                    *key = SortValue::Keyword(id.clone());
                                }
                            }
                            id_resolved = true;
                        }
                        IdVerdict::NotCompetitive => {}
                    }
                }

                if id_resolved
                    && let Some(cursor) = search_after
                    && !is_after_cursor(&key_buf, cursor, sort_specs)
                {
                    return;
                }

                if needs_score && !max_over_all {
                    max_score = Some(max_score.map_or(score, |cur| cur.max(score)));
                }

                if !id_resolved {
                    return;
                }

                let cand = SortCandidate {
                    segment_index: seg_idx,
                    doc_id,
                    score,
                    sort_keys: key_buf.clone(),
                    rescore_trace: None,
                };
                top.push(cand, sort_specs, k);
                if top.len() >= k
                    && let Some(worst) = top.worst()
                {
                    if let Some((_, kind)) = &lead_dv {
                        local_bottom_cell.set(
                            worst
                                .sort_keys
                                .first()
                                .and_then(|v| lead_sortable(*kind, v)),
                        );
                    }
                    if let Some(pruning) = score_pruning {
                        pruning.mark_total_proven();
                        pruning.publish_bottom(worst.score, pruning_seg_idx, worst.doc_id);
                    }
                }
            });

            Ok(())
        },
    )?;

    Ok(SegmentHeapResult {
        hits: top.into_hits()?,
        matched_count,
        max_score,
    })
}

/// Opens the lead sort field's doc values when a per-window min/max bound is sound for it:
/// a plain single-valued `long` / `date` / `unsigned_long` column without nested sort and with
/// `missing` first or last.
fn lead_bound_doc_values<'s>(
    segment: &'s dyn SegmentReader,
    spec: &SortSpec,
    sec: &SecurityContext,
) -> Option<(quorix_index::ScopedDocValues<'s>, ColumnKind)> {
    if spec.nested.is_some()
        || spec.numeric_type.is_some()
        || !matches!(spec.missing, SortMissing::First | SortMissing::Last)
    {
        return None;
    }
    let SortField::Field(name) = &spec.field else {
        return None;
    };
    let fid = segment.field_id_by_name(name, sec)?;
    // The bounds of a window are stored values, the keys are not.
    if is_cast(segment, fid, spec, sec) {
        return None;
    }
    let dv = segment.doc_values(fid, sec)?;
    if dv.is_multi_valued() {
        return None;
    }
    let kind = dv.raw_column_kind();
    matches!(
        kind,
        ColumnKind::NumericI64 | ColumnKind::DateMillis | ColumnKind::NumericU64
    )
    .then_some((dv, kind))
}

/// Order-preserving `u64` of a present lead sort value, `None` for anything the bound cannot use.
#[inline]
fn lead_sortable(kind: ColumnKind, value: &SortValue) -> Option<u64> {
    match (kind, value) {
        (ColumnKind::NumericI64 | ColumnKind::DateMillis, SortValue::I64(v)) => {
            Some(i64_to_sortable_u64(*v))
        }
        (ColumnKind::NumericU64, SortValue::U64(v)) => Some(*v),
        _ => None,
    }
}

/// Outer `Some(Some(k))` for finite cursor values, `Some(None)` for `Missing`, `None` when
/// pruning cannot safely interpret the cursor value.
#[inline]
fn lead_cursor_sortable(kind: ColumnKind, value: &SortValue) -> Option<Option<u64>> {
    if matches!(value, SortValue::Missing) {
        return Some(None);
    }
    lead_sortable(kind, value).map(Some)
}

#[inline]
fn push_bounded<'a>(
    heap: &mut BinaryHeap<WorstFirst<'a>>,
    cand: SortCandidate,
    sort_specs: &'a [SortSpec],
    k: usize,
) {
    let entry = WorstFirst { cand, sort_specs };
    if heap.len() < k {
        heap.push(entry);
    } else if let Some(mut worst) = heap.peek_mut()
        && compare_candidates(&entry.cand, &worst.cand, sort_specs) == Ordering::Less
    {
        *worst = entry;
    }
}

/// OpenSearch compares the deadline of a search with a cached clock that advances in steps of
/// 200 ms, so a shorter timeout never ends a search that is done within that step.
const TIMEOUT_CLOCK_STEP: std::time::Duration = std::time::Duration::from_millis(200);

/// Whether `err` is the deadline of the request, which ends a search with a partial result.
fn is_timeout(err: &QuorixError) -> bool {
    matches!(err, QuorixError::Timeout { .. })
}

/// Fails for a cancelled search; an expired deadline is no failure after the segments ran.
fn check_not_cancelled(token: &CancellationToken) -> QuorixResult<()> {
    if token.is_cancelled() {
        token.check()?;
    }
    Ok(())
}

fn shards_of(groups: &[SearchGroup]) -> Vec<(Range<usize>, &SearchRequest)> {
    groups
        .iter()
        .map(|g| (g.segments.clone(), &g.request))
        .collect()
}

fn no_index() -> QuorixError {
    QuorixError::Internal {
        reason: "a search needs at least one index".to_owned(),
        caused_by: None,
    }
}

/// The candidate a reference stands for, in the segment list of this search.
fn winner_of(
    segments: &[Arc<dyn SegmentReader>],
    shards: &[(Range<usize>, &SearchRequest)],
    hit: Candidate,
) -> QuorixResult<SortCandidate> {
    let segment_index = shards
        .get(hit.doc.group as usize)
        .and_then(|(range, _)| {
            range
                .clone()
                .find(|&at| segments[at].segment_ulid() == hit.doc.segment)
        })
        .ok_or_else(|| QuorixError::Internal {
            reason: "a hit names a segment that this search does not hold".to_owned(),
            caused_by: None,
        })?;
    Ok(SortCandidate {
        segment_index,
        doc_id: hit.doc.doc_id,
        score: hit.score,
        sort_keys: hit.sort_keys,
        rescore_trace: hit.rescore_trace,
    })
}

impl QueryAnswer {
    /// The answer of a search whose deadline had passed before it started.
    fn timed_out() -> Self {
        Self {
            hits: Vec::new(),
            total_hits: TotalHits {
                value: 0,
                relation: TotalHitsRelation::Eq,
            },
            max_score: None,
            timed_out: true,
        }
    }
}

fn effective_cancel(
    cancel: CancellationToken,
    timeout: Option<std::time::Duration>,
) -> CancellationToken {
    match timeout.map(|dur| dur.max(TIMEOUT_CLOCK_STEP)) {
        Some(dur) => {
            if let Some(deadline) = Instant::now().checked_add(dur) {
                cancel.child_with_deadline(deadline)
            } else {
                cancel
            }
        }
        None => cancel,
    }
}

/// Constructs an internal fetch-only [`SecurityContext`] preserving DLS, principal, tenant,
/// security epoch, and strict-DLS-IDF semantics. FLS and masking are cleared solely for the
/// immediate `fetch_stored_sources` call; every returned byte buffer MUST immediately pass
/// through [`SourceProjector::project`] before leaving the coordinator.
pub(crate) fn fetch_sec_for_projection(sec: &SecurityContext) -> SecurityContext {
    SecurityContext::new(
        sec.principal.clone(),
        sec.tenant.clone(),
        sec.security_epoch,
    )
    .with_dls(sec.dls.clone())
    .with_strict_dls_idf(sec.strict_dls_idf)
}

fn resolve_doc_id(segment: &dyn SegmentReader, doc_id: u32, sec: &SecurityContext) -> String {
    if let Some(id) = segment.primary_id_for_doc(doc_id, sec) {
        return id.to_owned();
    }
    let id_index = segment.id_primary_index(sec);
    if !id_index.is_present() {
        return doc_id.to_string();
    }
    for item in id_index.iter() {
        if let Ok((id, entry)) = item
            && entry.doc_id == doc_id
        {
            return id.to_owned();
        }
    }
    doc_id.to_string()
}

struct ThreadWaker {
    thread: std::thread::Thread,
    notified: AtomicBool,
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        // Store Release before unpark so the waiter cannot miss a wakeup racing with park().
        self.notified.store(true, AtomicOrdering::Release);
        self.thread.unpark();
    }
}

/// Polls a stored-field fetch future directly on the calling thread without spawning an OS
/// thread or constructing a Tokio runtime per call.
///
/// Storage `read_batch` backends only synchronize on `tokio::sync` primitives (no I/O or timer
/// driver required), so a safe `Wake` + `thread::park` loop works both inside and outside any
/// Tokio runtime flavor (including `spawn_blocking`).
///
/// The future is polled under Tokio's unconstrained cooperative-scheduling mode: when called from
/// inside a Tokio task whose coop budget is exhausted, `tokio::sync` futures would otherwise
/// return `Pending` with an immediate self-wake on every poll and this loop would spin forever.
pub(crate) fn block_on_fetch<T: Send>(fut: BoxFuture<'_, QuorixResult<T>>) -> QuorixResult<T> {
    let mut fut = std::pin::pin!(tokio::task::unconstrained(fut));
    let waker_state = Arc::new(ThreadWaker {
        thread: std::thread::current(),
        notified: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&waker_state));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => return res,
            Poll::Pending => {
                while !waker_state.notified.swap(false, AtomicOrdering::Acquire) {
                    std::thread::park();
                }
            }
        }
    }
}

#[cfg(test)]
mod block_on_fetch_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn completes_inside_a_task_with_an_exhausted_coop_budget() {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let total = rt.block_on(async {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
                // Far more ready items than one task poll's coop budget (128).
                for i in 0..1000 {
                    tx.send(i).expect("send");
                }
                drop(tx);
                let fut: BoxFuture<'_, QuorixResult<u64>> = Box::pin(async move {
                    let mut sum = 0_u64;
                    while let Some(v) = rx.recv().await {
                        sum += u64::from(v);
                    }
                    Ok(sum)
                });
                block_on_fetch(fut)
            });
            let _ = done_tx.send(total);
        });
        let total = done_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("block_on_fetch spun on the exhausted coop budget")
            .expect("fetch result");
        assert_eq!(total, (0..1000_u64).sum::<u64>());
    }
}

#[cfg(test)]
mod fetch_shards_tests {
    use super::*;
    use quorix_common::{PoolConfig, PrimaryTerm, SeqNo, ThreadPoolRegistryConfig};
    use quorix_index::{
        IdEntry, IdPrimaryIndexWriter, QsegReader, QsegSegmentReader, QsegWriter,
        StoredFieldsWriter,
    };

    fn ulid_from_seed(seed: u64) -> SegmentUlid {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&seed.to_be_bytes());
        bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
        SegmentUlid::from_bytes(bytes)
    }

    fn build_doc_segment(seed: u64, id: &str, source_json: &str) -> Arc<dyn SegmentReader> {
        let mut qseg = QsegWriter::new(ulid_from_seed(seed), 1).expect("QsegWriter::new");
        let mut sf = StoredFieldsWriter::with_defaults();
        sf.append_raw_utf8(source_json.as_bytes())
            .expect("append source");
        sf.finish_into_qseg(&mut qseg).expect("write stored fields");

        let mut idw = IdPrimaryIndexWriter::new();
        let entry = IdEntry::new(0, 1, SeqNo::new(1).expect("seq_no"), PrimaryTerm::new(1))
            .expect("id entry");
        idw.add(id.to_owned(), entry).expect("add id");
        idw.write_to_qseg(&mut qseg).expect("write id index");

        let (raw, _) = qseg.into_bytes().expect("into_bytes");
        let reader = Arc::new(QsegReader::open_bytes(raw).expect("open_bytes"));
        Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
    }

    fn make_coord() -> LocalSearchCoordinator {
        let cfg = ThreadPoolRegistryConfig::default_for_cores(2)
            .with_search(PoolConfig::new(2, 64).expect("pool config"));
        LocalSearchCoordinator::new(Arc::new(ThreadPoolRegistry::new(cfg).expect("pools")))
    }

    #[test]
    fn expired_deadline_still_fetches_all_hits_and_cancel_stops() {
        let coord = make_coord();
        let seg0 = build_doc_segment(1, "s0-d0", r#"{"shard":0}"#);
        let seg1 = build_doc_segment(2, "s1-d0", r#"{"shard":1}"#);
        let segments = vec![seg0, seg1];
        let req0 = SearchRequest::new("idx0", Query::match_all());
        let req1 = SearchRequest::new("idx1", Query::match_all());
        let shards = vec![(0..1, &req0), (1..2, &req1)];
        let state = QueryState::default();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let hits = vec![
            Candidate {
                doc: DocRef {
                    group: 0,
                    segment: ulid_from_seed(1),
                    doc_id: 0,
                },
                score: 2.0,
                sort_keys: Vec::new(),
                rescore_trace: None,
            },
            Candidate {
                doc: DocRef {
                    group: 1,
                    segment: ulid_from_seed(2),
                    doc_id: 0,
                },
                score: 1.0,
                sort_keys: Vec::new(),
                rescore_trace: None,
            },
        ];

        let expired = CancellationToken::with_deadline(Instant::now());
        let fetched = coord
            .fetch_shards(
                &segments,
                &shards,
                &state,
                hits.clone(),
                &analyzers,
                &sec,
                false,
                Some(&expired),
            )
            .expect("expired deadline must not fail fetch");
        let ids: Vec<&str> = fetched.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, vec!["s0-d0", "s1-d0"]);

        let single_fetched = coord
            .fetch_shards(
                &segments,
                &shards,
                &state,
                hits[..1].to_vec(),
                &analyzers,
                &sec,
                false,
                Some(&expired),
            )
            .expect("expired deadline must not fail single-shard fetch");
        assert_eq!(
            single_fetched
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["s0-d0"]
        );

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let err = coord
            .fetch_shards(
                &segments,
                &shards,
                &state,
                hits,
                &analyzers,
                &sec,
                false,
                Some(&cancelled),
            )
            .expect_err("real cancellation must stop fetch");
        assert!(matches!(err, QuorixError::TaskCancelled { .. }));
    }
}
