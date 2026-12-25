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
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::parallel::{InFlightSearchGuard, adaptive_worker_count, parallel_run_workers};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, HybridDocHit, HybridFusionConfig, HybridQuery, MICRO_BATCH_DOCS,
    MICRO_BATCH_WORDS, PARALLEL_MIN_SEGMENT_DOCS, PreparedShardPlan, Query, QueryExecOptions,
    TopKSearchOptions, TotalHits, TotalHitsRelation, TrackTotalHits, WindowGate,
    execute_query_to_bitset, execute_top_k_on_shard, fuse_subquery_hits, parallel_map_indices,
    parallel_worker_count,
};

use crate::collapse::{GroupedHits, group_key, keep_first_of_group};
use crate::explain::explain_hit;
use crate::numeric_type::NumericCast;
use crate::request::{CountRequest, SearchRequest, SortField, SortMissing, SortOrder, SortSpec};
use crate::response::{CountResponse, SearchHitDocument, SearchResponse, SortValue};
use crate::sort::{
    RescoreStep, SegmentIdResolver, SortCandidate, apply_missing_sort_sentinels,
    cast_custom_missing, compare_candidates, compare_id_to_key, compare_key_prefix,
    effective_sort_specs, effective_sort_specs_with_shard_doc, extract_docvalue_fields,
    extract_script_fields, extract_window_sort_keys_deferring_ids, is_after_cursor,
    is_fast_score_only_sort, is_id_sort_spec, normalize_search_after_missing_sentinels,
    sort_needs_score, validate_search_after,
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
    hybrid_total_hits: Option<TotalHits>,
}

impl QueryState {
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
}

impl LocalSearchCoordinator {
    /// Creates a new coordinator backed by `pools` (must contain `PoolKind::Search`).
    #[must_use]
    pub fn new(pools: Arc<ThreadPoolRegistry>) -> Self {
        Self { pools }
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
    ) -> QuorixResult<Vec<SearchHitDocument>> {
        let page = hits
            .into_iter()
            .map(|hit| winner_of(segments, shards, hit))
            .collect::<QuorixResult<Vec<SortCandidate>>>()?;
        let hits = if let [(_, request)] = shards {
            fetch_hits(
                segments,
                request,
                page,
                state.explain_plans.first().and_then(Option::as_deref),
                FetchMode::root(force_shard_doc),
                analyzers,
                sec,
            )?
        } else {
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
            for (idx, (positions, winners)) in by_shard.into_iter().enumerate() {
                if winners.is_empty() {
                    continue;
                }
                let hits = fetch_hits(
                    segments,
                    shards[idx].1,
                    winners,
                    state.explain_plans.get(idx).and_then(Option::as_deref),
                    FetchMode::root(force_shard_doc),
                    analyzers,
                    sec,
                )?;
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
        let (mut answer, state) =
            self.query_shards(segments, shards, analyzers, sec, cancel, force_shard_doc)?;
        let Some(&(_, request)) = shards.first() else {
            return Err(no_index());
        };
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
        let active_query = rewritten_query.as_ref().unwrap_or(&request.query);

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
                timed_out: false,
            }
        } else {
            // Concurrent Multi-Segment Path: prepare once, fan out per segment on PoolKind::Search.
            let plan = Arc::new(match request.global_stats.as_deref() {
                Some(global) => PreparedShardPlan::prepare_with_global_stats(
                    active_query,
                    &seg_refs,
                    global,
                    sec,
                    analyzers,
                    QueryExecOptions {
                        bm25: request.bm25,
                        enable_cbo: request.enable_cbo,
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
                    },
                )?,
            });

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
            let total_docs: u64 = segments
                .iter()
                .map(|seg| u64::from(seg.doc_count_internal(&priv_token)))
                .sum();

            let track_total_hits = request.track_total_hits;
            let shared_threshold = (sort_specs.len() == 1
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
            });

            let group_base_offset = offsets.first().copied().unwrap_or(0);
            let shard_ordinal = request.shard_ordinal;
            let mut timed_out = false;
            let per_seg_results = if segments.len() <= 1 {
                let mut out = Vec::with_capacity(segments.len());
                for (seg_idx, seg) in segments.iter().enumerate() {
                    let result = eval_single_segment_sorted(
                        seg_idx,
                        offsets[seg_idx],
                        group_base_offset,
                        shard_ordinal,
                        seg.as_ref(),
                        &plan,
                        &sort_specs,
                        request.collapse.as_deref(),
                        search_after.as_deref().map(Vec::as_slice),
                        min_score,
                        needs_score,
                        k,
                        track_total_hits,
                        shared_threshold.as_deref(),
                        segments.len() == 1,
                        sec,
                        analyzers,
                        eff_cancel,
                    );
                    match result {
                        Ok(seg_res) => out.push(seg_res),
                        Err(err) if is_timeout(&err) => {
                            timed_out = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                out
            } else if total_docs >= PARALLEL_MIN_SEGMENT_DOCS
                && parallel_worker_count(segments.len()) > 1
            {
                let shared_ref = shared_threshold.as_deref();
                let results = parallel_map_indices(segments.len(), |seg_idx| {
                    eval_single_segment_sorted(
                        seg_idx,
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
                        sec,
                        analyzers,
                        eff_cancel,
                    )
                });
                let mut collected = Vec::with_capacity(segments.len());
                for result in results {
                    match result {
                        Ok(seg_res) => collected.push(seg_res),
                        Err(err) if is_timeout(&err) => timed_out = true,
                        Err(err) => return Err(err),
                    }
                }
                collected
            } else {
                let search_pool = self.pools.pool(PoolKind::Search);
                let mut handles = Vec::with_capacity(segments.len());
                for (seg_idx, seg) in segments.iter().enumerate() {
                    let seg_arc = Arc::clone(seg);
                    let plan_arc = Arc::clone(&plan);
                    let sort_arc = Arc::clone(&sort_specs);
                    let cursor_arc = search_after.clone();
                    let collapse = request.collapse.clone();
                    let shared_clone = shared_threshold.clone();
                    let sec_clone = sec.clone();
                    let analyzers_clone = analyzers.clone();
                    let cancel_clone = eff_cancel.clone();
                    let seg_offset = offsets[seg_idx];

                    let handle = search_pool.try_execute(move || {
                        eval_single_segment_sorted(
                            seg_idx,
                            seg_offset,
                            group_base_offset,
                            shard_ordinal,
                            seg_arc.as_ref(),
                            &plan_arc,
                            &sort_arc,
                            collapse.as_deref(),
                            cursor_arc.as_deref().map(Vec::as_slice),
                            min_score,
                            needs_score,
                            k,
                            track_total_hits,
                            shared_clone.as_deref(),
                            false,
                            &sec_clone,
                            &analyzers_clone,
                            &cancel_clone,
                        )
                    });
                    match handle {
                        Ok(h) => handles.push(h),
                        Err(err) => {
                            // Signal cancellation to in-flight sibling segment tasks on 429 saturation.
                            eff_cancel.cancel();
                            for h in handles {
                                let _ = h.wait();
                            }
                            return Err(err);
                        }
                    }
                }

                let mut collected = Vec::with_capacity(handles.len());
                let mut first_err: Option<QuorixError> = None;
                for h in handles {
                    match h.wait() {
                        Ok(Ok(seg_res)) => collected.push(seg_res),
                        Ok(Err(e)) if is_timeout(&e) => timed_out = true,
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
                collected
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

            let total_matched = if let quorix_query::Query::Knn(knn) = &request.query
                && let Some(knn_k) = knn.k
            {
                total_matched.min(knn_k as u64)
            } else {
                total_matched
            };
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
            let scores = self.score_docs(
                segments,
                &clause.query,
                &docs,
                analyzers,
                sec,
                cancel.clone(),
            )?;
            let tracing = request.explain;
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
        let plan = PreparedShardPlan::prepare(
            query,
            &seg_refs,
            sec,
            analyzers,
            QueryExecOptions::default(),
        )?;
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
        let plan = Arc::new(PreparedShardPlan::prepare(
            &request.query,
            &seg_refs,
            sec,
            analyzers,
            QueryExecOptions {
                bm25: quorix_query::Bm25Params::default(),
                enable_cbo: request.enable_cbo,
            },
        )?);

        if segments.len() == 1 {
            let mut count = 0_u64;
            plan.eval_segment_windows(
                segments[0].as_ref(),
                sec,
                analyzers,
                false,
                Some(&eff_cancel),
                |_base_doc, out_mask, _scores| {
                    count = count.saturating_add(u64::from(out_mask.count_ones()));
                    Ok(())
                },
            )?;
            return Ok(CountResponse {
                count,
                timed_out: false,
            });
        }

        let search_pool = self.pools.pool(PoolKind::Search);
        let mut handles = Vec::with_capacity(segments.len());
        for seg in segments {
            let seg_arc = Arc::clone(seg);
            let plan_arc = Arc::clone(&plan);
            let sec_clone = sec.clone();
            let analyzers_clone = analyzers.clone();
            let cancel_clone = eff_cancel.clone();

            let handle = search_pool.try_execute(move || {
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

        for position in 0..num_queries {
            let mut hits: Vec<HybridSubqueryHit> = Vec::new();
            for (group_idx, (range, request, hybrid, shared_filter)) in parts.iter().enumerate() {
                cancel.check()?;
                let Some(sub_query) = hybrid.queries.get(position) else {
                    continue;
                };
                let pushed = push_down_hybrid_filter(sub_query, shared_filter.as_ref());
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
                total_count = total_count.saturating_add(count_hybrid_shard_matches(
                    &segments[range.clone()],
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
        for (range, request) in &shards {
            explain_plans.push(if request.explain && !candidates.is_empty() {
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                Some(Arc::new(PreparedShardPlan::prepare_unfolded(
                    &request.query,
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

        for position in 0..hybrid.queries.len() {
            let mut hits: Vec<HybridDocHit> = Vec::new();
            for (part_idx, (range, hybrid, shared_filter)) in parts.iter().enumerate() {
                eff_cancel.check()?;
                let Some(sub_query) = hybrid.queries.get(position) else {
                    continue;
                };
                let pushed = push_down_hybrid_filter(sub_query, shared_filter.as_ref());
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
                union_count = union_count.saturating_add(count_hybrid_shard_matches(
                    &segments[range.clone()],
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
        for (range, request) in shards {
            explain_plans.push(if request.explain && !fused.is_empty() {
                let seg_refs: Vec<&dyn SegmentReader> =
                    segments[range.clone()].iter().map(Arc::as_ref).collect();
                Some(Arc::new(PreparedShardPlan::prepare_unfolded(
                    &request.query,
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

fn fetch_hits(
    segments: &[Arc<dyn SegmentReader>],
    request: &SearchRequest,
    winners: Vec<SortCandidate>,
    explain_plan: Option<&PreparedShardPlan>,
    mode: FetchMode<'_>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SearchHitDocument>> {
    let FetchMode {
        force_shard_doc,
        nested_path,
    } = mode;
    let resolve_ids = nested_path.is_none();
    let rescore_plans = if explain_plan.is_some() && !request.rescore.is_empty() {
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
            plans.push((clause, plan));
        }
        plans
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
    let mut full_sources: Vec<Option<Bytes>> = vec![None; winners.len()];
    if (!omit_source || need_raw_source || hl_projector.is_some()) && !winners.is_empty() {
        let mut by_seg: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
        for (pos, w) in winners.iter().enumerate() {
            by_seg
                .entry(w.segment_index)
                .or_default()
                .push((pos, w.doc_id));
        }
        let fetch_sec = if sec.has_fls() || sec.has_masking() {
            fetch_sec_for_projection(sec)
        } else {
            sec.clone()
        };

        for (seg_idx, entries) in by_seg {
            let doc_ids: Vec<u32> = entries.iter().map(|&(_, d)| d).collect();
            let raw_sources =
                block_on_fetch(segments[seg_idx].fetch_stored_sources(&doc_ids, &fetch_sec))?;
            for ((winner_pos, _), maybe_raw) in entries.into_iter().zip(raw_sources) {
                if let Some(raw) = maybe_raw {
                    if need_raw_source {
                        raw_sources_buf[winner_pos] = Some(raw.clone());
                    }
                    // A nested document is projected inside the path that leads to it, so that
                    // patterns and field rules name its fields the way the root document does.
                    let doc = match nested_path {
                        Some(path) => wrap_in_path(path, &raw),
                        None => raw,
                    };
                    if !omit_source {
                        fetched_sources[winner_pos] = match (projector.project(&doc)?, nested_path)
                        {
                            (Some(projected), Some(path)) => {
                                Some(unwrap_from_path(path, projected))
                            }
                            (projected, _) => projected,
                        };
                    }
                    if let Some(hp) = &hl_projector {
                        full_sources[winner_pos] = hp.project(&doc)?;
                    }
                }
            }
        }
    }

    // Resolve `_id`, `docvalue_fields`, and optional `explain` for each winning hit.
    let mut hits = Vec::with_capacity(winners.len());
    let mut id_cache: BTreeMap<(usize, u32), String> = BTreeMap::new();
    for (pos, w) in winners.into_iter().enumerate() {
        let seg = segments[w.segment_index].as_ref();
        let id = if !resolve_ids {
            String::new()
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
            extract_script_fields(
                seg,
                w.doc_id,
                w.score,
                &request.script_fields,
                raw_sources_buf[pos].as_deref(),
                sec,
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
        crate::sort::extract_window_sort_keys_with_analyzers(
            segment.as_ref(),
            offsets[segment_index],
            base_doc,
            &mask,
            &specs,
            &scores,
            sec,
            analyzers,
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
        FetchMode {
            force_shard_doc: false,
            nested_path,
        },
        analyzers,
        sec,
    )
}

/// `{"a":{"b":<doc>}}` for the path `["a", "b"]`.
fn wrap_in_path(path: &[String], doc: &Bytes) -> Bytes {
    let mut out = Vec::with_capacity(doc.len() + path.len() * 8);
    for segment in path {
        out.extend_from_slice(b"{\"");
        out.extend_from_slice(segment.as_bytes());
        out.extend_from_slice(b"\":");
    }
    out.extend_from_slice(doc);
    out.extend(std::iter::repeat_n(b'}', path.len()));
    Bytes::from(out)
}

/// The object at `path` of a projected wrapped document; `{}` when the projection removed it.
fn unwrap_from_path(path: &[String], projected: Bytes) -> Bytes {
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

fn merge_query_phases(
    mut phases: Vec<QueryPhase>,
    request: &SearchRequest,
    force_shard_doc: bool,
) -> MergedPhase {
    let explain_plans = phases
        .iter_mut()
        .map(|phase| phase.explain_plan.take())
        .collect();
    if phases.len() == 1
        && let Some(phase) = phases.pop()
    {
        return MergedPhase {
            winners: phase.winners,
            total_hits: phase.total_hits,
            max_score: phase.max_score,
            explain_plans,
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

fn count_hybrid_shard_matches(
    segments: &[Arc<dyn SegmentReader>],
    hybrid: &HybridQuery,
    shared_filter: Option<&Query>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<u64> {
    let pushed_queries: Vec<Query> = hybrid
        .queries
        .iter()
        .map(|sub| push_down_hybrid_filter(sub, shared_filter))
        .collect();
    let union_query = Query::Hybrid(HybridQuery {
        queries: pushed_queries,
        pagination_depth: None,
        filter: None,
        boost: 1.0,
        name: None,
    });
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
                seg_idx,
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
                            seg_idx,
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
                                    seg_idx,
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
                                    seg_idx,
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
                    let cand_bottom = (s, worst.cand.segment_index, worst.cand.doc_id);
                    local_bottom.set(Some(match local_bottom.get() {
                        Some(lb) if !is_strictly_better_bottom(desc, cand_bottom, lb) => lb,
                        _ => cand_bottom,
                    }));
                    if let Some(shared) = shared_threshold {
                        shared.tighten(s, worst.cand.segment_index, worst.cand.doc_id);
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
                if !is_f64 && !candidate_can_beat_bottom(desc, key, seg_idx, doc_id, b) {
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
                && !candidate_can_beat_bottom(desc, sortable, seg_idx, doc_id, b)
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
                let cand_bottom = (s, worst.cand.segment_index, worst.cand.doc_id);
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
            shared.tighten(s, worst.cand.segment_index, worst.cand.doc_id);
        }
        shared.record_hits(matched);
    }
    Ok(Some((heap, matched)))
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

    // Value-order walk over the 1D tree on the calling thread, before any window fan-out.
    let walked = eval_sorted_bkd_walk(
        seg_idx,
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

#[allow(clippy::too_many_arguments)]
fn eval_single_segment_sorted<'a>(
    seg_idx: usize,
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
    sec: &'a SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: &CancellationToken,
) -> QuorixResult<SegmentHeapResult> {
    if collapse.is_none()
        && let Some(result) = eval_single_segment_sorted_primitive(
            seg_idx,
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

    plan.eval_segment_windows(
        segment,
        sec,
        analyzers,
        needs_score,
        Some(cancel),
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
                && top.len() >= k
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
