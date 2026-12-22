//! Shard-level global best-first DiskANN beam scheduler via batched `O_DIRECT` `read_batch`
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use quorix_common::{BitsetView, CancellationToken, QuorixError, QuorixResult};
use quorix_storage::RandomReadWrite;
use roaring::RoaringBitmap;

use crate::DistanceMetric;
use crate::diskann::builder::{
    DEFAULT_DISKANN_BEAM_WIDTH, MAX_DISKANN_BEAM_WIDTH, MIN_DISKANN_BEAM_WIDTH,
};
use crate::diskann::codes::{
    DiskAnnPreparedQuery, DiskAnnRamCodes, exact_distance_f32, internal_score_from_distance,
};
use crate::qvec::{QvecNodeRecord, QvecReadBatchStats, QvecReader};
use crate::scoring::ScoreTransform;

/// Disk-backed DiskANN/Vamana segment pairing an `O_DIRECT` [`QvecReader`] with compact in-RAM
/// quantized codes ([`DiskAnnRamCodes`]) for zero-I/O neighbor expansion.
pub struct DiskAnnSegment<F: RandomReadWrite> {
    /// Verified `O_DIRECT`-only `.qvec` reader.
    pub reader: Arc<QvecReader<F>>,
    /// Field index inside `reader`.
    pub field_idx: usize,
    /// In-RAM quantized codes used to score disk neighbor IDs with zero disk I/O.
    pub ram_codes: DiskAnnRamCodes,
    /// Deterministic Vamana medoid entry-point node ID.
    pub medoid_node_id: u32,
    /// Internal distance metric matching the `.qvec` field.
    pub metric: DistanceMetric,
    /// Optional OpenSearch 3.10.1 score transform applied exactly once at final output.
    pub score_transform: Option<ScoreTransform>,
}

impl<F: RandomReadWrite> DiskAnnSegment<F> {
    /// Constructs a new [`DiskAnnSegment`] reading `medoid_node_id`, `metric`, and
    /// `score_transform` directly from `reader.fields()[field_idx]`.
    pub fn from_reader(
        reader: Arc<QvecReader<F>>,
        field_idx: usize,
        ram_codes: DiskAnnRamCodes,
    ) -> QuorixResult<Self> {
        let meta = reader
            .fields()
            .get(field_idx)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("invalid .qvec field_idx {field_idx}"),
            })?;
        Ok(Self {
            medoid_node_id: meta.medoid_node_id,
            metric: meta.metric,
            score_transform: meta.score_transform,
            reader,
            field_idx,
            ram_codes,
        })
    }

    /// Number of nodes stored in this segment field.
    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.reader
            .fields()
            .get(self.field_idx)
            .map_or(0, |m| m.node_count)
    }

    /// Resident RAM footprint of the segment's quantized neighbor-scoring store.
    #[must_use]
    pub fn ram_bytes(&self) -> usize {
        self.ram_codes.ram_bytes()
    }

    /// Translates `doc_id`-space mandatory live docs (`live_docs & dls`) and an optional
    /// Query DSL filter into a `node_id`-space [`RoaringBitmap`] for this segment field.
    ///
    /// Operates purely in RAM using the `.qvec` footer's `doc_ids` table (zero disk I/O).
    #[must_use]
    pub fn effective_nodes_for_filter(
        &self,
        live_docs: &dyn BitsetView,
        query_filter: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        let Some(doc_ids) = self.reader.doc_ids(self.field_idx) else {
            return out;
        };
        for (node_idx, &doc_id) in doc_ids.iter().enumerate() {
            if live_docs.contains(doc_id) && query_filter.is_none_or(|f| f.contains(doc_id)) {
                out.insert(node_idx as u32);
            }
        }
        out
    }
}

/// Query-time parameters for [`GlobalBeamScheduler`].
#[derive(Debug, Clone)]
pub struct BeamSearchParams {
    /// Requested top-`k` results.
    pub k: usize,
    /// Exact reranked pool size (`L_search`).
    pub l_search: usize,
    /// Maximum candidates popped across segments per beam step (`4..=16`, default `8`).
    pub beam_width: usize,
    /// Optional cooperative cancellation token checked before and after every `read_batch` step.
    pub cancel: Option<CancellationToken>,
}

impl BeamSearchParams {
    /// Creates default beam search parameters for `k` hits (`beam_width = 8`, `l_search = max(64, k * 4)`).
    #[must_use]
    pub fn new(k: usize) -> Self {
        Self {
            k,
            l_search: (k.saturating_mul(4)).max(64),
            beam_width: DEFAULT_DISKANN_BEAM_WIDTH,
            cancel: None,
        }
    }

    /// Overrides the exact reranked pool size (`L_search`).
    #[must_use]
    pub fn with_l_search(mut self, l_search: usize) -> Self {
        self.l_search = l_search.max(self.k);
        self
    }

    /// Overrides the beam width (`4..=16`).
    #[must_use]
    pub fn with_beam_width(mut self, beam_width: usize) -> Self {
        self.beam_width = beam_width;
        self
    }

    /// Attaches a cooperative [`CancellationToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Validates beam parameters before executing I/O.
    pub fn validate(&self) -> QuorixResult<()> {
        if !(MIN_DISKANN_BEAM_WIDTH..=MAX_DISKANN_BEAM_WIDTH).contains(&self.beam_width) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DiskANN beam_width must be in {MIN_DISKANN_BEAM_WIDTH}..={MAX_DISKANN_BEAM_WIDTH}, got {}",
                    self.beam_width
                ),
            });
        }
        Ok(())
    }
}

/// Final top-`k` hit returned by [`GlobalBeamScheduler::search`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamSearchHit {
    /// Index of the originating segment in the `segments` slice.
    pub seg_idx: usize,
    /// Field-local `.qvec` node ID.
    pub node_id: u32,
    /// Segment-local document ID mapped via the `.qvec` footer table.
    pub doc_id: u32,
    /// Exact lower-is-better FP16/FP32 distance computed from the fetched `.qvec` sector.
    pub distance: f32,
    /// Final higher-is-better OpenSearch `_score` (with `ScoreTransform` applied once).
    pub score: f32,
}

/// Telemetry returned alongside hits by [`GlobalBeamScheduler::search`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BeamSearchStats {
    /// Number of global beam iterations executed.
    pub beam_steps: usize,
    /// Total `RandomReadWrite::read_batch` calls submitted across all segments.
    pub batch_io_calls: usize,
    /// Total unique 4KB sectors read across all segments.
    pub unique_sectors_read: usize,
    /// Total `.qvec` nodes fetched and expanded.
    pub nodes_expanded: usize,
    /// Whether the search terminated early due to cancellation.
    pub cancelled: bool,
}

/// Global min-heap entry ordered by `(approx_dist, seg_idx, node_id)`.
#[derive(Debug, Clone, Copy)]
struct GlobalFrontierEntry {
    approx_dist: f32,
    seg_idx: usize,
    node_id: u32,
}

impl PartialEq for GlobalFrontierEntry {
    fn eq(&self, other: &Self) -> bool {
        self.approx_dist.to_bits() == other.approx_dist.to_bits()
            && self.seg_idx == other.seg_idx
            && self.node_id == other.node_id
    }
}

impl Eq for GlobalFrontierEntry {}

impl PartialOrd for GlobalFrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GlobalFrontierEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .approx_dist
            .total_cmp(&self.approx_dist)
            .then_with(|| other.seg_idx.cmp(&self.seg_idx))
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

type BatchReadFuture<'a> = Pin<
    Box<dyn Future<Output = QuorixResult<(Vec<QvecNodeRecord>, QvecReadBatchStats)>> + Send + 'a>,
>;

/// Zero-dependency concurrent future poller for issuing per-segment `read_batch` calls
/// concurrently inside a single beam step.
async fn join_all_boxed<T>(mut futs: Vec<Pin<Box<dyn Future<Output = T> + Send + '_>>>) -> Vec<T> {
    let n = futs.len();
    let mut results: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let mut remaining = n;

    poll_fn(|cx| {
        for (idx, fut) in futs.iter_mut().enumerate() {
            if results[idx].is_none()
                && let Poll::Ready(val) = fut.as_mut().poll(cx)
            {
                results[idx] = Some(val);
                remaining -= 1;
            }
        }
        if remaining == 0 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;

    results
        .into_iter()
        .map(|opt| opt.expect("all futures completed before Poll::Ready"))
        .collect()
}

/// Shard-level global best-first beam scheduler spanning `1..N` immutable `.qvec` segments.
///
/// Maintains a single global min-heap `(approx_dist, seg_idx, node_id)` seeded with every
/// segment's `medoid_node_id`, batches up to `beam_width` unexpanded candidates per step into
/// one [`QvecReader::read_nodes_batch`] (`RandomReadWrite::read_batch`) per active segment, and
/// scores discovered disk neighbors purely via in-RAM [`DiskAnnRamCodes`].
#[derive(Debug, Default)]
pub struct GlobalBeamScheduler;

impl GlobalBeamScheduler {
    /// Executes multi-segment global best-first beam search via batched `O_DIRECT` I/O.
    pub async fn search<F: RandomReadWrite>(
        segments: &[DiskAnnSegment<F>],
        query: &[f32],
        params: &BeamSearchParams,
        live_docs: Option<&[Option<&dyn BitsetView>]>,
    ) -> QuorixResult<(Vec<BeamSearchHit>, BeamSearchStats)> {
        Self::search_inner(segments, query, params, live_docs, None, None).await
    }

    /// Executes bitmap-filtered beam search enforcing per-segment `node_id`-space
    /// [`RoaringBitmap`] masks (with optional `ScoreTransform` override applied strictly once).
    pub(crate) async fn search_with_node_filter<F: RandomReadWrite>(
        segments: &[DiskAnnSegment<F>],
        query: &[f32],
        params: &BeamSearchParams,
        allowed_nodes: Option<&[Option<&RoaringBitmap>]>,
        score_transform_override: Option<ScoreTransform>,
    ) -> QuorixResult<(Vec<BeamSearchHit>, BeamSearchStats)> {
        Self::search_inner(
            segments,
            query,
            params,
            None,
            allowed_nodes,
            score_transform_override,
        )
        .await
    }

    async fn search_inner<F: RandomReadWrite>(
        segments: &[DiskAnnSegment<F>],
        query: &[f32],
        params: &BeamSearchParams,
        live_docs: Option<&[Option<&dyn BitsetView>]>,
        allowed_nodes: Option<&[Option<&RoaringBitmap>]>,
        score_transform_override: Option<ScoreTransform>,
    ) -> QuorixResult<(Vec<BeamSearchHit>, BeamSearchStats)> {
        params.validate()?;
        let mut stats = BeamSearchStats::default();

        if let Some(cancel) = params.cancel.as_ref() {
            cancel.check()?;
        }

        if segments.is_empty() || params.k == 0 {
            return Ok((Vec::new(), stats));
        }

        if let Some(ld) = live_docs
            && ld.len() != segments.len()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "live_docs slice length {} does not match segments length {}",
                    ld.len(),
                    segments.len()
                ),
            });
        }

        if let Some(an) = allowed_nodes
            && an.len() != segments.len()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "allowed_nodes slice length {} does not match segments length {}",
                    an.len(),
                    segments.len()
                ),
            });
        }

        let num_segs = segments.len();
        let l_search = params.l_search.max(params.k);
        let beam_width = params.beam_width;

        let mut prepared_queries: Vec<DiskAnnPreparedQuery> = Vec::with_capacity(num_segs);
        let mut visited: Vec<HashSet<u32>> = Vec::with_capacity(num_segs);
        let mut frontier: BinaryHeap<GlobalFrontierEntry> = BinaryHeap::new();

        for (seg_idx, seg) in segments.iter().enumerate() {
            let prepared =
                seg.ram_codes
                    .prepare_query(query)
                    .map_err(|e| QuorixError::IllegalArgument {
                        reason: e.to_string(),
                    })?;
            let mut seg_visited = HashSet::with_capacity(l_search * 2);
            if seg.node_count() > 0 {
                let medoid = seg.medoid_node_id;
                if seg_visited.insert(medoid) {
                    let approx_dist = seg.ram_codes.approx_distance(&prepared, medoid, seg.metric);
                    frontier.push(GlobalFrontierEntry {
                        approx_dist,
                        seg_idx,
                        node_id: medoid,
                    });
                }
            }
            prepared_queries.push(prepared);
            visited.push(seg_visited);
        }

        // Exact reranked pool sorted ascending by `(distance, seg_idx, node_id)`.
        let mut top_l_exact: Vec<(f32, usize, u32, u32)> = Vec::with_capacity(l_search + 1);
        let mut grouped: Vec<Vec<u32>> = (0..num_segs).map(|_| Vec::new()).collect();
        let mut seg_expanded_count: Vec<usize> = vec![0; num_segs];
        let mut no_improve_steps = 0usize;
        const MAX_NO_IMPROVE_STEPS: usize = 2;

        while !frontier.is_empty() {
            // Check cancellation BEFORE popping/submitting the next beam step.
            if let Some(cancel) = params.cancel.as_ref() {
                cancel.check()?;
            }

            for bucket in &mut grouped {
                bucket.clear();
            }

            let mut popped_count = 0usize;
            while popped_count < beam_width {
                let Some(entry) = frontier.pop() else {
                    break;
                };
                grouped[entry.seg_idx].push(entry.node_id);
                popped_count += 1;
            }
            if popped_count == 0 {
                break;
            }

            stats.beam_steps += 1;

            // Issue one batched read_batch per active segment concurrently.
            let mut active_segs: Vec<usize> = Vec::new();
            let mut batch_futs: Vec<BatchReadFuture<'_>> = Vec::new();

            for (seg_idx, node_ids) in grouped.iter().enumerate() {
                if !node_ids.is_empty() {
                    active_segs.push(seg_idx);
                    let seg = &segments[seg_idx];
                    batch_futs.push(Box::pin(
                        seg.reader.read_nodes_batch(seg.field_idx, node_ids),
                    ));
                }
            }

            let batch_results = join_all_boxed(batch_futs).await;

            // Check cancellation IMMEDIATELY after read_batch returns (all AlignedBufs already released).
            if let Some(cancel) = params.cancel.as_ref() {
                cancel.check()?;
            }

            let mut improved_this_step = false;

            for (seg_idx, result) in active_segs.into_iter().zip(batch_results) {
                let (records, batch_stats) = result?;
                stats.batch_io_calls += batch_stats.batch_calls;
                stats.unique_sectors_read += batch_stats.unique_sectors_read;
                stats.nodes_expanded += records.len();
                seg_expanded_count[seg_idx] += records.len();

                let seg = &segments[seg_idx];
                let prepared = &prepared_queries[seg_idx];
                let seg_visited = &mut visited[seg_idx];
                let seg_live = live_docs.and_then(|ld| ld[seg_idx]);
                let seg_allowed_nodes = allowed_nodes.and_then(|an| an[seg_idx]);
                let node_count = seg.node_count();

                for record in records {
                    if let Some(doc_id) = seg.reader.doc_id(seg.field_idx, record.node_id) {
                        let is_live = seg_live.is_none_or(|bits| bits.contains(doc_id))
                            && seg_allowed_nodes.is_none_or(|bm| bm.contains(record.node_id));
                        if is_live {
                            let exact_dist = exact_distance_f32(&record.vector, query, seg.metric);
                            let entry = (exact_dist, seg_idx, record.node_id, doc_id);
                            let pos = top_l_exact.partition_point(|&(d, si, nid, _)| {
                                d < entry.0
                                    || (d == entry.0
                                        && (si < entry.1 || (si == entry.1 && nid < entry.2)))
                            });
                            if pos < l_search {
                                if pos < params.k || top_l_exact.len() < l_search {
                                    improved_this_step = true;
                                }
                                top_l_exact.insert(pos, entry);
                                if top_l_exact.len() > l_search {
                                    top_l_exact.pop();
                                }
                            }
                        }
                    }

                    // Expand disk neighbor IDs via zero-I/O in-RAM quantized distance.
                    for nbr_id in record.active_neighbors() {
                        if nbr_id < node_count && seg_visited.insert(nbr_id) {
                            let approx_dist =
                                seg.ram_codes.approx_distance(prepared, nbr_id, seg.metric);
                            frontier.push(GlobalFrontierEntry {
                                approx_dist,
                                seg_idx,
                                node_id: nbr_id,
                            });
                        }
                    }
                }
            }

            let all_non_empty_segs_started = segments
                .iter()
                .enumerate()
                .all(|(i, s)| s.node_count() == 0 || seg_expanded_count[i] > 0);
            if top_l_exact.len() >= l_search && all_non_empty_segs_started {
                if improved_this_step {
                    no_improve_steps = 0;
                } else {
                    no_improve_steps += 1;
                    if no_improve_steps >= MAX_NO_IMPROVE_STEPS {
                        break;
                    }
                }
            }
        }

        // Apply ScoreTransform strictly ONCE at final output.
        top_l_exact.truncate(params.k);
        let hits = top_l_exact
            .into_iter()
            .map(|(distance, seg_idx, node_id, doc_id)| {
                let seg = &segments[seg_idx];
                let internal_score = internal_score_from_distance(distance, seg.metric);
                let score = match score_transform_override.or(seg.score_transform) {
                    Some(transform) => transform.score_from_internal(internal_score),
                    None => internal_score,
                };
                BeamSearchHit {
                    seg_idx,
                    node_id,
                    doc_id,
                    distance,
                    score,
                }
            })
            .collect();

        Ok((hits, stats))
    }
}
