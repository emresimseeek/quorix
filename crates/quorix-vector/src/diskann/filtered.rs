//! RAM RaBitQ `RoaringBitmap` fast-path and adaptive bitmap-filtered Vamana beam search
//! for `mode: on_disk` `.qvec` segments.
//!
//! All `.qvec` reads go strictly through [`QvecReader::read_nodes_batch`] (`O_DIRECT` +
//! `AlignedBufPool` + `RandomReadWrite::read_batch`). Zero `mmap`, zero buffered reads,
//! zero inline metadata tags inside `.qvec` sectors.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_storage::RandomReadWrite;
use roaring::RoaringBitmap;

use crate::diskann::beam::{BeamSearchHit, BeamSearchParams, DiskAnnSegment, GlobalBeamScheduler};
use crate::diskann::builder::{
    DEFAULT_DISKANN_BEAM_WIDTH, MAX_DISKANN_BEAM_WIDTH, MIN_DISKANN_BEAM_WIDTH,
};
use crate::diskann::codes::{exact_distance_f32, internal_score_from_distance};
use crate::hnsw::filtered::count_in_bounds;
use crate::scoring::{KnnSpaceType, ScoreTransform, validate_non_zero_f32};

/// Default maximum matching cardinality eligible for the RAM RaBitQ `RoaringBitmap` fast-path
///.
pub const DEFAULT_RAM_RABITQ_MAX_MATCHES: u64 = 500_000;

/// Default maximum selectivity fraction (`matching / total_nodes`) eligible for the RAM RaBitQ
/// `RoaringBitmap` fast-path.
pub const DEFAULT_RAM_RABITQ_MAX_SELECTIVITY: f64 = 0.20;

/// Default oversampling factor (`3..=5`) for exact `.qvec` rescoring on the RAM RaBitQ fast-path.
pub const DEFAULT_RESCORE_OVERSAMPLE: usize = 4;

/// Default minimum candidate pool fetched in the single batched `.qvec` rescore read.
pub const DEFAULT_RESCORE_MIN_CANDIDATES: usize = 32;

/// Maximum adaptive beam/L_search expansion factor applied to above-threshold bitmap-filtered
/// Vamana beam search.
pub const DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION: usize = 4;

/// Execution path chosen by [`search_on_disk_filtered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnDiskFilterPath {
    /// Empty effective live set or `k == 0`: short-circuited with zero `.qvec` I/O.
    #[default]
    Empty,
    /// In-RAM RaBitQ/bitplane scan over matching `RoaringBitmap` ordinals followed by a single
    /// batched `.qvec` `read_batch` exact rescore (`graph_hop_iops == 0`).
    RamRabitqFastPath,
    /// Above-threshold bitmap-filtered Vamana beam search with adaptive beam expansion.
    DiskVamanaBeam,
}

/// Query-time configuration for unified filtered `on_disk` `.qvec` k-NN search.
#[derive(Debug, Clone)]
pub struct FilteredDiskAnnParams {
    /// Requested top-`k` results.
    pub k: usize,
    /// Base exact reranked pool size (`L_search`) for the disk Vamana beam path.
    pub l_search: usize,
    /// Base beam width (`4..=16`, default `8`) for the disk Vamana beam path.
    pub beam_width: usize,
    /// Maximum matching cardinality eligible for the RAM RaBitQ `RoaringBitmap` fast-path.
    pub ram_rabitq_max_matches: u64,
    /// Maximum selectivity (`matching / total_nodes`) eligible for the RAM RaBitQ fast-path.
    pub ram_rabitq_max_selectivity: f64,
    /// Oversampling multiplier (`3..=5` typical) for exact `.qvec` rescoring on the fast-path.
    pub rescore_oversample: usize,
    /// Minimum candidate floor fetched in the single batched `.qvec` rescore read.
    pub rescore_min_candidates: usize,
    /// Optional `ScoreTransform` override (defaults to the `.qvec` field metadata transform).
    pub score_transform: Option<ScoreTransform>,
    /// Optional cooperative cancellation token checked before and after I/O steps.
    pub cancel: Option<CancellationToken>,
}

impl FilteredDiskAnnParams {
    /// Creates default parameters for `k` hits (`<= 500K` matches and `<= 20%` selectivity
    /// fast-path, `4x` rescore oversampling with `32` candidate floor, `beam_width = 8`).
    #[must_use]
    pub fn new(k: usize) -> Self {
        Self {
            k,
            l_search: (k.saturating_mul(4)).max(64),
            beam_width: DEFAULT_DISKANN_BEAM_WIDTH,
            ram_rabitq_max_matches: DEFAULT_RAM_RABITQ_MAX_MATCHES,
            ram_rabitq_max_selectivity: DEFAULT_RAM_RABITQ_MAX_SELECTIVITY,
            rescore_oversample: DEFAULT_RESCORE_OVERSAMPLE,
            rescore_min_candidates: DEFAULT_RESCORE_MIN_CANDIDATES,
            score_transform: None,
            cancel: None,
        }
    }

    /// Overrides the base `L_search` pool size for the disk Vamana beam path.
    #[must_use]
    pub fn with_l_search(mut self, l_search: usize) -> Self {
        self.l_search = l_search.max(self.k);
        self
    }

    /// Overrides the base beam width (`4..=16`) for the disk Vamana beam path.
    #[must_use]
    pub fn with_beam_width(mut self, beam_width: usize) -> Self {
        self.beam_width = beam_width;
        self
    }

    /// Overrides the maximum matching cardinality for the RAM RaBitQ fast-path.
    #[must_use]
    pub fn with_ram_rabitq_max_matches(mut self, max_matches: u64) -> Self {
        self.ram_rabitq_max_matches = max_matches;
        self
    }

    /// Overrides the maximum selectivity fraction (`0.0..=1.0`) for the RAM RaBitQ fast-path.
    #[must_use]
    pub fn with_ram_rabitq_max_selectivity(mut self, max_selectivity: f64) -> Self {
        self.ram_rabitq_max_selectivity = max_selectivity;
        self
    }

    /// Overrides the oversampling factor for exact `.qvec` rescoring on the RAM fast-path.
    #[must_use]
    pub fn with_rescore_oversample(mut self, oversample: usize) -> Self {
        self.rescore_oversample = oversample;
        self
    }

    /// Overrides the minimum candidate floor for exact `.qvec` rescoring on the RAM fast-path.
    #[must_use]
    pub fn with_rescore_min_candidates(mut self, min_candidates: usize) -> Self {
        self.rescore_min_candidates = min_candidates;
        self
    }

    /// Overrides the final output [`ScoreTransform`].
    #[must_use]
    pub fn with_score_transform(mut self, transform: ScoreTransform) -> Self {
        self.score_transform = Some(transform);
        self
    }

    /// Attaches a cooperative [`CancellationToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Validates parameter bounds before running RAM scanning or disk I/O.
    pub fn validate(&self) -> QuorixResult<()> {
        if !(MIN_DISKANN_BEAM_WIDTH..=MAX_DISKANN_BEAM_WIDTH).contains(&self.beam_width) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DiskANN beam_width must be in {MIN_DISKANN_BEAM_WIDTH}..={MAX_DISKANN_BEAM_WIDTH}, got {}",
                    self.beam_width
                ),
            });
        }
        if !self.ram_rabitq_max_selectivity.is_finite()
            || !(0.0..=1.0).contains(&self.ram_rabitq_max_selectivity)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "ram_rabitq_max_selectivity must be within 0.0..=1.0, got {}",
                    self.ram_rabitq_max_selectivity
                ),
            });
        }
        if self.rescore_oversample == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "rescore_oversample must be >= 1".to_owned(),
            });
        }
        Ok(())
    }

    /// Selects the execution path from `(matching_count, total_nodes)`.
    ///
    /// Uses `matching_count <= ram_rabitq_max_matches && selectivity <= ram_rabitq_max_selectivity`
    /// so selective queries bypass `.qvec` graph traversal (`0` graph-hop IOPS) while capping linear
    /// RAM scan work on multi-million-vector segments.
    #[must_use]
    pub fn select_path(&self, matching_count: u64, total_nodes: u64) -> OnDiskFilterPath {
        if self.k == 0 || matching_count == 0 || total_nodes == 0 {
            return OnDiskFilterPath::Empty;
        }
        let selectivity = matching_count as f64 / total_nodes as f64;
        if matching_count <= self.ram_rabitq_max_matches
            && selectivity <= self.ram_rabitq_max_selectivity
        {
            OnDiskFilterPath::RamRabitqFastPath
        } else {
            OnDiskFilterPath::DiskVamanaBeam
        }
    }
}

/// Telemetry returned alongside hits by [`search_on_disk_filtered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilteredDiskAnnStats {
    /// Execution path taken (`Empty`, `RamRabitqFastPath`, or `DiskVamanaBeam`).
    pub path: OnDiskFilterPath,
    /// Number of in-bounds matching ordinals in `effective_nodes`.
    pub matching_cardinality: u64,
    /// Total node count in the segment field.
    pub total_nodes: u64,
    /// Number of `.qvec` graph-hop `read_batch` calls (`0` on `RamRabitqFastPath` and `Empty`).
    pub graph_hop_iops: usize,
    /// Number of exact `.qvec` rescore `read_batch` calls (`0` or `1` on `RamRabitqFastPath`).
    pub rescore_read_ops: usize,
    /// Total unique 4KB sectors fetched from `.qvec`.
    pub unique_sectors_read: usize,
    /// Total matching ordinals scanned via in-RAM quantized codes.
    pub candidates_scanned: usize,
    /// Total `.qvec` node records fetched (rescore candidates or expanded graph nodes).
    pub nodes_fetched: usize,
    /// Number of Vamana beam iterations executed (`0` on `RamRabitqFastPath` and `Empty`).
    pub beam_steps: usize,
    /// Effective beam width used for the disk Vamana beam path (`0` otherwise).
    pub effective_beam_width: usize,
    /// Effective `L_search` pool size used for the disk Vamana beam path (`0` otherwise).
    pub effective_l_search: usize,
}

/// Bounded max-heap candidate ordered by worst (largest) approximate distance first.
#[derive(Debug, Clone, Copy)]
struct ApproxCandidate {
    approx_dist: f32,
    node_id: u32,
}

impl PartialEq for ApproxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.approx_dist.to_bits() == other.approx_dist.to_bits() && self.node_id == other.node_id
    }
}

impl Eq for ApproxCandidate {}

impl PartialOrd for ApproxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ApproxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.approx_dist
            .total_cmp(&other.approx_dist)
            .then_with(|| self.node_id.cmp(&other.node_id))
    }
}

/// Computes adaptive `(effective_beam_width, effective_l_search)` scaled inversely with filter
/// selectivity and bounded by [`DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION`] and
/// [`MAX_DISKANN_BEAM_WIDTH`].
#[must_use]
pub fn compute_adaptive_beam_params(
    base_beam_width: usize,
    base_l_search: usize,
    k: usize,
    selectivity: f64,
) -> (usize, usize) {
    let clamped_sel = selectivity.clamp(1.0 / DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION as f64, 1.0);
    let expansion = (1.0 / clamped_sel).clamp(1.0, DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION as f64);
    let effective_beam_width = ((base_beam_width as f64 * expansion).ceil() as usize)
        .clamp(MIN_DISKANN_BEAM_WIDTH, MAX_DISKANN_BEAM_WIDTH);
    let effective_l_search = ((base_l_search.max(k) as f64 * expansion).ceil() as usize).max(k);
    (effective_beam_width, effective_l_search)
}

/// Executes unified filtered `on_disk` `.qvec` k-NN search over a single [`DiskAnnSegment`].
///
/// `effective_nodes` MUST contain the `node_id`-space intersection of live docs, active DLS
/// permissions, and optional Query DSL filters.
///
/// - When `matching_count <= ram_rabitq_max_matches && selectivity <= ram_rabitq_max_selectivity`,
///   runs the **RAM RaBitQ `RoaringBitmap` fast-path** (`graph_hop_iops == 0`) scanning in-RAM
///   quantized codes directly over `effective_nodes`, selecting top `k * oversample` candidates
///   (floored by `rescore_min_candidates`), and issuing a single batched `.qvec` `read_batch` to
///   exact-rescore and apply `ScoreTransform` strictly once.
/// - Otherwise routes to **bitmap-filtered Vamana beam search** with adaptive beam expansion,
///   enforcing the exact same `effective_nodes` mask.
pub async fn search_on_disk_filtered<F: RandomReadWrite>(
    segment: &DiskAnnSegment<F>,
    query: &[f32],
    effective_nodes: &RoaringBitmap,
    params: &FilteredDiskAnnParams,
) -> QuorixResult<(Vec<BeamSearchHit>, FilteredDiskAnnStats)> {
    params.validate()?;
    if let Some(cancel) = params.cancel.as_ref() {
        cancel.check()?;
    }

    let node_count = segment.node_count();
    let total_nodes = u64::from(node_count);
    let matching_cardinality = count_in_bounds(effective_nodes, node_count as usize);
    let path = params.select_path(matching_cardinality, total_nodes);

    let mut stats = FilteredDiskAnnStats {
        path,
        matching_cardinality,
        total_nodes,
        ..FilteredDiskAnnStats::default()
    };

    if path == OnDiskFilterPath::Empty {
        return Ok((Vec::new(), stats));
    }

    let effective_transform = params.score_transform.or(segment.score_transform);
    if let Some(transform) = effective_transform {
        transform.validate()?;
        if transform.internal_metric() != Some(segment.metric) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "score_transform space [{}] does not match metric [{:?}]",
                    transform.space_type.as_str(),
                    segment.metric
                ),
            });
        }
        if transform.space_type == KnnSpaceType::CosineSimil {
            validate_non_zero_f32(query, "query")?;
        }
    }

    match path {
        OnDiskFilterPath::Empty => Ok((Vec::new(), stats)),
        OnDiskFilterPath::RamRabitqFastPath => {
            let prepared = segment.ram_codes.prepare_query(query).map_err(|err| {
                QuorixError::IllegalArgument {
                    reason: err.to_string(),
                }
            })?;

            let rescore_k = params
                .k
                .saturating_mul(params.rescore_oversample)
                .max(params.rescore_min_candidates)
                .min(matching_cardinality as usize);

            let mut top_heap: BinaryHeap<ApproxCandidate> =
                BinaryHeap::with_capacity(rescore_k + 1);
            let mut scanned = 0usize;

            for node_id in effective_nodes.iter() {
                if node_id >= node_count {
                    break;
                }
                let approx_dist =
                    segment
                        .ram_codes
                        .approx_distance(&prepared, node_id, segment.metric);
                let cand = ApproxCandidate {
                    approx_dist,
                    node_id,
                };
                if top_heap.len() < rescore_k {
                    top_heap.push(cand);
                } else if let Some(&worst) = top_heap.peek()
                    && cand < worst
                {
                    top_heap.pop();
                    top_heap.push(cand);
                }
                scanned += 1;
            }
            stats.candidates_scanned = scanned;

            let mut candidate_ids: Vec<u32> = top_heap.into_iter().map(|c| c.node_id).collect();
            candidate_ids.sort_unstable();

            if let Some(cancel) = params.cancel.as_ref() {
                cancel.check()?;
            }

            let (records, batch_stats) = segment
                .reader
                .read_nodes_batch(segment.field_idx, &candidate_ids)
                .await?;

            if let Some(cancel) = params.cancel.as_ref() {
                cancel.check()?;
            }

            // Fast-path invariant: zero graph-hop IOPS, single batched exact rescore read.
            stats.graph_hop_iops = 0;
            stats.rescore_read_ops = batch_stats.batch_calls;
            stats.unique_sectors_read = batch_stats.unique_sectors_read;
            stats.nodes_fetched = records.len();

            let mut exact: Vec<(f32, u32, u32)> = Vec::with_capacity(records.len());
            for record in records {
                if let Some(doc_id) = segment.reader.doc_id(segment.field_idx, record.node_id) {
                    let distance = exact_distance_f32(&record.vector, query, segment.metric);
                    exact.push((distance, record.node_id, doc_id));
                }
            }
            exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            exact.truncate(params.k);

            // Apply ScoreTransform strictly ONCE at final output.
            let hits = exact
                .into_iter()
                .map(|(distance, node_id, doc_id)| {
                    let internal_score = internal_score_from_distance(distance, segment.metric);
                    let score = match effective_transform {
                        Some(transform) => transform.score_from_internal(internal_score),
                        None => internal_score,
                    };
                    BeamSearchHit {
                        seg_idx: 0,
                        node_id,
                        doc_id,
                        distance,
                        score,
                    }
                })
                .collect();

            Ok((hits, stats))
        }
        OnDiskFilterPath::DiskVamanaBeam => {
            let selectivity = matching_cardinality as f64 / total_nodes as f64;
            let (effective_beam_width, effective_l_search) = compute_adaptive_beam_params(
                params.beam_width,
                params.l_search,
                params.k,
                selectivity,
            );
            let mut beam_params = BeamSearchParams::new(params.k)
                .with_beam_width(effective_beam_width)
                .with_l_search(effective_l_search);
            if let Some(cancel) = params.cancel.clone() {
                beam_params = beam_params.with_cancel(cancel);
            }

            let allowed_nodes = [Some(effective_nodes)];
            let (hits, beam_stats) = GlobalBeamScheduler::search_with_node_filter(
                std::slice::from_ref(segment),
                query,
                &beam_params,
                Some(&allowed_nodes),
                effective_transform,
            )
            .await?;

            stats.graph_hop_iops = beam_stats.batch_io_calls;
            stats.rescore_read_ops = 0;
            stats.unique_sectors_read = beam_stats.unique_sectors_read;
            stats.nodes_fetched = beam_stats.nodes_expanded;
            stats.beam_steps = beam_stats.beam_steps;
            stats.effective_beam_width = effective_beam_width;
            stats.effective_l_search = effective_l_search;

            Ok((hits, stats))
        }
    }
}
