//! Baseline Lucene/OpenSearch-style [`TieredMergePolicy`].
//!
//! Excludes segments participating in active merges and emits deterministic, non-overlapping
//! [`MergeCandidate`]s respecting `max_merged_doc_count <= i32::MAX`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Reverse;
use std::collections::BTreeSet;

use quorix_common::{QuorixError, QuorixResult, SegmentUlid};
use quorix_storage::SegmentFileRef;
use quorix_vector::{HnswBuildLimiter, HnswBuildPermit};

use crate::merge::delete_queue::MergeDeleteQueue;
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Segments per tier of the policy that selects background merges.
pub const BACKGROUND_SEGMENTS_PER_TIER: usize = 10;

/// Maximum estimated live size of one segment produced by a background merge (`1 GiB`).
///
/// Bounds the memory and time of a single merge; segments of at least half of this size are
/// left alone by background merging and only a force merge combines them.
pub const BACKGROUND_MAX_MERGED_SEGMENT_BYTES: u64 = 1024 * 1024 * 1024;

/// Smallest cap of the output of a background merge, however small the memory limit is (`64 MiB`).
pub const MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;

/// Cap of the output of a background merge on a node with `memory_limit_bytes` of memory: an
/// eighth of it, within [`MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES`] and
/// [`BACKGROUND_MAX_MERGED_SEGMENT_BYTES`]. The merge keeps the section payloads of its output on
/// the heap until they are written, so the cap bounds the memory of one merge.
#[must_use]
pub fn background_max_merged_segment_bytes(memory_limit_bytes: u64) -> u64 {
    (memory_limit_bytes / 8).clamp(
        MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
        BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
    )
}

/// Default maximum number of segments combined in a single normal merge (`10`).
pub const DEFAULT_MAX_MERGE_AT_ONCE: usize = 10;

/// Default target number of segments per tier (`10.0`).
pub const DEFAULT_SEGMENTS_PER_TIER: f64 = 10.0;

/// Default maximum merged segment byte size (`5 GiB`).
pub const DEFAULT_MAX_MERGED_SEGMENT_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Default floor segment byte size grouping tiny segments into one tier (`2 MiB`).
pub const DEFAULT_FLOOR_SEGMENT_BYTES: u64 = 2 * 1024 * 1024;

/// Default maximum percentage of deleted documents allowed across eligible segments (`20.0%`).
pub const DEFAULT_DELETES_PCT_ALLOWED: f64 = 20.0;

/// Default weight favoring merges that reclaim deleted documents (`2.0`).
pub const DEFAULT_RECLAIM_DELETES_WEIGHT: f64 = 2.0;

/// Vector count threshold separating small/medium segments (`< 100K`) from large/`.qvec`
/// segments (`>= 100K`) for tiered delete reclamation.
pub const LARGE_VECTOR_SEGMENT_THRESHOLD: u64 = 100_000;

/// Default delete ratio threshold for small/medium vector segments (`20%`).
pub const DEFAULT_SMALL_VECTOR_RECLAIM_RATIO: f64 = 0.20;

/// Minimum allowed delete ratio threshold for large/`.qvec` vector segments (`30%`).
pub const MIN_LARGE_VECTOR_RECLAIM_RATIO: f64 = 0.30;

/// Maximum allowed delete ratio threshold for large/`.qvec` vector segments (`35%`).
pub const MAX_LARGE_VECTOR_RECLAIM_RATIO: f64 = 0.35;

/// Default delete ratio threshold for large/`.qvec` vector segments (`32%`).
pub const DEFAULT_LARGE_VECTOR_RECLAIM_RATIO: f64 = 0.32;

/// Vector-aware tiered delete reclamation policy.
///
/// - Small/medium segments (`vector_count < large_segment_threshold`): reclaim when delete ratio
///   `> small_delete_ratio` (default `0.20`).
/// - Large / `.qvec` segments (`vector_count >= large_segment_threshold`): reclaim when delete
///   ratio `> large_delete_ratio` (default `0.32`, configurable in `0.30..=0.35`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorDeleteReclaimPolicy {
    /// Vector count boundary between small/medium and large segments.
    pub large_segment_threshold: u64,
    /// Delete ratio trigger (`0.0..=1.0`) for small/medium segments.
    pub small_delete_ratio: f64,
    /// Delete ratio trigger (`0.30..=0.35`) for large / `.qvec` segments.
    pub large_delete_ratio: f64,
}

impl Default for VectorDeleteReclaimPolicy {
    fn default() -> Self {
        Self {
            large_segment_threshold: LARGE_VECTOR_SEGMENT_THRESHOLD,
            small_delete_ratio: DEFAULT_SMALL_VECTOR_RECLAIM_RATIO,
            large_delete_ratio: DEFAULT_LARGE_VECTOR_RECLAIM_RATIO,
        }
    }
}

impl VectorDeleteReclaimPolicy {
    /// Constructs a validated [`VectorDeleteReclaimPolicy`].
    pub fn new(
        large_segment_threshold: u64,
        small_delete_ratio: f64,
        large_delete_ratio: f64,
    ) -> QuorixResult<Self> {
        let policy = Self {
            large_segment_threshold,
            small_delete_ratio,
            large_delete_ratio,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validates threshold bounds.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.large_segment_threshold == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "VectorDeleteReclaimPolicy large_segment_threshold must be >= 1".to_owned(),
            });
        }
        if !self.small_delete_ratio.is_finite()
            || self.small_delete_ratio <= 0.0
            || self.small_delete_ratio > 1.0
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "VectorDeleteReclaimPolicy small_delete_ratio ({}) must be in (0.0, 1.0]",
                    self.small_delete_ratio
                ),
            });
        }
        if !self.large_delete_ratio.is_finite()
            || self.large_delete_ratio < MIN_LARGE_VECTOR_RECLAIM_RATIO
            || self.large_delete_ratio > MAX_LARGE_VECTOR_RECLAIM_RATIO
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "VectorDeleteReclaimPolicy large_delete_ratio ({}) must be in {MIN_LARGE_VECTOR_RECLAIM_RATIO}..={MAX_LARGE_VECTOR_RECLAIM_RATIO}",
                    self.large_delete_ratio
                ),
            });
        }
        Ok(())
    }

    /// Returns the delete ratio threshold applicable to a segment with `vector_count` vectors.
    #[must_use]
    #[inline]
    pub const fn threshold_for_vector_count(&self, vector_count: u64) -> f64 {
        if vector_count >= self.large_segment_threshold {
            self.large_delete_ratio
        } else {
            self.small_delete_ratio
        }
    }

    /// Evaluates whether a vector segment should be selected for delete reclamation merge.
    #[must_use]
    #[inline]
    pub fn should_reclaim(&self, vector_count: u64, deleted_vectors: u64) -> bool {
        if vector_count == 0 || deleted_vectors == 0 {
            return false;
        }
        if deleted_vectors >= vector_count {
            return true;
        }
        let ratio = deleted_vectors as f64 / vector_count as f64;
        ratio > self.threshold_for_vector_count(vector_count)
    }

    /// Selects eligible vector segments needing delete reclamation while skipping `active_merges`.
    #[must_use]
    pub fn select_reclaim_segments(
        &self,
        segments: &[(SegmentMergeInfo, u64, u64)],
        active_merges: &BTreeSet<SegmentUlid>,
    ) -> Vec<SegmentUlid> {
        let mut selected = Vec::new();
        for &(info, vector_count, deleted_vectors) in segments {
            if !active_merges.contains(&info.segment_ulid)
                && self.should_reclaim(vector_count, deleted_vectors)
            {
                selected.push(info.segment_ulid);
            }
        }
        selected
    }

    /// Acquires a bounded concurrent HNSW graph-build permit from `limiter`.
    pub fn try_acquire_build_permit<'a>(
        limiter: &'a HnswBuildLimiter,
    ) -> QuorixResult<HnswBuildPermit<'a>> {
        limiter
            .try_acquire()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!(
                    "HNSW concurrent build limit reached (max={})",
                    limiter.max_concurrent()
                ),
            })
    }
}

/// Configuration parameters controlling [`TieredMergePolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TieredMergeConfig {
    /// Maximum number of segments selected for a single merge (`>= 2`).
    pub max_merge_at_once: usize,
    /// Target number of segments allowed per tier (`>= 2.0`).
    pub segments_per_tier: f64,
    /// Maximum estimated live byte size of a normal merged segment.
    pub max_merged_segment_bytes: u64,
    /// Minimum size floor grouping small flushed segments together (`>= 1`).
    pub floor_segment_bytes: u64,
    /// Maximum acceptable delete percentage across eligible segments in `(0.0, 100.0]`.
    pub deletes_pct_allowed: f64,
    /// Exponent controlling how strongly delete ratio lowers (improves) a merge score (`0.0..=4.0`).
    pub reclaim_deletes_weight: f64,
    /// Hard document-count cap per merged segment (strictly `1..=i32::MAX`).
    pub max_merged_doc_count: u32,
}

impl Default for TieredMergeConfig {
    fn default() -> Self {
        Self {
            max_merge_at_once: DEFAULT_MAX_MERGE_AT_ONCE,
            segments_per_tier: DEFAULT_SEGMENTS_PER_TIER,
            max_merged_segment_bytes: DEFAULT_MAX_MERGED_SEGMENT_BYTES,
            floor_segment_bytes: DEFAULT_FLOOR_SEGMENT_BYTES,
            deletes_pct_allowed: DEFAULT_DELETES_PCT_ALLOWED,
            reclaim_deletes_weight: DEFAULT_RECLAIM_DELETES_WEIGHT,
            max_merged_doc_count: MAX_QSEG_DOC_COUNT,
        }
    }
}

impl TieredMergeConfig {
    /// Overrides `max_merge_at_once`.
    #[must_use]
    pub const fn with_max_merge_at_once(mut self, value: usize) -> Self {
        self.max_merge_at_once = value;
        self
    }

    /// Overrides `segments_per_tier`.
    #[must_use]
    pub const fn with_segments_per_tier(mut self, value: f64) -> Self {
        self.segments_per_tier = value;
        self
    }

    /// Overrides `max_merged_segment_bytes`.
    #[must_use]
    pub const fn with_max_merged_segment_bytes(mut self, value: u64) -> Self {
        self.max_merged_segment_bytes = value;
        self
    }

    /// Overrides `floor_segment_bytes`.
    #[must_use]
    pub const fn with_floor_segment_bytes(mut self, value: u64) -> Self {
        self.floor_segment_bytes = value;
        self
    }

    /// Overrides `deletes_pct_allowed`.
    #[must_use]
    pub const fn with_deletes_pct_allowed(mut self, value: f64) -> Self {
        self.deletes_pct_allowed = value;
        self
    }

    /// Overrides `reclaim_deletes_weight`.
    #[must_use]
    pub const fn with_reclaim_deletes_weight(mut self, value: f64) -> Self {
        self.reclaim_deletes_weight = value;
        self
    }

    /// Overrides `max_merged_doc_count`.
    #[must_use]
    pub const fn with_max_merged_doc_count(mut self, value: u32) -> Self {
        self.max_merged_doc_count = value;
        self
    }

    /// Validates all configuration bounds before constructing a [`TieredMergePolicy`].
    pub fn validate(&self) -> QuorixResult<()> {
        if self.max_merge_at_once < 2 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig max_merge_at_once ({}) must be >= 2",
                    self.max_merge_at_once
                ),
            });
        }
        if !self.segments_per_tier.is_finite() || self.segments_per_tier < 2.0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig segments_per_tier ({}) must be finite and >= 2.0",
                    self.segments_per_tier
                ),
            });
        }
        if self.floor_segment_bytes == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "TieredMergeConfig floor_segment_bytes must be >= 1".to_owned(),
            });
        }
        if self.max_merged_segment_bytes < self.floor_segment_bytes {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig max_merged_segment_bytes ({}) must be >= floor_segment_bytes ({})",
                    self.max_merged_segment_bytes, self.floor_segment_bytes
                ),
            });
        }
        if !self.deletes_pct_allowed.is_finite()
            || self.deletes_pct_allowed <= 0.0
            || self.deletes_pct_allowed > 100.0
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig deletes_pct_allowed ({}) must be in (0.0, 100.0]",
                    self.deletes_pct_allowed
                ),
            });
        }
        if !self.reclaim_deletes_weight.is_finite()
            || self.reclaim_deletes_weight < 0.0
            || self.reclaim_deletes_weight > 4.0
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig reclaim_deletes_weight ({}) must be in 0.0..=4.0",
                    self.reclaim_deletes_weight
                ),
            });
        }
        if self.max_merged_doc_count == 0 || self.max_merged_doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "TieredMergeConfig max_merged_doc_count ({}) must be in 1..={MAX_QSEG_DOC_COUNT}",
                    self.max_merged_doc_count
                ),
            });
        }
        Ok(())
    }
}

/// Per-segment size and deletion snapshot consumed by [`TieredMergePolicy::find_merges`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentMergeInfo {
    /// Immutable segment ULID.
    pub segment_ulid: SegmentUlid,
    /// On-disk `.qseg` size in bytes.
    pub size_bytes: u64,
    /// Total document count stored in the segment (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of deleted documents in the segment (`<= doc_count`).
    pub deleted_count: u32,
}

impl SegmentMergeInfo {
    /// Constructs a [`SegmentMergeInfo`] from a committed [`SegmentFileRef`].
    pub fn from_segment_file_ref(seg_ref: &SegmentFileRef) -> QuorixResult<Self> {
        let ulid = seg_ref.ulid()?;
        if seg_ref.doc_count > MAX_QSEG_DOC_COUNT || seg_ref.live_doc_count > seg_ref.doc_count {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid SegmentFileRef counts for {ulid}: doc_count={}, live_doc_count={}",
                    seg_ref.doc_count, seg_ref.live_doc_count
                ),
            });
        }
        Ok(Self {
            segment_ulid: ulid,
            size_bytes: seg_ref.qseg_size_bytes,
            doc_count: seg_ref.doc_count,
            deleted_count: seg_ref.doc_count - seg_ref.live_doc_count,
        })
    }

    /// Returns the live (non-deleted) document count.
    #[must_use]
    #[inline]
    pub const fn live_doc_count(&self) -> u32 {
        self.doc_count - self.deleted_count
    }

    /// Returns the estimated live byte footprint (`size_bytes * live_docs / doc_count`).
    #[must_use]
    #[inline]
    pub const fn estimated_live_bytes(&self) -> u64 {
        if self.doc_count == 0 {
            return 0;
        }
        let live = self.live_doc_count() as u128;
        let scaled = (self.size_bytes as u128) * live;
        (scaled / (self.doc_count as u128)) as u64
    }

    /// Returns the fraction of deleted documents in `[0.0, 1.0]`.
    #[must_use]
    #[inline]
    pub fn delete_ratio(&self) -> f64 {
        if self.doc_count == 0 {
            0.0
        } else {
            f64::from(self.deleted_count) / f64::from(self.doc_count)
        }
    }
}

/// Deterministic, non-overlapping merge batch selected by [`TieredMergePolicy`].
#[derive(Debug, Clone, PartialEq)]
pub struct MergeCandidate {
    /// Segment ULIDs to compact together.
    pub segments: Vec<SegmentUlid>,
    /// Sum of estimated live bytes across `segments`.
    pub estimated_merged_bytes: u64,
    /// Sum of live documents across `segments` (guaranteed `<= max_merged_doc_count <= i32::MAX`).
    pub estimated_merged_docs: u32,
    /// Total deleted documents reclaimed if this merge runs.
    pub reclaimed_deletes: u64,
    /// Policy score (lower is better).
    pub score: f64,
}

/// Baseline Lucene/OpenSearch-style tiered merge planner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TieredMergePolicy {
    config: TieredMergeConfig,
}

impl Default for TieredMergePolicy {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl TieredMergePolicy {
    /// Creates a validated [`TieredMergePolicy`].
    pub fn new(config: TieredMergeConfig) -> QuorixResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Creates a policy using [`TieredMergeConfig::default`].
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(TieredMergeConfig::default()).expect("default TieredMergeConfig is valid")
    }

    /// Returns the policy configuration.
    #[must_use]
    #[inline]
    pub const fn config(&self) -> TieredMergeConfig {
        self.config
    }

    /// Creates the policy that selects background merges after a refresh.
    ///
    /// Size-tiered: segments of similar size are combined [`BACKGROUND_SEGMENTS_PER_TIER`] at a
    /// time once a tier holds more than that, so a document is rewritten once per tier it
    /// climbs (`O(log n)` times) and the segment count a search sees stays bounded by
    /// `segments_per_tier` per tier. No merge produces a segment above
    /// [`BACKGROUND_MAX_MERGED_SEGMENT_BYTES`]. Deletes never trigger a background merge by
    /// themselves (`deletes_pct_allowed` is `100`).
    #[must_use]
    pub fn background() -> Self {
        Self::background_with_max_merged_bytes(BACKGROUND_MAX_MERGED_SEGMENT_BYTES)
    }

    /// Like [`Self::background`], with the output of a merge capped at `max_merged_bytes`
    /// (clamped to [`MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES`]..=[`BACKGROUND_MAX_MERGED_SEGMENT_BYTES`];
    /// see [`background_max_merged_segment_bytes`]).
    #[must_use]
    pub fn background_with_max_merged_bytes(max_merged_bytes: u64) -> Self {
        let config = TieredMergeConfig::default()
            .with_max_merge_at_once(BACKGROUND_SEGMENTS_PER_TIER)
            .with_segments_per_tier(BACKGROUND_SEGMENTS_PER_TIER as f64)
            .with_max_merged_segment_bytes(max_merged_bytes.clamp(
                MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
                BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
            ))
            .with_deletes_pct_allowed(100.0);
        Self::new(config).expect("background TieredMergeConfig is valid")
    }

    /// Returns `true` when `segment_count` segments can exceed the allowed count, so planning a
    /// merge is worth the effort. Cheap pre-check for the refresh path.
    #[must_use]
    #[inline]
    pub fn may_need_merge(&self, segment_count: usize) -> bool {
        segment_count > self.config.segments_per_tier.ceil() as usize
    }

    /// Returns the best merge of two or more segments for a background pass, if the segment set
    /// is over its allowed count. Single-segment (delete-reclaiming) candidates are ignored.
    pub fn find_background_merge(
        &self,
        segments: &[SegmentMergeInfo],
    ) -> QuorixResult<Option<MergeCandidate>> {
        if !self.may_need_merge(segments.len()) {
            return Ok(None);
        }
        let candidates = self.find_merges(segments, &BTreeSet::new())?;
        Ok(candidates.into_iter().find(|c| c.segments.len() >= 2))
    }

    /// Selects deterministic, non-overlapping merge candidates excluding `active_merges`.
    pub fn find_merges(
        &self,
        segments: &[SegmentMergeInfo],
        active_merges: &BTreeSet<SegmentUlid>,
    ) -> QuorixResult<Vec<MergeCandidate>> {
        let mut seen = BTreeSet::new();
        let mut remaining: Vec<SegmentMergeInfo> = Vec::with_capacity(segments.len());

        for &seg in segments {
            if !seen.insert(seg.segment_ulid) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "duplicate segment {} passed to TieredMergePolicy",
                        seg.segment_ulid
                    ),
                });
            }
            if seg.doc_count > MAX_QSEG_DOC_COUNT || seg.deleted_count > seg.doc_count {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "invalid counts for segment {}: doc_count={}, deleted_count={}",
                        seg.segment_ulid, seg.doc_count, seg.deleted_count
                    ),
                });
            }
            if !active_merges.contains(&seg.segment_ulid) {
                remaining.push(seg);
            }
        }

        if remaining.is_empty() {
            return Ok(Vec::new());
        }

        // Deterministic descending size order matching Lucene's TieredMergePolicy.
        remaining.sort_unstable_by_key(|s| {
            (
                Reverse(s.estimated_live_bytes()),
                Reverse(s.size_bytes),
                s.segment_ulid,
            )
        });

        let mut candidates = Vec::new();
        let cfg = &self.config;
        let max_big_live_bytes = cfg.max_merged_segment_bytes / 2;

        loop {
            if remaining.is_empty() {
                break;
            }

            let mut tot_index_bytes: u64 = 0;
            let mut non_too_big_count: usize = 0;
            let mut tot_docs: u64 = 0;
            let mut tot_deletes: u64 = 0;
            let mut min_segment_bytes: u64 = u64::MAX;

            for seg in &remaining {
                let live_bytes = seg.estimated_live_bytes();
                min_segment_bytes = min_segment_bytes.min(live_bytes);
                tot_docs += u64::from(seg.doc_count);
                tot_deletes += u64::from(seg.deleted_count);
                if !is_too_big(seg, max_big_live_bytes, cfg.deletes_pct_allowed) {
                    tot_index_bytes = tot_index_bytes.saturating_add(live_bytes);
                    non_too_big_count += 1;
                }
            }

            let deletes_pct = if tot_docs == 0 {
                0.0
            } else {
                (tot_deletes as f64) * 100.0 / (tot_docs as f64)
            };
            let allowed_seg_count =
                compute_allowed_segment_count(tot_index_bytes, min_segment_bytes, cfg);
            let over_tier_limit = non_too_big_count > allowed_seg_count;
            let must_reclaim_deletes = deletes_pct > cfg.deletes_pct_allowed;

            // Always drop fully deleted segments promptly even when below global threshold.
            let has_fully_deleted = remaining
                .iter()
                .any(|s| s.deleted_count > 0 && s.live_doc_count() == 0);

            if !over_tier_limit && !must_reclaim_deletes && !has_fully_deleted {
                break;
            }

            let best = pick_best_candidate(
                &remaining,
                cfg,
                over_tier_limit,
                must_reclaim_deletes,
                has_fully_deleted,
            );
            let Some((chosen_indices, candidate)) = best else {
                break;
            };

            let chosen_set: BTreeSet<usize> = chosen_indices.into_iter().collect();
            let mut next_remaining = Vec::with_capacity(remaining.len() - chosen_set.len());
            for (idx, seg) in remaining.into_iter().enumerate() {
                if !chosen_set.contains(&idx) {
                    next_remaining.push(seg);
                }
            }
            remaining = next_remaining;
            candidates.push(candidate);
        }

        Ok(candidates)
    }

    /// Convenience wrapper excluding segments currently registered in `delete_queue`.
    pub fn find_merges_with_queue(
        &self,
        segments: &[SegmentMergeInfo],
        delete_queue: &MergeDeleteQueue,
    ) -> QuorixResult<Vec<MergeCandidate>> {
        let active = delete_queue.active_merge_segments();
        self.find_merges(segments, &active)
    }
}

fn is_too_big(seg: &SegmentMergeInfo, half_max_bytes: u64, deletes_pct_allowed: f64) -> bool {
    seg.live_doc_count() > 0
        && seg.estimated_live_bytes() >= half_max_bytes
        && seg.delete_ratio() * 100.0 <= deletes_pct_allowed
}

fn merge_factor(cfg: &TieredMergeConfig) -> usize {
    (cfg.max_merge_at_once as f64)
        .min(cfg.segments_per_tier)
        .floor()
        .max(1.0) as usize
}

fn compute_allowed_segment_count(
    tot_index_bytes: u64,
    min_segment_bytes: u64,
    cfg: &TieredMergeConfig,
) -> usize {
    if tot_index_bytes == 0 {
        return 0;
    }
    let min_bytes = if min_segment_bytes == u64::MAX {
        0
    } else {
        min_segment_bytes
    };
    let mut level_size = min_bytes.max(cfg.floor_segment_bytes) as f64;
    let mut bytes_left = tot_index_bytes as f64;
    let mut allowed = 0.0_f64;
    let max_bytes = cfg.max_merged_segment_bytes as f64;
    let factor = merge_factor(cfg) as f64;

    loop {
        let seg_count_level = bytes_left / level_size;
        if seg_count_level < cfg.segments_per_tier || level_size >= max_bytes {
            allowed += seg_count_level.ceil();
            break;
        }
        allowed += cfg.segments_per_tier;
        bytes_left -= cfg.segments_per_tier * level_size;
        level_size = (level_size * factor).min(max_bytes);
    }

    let capped = allowed.max(cfg.segments_per_tier.ceil());
    capped.min(usize::MAX as f64) as usize
}

fn pick_best_candidate(
    remaining: &[SegmentMergeInfo],
    cfg: &TieredMergeConfig,
    over_tier_limit: bool,
    must_reclaim_deletes: bool,
    has_fully_deleted: bool,
) -> Option<(Vec<usize>, MergeCandidate)> {
    let mut best: Option<(Vec<usize>, MergeCandidate)> = None;
    let factor = merge_factor(cfg);

    for start_idx in 0..remaining.len() {
        let mut indices = Vec::with_capacity(cfg.max_merge_at_once.min(remaining.len()));
        let mut hit_too_large = false;
        let mut sum_live_bytes: u64 = 0;
        let mut sum_total_bytes: u64 = 0;
        let mut sum_live_docs: u64 = 0;
        let mut sum_reclaimed: u64 = 0;

        for (offset, seg) in remaining[start_idx..].iter().enumerate() {
            if indices.len() >= cfg.max_merge_at_once {
                break;
            }
            if indices.len() >= factor && sum_live_bytes >= cfg.floor_segment_bytes {
                break;
            }
            if !indices.is_empty() && sum_live_bytes >= cfg.max_merged_segment_bytes {
                break;
            }
            let seg_live_bytes = seg.estimated_live_bytes();
            let seg_live_docs = u64::from(seg.live_doc_count());
            let next_live_docs = sum_live_docs.saturating_add(seg_live_docs);
            let next_live_bytes = sum_live_bytes.saturating_add(seg_live_bytes);
            if !indices.is_empty()
                && (next_live_docs > u64::from(cfg.max_merged_doc_count)
                    || next_live_bytes > cfg.max_merged_segment_bytes)
            {
                if next_live_bytes > cfg.max_merged_segment_bytes {
                    hit_too_large = true;
                }
                continue;
            }

            indices.push(start_idx + offset);
            sum_live_bytes = next_live_bytes;
            sum_total_bytes = sum_total_bytes.saturating_add(seg.size_bytes);
            sum_live_docs = next_live_docs;
            sum_reclaimed = sum_reclaimed.saturating_add(u64::from(seg.deleted_count));
        }

        if indices.is_empty() {
            continue;
        }

        let max_seg = &remaining[indices[0]];
        let allow_single = indices.len() == 1
            && sum_reclaimed > 0
            && (sum_live_docs == 0
                || (must_reclaim_deletes
                    && max_seg.delete_ratio() * 100.0 > cfg.deletes_pct_allowed));
        let allow_multi =
            indices.len() >= 2 && (over_tier_limit || (must_reclaim_deletes && sum_reclaimed > 0));
        let allow_fully_deleted_only = has_fully_deleted && sum_live_docs == 0 && sum_reclaimed > 0;
        if !(allow_single || allow_multi || allow_fully_deleted_only) {
            continue;
        }

        // Match Lucene 10.6.0 TieredMergePolicy's O(N^2) guard: skip natural merges whose output
        // is not at least 50% larger than the biggest input segment unless that segment is itself
        // past deletes_pct_allowed (or the merge hits max_merged_segment_bytes).
        if !hit_too_large
            && !allow_fully_deleted_only
            && (sum_live_bytes as f64) < (max_seg.estimated_live_bytes() as f64) * 1.5
            && max_seg.delete_ratio() * 100.0 < cfg.deletes_pct_allowed
        {
            continue;
        }

        if indices.len() == 1 && sum_reclaimed == 0 {
            continue;
        }

        if best.is_some() && !hit_too_large && indices.len() < factor && !allow_fully_deleted_only {
            break;
        }

        let candidate = build_candidate(
            remaining,
            &indices,
            hit_too_large,
            sum_live_bytes,
            sum_live_docs as u32,
            sum_total_bytes,
            sum_reclaimed,
            cfg,
        );
        let is_better = match &best {
            None => true,
            Some((_, prev)) => compare_candidates(&candidate, prev).is_lt(),
        };
        if is_better {
            best = Some((indices, candidate));
        }
    }

    best
}

#[allow(clippy::too_many_arguments)]
fn build_candidate(
    remaining: &[SegmentMergeInfo],
    indices: &[usize],
    hit_too_large: bool,
    estimated_merged_bytes: u64,
    estimated_merged_docs: u32,
    total_bytes: u64,
    reclaimed_deletes: u64,
    cfg: &TieredMergeConfig,
) -> MergeCandidate {
    let mut segments = Vec::with_capacity(indices.len());
    let mut tot_after_merge_bytes_floored: u64 = 0;

    for &idx in indices {
        let seg = &remaining[idx];
        segments.push(seg.segment_ulid);
        let seg_floored = seg.estimated_live_bytes().max(cfg.floor_segment_bytes);
        tot_after_merge_bytes_floored = tot_after_merge_bytes_floored.saturating_add(seg_floored);
    }

    let score = if estimated_merged_docs == 0 && reclaimed_deletes > 0 {
        0.0
    } else {
        let largest_floored = remaining[indices[0]]
            .estimated_live_bytes()
            .max(cfg.floor_segment_bytes);
        let skew = if hit_too_large {
            1.0 / cfg.segments_per_tier.max(1.0)
        } else {
            (largest_floored as f64) / (tot_after_merge_bytes_floored.max(1) as f64)
        };
        let size_bias = (estimated_merged_bytes.max(1) as f64).powf(0.05);
        let non_del_ratio = if total_bytes == 0 {
            1.0
        } else {
            (estimated_merged_bytes as f64) / (total_bytes as f64)
        };
        let del_bias = non_del_ratio.powf(cfg.reclaim_deletes_weight);
        skew * size_bias * del_bias
    };

    MergeCandidate {
        segments,
        estimated_merged_bytes,
        estimated_merged_docs,
        reclaimed_deletes,
        score,
    }
}

fn compare_candidates(a: &MergeCandidate, b: &MergeCandidate) -> std::cmp::Ordering {
    a.score
        .total_cmp(&b.score)
        .then_with(|| b.reclaimed_deletes.cmp(&a.reclaimed_deletes))
        .then_with(|| a.segments.cmp(&b.segments))
}

#[cfg(test)]
mod background_tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn seg(n: u64, size_bytes: u64, doc_count: u32, deleted_count: u32) -> SegmentMergeInfo {
        let mut bytes = [0u8; 16];
        bytes[8..].copy_from_slice(&n.to_be_bytes());
        SegmentMergeInfo {
            segment_ulid: SegmentUlid::from_bytes(bytes),
            size_bytes,
            doc_count,
            deleted_count,
        }
    }

    fn uniform(count: u64, size_bytes: u64) -> Vec<SegmentMergeInfo> {
        (0..count).map(|n| seg(n, size_bytes, 1_000, 0)).collect()
    }

    #[test]
    fn background_merge_cap_scales_with_the_memory_limit() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(
            background_max_merged_segment_bytes(512 * MIB),
            MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES
        );
        assert_eq!(background_max_merged_segment_bytes(1024 * MIB), 128 * MIB);
        assert_eq!(
            background_max_merged_segment_bytes(3 * 1024 * MIB),
            384 * MIB
        );
        assert_eq!(
            background_max_merged_segment_bytes(64 * 1024 * MIB),
            BACKGROUND_MAX_MERGED_SEGMENT_BYTES
        );
        let policy = TieredMergePolicy::background_with_max_merged_bytes(
            background_max_merged_segment_bytes(1024 * MIB),
        );
        assert_eq!(policy.config().max_merged_segment_bytes, 128 * MIB);
        // Segments at or above half the cap are left to a force merge.
        let infos: Vec<SegmentMergeInfo> = (0..12).map(|n| seg(n, 80 * MIB, 1_000, 0)).collect();
        let candidate = policy.find_background_merge(&infos).expect("plan");
        assert!(candidate.is_none());
    }

    #[test]
    fn no_merge_while_a_tier_is_not_over_its_allowance() {
        let policy = TieredMergePolicy::background();
        assert!(!policy.may_need_merge(BACKGROUND_SEGMENTS_PER_TIER));
        let segments = uniform(BACKGROUND_SEGMENTS_PER_TIER as u64, MIB);
        assert_eq!(policy.find_background_merge(&segments).unwrap(), None);
        assert_eq!(policy.find_background_merge(&[]).unwrap(), None);
    }

    #[test]
    fn over_allowance_merges_one_tier_worth_of_segments() {
        let policy = TieredMergePolicy::background();
        let segments = uniform(16, MIB);
        let candidate = policy
            .find_background_merge(&segments)
            .unwrap()
            .expect("16 small segments exceed the allowance");
        assert_eq!(candidate.segments.len(), BACKGROUND_SEGMENTS_PER_TIER);
        assert_eq!(
            candidate.estimated_merged_docs,
            (BACKGROUND_SEGMENTS_PER_TIER as u32) * 1_000
        );
    }

    #[test]
    fn similar_sized_segments_merge_before_a_larger_one() {
        let policy = TieredMergePolicy::background();
        let big = seg(1_000, 300 * MIB, 1_000_000, 0);
        let mut segments = vec![big];
        // With 10 segments per tier and a 2 MiB floor, 325 MiB allows 21 segments, so 26 exceed it.
        segments.extend((0..25).map(|n| seg(n, MIB, 1_000, 0)));
        let candidate = policy
            .find_background_merge(&segments)
            .unwrap()
            .expect("26 segments exceed the allowance");
        assert!(!candidate.segments.contains(&big.segment_ulid));
        assert_eq!(candidate.segments.len(), BACKGROUND_SEGMENTS_PER_TIER);
    }

    #[test]
    fn merged_output_never_exceeds_the_size_cap() {
        let policy = TieredMergePolicy::background();
        let segments = uniform(40, 400 * MIB);
        for candidate in policy.find_merges(&segments, &BTreeSet::new()).unwrap() {
            assert!(candidate.estimated_merged_bytes <= BACKGROUND_MAX_MERGED_SEGMENT_BYTES);
        }
        if let Some(candidate) = policy.find_background_merge(&segments).unwrap() {
            assert!(candidate.estimated_merged_bytes <= BACKGROUND_MAX_MERGED_SEGMENT_BYTES);
            assert!(candidate.segments.len() >= 2);
        }
    }

    #[test]
    fn deletes_alone_do_not_trigger_a_background_merge() {
        let policy = TieredMergePolicy::background();
        let segments: Vec<SegmentMergeInfo> = (0..4).map(|n| seg(n, MIB, 1_000, 900)).collect();
        assert_eq!(policy.find_background_merge(&segments).unwrap(), None);
        let single_fully_deleted = [seg(1, MIB, 1_000, 1_000)];
        assert_eq!(
            policy.find_background_merge(&single_fully_deleted).unwrap(),
            None
        );
    }

    #[test]
    fn repeated_merging_keeps_the_segment_count_bounded() {
        let policy = TieredMergePolicy::background();
        let mut segments: Vec<SegmentMergeInfo> = Vec::new();
        let mut next = 0u64;
        let mut rewritten_docs = 0u64;
        let mut total_docs = 0u64;
        for _ in 0..200 {
            segments.push(seg(next, 4 * MIB, 4_000, 0));
            next += 1;
            total_docs += 4_000;
            while let Some(candidate) = policy.find_background_merge(&segments).unwrap() {
                let (merged, rest): (Vec<&SegmentMergeInfo>, Vec<&SegmentMergeInfo>) = segments
                    .iter()
                    .partition(|s| candidate.segments.contains(&s.segment_ulid));
                let size: u64 = merged.iter().map(|s| s.size_bytes).sum();
                let docs: u32 = merged.iter().map(|s| s.doc_count).sum();
                rewritten_docs += u64::from(docs);
                let out = seg(next, size, docs, 0);
                next += 1;
                segments = rest.into_iter().copied().collect();
                segments.push(out);
            }
            assert!(segments.len() <= 40, "segment count {}", segments.len());
        }
        // Every document is rewritten a logarithmic number of times, far below once per flush.
        assert!(rewritten_docs < total_docs * 5);
    }

    #[test]
    fn tiny_flushes_do_not_pull_a_large_segment_with_few_deletes() {
        let policy = TieredMergePolicy::background();
        let big = seg(1_000, 32 * MIB, 1_650, 150);
        let mut segments = vec![big];
        // ~31.3 MiB total live bytes allows 11 segments (10 on the 2 MiB tier + 1 on 20 MiB),
        // so 11 tiny segments beside `big` (12 total) exceed the allowance.
        segments.extend((0..11).map(|n| seg(n, 200 * 1024, 20, 0)));
        let candidate = policy
            .find_background_merge(&segments)
            .unwrap()
            .expect("11 tiny segments beside a large segment must merge");
        assert!(
            !candidate.segments.contains(&big.segment_ulid),
            "large segment with ~9% deletes must not be dragged into a tiny-segment merge"
        );
        assert_eq!(candidate.segments.len(), BACKGROUND_SEGMENTS_PER_TIER);
    }

    #[test]
    fn score_floors_each_segment_and_uses_unfloored_total_for_size_bias() {
        let cfg = TieredMergeConfig::default();
        let floor = cfg.floor_segment_bytes;
        let tiny = uniform(10, 100 * 1024);
        let indices: Vec<usize> = (0..10).collect();
        let tot_after: u64 = tiny.iter().map(|s| s.estimated_live_bytes()).sum();
        let tot_before: u64 = tiny.iter().map(|s| s.size_bytes).sum();
        let c = build_candidate(
            &tiny, &indices, false, tot_after, 10_000, tot_before, 0, &cfg,
        );
        let expected_skew = (floor as f64) / ((10 * floor) as f64);
        let expected = expected_skew * (tot_after.max(1) as f64).powf(0.05);
        assert!(
            (c.score - expected).abs() <= 1e-12,
            "got {}, expected {expected}",
            c.score
        );

        let hit = build_candidate(
            &tiny, &indices, true, tot_after, 10_000, tot_before, 0, &cfg,
        );
        let expected_hit = (1.0 / cfg.segments_per_tier) * (tot_after.max(1) as f64).powf(0.05);
        assert!(
            (hit.score - expected_hit).abs() <= 1e-12,
            "got {}, expected {expected_hit}",
            hit.score
        );
    }
}
