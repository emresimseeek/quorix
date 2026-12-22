//! Concurrent [`MergeDeleteQueue`] and O(1) [`DocIdRemap`] preventing zombie document
//! resurrection across active Tiered Merges with zero `_id` re-lookup.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::BTreeSet;
use std::fmt;
use std::ops::RangeInclusive;
use std::sync::{Mutex, PoisonError};

use quorix_common::{CoarseMap, ParentBitset, QuorixError, QuorixResult, SegmentUlid};

use crate::merge::live_docs::LiveDocs;
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Sentinel stored in [`DocIdRemap`] for documents already dropped/deleted during compaction.
pub const DELETED_DOC_ID: u32 = u32::MAX;

/// Monotonic identifier assigned to each active merge registered in [`MergeDeleteQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MergeId(u64);

impl MergeId {
    /// Returns the raw numeric identifier.
    #[must_use]
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for MergeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "merge#{}", self.0)
    }
}

/// O(1) mapping from `(old_seg_ulid, old_doc_id)` to merged `new_doc_id` (or [`DELETED_DOC_ID`]).
///
/// Built once during compaction and used under the commit lock to replay deletes captured in
/// [`MergeDeleteQueue`] with zero `_id` re-lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocIdRemap {
    output_segment: SegmentUlid,
    output_doc_count: u32,
    source_order: Vec<SegmentUlid>,
    per_segment: CoarseMap<SegmentUlid, Vec<u32>>,
}

impl DocIdRemap {
    /// Constructs a validated [`DocIdRemap`] mapping each source segment's `0..old_doc_count`
    /// ordinals into `0..output_doc_count` or [`DELETED_DOC_ID`].
    pub fn new(
        output_segment: SegmentUlid,
        output_doc_count: u32,
        mappings: Vec<(SegmentUlid, Vec<u32>)>,
    ) -> QuorixResult<Self> {
        if output_doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DocIdRemap output_doc_count ({output_doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                ),
            });
        }
        let mut source_order = Vec::with_capacity(mappings.len());
        let mut per_segment = CoarseMap::with_capacity(mappings.len());

        for (ulid, map) in mappings {
            if per_segment.contains_key(&ulid) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("duplicate source segment {ulid} in DocIdRemap"),
                });
            }
            for (old_doc, &new_doc) in map.iter().enumerate() {
                if new_doc != DELETED_DOC_ID && new_doc >= output_doc_count {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "DocIdRemap entry ({ulid}, {old_doc}) -> {new_doc} exceeds output_doc_count {output_doc_count}"
                        ),
                    });
                }
            }
            source_order.push(ulid);
            per_segment.insert(ulid, map);
        }

        Ok(Self {
            output_segment,
            output_doc_count,
            source_order,
            per_segment,
        })
    }

    /// Returns the merged output segment's [`SegmentUlid`].
    #[must_use]
    #[inline]
    pub const fn output_segment(&self) -> SegmentUlid {
        self.output_segment
    }

    /// Returns the merged output segment's document count (`0` when all documents were deleted).
    #[must_use]
    #[inline]
    pub const fn output_doc_count(&self) -> u32 {
        self.output_doc_count
    }

    /// Returns the source segment ULIDs in compaction input order.
    #[must_use]
    #[inline]
    pub fn source_segments(&self) -> &[SegmentUlid] {
        &self.source_order
    }

    /// Returns the raw mapping slice for `old_seg`, if present.
    #[must_use]
    #[inline]
    pub fn segment_mapping(&self, old_seg: SegmentUlid) -> Option<&[u32]> {
        self.per_segment.get(&old_seg).map(Vec::as_slice)
    }

    /// Translates `(old_seg, old_doc_id)` to the merged `new_doc_id` in O(1) time.
    ///
    /// Returns `Some(DELETED_DOC_ID)` if the document was already deleted during compaction,
    /// `Some(new_doc_id)` if live in the compacted segment, or `None` if `old_seg` or `old_doc_id`
    /// is outside this remap.
    #[must_use]
    #[inline]
    pub fn map(&self, old_seg: SegmentUlid, old_doc_id: u32) -> Option<u32> {
        self.per_segment
            .get(&old_seg)
            .and_then(|v| v.get(old_doc_id as usize).copied())
    }
}

/// Summary produced when draining queued deletes onto a merged segment's [`LiveDocs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrainApplyReport {
    /// Merge identifier whose queue was drained.
    pub merge_id: u64,
    /// Total queued `(old_seg_ulid, old_doc_id)` events drained.
    pub drained_events: usize,
    /// Events that cleared a previously live document bit in `merged_live_docs`.
    pub newly_deleted: usize,
    /// Events targeting a merged `doc_id` that was already deleted in `merged_live_docs`.
    pub already_deleted_in_merge: usize,
    /// Events targeting a document already dropped (`DELETED_DOC_ID`) during compaction.
    pub already_dropped_during_compaction: usize,
}

/// Cumulative telemetry snapshot for [`MergeDeleteQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MergeDeleteQueueStats {
    /// Number of currently registered active merges.
    pub active_merges: usize,
    /// Total number of source segments currently locked against double-merge.
    pub merging_segments: usize,
    /// Cumulative `(old_seg_ulid, old_doc_id)` deletes recorded into active merge queues.
    pub total_recorded_deletes: u64,
    /// Cumulative queued deletes applied via [`DocIdRemap`] onto merged [`LiveDocs`].
    pub total_applied_deletes: u64,
    /// Cumulative merges finalized via [`MergeDeleteQueue::drain_and_apply`].
    pub total_committed_merges: u64,
    /// Cumulative merges rolled back via [`MergeDeleteQueue::abort_merge`].
    pub total_aborted_merges: u64,
}

struct ActiveMergeEntry {
    source_segments: Vec<SegmentUlid>,
    pending_deletes: Vec<(SegmentUlid, u32)>,
}

struct QueueState {
    next_merge_id: u64,
    active_merges: CoarseMap<MergeId, ActiveMergeEntry>,
    segment_to_merge: CoarseMap<SegmentUlid, MergeId>,
    total_recorded_deletes: u64,
    total_applied_deletes: u64,
    total_committed_merges: u64,
    total_aborted_merges: u64,
}

impl Default for QueueState {
    fn default() -> Self {
        Self {
            next_merge_id: 1,
            active_merges: CoarseMap::new(),
            segment_to_merge: CoarseMap::new(),
            total_recorded_deletes: 0,
            total_applied_deletes: 0,
            total_committed_merges: 0,
            total_aborted_merges: 0,
        }
    }
}

/// Thread-safe queue capturing concurrent `(old_seg_ulid, old_doc_id)` deletes targeting segments
/// undergoing active background merges.
pub struct MergeDeleteQueue {
    state: Mutex<QueueState>,
}

impl Default for MergeDeleteQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for MergeDeleteQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MergeDeleteQueue")
            .field("stats", &self.stats())
            .finish()
    }
}

impl MergeDeleteQueue {
    /// Creates an empty [`MergeDeleteQueue`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(QueueState::default()),
        }
    }

    /// Registers a new active merge covering `source_segments`, returning its [`MergeId`].
    ///
    /// Rejects empty inputs, duplicate ULIDs inside `source_segments`, and any segment that is
    /// already participating in another active merge.
    pub fn register_merge(&self, source_segments: &[SegmentUlid]) -> QuorixResult<MergeId> {
        if source_segments.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "cannot register merge with zero source segments".to_owned(),
            });
        }
        let mut seen = BTreeSet::new();
        for &ulid in source_segments {
            if !seen.insert(ulid) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("duplicate segment {ulid} in merge source list"),
                });
            }
        }

        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for &ulid in source_segments {
            if let Some(&existing) = guard.segment_to_merge.get(&ulid) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "segment {ulid} is already participating in active merge {existing}"
                    ),
                });
            }
        }

        let merge_id = MergeId(guard.next_merge_id);
        guard.next_merge_id =
            guard
                .next_merge_id
                .checked_add(1)
                .ok_or_else(|| QuorixError::Internal {
                    reason: "MergeId counter overflowed u64".to_owned(),
                    caused_by: None,
                })?;

        for &ulid in source_segments {
            guard.segment_to_merge.insert(ulid, merge_id);
        }
        guard.active_merges.insert(
            merge_id,
            ActiveMergeEntry {
                source_segments: source_segments.to_vec(),
                pending_deletes: Vec::new(),
            },
        );
        Ok(merge_id)
    }

    /// Records a delete `(old_seg_ulid, old_doc_id)` if `old_seg_ulid` belongs to an active merge.
    ///
    /// Returns `true` when the delete was queued for an active merge, or `false` when no active
    /// merge owns `old_seg_ulid`.
    pub fn record_delete(&self, old_seg_ulid: SegmentUlid, old_doc_id: u32) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(&merge_id) = guard.segment_to_merge.get(&old_seg_ulid) else {
            return false;
        };
        if let Some(entry) = guard.active_merges.get_mut(&merge_id) {
            entry.pending_deletes.push((old_seg_ulid, old_doc_id));
            guard.total_recorded_deletes += 1;
            true
        } else {
            false
        }
    }

    /// Atomically queues deletes for an entire contiguous Block-Join range
    /// `[prev_parent + 1 ..= parent_doc]` under a single lock acquisition so no concurrent merge
    /// drain can ever observe a half-deleted block.
    ///
    /// Returns `true` if `old_seg_ulid` belongs to an active merge and `parent_doc` is a valid
    /// parent bit in `parent_bitset`.
    pub fn record_block_delete(
        &self,
        old_seg_ulid: SegmentUlid,
        parent_bitset: &ParentBitset<'_>,
        parent_doc: u32,
    ) -> bool {
        let Some(block_range) = parent_bitset.block_range(parent_doc) else {
            return false;
        };
        self.record_block_range_delete(old_seg_ulid, block_range)
    }

    /// Atomically queues deletes for every `doc_id` in `block_range` under a single mutex lock.
    pub fn record_block_range_delete(
        &self,
        old_seg_ulid: SegmentUlid,
        block_range: RangeInclusive<u32>,
    ) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(&merge_id) = guard.segment_to_merge.get(&old_seg_ulid) else {
            return false;
        };
        if let Some(entry) = guard.active_merges.get_mut(&merge_id) {
            let mut added = 0u64;
            for doc_id in block_range {
                entry.pending_deletes.push((old_seg_ulid, doc_id));
                added += 1;
            }
            guard.total_recorded_deletes += added;
            true
        } else {
            false
        }
    }

    /// Drains currently queued deletes for `merge_id` while KEEPING the merge registered, applying
    /// them directly via O(1) [`DocIdRemap`] onto `merged_live_docs` with zero `_id` re-lookup.
    pub fn drain_pending_and_apply(
        &self,
        merge_id: MergeId,
        remap: &DocIdRemap,
        merged_live_docs: &mut LiveDocs,
    ) -> QuorixResult<DrainApplyReport> {
        validate_drain_target(remap, merged_live_docs)?;

        let events = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let entry = guard.active_merges.get_mut(&merge_id).ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: format!("unknown or inactive merge {merge_id}"),
                }
            })?;
            std::mem::take(&mut entry.pending_deletes)
        };

        let report = apply_events(merge_id, &events, remap, merged_live_docs)?;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.total_applied_deletes += report.newly_deleted as u64;
        Ok(report)
    }

    /// Atomically drains all remaining queued deletes for `merge_id`, unregisters the merge and
    /// its source segments, and applies every delete via O(1) [`DocIdRemap`] onto
    /// `merged_live_docs`.
    pub fn drain_and_apply(
        &self,
        merge_id: MergeId,
        remap: &DocIdRemap,
        merged_live_docs: &mut LiveDocs,
    ) -> QuorixResult<DrainApplyReport> {
        validate_drain_target(remap, merged_live_docs)?;

        let events = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let entry = guard.active_merges.remove(&merge_id).ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: format!("unknown or inactive merge {merge_id}"),
                }
            })?;
            for &ulid in &entry.source_segments {
                guard.segment_to_merge.remove(&ulid);
            }
            guard.total_committed_merges += 1;
            entry.pending_deletes
        };

        let report = apply_events(merge_id, &events, remap, merged_live_docs)?;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.total_applied_deletes += report.newly_deleted as u64;
        Ok(report)
    }

    /// Aborts an active merge on error or cancellation, releasing all its source segments without
    /// modifying deletes recorded on the original live segments.
    ///
    /// Returns the number of queued merge-side delete events discarded.
    pub fn abort_merge(&self, merge_id: MergeId) -> QuorixResult<usize> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let entry =
            guard
                .active_merges
                .remove(&merge_id)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("cannot abort unknown or inactive merge {merge_id}"),
                })?;
        for &ulid in &entry.source_segments {
            guard.segment_to_merge.remove(&ulid);
        }
        guard.total_aborted_merges += 1;
        Ok(entry.pending_deletes.len())
    }

    /// Returns `true` if `ulid` is currently part of an active merge.
    #[must_use]
    pub fn is_segment_merging(&self, ulid: SegmentUlid) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .segment_to_merge
            .contains_key(&ulid)
    }

    /// Returns a deterministic sorted set of all segment ULIDs currently in active merges.
    #[must_use]
    pub fn active_merge_segments(&self) -> BTreeSet<SegmentUlid> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .segment_to_merge
            .keys()
            .copied()
            .collect()
    }

    /// Returns the number of currently active merges.
    #[must_use]
    pub fn active_merge_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active_merges
            .len()
    }

    /// Returns the number of queued delete events currently awaiting drain for `merge_id`.
    #[must_use]
    pub fn pending_delete_count(&self, merge_id: MergeId) -> Option<usize> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active_merges
            .get(&merge_id)
            .map(|entry| entry.pending_deletes.len())
    }

    /// Returns a point-in-time telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> MergeDeleteQueueStats {
        let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        MergeDeleteQueueStats {
            active_merges: guard.active_merges.len(),
            merging_segments: guard.segment_to_merge.len(),
            total_recorded_deletes: guard.total_recorded_deletes,
            total_applied_deletes: guard.total_applied_deletes,
            total_committed_merges: guard.total_committed_merges,
            total_aborted_merges: guard.total_aborted_merges,
        }
    }
}

fn validate_drain_target(remap: &DocIdRemap, merged_live_docs: &LiveDocs) -> QuorixResult<()> {
    if merged_live_docs.segment_ulid() != remap.output_segment() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "merged LiveDocs segment {} does not match remap output {}",
                merged_live_docs.segment_ulid(),
                remap.output_segment()
            ),
        });
    }
    if merged_live_docs.doc_count() != remap.output_doc_count() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "merged LiveDocs doc_count ({}) does not match remap output_doc_count ({})",
                merged_live_docs.doc_count(),
                remap.output_doc_count()
            ),
        });
    }
    Ok(())
}

fn apply_events(
    merge_id: MergeId,
    events: &[(SegmentUlid, u32)],
    remap: &DocIdRemap,
    merged_live_docs: &mut LiveDocs,
) -> QuorixResult<DrainApplyReport> {
    let mut report = DrainApplyReport {
        merge_id: merge_id.as_u64(),
        drained_events: events.len(),
        ..DrainApplyReport::default()
    };

    for &(old_seg, old_doc_id) in events {
        let Some(new_doc_id) = remap.map(old_seg, old_doc_id) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "queued delete ({old_seg}, {old_doc_id}) missing from DocIdRemap for {merge_id}"
                ),
            });
        };
        if new_doc_id == DELETED_DOC_ID {
            report.already_dropped_during_compaction += 1;
            continue;
        }
        if merged_live_docs.delete(new_doc_id)? {
            report.newly_deleted += 1;
        } else {
            report.already_deleted_in_merge += 1;
        }
    }

    Ok(report)
}
