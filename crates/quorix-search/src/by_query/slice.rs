//! Slice planning and deterministic doc-id partitioning for `_reindex`, `_update_by_query`,
//! and `_delete_by_query`.

use quorix_common::{QuorixError, QuorixResult, murmurhash3_x86_32};

use crate::by_query::dto::{SliceRef, SlicesSpec};

/// Default upper bound when resolving `slices: "auto"`.
pub const DEFAULT_MAX_AUTO_SLICES: usize = 64;

/// Resolves an optional [`SlicesSpec`] into a concrete slice count bounded safely for auto mode.
pub fn resolve_slice_count(
    spec: Option<SlicesSpec>,
    source_shard_count: usize,
    max_auto_slices: usize,
) -> QuorixResult<usize> {
    let cap = max_auto_slices.max(1);
    match spec {
        None => Ok(1),
        Some(SlicesSpec::Auto) => Ok(source_shard_count.max(1).min(cap)),
        Some(SlicesSpec::Count(0)) => Err(QuorixError::IllegalArgument {
            reason: "slices must be a positive integer or \"auto\"".to_owned(),
        }),
        Some(SlicesSpec::Count(n)) => Ok(n),
    }
}

/// Builds the ordered list of [`SliceRef`] partitions for `slice_count`.
#[must_use]
pub fn plan_slices(slice_count: usize) -> Vec<SliceRef> {
    let max = slice_count.max(1);
    (0..max).map(|id| SliceRef { id, max }).collect()
}

/// Returns `true` if `doc_id` deterministically belongs to `slice`.
///
/// Uses `quorix_common::murmurhash3_x86_32` with seed `0` modulo `slice.max`.
#[must_use]
pub fn doc_in_slice(doc_id: &str, slice: SliceRef) -> bool {
    if slice.max <= 1 {
        return true;
    }
    let hash = murmurhash3_x86_32(doc_id.as_bytes(), 0);
    (hash as usize) % slice.max == slice.id
}
