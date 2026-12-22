//! Vector segment merge helper with delete reclamation, centroid drift tracking,
//! automatic RaBitQ requantization, bounded build concurrency, and Section 6 rewrite
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use quorix_common::{EffectiveLiveDocs, QuorixError, QuorixResult};
use quorix_vector::{
    CentroidDriftDecision, HnswBuildLimiter, HnswConfig, HnswIndex, ScoreTransform,
    requantize_merged_vectors,
};

use crate::vectors::{VectorSectionError, VectorSectionWriter};

/// Input source segment contributing vector entries to a merge.
pub struct VectorMergeSource<'a> {
    /// Segment-local document IDs aligned with `raw_fp32` rows.
    pub doc_ids: &'a [u32],
    /// Flat row-major FP32 vectors (`len == doc_ids.len() * dim`).
    pub raw_fp32: &'a [f32],
    /// Effective live-doc mask (`live_docs & dls_bitset`) enforcing delete/DLS exclusion.
    pub live_docs: &'a EffectiveLiveDocs<'a>,
    /// Optional base doc ID offset applied to surviving documents in the merged output.
    pub merged_doc_id_offset: u32,
}

/// Configuration for merging HNSW vector segments with drift-checked RaBitQ requantization.
pub struct VectorMergeRequest<'a> {
    /// Target vector field name.
    pub field_name: &'a str,
    /// Vector dimension.
    pub dim: usize,
    /// Base HNSW build configuration (its `seed` is reused unless drift triggers requantization).
    pub config: HnswConfig,
    /// Shard-level reference centroid (`len == dim`).
    pub reference_centroid: &'a [f32],
    /// Optional centroid drift threshold (defaults to `quorix_vector::DEFAULT_CENTROID_DRIFT_THRESHOLD`).
    pub drift_threshold: Option<f32>,
    /// Optional OpenSearch 3.10.1 [`ScoreTransform`] metadata preserved into Section 6.
    pub score_transform: Option<ScoreTransform>,
}

/// Result of merging vector segments and evaluating centroid drift.
#[derive(Debug)]
pub struct VectorMergeOutput {
    /// Target vector field name.
    pub field_name: String,
    /// Surviving document IDs in the merged segment (aligned with `index` node IDs).
    pub doc_ids: Vec<u32>,
    /// Surviving flat row-major FP32 vectors (`len == doc_ids.len() * dim`).
    pub live_fp32: Vec<f32>,
    /// Newly built immutable HNSW index containing only live vectors.
    pub index: HnswIndex,
    /// Active rotation centroid used by `index`.
    pub centroid: Vec<f32>,
    /// Active Block-FHT rotation seed used by `index`.
    pub fht_seed: u64,
    /// Drift evaluation decision.
    pub drift_decision: CentroidDriftDecision,
    /// `true` if drift triggered full RaBitQ requantization with fresh `(centroid, fht_seed)`.
    pub requantized: bool,
    /// Preserved OpenSearch 3.10.1 [`ScoreTransform`] metadata, if present.
    pub score_transform: Option<ScoreTransform>,
    /// Total deleted/filtered-out vector nodes reclaimed across all sources.
    pub reclaimed_vectors: usize,
}

impl VectorMergeOutput {
    /// Appends the merged `InMemoryHnsw` field (preserving `ScoreTransform` and optional cold
    /// 4KB-aligned FP32 tail) into `writer` so a fresh checksummed Section 6 can be emitted.
    pub fn write_to_section(
        &self,
        writer: &mut VectorSectionWriter,
        store_cold_fp32: bool,
    ) -> Result<(), VectorSectionError> {
        let raw_fp32 = store_cold_fp32.then_some(self.live_fp32.as_slice());
        match self.score_transform {
            Some(transform) => writer.add_hnsw_field_with_transform(
                self.field_name.clone(),
                self.doc_ids.clone(),
                self.index.clone(),
                raw_fp32,
                transform,
            ),
            None => writer.add_hnsw_field(
                self.field_name.clone(),
                self.doc_ids.clone(),
                self.index.clone(),
                raw_fp32,
            ),
        }
    }
}

/// Filters deleted/DLS-excluded vectors across `sources`, evaluates centroid drift against
/// `request.reference_centroid`, acquires a bounded build permit from `limiter`, and rebuilds
/// the merged HNSW index (triggering full RaBitQ requantization with fresh `(centroid, fht_seed)`
/// when `drift_ratio > threshold`).
pub fn merge_hnsw_vector_segments(
    sources: &[VectorMergeSource<'_>],
    request: &VectorMergeRequest<'_>,
    limiter: &HnswBuildLimiter,
) -> QuorixResult<VectorMergeOutput> {
    if request.dim == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "vector merge dimension must be > 0".to_owned(),
        });
    }
    if request.reference_centroid.len() != request.dim {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "reference centroid length mismatch: expected {}, got {}",
                request.dim,
                request.reference_centroid.len()
            ),
        });
    }

    let mut live_doc_ids = Vec::new();
    let mut live_fp32 = Vec::new();
    let mut reclaimed_vectors = 0usize;

    for src in sources {
        let expected_len = src.doc_ids.len().checked_mul(request.dim).ok_or_else(|| {
            QuorixError::IllegalArgument {
                reason: "source vector buffer length overflow".to_owned(),
            }
        })?;
        if src.raw_fp32.len() != expected_len {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "source raw_fp32 length mismatch: expected {expected_len}, got {}",
                    src.raw_fp32.len()
                ),
            });
        }
        for (vec_idx, &doc_id) in src.doc_ids.iter().enumerate() {
            if src.live_docs.is_live(doc_id) {
                let merged_doc_id =
                    doc_id
                        .checked_add(src.merged_doc_id_offset)
                        .ok_or_else(|| QuorixError::IllegalArgument {
                            reason: format!(
                                "merged doc_id overflow: doc_id={doc_id}, offset={}",
                                src.merged_doc_id_offset
                            ),
                        })?;
                live_doc_ids.push(merged_doc_id);
                let start = vec_idx * request.dim;
                live_fp32.extend_from_slice(&src.raw_fp32[start..start + request.dim]);
            } else {
                reclaimed_vectors = reclaimed_vectors.saturating_add(1);
            }
        }
    }

    let rebuild = requantize_merged_vectors(
        &live_fp32,
        request.dim,
        request.reference_centroid,
        request.config,
        request.drift_threshold,
        limiter,
    )
    .map_err(|err| QuorixError::IllegalArgument {
        reason: err.to_string(),
    })?;

    Ok(VectorMergeOutput {
        field_name: request.field_name.to_owned(),
        doc_ids: live_doc_ids,
        live_fp32,
        index: rebuild.index,
        centroid: rebuild.centroid,
        fht_seed: rebuild.fht_seed,
        drift_decision: rebuild.decision,
        requantized: rebuild.requantized,
        score_transform: request.score_transform,
        reclaimed_vectors,
    })
}
