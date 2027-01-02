//! A [`SegmentReader`] that adds in-memory columns to another one: every other accessor reads
//! the wrapped segment. Aggregations read script results and `missing` replacements through it
//! like they read a stored field.

use std::sync::Arc;

use bytes::Bytes;
use quorix_common::{
    BoxFuture, EffectiveLiveDocs, FieldId, InternalSystemPrivilege, QuorixResult, SecurityContext,
    SegmentUlid,
};

use super::memory_column::MemoryColumn;
use super::scoped::{
    ScopedBkdNdReader, ScopedBkdReader, ScopedDocValues, ScopedIdIndex, ScopedPositions,
    ScopedPostings, ScopedStarTree, ScopedTermDict, ScopedVectorReader,
};
use super::segment::SegmentReader;
use crate::block_join::ScopedBlockJoin;
use crate::index_sort::{EarlyTermScanResult, IndexSortField, IndexSortSpec};
use crate::qseg::{FieldBm25Stats, FieldInfoEntry};

/// First field id handed to the columns of an overlay; the ids stay clear of stored fields.
const FIRST_OVERLAY_FIELD_ID: u32 = 0xFFFF_0000;

/// One column an [`OverlaySegment`] serves under `name`.
pub struct OverlayColumn {
    /// Field name the column answers to.
    pub name: String,
    /// Values of the column, one entry per document of the segment.
    pub column: MemoryColumn,
    /// Mapped date format reported for the column, when its values are dates.
    pub date_format: Option<String>,
}

/// A segment with extra columns on top of the stored ones.
pub struct OverlaySegment {
    inner: Arc<dyn SegmentReader>,
    columns: Vec<OverlayColumn>,
}

impl OverlaySegment {
    /// Wraps `inner`; column `i` is served as field id `FIRST_OVERLAY_FIELD_ID + i`.
    #[must_use]
    pub fn new(inner: Arc<dyn SegmentReader>, columns: Vec<OverlayColumn>) -> Self {
        Self { inner, columns }
    }

    fn overlay(&self, field_id: FieldId) -> Option<&OverlayColumn> {
        let at = field_id.as_u32().checked_sub(FIRST_OVERLAY_FIELD_ID)?;
        self.columns.get(at as usize)
    }
}

impl SegmentReader for OverlaySegment {
    fn segment_ulid(&self) -> SegmentUlid {
        self.inner.segment_ulid()
    }

    fn effective_live_docs(&self, sec: &SecurityContext) -> EffectiveLiveDocs<'_> {
        self.inner.effective_live_docs(sec)
    }

    fn doc_count_internal(&self, token: &InternalSystemPrivilege) -> u32 {
        self.inner.doc_count_internal(token)
    }

    fn id_primary_index(&self, sec: &SecurityContext) -> ScopedIdIndex<'_> {
        self.inner.id_primary_index(sec)
    }

    fn primary_id_for_doc(&self, doc_id: u32, sec: &SecurityContext) -> Option<&str> {
        self.inner.primary_id_for_doc(doc_id, sec)
    }

    fn primary_ids_for_docs(&self, doc_ids: &[u32], sec: &SecurityContext) -> Vec<Option<&str>> {
        self.inner.primary_ids_for_docs(doc_ids, sec)
    }

    fn term_dict(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedTermDict<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.term_dict(field_id, sec)
    }

    fn completion_companion(
        &self,
        parent_field: &str,
        sec: &SecurityContext,
    ) -> Option<(
        crate::term_dict::FieldTermDictReader<'_>,
        ScopedPostings<'_>,
    )> {
        self.inner.completion_companion(parent_field, sec)
    }

    fn postings(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedPostings<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.postings(field_id, sec)
    }

    fn positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedPositions<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.positions_offsets(field_id, sec)
    }

    fn try_positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<ScopedPositions<'_>>> {
        if self.overlay(field_id).is_some() {
            return Ok(None);
        }
        self.inner.try_positions_offsets(field_id, sec)
    }

    fn doc_values(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        match self.overlay(field_id) {
            Some(col) => col
                .column
                .view(self.inner.effective_live_docs(sec), sec.has_dls()),
            None => self.inner.doc_values(field_id, sec),
        }
    }

    fn date_format(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        match self.overlay(field_id) {
            Some(col) => col.date_format.clone(),
            None => self.inner.date_format(field_id, sec),
        }
    }

    fn keyword_normalizer(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.keyword_normalizer(field_id, sec)
    }

    fn constant_keywords(&self, sec: &SecurityContext) -> Vec<(String, String)> {
        self.inner.constant_keywords(sec)
    }

    fn random_score_salt(&self) -> i32 {
        self.inner.random_score_salt()
    }

    fn index_token(&self) -> u64 {
        self.inner.index_token()
    }

    fn agg_doc_values(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedDocValues<'_>> {
        match self.overlay(field_id) {
            Some(_) => self.doc_values(field_id, sec),
            None => self.inner.agg_doc_values(field_id, sec),
        }
    }

    fn bkd_tree(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdReader<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.bkd_tree(field_id, sec)
    }

    fn bkd_nd(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdNdReader<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.bkd_nd(field_id, sec)
    }

    fn vector_index(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.vector_index(field_id, sec)
    }

    fn star_tree(&self, name: &str, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        self.inner.star_tree(name, sec)
    }

    fn star_tree_default(&self, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        self.inner.star_tree_default(sec)
    }

    fn norms(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&[u8]> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.norms(field_id, sec)
    }

    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        self.inner.fetch_stored_sources(doc_ids, sec)
    }

    fn field_info(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&FieldInfoEntry> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.field_info(field_id, sec)
    }

    fn field_id_by_name(&self, field_name: &str, sec: &SecurityContext) -> Option<FieldId> {
        if let Some(at) = self.columns.iter().position(|c| c.name == field_name) {
            let at = u32::try_from(at).ok()?;
            return Some(FieldId::new(FIRST_OVERLAY_FIELD_ID + at));
        }
        self.inner.field_id_by_name(field_name, sec)
    }

    fn scaling_factor(&self, field_id: FieldId, sec: &SecurityContext) -> Option<f64> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.scaling_factor(field_id, sec)
    }

    fn field_bm25_stats(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<&FieldBm25Stats> {
        if self.overlay(field_id).is_some() {
            return None;
        }
        self.inner.field_bm25_stats(field_id, sec)
    }

    fn block_join(&self, sec: &SecurityContext) -> Option<ScopedBlockJoin<'_>> {
        self.inner.block_join(sec)
    }

    fn scoped_field_names(&self, sec: &SecurityContext) -> Vec<String> {
        self.inner.scoped_field_names(sec)
    }

    fn index_sort_spec(&self, sec: &SecurityContext) -> Option<IndexSortSpec> {
        self.inner.index_sort_spec(sec)
    }

    fn scan_sorted_top_k(
        &self,
        query_sort: &[IndexSortField],
        from: usize,
        size: usize,
        sec: &SecurityContext,
    ) -> Option<EarlyTermScanResult> {
        self.inner.scan_sorted_top_k(query_sort, from, size, sec)
    }
}
