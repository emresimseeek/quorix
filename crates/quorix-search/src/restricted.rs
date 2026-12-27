//! Segments that show a user only what the roles allow.

use std::sync::Arc;

use bytes::Bytes;
use quorix_common::{
    BoxFuture, EffectiveLiveDocs, FieldId, FixedBitset, InternalSystemPrivilege, METADATA_FIELDS,
    QuorixResult, SecurityContext, SegmentUlid,
};
use quorix_index::block_join::ScopedBlockJoin;
use quorix_index::index_sort::{EarlyTermScanResult, IndexSortField, IndexSortSpec};
use quorix_index::qseg::{FieldBm25Stats, FieldInfoEntry};
use quorix_index::{
    DlsBitsetProvider, QsegSegmentReader, ScopedBkdNdReader, ScopedBkdReader, ScopedDocValues,
    ScopedIdIndex, ScopedPositions, ScopedPostings, ScopedStarTree, ScopedTermDict,
    ScopedVectorReader, SegmentReader,
};

use crate::coordinator::fetch_sec_for_projection;
use crate::derived::project_source_for_script;
use crate::source_filter::doc_value_mask;

/// The documents of one segment that a document rule allows.
struct AllowedDocs(Arc<FixedBitset>);

impl DlsBitsetProvider for AllowedDocs {
    fn dls_bitset(&self, _: SegmentUlid, _: &SecurityContext) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

/// A segment bound to the document, field and masking rules of its index.
///
/// The rules replace the context that a caller passes. A search over several indices can therefore
/// use one context although every index has rules of its own. The stored source comes back without
/// the hidden fields and with masked values. Masked fields have no terms, points, vectors or doc
/// values, so queries, sorting, aggregations and scripts cannot reveal them.
pub struct RestrictedSegment {
    segment: QsegSegmentReader,
    rules: Arc<SecurityContext>,
    /// `rules` without the field rules, which are applied after the source is read.
    fetch: SecurityContext,
}

impl RestrictedSegment {
    /// Binds `segment` to `rules`. `allowed` holds the documents that match the document rule; when
    /// it is missing although there is such a rule, the segment shows no document.
    #[must_use]
    pub fn new(
        segment: &QsegSegmentReader,
        rules: Arc<SecurityContext>,
        allowed: Option<Arc<FixedBitset>>,
    ) -> Self {
        let provider =
            allowed.map(|docs| Arc::new(AllowedDocs(docs)) as Arc<dyn DlsBitsetProvider>);
        Self {
            segment: segment.with_dls_provider(provider),
            fetch: fetch_sec_for_projection(&rules),
            rules,
        }
    }

    fn is_masked(&self, field_id: FieldId) -> bool {
        self.rules.has_masking()
            && self
                .segment
                .field_info(field_id, &self.rules)
                .is_none_or(|info| self.is_masked_name(&info.name))
    }

    /// A keyword column of a masked field shows the masked values; other columns stay hidden.
    fn masked_keywords<'a>(
        &self,
        field_id: FieldId,
        values: Option<ScopedDocValues<'a>>,
    ) -> Option<ScopedDocValues<'a>> {
        let values = values.filter(ScopedDocValues::is_sorted_keyword)?;
        let name = &self.segment.field_info(field_id, &self.rules)?.name;
        let rule = self.rules.masking_rule_for(name)?;
        Some(values.with_value_mask(doc_value_mask(&rule.algorithm)?))
    }

    fn is_masked_name(&self, field: &str) -> bool {
        !METADATA_FIELDS.contains(&field) && self.rules.masking_rule_for(field).is_some()
    }
}

// Every method of the trait is forwarded, also the ones with a default.
impl SegmentReader for RestrictedSegment {
    fn segment_ulid(&self) -> SegmentUlid {
        self.segment.segment_ulid()
    }

    fn effective_live_docs(&self, _: &SecurityContext) -> EffectiveLiveDocs<'_> {
        self.segment.effective_live_docs(&self.rules)
    }

    fn doc_count_internal(&self, privilege: &InternalSystemPrivilege) -> u32 {
        self.segment.doc_count_internal(privilege)
    }

    fn id_primary_index(&self, _: &SecurityContext) -> ScopedIdIndex<'_> {
        self.segment.id_primary_index(&self.rules)
    }

    fn primary_id_for_doc(&self, doc_id: u32, _: &SecurityContext) -> Option<&str> {
        self.segment.primary_id_for_doc(doc_id, &self.rules)
    }

    fn term_dict(&self, field_id: FieldId, _: &SecurityContext) -> Option<ScopedTermDict<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.term_dict(field_id, &self.rules)
    }

    fn postings(&self, field_id: FieldId, _: &SecurityContext) -> Option<ScopedPostings<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.postings(field_id, &self.rules)
    }

    fn positions_offsets(
        &self,
        field_id: FieldId,
        _: &SecurityContext,
    ) -> Option<ScopedPositions<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.positions_offsets(field_id, &self.rules)
    }

    fn try_positions_offsets(
        &self,
        field_id: FieldId,
        _: &SecurityContext,
    ) -> QuorixResult<Option<ScopedPositions<'_>>> {
        if self.is_masked(field_id) {
            return Ok(None);
        }
        self.segment.try_positions_offsets(field_id, &self.rules)
    }

    fn doc_values(&self, field_id: FieldId, _: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        let values = self.segment.doc_values(field_id, &self.rules);
        if self.is_masked(field_id) {
            return self.masked_keywords(field_id, values);
        }
        values
    }

    fn date_format(&self, field_id: FieldId, _: &SecurityContext) -> Option<String> {
        self.segment.date_format(field_id, &self.rules)
    }

    fn keyword_normalizer(&self, field_id: FieldId, _: &SecurityContext) -> Option<String> {
        self.segment.keyword_normalizer(field_id, &self.rules)
    }

    fn constant_keywords(&self, _: &SecurityContext) -> Vec<(String, String)> {
        let mut fields = self.segment.constant_keywords(&self.rules);
        fields.retain(|(name, _)| !self.is_masked_name(name));
        fields
    }

    fn random_score_salt(&self) -> i32 {
        self.segment.random_score_salt()
    }

    fn index_token(&self) -> u64 {
        self.segment.index_token()
    }

    fn agg_doc_values(
        &self,
        field_id: FieldId,
        _: &SecurityContext,
    ) -> Option<ScopedDocValues<'_>> {
        let values = self.segment.agg_doc_values(field_id, &self.rules);
        if self.is_masked(field_id) {
            return self.masked_keywords(field_id, values);
        }
        values
    }

    fn bkd_tree(&self, field_id: FieldId, _: &SecurityContext) -> Option<ScopedBkdReader<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.bkd_tree(field_id, &self.rules)
    }

    fn bkd_nd(&self, field_id: FieldId, _: &SecurityContext) -> Option<ScopedBkdNdReader<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.bkd_nd(field_id, &self.rules)
    }

    fn vector_index(
        &self,
        field_id: FieldId,
        _: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.vector_index(field_id, &self.rules)
    }

    fn star_tree(&self, name: &str, _: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        if self.rules.has_masking() {
            return None;
        }
        self.segment.star_tree(name, &self.rules)
    }

    fn star_tree_default(&self, _: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        if self.rules.has_masking() {
            return None;
        }
        self.segment.star_tree_default(&self.rules)
    }

    fn norms(&self, field_id: FieldId, _: &SecurityContext) -> Option<&[u8]> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.norms(field_id, &self.rules)
    }

    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        _: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            let sources = self
                .segment
                .fetch_stored_sources(doc_ids, &self.fetch)
                .await?;
            if !self.rules.has_fls() && !self.rules.has_masking() {
                return Ok(sources);
            }
            sources
                .into_iter()
                .map(|source| {
                    source
                        .map(|raw| project_source_for_script(&raw, &self.rules).map(Bytes::from))
                        .transpose()
                })
                .collect()
        })
    }

    fn field_info(&self, field_id: FieldId, _: &SecurityContext) -> Option<&FieldInfoEntry> {
        self.segment.field_info(field_id, &self.rules)
    }

    fn field_id_by_name(&self, field_name: &str, _: &SecurityContext) -> Option<FieldId> {
        self.segment.field_id_by_name(field_name, &self.rules)
    }

    fn scaling_factor(&self, field_id: FieldId, _: &SecurityContext) -> Option<f64> {
        self.segment.scaling_factor(field_id, &self.rules)
    }

    fn field_bm25_stats(&self, field_id: FieldId, _: &SecurityContext) -> Option<&FieldBm25Stats> {
        if self.is_masked(field_id) {
            return None;
        }
        self.segment.field_bm25_stats(field_id, &self.rules)
    }

    fn block_join(&self, _: &SecurityContext) -> Option<ScopedBlockJoin<'_>> {
        self.segment.block_join(&self.rules)
    }

    fn scoped_field_names(&self, _: &SecurityContext) -> Vec<String> {
        self.segment.scoped_field_names(&self.rules)
    }

    fn index_sort_spec(&self, _: &SecurityContext) -> Option<IndexSortSpec> {
        if self.rules.has_masking() {
            return None;
        }
        self.segment.index_sort_spec(&self.rules)
    }

    fn scan_sorted_top_k(
        &self,
        query_sort: &[IndexSortField],
        from: usize,
        size: usize,
        _: &SecurityContext,
    ) -> Option<EarlyTermScanResult> {
        if self.rules.has_masking() {
            return None;
        }
        self.segment
            .scan_sorted_top_k(query_sort, from, size, &self.rules)
    }
}
