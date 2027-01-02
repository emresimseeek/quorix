//! Segments that show a user only what the roles allow.

use std::sync::Arc;

use bytes::Bytes;
use quorix_common::{
    BoxFuture, CircuitBreakerRegistry, EffectiveLiveDocs, FieldId, FixedBitset,
    InternalSystemPrivilege, METADATA_FIELDS, QuorixError, QuorixResult, SecurityContext,
    SegmentUlid,
};
use quorix_index::block_join::ScopedBlockJoin;
use quorix_index::index_sort::{EarlyTermScanResult, IndexSortField, IndexSortSpec};
use quorix_index::qseg::{FieldBm25Stats, FieldInfoEntry};
use quorix_index::{
    DlsBitsetProvider, MaskedDictCache, QsegSegmentReader, ScopedBkdNdReader, ScopedBkdReader,
    ScopedDocValues, ScopedIdIndex, ScopedPositions, ScopedPostings, ScopedStarTree,
    ScopedTermDict, ScopedVectorReader, SegmentReader,
};

use crate::coordinator::{fetch_sec_for_projection, unwrap_from_path, wrap_in_path};
use crate::request::SourceFilter;
use crate::source_filter::{SourceProjector, doc_value_mask};

/// The documents of one segment that a document rule allows.
struct AllowedDocs(Arc<FixedBitset>);

impl DlsBitsetProvider for AllowedDocs {
    fn dls_bitset(&self, _: SegmentUlid, _: &SecurityContext) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

/// Synthetic field ID range for masked keyword aliases (below `DerivedOverlaySegment`'s
/// `1 << 30` range so overlay routing forwards them to this segment).
const MASKED_ALIAS_FIELD_ID_BASE: u32 = 1 << 29;

struct MaskedAlias {
    name: String,
    target_fid: FieldId,
    mask: quorix_index::ValueMask,
    mask_key: String,
    /// Copy of the target's `FieldInfoEntry` with `name` set to the alias name so callers such as
    /// `typed_lower` never rewrite the masked alias query back to the unmasked target field.
    info: FieldInfoEntry,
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
    /// Mapped nested paths used only for legacy segments without `_quorix_nested_path`.
    fallback_nested_paths: Arc<[Vec<String>]>,
    /// Masked keyword aliases assigned synthetic IDs starting at `MASKED_ALIAS_FIELD_ID_BASE`.
    masked_aliases: Vec<MaskedAlias>,
    /// Aliases whose target is hidden or whose masking rules differ from their target.
    hidden_aliases: Vec<String>,
    /// Per-request cache for masked ordinal dictionaries built under active DLS.
    request_masked_dicts: Arc<MaskedDictCache>,
    /// Optional circuit breaker registry charged before building masked ordinal dictionaries.
    breakers: Option<CircuitBreakerRegistry>,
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
        let segment = segment.with_dls_provider(provider);
        let fetch = fetch_sec_for_projection(&rules);
        let mut masked_aliases = Vec::new();
        let mut hidden_aliases = Vec::new();
        if rules.has_fls() || rules.has_masking() {
            for name in segment.field_alias_names() {
                if !segment.is_field_alias(&name) || METADATA_FIELDS.contains(&name.as_str()) {
                    continue;
                }
                let Some(target_fid) = segment.field_id_by_name(&name, &rules) else {
                    hidden_aliases.push(name);
                    continue;
                };
                let Some(target_info) = segment.field_info(target_fid, &rules) else {
                    hidden_aliases.push(name);
                    continue;
                };
                if !rules.is_field_allowed(&target_info.name)
                    || (target_info.field_type == "flat_object"
                        && (rules.fls_may_hide_descendant(&target_info.name)
                            || rules.may_mask_descendant(&target_info.name)))
                {
                    hidden_aliases.push(name);
                    continue;
                }
                let alias_rule = rules.masking_rule_for(&name);
                let target_rule = rules.masking_rule_for(&target_info.name);
                // When an alias and its target carry different rules, the alias behaves as hidden.
                if alias_rule != target_rule {
                    hidden_aliases.push(name);
                    continue;
                }
                let Some(rule) = alias_rule else {
                    continue;
                };
                let Some(mask) = doc_value_mask(&rule.algorithm) else {
                    continue;
                };
                if segment
                    .doc_values(target_fid, &rules)
                    .is_some_and(|dv| dv.is_sorted_keyword())
                {
                    let mut info = target_info.clone();
                    info.field_id = MASKED_ALIAS_FIELD_ID_BASE + masked_aliases.len() as u32;
                    info.name.clone_from(&name);
                    masked_aliases.push(MaskedAlias {
                        name,
                        target_fid,
                        mask,
                        mask_key: rule.algorithm.cache_key(),
                        info,
                    });
                }
            }
        }
        Self {
            segment,
            fetch,
            rules,
            fallback_nested_paths: Arc::from([]),
            masked_aliases,
            hidden_aliases,
            request_masked_dicts: Arc::new(MaskedDictCache::new()),
            breakers: None,
        }
    }

    /// Attaches a [`CircuitBreakerRegistry`] so masked ordinal dictionaries are accounted against
    /// `BreakerKind::Fielddata` before allocation.
    #[must_use]
    pub fn with_breakers(mut self, breakers: Option<CircuitBreakerRegistry>) -> Self {
        self.breakers = breakers;
        self
    }

    fn masked_alias(&self, field_id: FieldId) -> Option<&MaskedAlias> {
        let raw = field_id.as_u32();
        if raw < MASKED_ALIAS_FIELD_ID_BASE {
            return None;
        }
        self.masked_aliases
            .get((raw - MASKED_ALIAS_FIELD_ID_BASE) as usize)
    }

    fn masked_alias_id(&self, field_name: &str) -> Option<FieldId> {
        self.masked_aliases
            .iter()
            .position(|a| a.name == field_name)
            .map(|i| FieldId::new(MASKED_ALIAS_FIELD_ID_BASE + i as u32))
    }

    /// Sets the index's mapped nested paths as a fallback when a nested child document belongs to
    /// a segment written without `_quorix_nested_path`.
    #[must_use]
    pub fn with_fallback_nested_paths(mut self, paths: Arc<[Vec<String>]>) -> Self {
        self.fallback_nested_paths = paths;
        self
    }

    fn is_hidden_flat_object_entry(&self, info: &FieldInfoEntry) -> bool {
        info.field_type == "flat_object"
            && (self.rules.fls_may_hide_descendant(&info.name)
                || self.rules.may_mask_descendant(&info.name))
    }

    fn is_masked(&self, field_id: FieldId) -> bool {
        if self.masked_alias(field_id).is_some() {
            return true;
        }
        self.rules.has_masking()
            && self
                .segment
                .field_info(field_id, &self.rules)
                .is_none_or(|info| {
                    self.is_hidden_flat_object_entry(info) || self.is_masked_name(&info.name)
                })
    }

    /// A keyword column of a masked field shows the masked values; other columns stay hidden.
    fn masked_keywords<'a>(
        &'a self,
        field_id: FieldId,
        values: Option<ScopedDocValues<'a>>,
    ) -> Option<ScopedDocValues<'a>> {
        if let Some(alias) = self.masked_alias(field_id) {
            return self
                .segment
                .doc_values(alias.target_fid, &self.rules)
                .filter(ScopedDocValues::is_sorted_keyword)
                .map(|dv| {
                    dv.with_value_mask_cached(
                        Arc::clone(&alias.mask),
                        alias.mask_key.clone(),
                        self.segment.masked_dict_cache(),
                        Arc::clone(&self.request_masked_dicts),
                        self.breakers.clone(),
                    )
                });
        }
        let info = self.segment.field_info(field_id, &self.rules)?;
        if self.is_hidden_flat_object_entry(info) {
            return None;
        }
        let values = values.filter(ScopedDocValues::is_sorted_keyword)?;
        let rule = self.rules.masking_rule_for(&info.name)?;
        Some(values.with_value_mask_cached(
            doc_value_mask(&rule.algorithm)?,
            rule.algorithm.cache_key(),
            self.segment.masked_dict_cache(),
            Arc::clone(&self.request_masked_dicts),
            self.breakers.clone(),
        ))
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

    fn allows_shared_caches(&self) -> bool {
        false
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

    fn completion_companion(
        &self,
        parent_field: &str,
        _: &SecurityContext,
    ) -> Option<(quorix_index::FieldTermDictReader<'_>, ScopedPostings<'_>)> {
        if self.is_masked_name(parent_field) || !self.rules.can_access_field_unmasked(parent_field)
        {
            return None;
        }
        self.segment.completion_companion(parent_field, &self.rules)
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
        if self.masked_alias(field_id).is_some() {
            return self.masked_keywords(field_id, None);
        }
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
        fields.retain_mut(|(name, value)| {
            if METADATA_FIELDS.contains(&name.as_str()) {
                return true;
            }
            match self.rules.masking_rule_for(name) {
                None => true,
                Some(rule) => match doc_value_mask(&rule.algorithm) {
                    Some(mask) => {
                        *value = String::from_utf8_lossy(&mask(value.as_bytes())).into_owned();
                        true
                    }
                    None => false,
                },
            }
        });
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
        if let Some(alias) = self.masked_alias(field_id) {
            return self
                .segment
                .agg_doc_values(alias.target_fid, &self.rules)
                .filter(ScopedDocValues::is_sorted_keyword)
                .map(|dv| {
                    dv.with_value_mask_cached(
                        Arc::clone(&alias.mask),
                        alias.mask_key.clone(),
                        self.segment.masked_dict_cache(),
                        Arc::clone(&self.request_masked_dicts),
                        self.breakers.clone(),
                    )
                });
        }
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
            let block_join = self.segment.block_join(&self.fetch);
            let root_parents = block_join.as_ref().and_then(|bj| bj.parent_bitset(0));
            let path_dv = root_parents.as_ref().and_then(|_| {
                let fid = self
                    .segment
                    .field_id_by_name(quorix_query::NESTED_PATH_FIELD, &self.fetch)?;
                self.segment.doc_values(fid, &self.fetch)
            });
            let projector = SourceProjector::compile(&SourceFilter::All, &self.rules)?;
            doc_ids
                .iter()
                .zip(sources)
                .map(|(&doc_id, source)| {
                    let Some(raw) = source else {
                        return Ok(None);
                    };
                    let is_nested = root_parents
                        .as_ref()
                        .is_some_and(|pb| !pb.is_parent(doc_id));
                    if !is_nested {
                        return Ok(Some(
                            projector
                                .project(&raw)?
                                .unwrap_or_else(|| Bytes::from_static(b"{}")),
                        ));
                    }
                    // Apply field and masking rules with the nested document's full path in front.
                    // For legacy segments without `_quorix_nested_path`, fall back to the mapped
                    // nested paths (intersecting results when more than one exists).
                    let recorded = path_dv
                        .as_ref()
                        .and_then(|dv| dv.doc_terms(doc_id).ok())
                        .and_then(|mut terms| (!terms.is_empty()).then(|| terms.swap_remove(0)))
                        .and_then(|bytes| String::from_utf8(bytes).ok())
                        .filter(|s| !s.is_empty());
                    if let Some(path) = recorded {
                        let parts: Vec<String> = path.split('.').map(str::to_owned).collect();
                        let wrapped = wrap_in_path(&parts, &raw);
                        let projected = projector
                            .project(&wrapped)?
                            .unwrap_or_else(|| Bytes::from_static(b"{}"));
                        return Ok(Some(unwrap_from_path(&parts, projected)));
                    }
                    match self.fallback_nested_paths.as_ref() {
                        [] => Ok(Some(Bytes::from_static(b"{}"))),
                        [only] => {
                            let wrapped = wrap_in_path(only, &raw);
                            let projected = projector
                                .project(&wrapped)?
                                .unwrap_or_else(|| Bytes::from_static(b"{}"));
                            Ok(Some(unwrap_from_path(only, projected)))
                        }
                        candidates => project_nested_intersection(&projector, candidates, &raw),
                    }
                })
                .collect()
        })
    }

    fn field_info(&self, field_id: FieldId, _: &SecurityContext) -> Option<&FieldInfoEntry> {
        if let Some(alias) = self.masked_alias(field_id) {
            return Some(&alias.info);
        }
        let info = self.segment.field_info(field_id, &self.rules)?;
        (!self.is_hidden_flat_object_entry(info)).then_some(info)
    }

    fn field_id_by_name(&self, field_name: &str, _: &SecurityContext) -> Option<FieldId> {
        if self.hidden_aliases.iter().any(|h| h == field_name) {
            return None;
        }
        if let Some(id) = self.masked_alias_id(field_name) {
            return Some(id);
        }
        let fid = self.segment.field_id_by_name(field_name, &self.rules)?;
        self.field_info(fid, &self.rules)?;
        Some(fid)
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
        let mut names = self.segment.scoped_field_names(&self.rules);
        if !self.hidden_aliases.is_empty() {
            names.retain(|name| !self.hidden_aliases.contains(name));
        }
        if self.rules.has_masking() {
            names.retain(|name| {
                self.segment
                    .field_id_by_name(name, &self.rules)
                    .and_then(|fid| self.segment.field_info(fid, &self.rules))
                    .is_some_and(|info| !self.is_hidden_flat_object_entry(info))
            });
        }
        names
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

    fn fill_field_presence_window(
        &self,
        field_id: FieldId,
        base_doc: u32,
        active_mask: &[u64; quorix_common::SELECTION_MASK_WORDS],
        out_mask: &mut [u64; quorix_common::SELECTION_MASK_WORDS],
        _: &SecurityContext,
    ) -> QuorixResult<bool> {
        if !self.is_masked(field_id) {
            return Ok(false);
        }
        let info = match self.segment.field_info(field_id, &self.rules) {
            Some(info) if !self.is_hidden_flat_object_entry(info) => info,
            _ => return Ok(false),
        };
        let _ = info;
        if let Some(dv) = self.segment.doc_values(field_id, &self.rules) {
            let mark = |doc_id: u32, out: &mut [u64; quorix_common::SELECTION_MASK_WORDS]| {
                if let Some(rel) = doc_id.checked_sub(base_doc)
                    && rel < quorix_common::SELECTION_MASK_DOCS
                {
                    let idx = rel as usize;
                    out[idx >> 6] |= 1u64 << (idx & 63);
                }
            };
            match dv.raw_column_kind() {
                quorix_index::ColumnKind::NumericI64 | quorix_index::ColumnKind::DateMillis => {
                    dv.for_each_batch_1024_i64(base_doc, active_mask, |d, _| mark(d, out_mask))?;
                }
                quorix_index::ColumnKind::NumericU64 => {
                    dv.for_each_batch_1024_u64(base_doc, active_mask, |d, _| mark(d, out_mask))?;
                }
                quorix_index::ColumnKind::NumericF64 => {
                    dv.for_each_batch_1024_f64(base_doc, active_mask, |d, _| mark(d, out_mask))?;
                }
                quorix_index::ColumnKind::Boolean => {
                    dv.for_each_batch_1024_bool(base_doc, active_mask, |d, _| mark(d, out_mask))?;
                }
                quorix_index::ColumnKind::SortedKeyword => {
                    dv.for_each_batch_1024_ordinals(base_doc, active_mask, |d, _| {
                        mark(d, out_mask)
                    })?;
                }
            }
            return Ok(true);
        }
        if let Some(bkd) = self.segment.bkd_tree(field_id, &self.rules) {
            bkd.intersect_range_window_1024(
                &quorix_index::BkdRangeQuery::all(),
                base_doc,
                out_mask,
            )?;
            for (o, a) in out_mask.iter_mut().zip(active_mask) {
                *o &= *a;
            }
            return Ok(true);
        }
        if let Some(nd) = self.segment.bkd_nd(field_id, &self.rules) {
            nd.intersect_query_window_1024(
                base_doc,
                |_min_b, _max_b| quorix_index::PointRelation::CellInsideQuery,
                |_key| true,
                out_mask,
            )?;
            for (o, a) in out_mask.iter_mut().zip(active_mask) {
                *o &= *a;
            }
            return Ok(true);
        }
        if let (Some(dict), Some(postings)) = (
            self.segment.term_dict(field_id, &self.rules),
            self.segment.postings(field_id, &self.rules),
        ) {
            let mut remaining = *active_mask;
            let limit = base_doc.saturating_add(quorix_common::SELECTION_MASK_DOCS);
            let mut iter = dict.iter_all();
            while let Some((_, meta)) = iter.next_ref()? {
                if remaining.iter().all(|&w| w == 0) {
                    break;
                }
                let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
                let mut doc = cursor.advance(base_doc);
                while doc < limit {
                    let rel = (doc - base_doc) as usize;
                    let word = rel >> 6;
                    let bit = 1u64 << (rel & 63);
                    if (remaining[word] & bit) != 0 {
                        out_mask[word] |= bit;
                        remaining[word] &= !bit;
                    }
                    let Some(next) = doc.checked_add(1) else {
                        break;
                    };
                    if next >= limit {
                        break;
                    }
                    doc = cursor.advance(next);
                }
            }
            return Ok(true);
        }
        Ok(false)
    }
}

/// Projects `raw` under every candidate nested path and retains only values identical across all
/// of them, so legacy segments without `_quorix_nested_path` keep permitted fields without
/// risking exposure under an ambiguous path.
fn project_nested_intersection(
    projector: &SourceProjector<'_>,
    candidates: &[Vec<String>],
    raw: &Bytes,
) -> QuorixResult<Option<Bytes>> {
    let mut acc: Option<sonic_rs::Value> = None;
    for parts in candidates {
        let wrapped = wrap_in_path(parts, raw);
        let projected = projector
            .project(&wrapped)?
            .unwrap_or_else(|| Bytes::from_static(b"{}"));
        let unwrapped = unwrap_from_path(parts, projected);
        let Ok(value) = sonic_rs::from_slice::<sonic_rs::Value>(&unwrapped) else {
            return Ok(Some(Bytes::from_static(b"{}")));
        };
        acc = match acc {
            None => Some(value),
            Some(prev) => match intersect_json(&prev, &value) {
                Some(common) => Some(common),
                None => return Ok(Some(Bytes::from_static(b"{}"))),
            },
        };
    }
    match acc {
        Some(value) => sonic_rs::to_vec(&value)
            .map(|v| Some(Bytes::from(v)))
            .map_err(|_| QuorixError::Internal {
                reason: "failed to serialize intersected nested source".to_owned(),
                caused_by: None,
            }),
        None => Ok(Some(Bytes::from_static(b"{}"))),
    }
}

fn intersect_json(a: &sonic_rs::Value, b: &sonic_rs::Value) -> Option<sonic_rs::Value> {
    use sonic_rs::JsonContainerTrait;
    if a == b {
        return Some(a.clone());
    }
    match (a.as_object(), b.as_object()) {
        (Some(ma), Some(mb)) => {
            let mut out = sonic_rs::Object::new();
            for (k, va) in ma.iter() {
                if let Some(vb) = mb.get(&k)
                    && let Some(kept) = intersect_json(va, vb)
                {
                    out.insert(k, kept);
                }
            }
            (!out.is_empty()).then_some(sonic_rs::Value::from(out))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{FieldMaskingRule, FlsPolicy, MaskingAlgorithm};

    #[test]
    fn nested_intersection_keeps_only_identically_permitted_fields() {
        let sec = SecurityContext::unrestricted()
            .with_fls(FlsPolicy::Exclude(vec!["a.secret".into()]))
            .with_masking_rule(FieldMaskingRule::new("b.card", MaskingAlgorithm::Redact));
        let projector = SourceProjector::compile(&SourceFilter::All, &sec).expect("compile");
        let raw = Bytes::from_static(
            br#"{"who":"alice","secret":"s1","card":"4111-2222","info":{"ok":1,"x":2}}"#,
        );
        let candidates = vec![vec!["a".to_owned()], vec!["b".to_owned()]];
        let out = project_nested_intersection(&projector, &candidates, &raw)
            .expect("intersect")
            .expect("some");
        let val: sonic_rs::Value = sonic_rs::from_slice(&out).expect("json");
        let expected: sonic_rs::Value =
            sonic_rs::from_str(r#"{"who":"alice","info":{"ok":1,"x":2}}"#).expect("expected");
        assert_eq!(val, expected);
    }

    #[test]
    fn wrap_in_path_escapes_quotes_and_backslashes() {
        let parts = vec!["a\"b\\c".to_owned(), "d".to_owned()];
        let wrapped = wrap_in_path(&parts, &Bytes::from_static(br#"{"k":1}"#));
        let parsed: sonic_rs::Value = sonic_rs::from_slice(&wrapped).expect("valid json");
        use sonic_rs::JsonContainerTrait;
        assert_eq!(
            parsed
                .as_object()
                .and_then(|o| o.get(&"a\"b\\c"))
                .and_then(JsonContainerTrait::as_object)
                .and_then(|o| o.get(&"d"))
                .and_then(JsonContainerTrait::as_object)
                .and_then(|o| o.get(&"k"))
                .and_then(sonic_rs::JsonValueTrait::as_i64),
            Some(1)
        );
    }
}
