//! Strictly scoped, zero-raw-handle reader views enforcing `EffectiveLiveDocs = live_docs & dls`
//! across every `.qseg` section.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::sync::{Arc, Mutex, OnceLock};

use hashbrown::HashTable;
use quorix_common::{
    BitsetView, BreakerKind, CircuitBreakerRegistry, EffectiveLiveDocs, FieldId, FixedBitset,
    MemoryReservation, ParentBitset, QuorixError, QuorixResult, SELECTION_MASK_DOCS,
    SELECTION_MASK_WORDS, SecurityContext,
};
use quorix_storage::{AlignedBufPool, RandomReadWrite};
use quorix_vector::{
    AsyncFp32Rescorer, BeamSearchHit, BinaryHammingStore, DiskAnnSegment, DistanceMetric,
    ExactSimdBackend, FastScanBackend, FilterExecutionMode, FilteredDiskAnnParams,
    FilteredDiskAnnStats, FilteredPlanStrategy, FilteredSearchParams, FilteredSearchStats,
    HnswQuantization, KnnDataType, KnnSpaceType, ParentDiversifiedHit, RadialConstraint,
    RescoreStats, ScoreTransform, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
    resolve_parent_doc, search_on_disk_filtered, validate_non_zero_f32,
};
use roaring::RoaringBitmap;

use crate::bkd::{
    BKD_KEY_BYTES_1D, BkdError, BkdFieldReader, BkdKeyKind, BkdNdFieldReader, BkdNdKeyKind,
    BkdQueryStats, BkdRangeQuery, GeoBoundingBox, IpRange, PointRelation, XyBoundingBox,
    decode_geo_point,
};
use crate::doc_values::{
    ColumnKind, DocValuesError, DocValuesIter, NumericColumnReader, SortedKeywordColumnReader,
};
use crate::id_index::{
    IdEntry, IdIndexError, IdLookupResult, IdPrimaryIndexIter, IdPrimaryIndexReader,
};
use crate::mapping::decode_scaled_float;
use crate::norms_positions::{
    IndexOptions, PositionOccurrence, PositionsError, PositionsReader, PositionsSectionReader,
    TermPositionsMeta,
};
use crate::postings::{
    BLOCK_LEN, DENSE_CHUNK_DOCS, DENSE_CHUNK_SHIFT, DenseBitsetReader, Impact, NO_MORE_DOCS,
    PostingsError, PostingsSectionReader, SparsePostingsCursor, SparseWeightQuant,
    TermPostingCursor, TermPostingMeta,
};
use crate::star_tree::{
    StarTreeDateBucket, StarTreeDimFilter, StarTreeError, StarTreeEvalStats, StarTreeHeader,
    StarTreeMetricAgg, StarTreeReader, StarTreeTermBucket,
};
use crate::term_dict::{FieldTermDictReader, FieldTermStats, TermDictIter, TermMeta};
use crate::vectors::{
    BinaryHammingFieldReader, FlatFastScanFieldReader, HnswFieldReader, OnDiskQvecFieldRef,
};

/// Validates a JSON `f32` query vector against a `data_type: byte` field using the exact error
/// messages of OpenSearch k-NN 3.10.1.
fn validate_byte_query_vector(query: &[f32], expected_dim: usize) -> QuorixResult<()> {
    if query.len() != expected_dim {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Query vector has invalid dimension: {}. Dimension should be: {expected_dim}",
                query.len()
            ),
        });
    }
    for &v in query {
        if !v.is_finite() || v.fract() != 0.0_f32 {
            return Err(QuorixError::IllegalArgument {
                reason: "[data_type] field was set as [byte] in index mapping. But, KNN vector values are floats instead of byte integers".to_owned(),
            });
        }
        if !(-128.0_f32..=127.0_f32).contains(&v) {
            return Err(QuorixError::IllegalArgument {
                reason: "[data_type] field was set as [byte] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]".to_owned(),
            });
        }
    }
    Ok(())
}

/// Computes `caller_mask & live_docs` for the 1024-doc window starting at `base_doc`.
#[inline]
fn intersect_effective_mask_1024(
    live_docs: &EffectiveLiveDocs<'_>,
    base_doc: u32,
    caller_mask: &[u64; SELECTION_MASK_WORDS],
) -> ([u64; SELECTION_MASK_WORDS], u32) {
    let mut eff = [0u64; SELECTION_MASK_WORDS];
    if live_docs.fill_selection_mask_1024(base_doc, &mut eff) == 0 {
        return ([0u64; SELECTION_MASK_WORDS], 0);
    }
    let mut active = 0u32;
    for (dst, &src) in eff.iter_mut().zip(caller_mask.iter()) {
        *dst &= src;
        active += dst.count_ones();
    }
    (eff, active)
}

/// ORs `doc_ids` into `words`, folding consecutive ids of one word into a single store. Ids past
/// the end of `words` are ignored.
fn or_doc_ids_into_words(words: &mut [u64], doc_ids: &[u32]) {
    let mut cur = usize::MAX;
    let mut acc = 0u64;
    for &d in doc_ids {
        let w = (d >> 6) as usize;
        if w != cur {
            if let Some(dst) = words.get_mut(cur) {
                *dst |= acc;
            }
            cur = w;
            acc = 0;
        }
        acc |= 1u64 << (d & 63);
    }
    if let Some(dst) = words.get_mut(cur) {
        *dst |= acc;
    }
}

/// Returns `true` if `meta`'s posting list contains at least one document permitted by
/// `live_docs`. Fails closed (`Ok(false)`) when `postings` is absent under active tombstones/DLS.
const RAW_ITER_CANCEL_CHECK_INTERVAL: usize = 4_096;

fn has_any_live_posting(
    postings: Option<PostingsSectionReader<'_>>,
    meta: &TermMeta,
    live_docs: &EffectiveLiveDocs<'_>,
    cancel: Option<&quorix_common::CancellationToken>,
) -> QuorixResult<bool> {
    if matches!(live_docs, EffectiveLiveDocs::AllLive { .. }) {
        return Ok(true);
    }
    let Some(mut target) = live_docs.next_live(0) else {
        return Ok(false);
    };
    let Some(postings) = postings else {
        return Ok(false);
    };
    let mut cursor = postings.open_term_cursor(meta.to_term_posting_meta())?;
    let mut steps = 0_usize;
    loop {
        if let Some(tok) = cancel
            && steps & (RAW_ITER_CANCEL_CHECK_INTERVAL - 1) == 0
        {
            tok.check()?;
        }
        steps += 1;
        let doc = cursor.advance(target);
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
        if doc == NO_MORE_DOCS {
            return Ok(false);
        }
        if live_docs.is_live(doc) {
            return Ok(true);
        }
        let Some(next) = doc
            .checked_add(1)
            .and_then(|from| live_docs.next_live(from))
        else {
            return Ok(false);
        };
        target = next;
    }
}

/// Returns `true` if `ord` is referenced by at least one document permitted by `live_docs`.
fn ord_is_live(
    kw: &SortedKeywordColumnReader<'_>,
    ord: u32,
    live_docs: &EffectiveLiveDocs<'_>,
) -> Result<bool, DocValuesError> {
    if matches!(live_docs, EffectiveLiveDocs::AllLive { .. }) {
        return Ok(true);
    }
    let limit = kw.doc_count().min(live_docs.max_doc());
    let mut base_doc = 0u32;
    let mut found = false;
    while base_doc < limit {
        let mut eff = [0u64; SELECTION_MASK_WORDS];
        if live_docs.fill_selection_mask_1024(base_doc, &mut eff) > 0 {
            kw.for_each_batch_1024_ordinals(base_doc, &eff, |_doc, doc_ord| {
                if doc_ord == ord {
                    found = true;
                }
            })?;
            if found {
                return Ok(true);
            }
        }
        let Some(next) = base_doc.checked_add(SELECTION_MASK_DOCS) else {
            break;
        };
        base_doc = next;
    }
    Ok(false)
}

/// Strictly scoped view over Section 10 (`ID_PRIMARY_INDEX`).
///
/// Automatically filters out tombstoned (`.del`) and DLS-excluded documents and never exposes
/// raw Bloom filters, raw entry counts, or the underlying `IdPrimaryIndexReader`.
#[derive(Debug, Clone)]
pub struct ScopedIdIndex<'a> {
    inner: Option<IdPrimaryIndexReader<'a>>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedIdIndex<'a> {
    #[inline]
    pub(crate) const fn new(
        inner: Option<IdPrimaryIndexReader<'a>>,
        live_docs: EffectiveLiveDocs<'a>,
    ) -> Self {
        Self { inner, live_docs }
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns `true` when Section 10 (`ID_PRIMARY_INDEX`) is present on this segment.
    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.inner.is_some()
    }

    /// Looks up `_id`, returning `None` if absent, tombstoned, or excluded by DLS.
    #[inline]
    #[must_use]
    pub fn lookup(&self, id: &str) -> Option<IdEntry> {
        let entry = self.inner?.lookup(id)?;
        self.live_docs.is_live(entry.doc_id).then_some(entry)
    }

    /// Fallible variant of [`Self::lookup`] surfacing section corruption errors.
    pub fn try_lookup(&self, id: &str) -> Result<Option<IdEntry>, IdIndexError> {
        let Some(reader) = self.inner else {
            return Ok(None);
        };
        let Some(entry) = reader.try_lookup(id)? else {
            return Ok(None);
        };
        Ok(self.live_docs.is_live(entry.doc_id).then_some(entry))
    }

    /// Looks up `_id` and reports Bloom/binary-search stats while masking excluded entries to `None`.
    #[must_use]
    pub fn lookup_with_stats(&self, id: &str) -> IdLookupResult {
        let Some(reader) = self.inner else {
            return IdLookupResult {
                entry: None,
                bloom_rejected: true,
                binary_search_probes: 0,
            };
        };
        let mut res = reader.lookup_with_stats(id);
        if let Some(entry) = res.entry
            && !self.live_docs.is_live(entry.doc_id)
        {
            res.entry = None;
        }
        res
    }

    /// Returns a lazy iterator yielding only live and DLS-permitted `(_id, IdEntry)` pairs.
    #[must_use]
    pub fn iter(&self) -> ScopedIdIndexIter<'a> {
        ScopedIdIndexIter {
            inner: self.inner.map(|r| r.iter()),
            live_docs: self.live_docs.clone(),
        }
    }
}

/// Iterator over live and DLS-permitted `(_id, IdEntry)` pairs from [`ScopedIdIndex`].
#[derive(Debug, Clone)]
pub struct ScopedIdIndexIter<'a> {
    inner: Option<IdPrimaryIndexIter<'a>>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> Iterator for ScopedIdIndexIter<'a> {
    type Item = Result<(&'a str, IdEntry), IdIndexError>;

    fn next(&mut self) -> Option<Self::Item> {
        let iter = self.inner.as_mut()?;
        for item in iter.by_ref() {
            match item {
                Ok((id, entry)) => {
                    if self.live_docs.is_live(entry.doc_id) {
                        return Some(Ok((id, entry)));
                    }
                }
                Err(err) => return Some(Err(err)),
            }
        }
        None
    }
}

/// Strictly scoped view over a single field's Section 1 (`TERM_DICT_FST`) dictionary.
///
/// Under tombstones or DLS, every term lookup and iteration post-verifies that at least one live
/// and DLS-permitted posting exists so restricted terms never leak.
#[derive(Debug, Clone)]
pub struct ScopedTermDict<'a> {
    field_id: FieldId,
    reader: FieldTermDictReader<'a>,
    postings: Option<PostingsSectionReader<'a>>,
    live_docs: EffectiveLiveDocs<'a>,
    dls_active: bool,
}

impl<'a> ScopedTermDict<'a> {
    #[inline]
    pub(crate) const fn new(
        field_id: FieldId,
        reader: FieldTermDictReader<'a>,
        postings: Option<PostingsSectionReader<'a>>,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Self {
        Self {
            field_id,
            reader,
            postings,
            live_docs,
            dls_active,
        }
    }

    /// Returns this dictionary's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns `true` when `terms(min_doc_count: 0)` dictionary scans do not leak restricted terms.
    #[inline]
    #[must_use]
    pub const fn can_use_min_doc_count_zero(&self) -> bool {
        !self.dls_active
    }

    /// Returns field-level term statistics only when DLS is inactive (prevents leaking hidden
    /// `term_count` / `sum_doc_freq` totals).
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> Option<FieldTermStats> {
        if self.dls_active {
            None
        } else {
            Some(self.reader.stats())
        }
    }

    /// Looks up `term`, returning `Ok(None)` if absent or if all matching docs are excluded.
    pub fn seek_exact(&self, term: &[u8]) -> QuorixResult<Option<TermMeta>> {
        let Some(meta) = self.reader.seek_exact(term)? else {
            return Ok(None);
        };
        if has_any_live_posting(self.postings, &meta, &self.live_docs, None)? {
            Ok(Some(meta))
        } else {
            Ok(None)
        }
    }

    /// Returns the smallest visible `(term, meta)` pair lexicographically `>= term`.
    pub fn seek_ceil(&self, term: &[u8]) -> QuorixResult<Option<(Vec<u8>, TermMeta)>> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return Ok(self.reader.seek_ceil(term)?);
        }
        if self.live_docs.next_live(0).is_none() || self.postings.is_none() {
            return Ok(None);
        }
        let mut probe = term.to_vec();
        loop {
            let Some((found, meta)) = self.reader.seek_ceil(&probe)? else {
                return Ok(None);
            };
            if has_any_live_posting(self.postings, &meta, &self.live_docs, None)? {
                return Ok(Some((found, meta)));
            }
            // Exact immediate lexicographical successor in `[u8]`.
            probe = found;
            probe.push(0x00);
        }
    }

    /// Returns a lazy streaming iterator yielding only terms with at least one visible posting.
    #[must_use]
    pub fn iter_all(&self) -> ScopedTermDictIter<'a> {
        ScopedTermDictIter {
            inner: self.reader.iter_all(),
            postings: self.postings,
            live_docs: self.live_docs.clone(),
            cur_term: Vec::new(),
        }
    }

    /// Returns a lazy prefix iterator yielding only terms with at least one visible posting.
    #[must_use]
    pub fn prefix_iter(&self, prefix: &[u8]) -> ScopedTermDictIter<'a> {
        ScopedTermDictIter {
            inner: self.reader.prefix_iter(prefix),
            postings: self.postings,
            live_docs: self.live_docs.clone(),
            cur_term: Vec::new(),
        }
    }

    /// Returns the exact count of live and DLS-permitted postings for `meta`.
    pub fn live_doc_freq(&self, meta: &TermMeta) -> QuorixResult<u32> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return Ok(meta.doc_freq);
        }
        Ok(self.count_live(meta)?.0)
    }

    /// Returns the document frequency and the total term frequency of `meta` over the live and
    /// DLS-permitted documents. A field without frequencies counts each document once.
    pub fn live_term_freqs(&self, meta: &TermMeta) -> QuorixResult<(u32, u64)> {
        let (docs, freqs) = if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            (meta.doc_freq, meta.total_term_freq)
        } else {
            self.count_live(meta)?
        };
        Ok((docs, if meta.has_freqs() { freqs } else { docs.into() }))
    }

    fn count_live(&self, meta: &TermMeta) -> QuorixResult<(u32, u64)> {
        let Some(postings) = self.postings else {
            return Ok((0, 0));
        };
        let scoped = ScopedPostings::new(self.field_id, postings, self.live_docs.clone());
        let mut cursor = scoped.open_cursor_from_term_meta(meta)?;
        let (mut docs, mut freqs) = (0_u32, 0_u64);
        while cursor.next_doc() != NO_MORE_DOCS {
            docs = docs.saturating_add(1);
            freqs = freqs.saturating_add(cursor.freq().into());
        }
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
        Ok((docs, freqs))
    }
}

/// Filtered iterator over [`ScopedTermDict`] skipping terms with zero visible postings.
pub struct ScopedTermDictIter<'a> {
    inner: TermDictIter<'a>,
    postings: Option<PostingsSectionReader<'a>>,
    live_docs: EffectiveLiveDocs<'a>,
    cur_term: Vec<u8>,
}

impl ScopedTermDictIter<'_> {
    /// Moves forward so that the next visible pair is the first one at or after `target`.
    pub fn seek(&mut self, target: &[u8]) -> QuorixResult<()> {
        Ok(self.inner.seek(target)?)
    }

    /// Advances to the next visible `(term, meta)` pair without allocating per term.
    pub fn next_ref(&mut self) -> QuorixResult<Option<(&[u8], TermMeta)>> {
        self.next_ref_with_cancel(None)
    }

    /// Like [`Self::next_ref`], checking `cancel` every [`RAW_ITER_CANCEL_CHECK_INTERVAL`] raw
    /// dictionary terms and postings even when no term has a live posting.
    pub fn next_ref_with_cancel(
        &mut self,
        cancel: Option<&quorix_common::CancellationToken>,
    ) -> QuorixResult<Option<(&[u8], TermMeta)>> {
        let mut raw_seen = 0_usize;
        while let Some((term, meta)) = self.inner.next_ref()? {
            if let Some(tok) = cancel
                && raw_seen & (RAW_ITER_CANCEL_CHECK_INTERVAL - 1) == 0
            {
                tok.check()?;
            }
            raw_seen += 1;
            if has_any_live_posting(self.postings, &meta, &self.live_docs, cancel)? {
                self.cur_term.clear();
                self.cur_term.extend_from_slice(term);
                return Ok(Some((self.cur_term.as_slice(), meta)));
            }
        }
        Ok(None)
    }
}

impl Iterator for ScopedTermDictIter<'_> {
    type Item = QuorixResult<(Vec<u8>, TermMeta)>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_ref() {
            Ok(Some((term, meta))) => Some(Ok((term.to_vec(), meta))),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }
}

/// Strictly scoped view over Section 2 (`POSTINGS`) covering `SIMD-BP128`, `VINT_TAIL`, and
/// `DENSE_BITSET` containers.
#[derive(Debug, Clone)]
pub struct ScopedPostings<'a> {
    field_id: FieldId,
    reader: PostingsSectionReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedPostings<'a> {
    #[inline]
    pub(crate) const fn new(
        field_id: FieldId,
        reader: PostingsSectionReader<'a>,
        live_docs: EffectiveLiveDocs<'a>,
    ) -> Self {
        Self {
            field_id,
            reader,
            live_docs,
        }
    }

    /// Returns this view's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Opens a filtered [`ScopedPostingCursor`] dispatching across both `CONTAINER_MODE_POSTINGS`
    /// and `CONTAINER_MODE_DENSE_BITSET`.
    pub fn open_cursor(
        &self,
        meta: TermPostingMeta,
    ) -> Result<ScopedPostingCursor<'a>, PostingsError> {
        let inner = self.reader.open_term_cursor(meta)?;
        Ok(ScopedPostingCursor {
            inner,
            live_docs: self.live_docs.clone(),
            meta,
            started: false,
            exhausted: false,
            current_doc: NO_MORE_DOCS,
            current_freq: 0,
            dense_shallow_impact: [Impact::new(1, 0)],
            dense_shallow_has_impact: false,
        })
    }

    /// Builds the bitset of `max_doc` bits holding every live and DLS-permitted document of the
    /// term, equal to draining [`Self::open_cursor`] into a bitset.
    ///
    /// `DENSE_BITSET` terms AND their 1024-doc windows with the live mask word by word; packed
    /// terms decode whole `BLOCK_LEN` blocks and fold ids sharing a word into one store.
    pub fn term_bitset(&self, meta: TermPostingMeta, max_doc: u32) -> QuorixResult<FixedBitset> {
        let mut words = vec![0u64; (max_doc as usize).div_ceil(64)];
        self.or_term_into_words(meta, max_doc, &mut words)?;
        FixedBitset::from_words(words, max_doc)
    }

    /// ORs every live and DLS-permitted document of `meta` (below `max_doc`) into `words`.
    pub fn or_term_into_words(
        &self,
        meta: TermPostingMeta,
        max_doc: u32,
        words: &mut [u64],
    ) -> QuorixResult<()> {
        if meta.is_dense_bitset() {
            let dense = self.reader.open_dense_bitset(meta)?;
            let header = dense.header();
            let (first, last) = (header.first_doc_id, header.last_doc_id);
            let mut base = u64::from(first & !1023);
            while base <= u64::from(last) && base < u64::from(max_doc) {
                let base_doc = base as u32;
                if let Some(term_win) = dense.window_mask_1024(base_doc) {
                    let mut live_win = [0u64; SELECTION_MASK_WORDS];
                    if self
                        .live_docs
                        .fill_selection_mask_1024(base_doc, &mut live_win)
                        != 0
                    {
                        let start = (base_doc >> 6) as usize;
                        for ((dst, &t), &l) in words[start..]
                            .iter_mut()
                            .zip(term_win.iter())
                            .zip(live_win.iter())
                        {
                            *dst |= t & l;
                        }
                    }
                }
                base += SELECTION_MASK_DOCS as u64;
            }
        } else {
            let mut cursor = self.open_cursor(meta)?;
            let mut docs = [0u32; BLOCK_LEN];
            let mut tfs = [0u32; BLOCK_LEN];
            loop {
                let n = cursor.decode_live_block(&mut docs, &mut tfs);
                if n == 0 {
                    break;
                }
                or_doc_ids_into_words(words, &docs[..n]);
            }
            if let Some(err) = cursor.error() {
                return Err(err.clone().into());
            }
        }
        Ok(())
    }

    /// Convenience wrapper constructing [`TermPostingMeta`] from a [`TermMeta`] reference.
    pub fn open_cursor_from_term_meta(
        &self,
        meta: &TermMeta,
    ) -> Result<ScopedPostingCursor<'a>, PostingsError> {
        self.open_cursor(meta.to_term_posting_meta())
    }

    /// Opens a DLS/tombstone-filtered [`ScopedSparsePostingCursor`] over a `SPARSE_WEIGHT` term.
    pub fn open_sparse_cursor(
        &self,
        meta: TermPostingMeta,
    ) -> Result<ScopedSparsePostingCursor<'a>, PostingsError> {
        let inner = self.reader.open_sparse_cursor(meta)?;
        Ok(ScopedSparsePostingCursor {
            inner,
            live_docs: self.live_docs.clone(),
            meta,
            started: false,
            exhausted: false,
            current_doc: NO_MORE_DOCS,
            current_code: 0,
        })
    }

    /// Intersects `in_out_mask` with both `effective_live_docs` and a `DENSE_BITSET` term window.
    pub fn intersect_dense_window_1024(
        &self,
        meta: TermPostingMeta,
        base_doc: u32,
        in_out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, PostingsError> {
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, in_out_mask);
        if active == 0 {
            *in_out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        *in_out_mask = eff_mask;
        let dense = self.reader.open_dense_bitset(meta)?;
        Ok(dense.intersect_window_1024(base_doc, in_out_mask))
    }

    /// Extracts term frequencies for a `DENSE_BITSET` window restricted to `caller_mask & live_docs`.
    pub fn extract_dense_window_tfs_1024(
        &self,
        meta: TermPostingMeta,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        out_tfs: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, PostingsError> {
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        let dense = self.reader.open_dense_bitset(meta)?;
        dense.extract_window_tfs_1024(base_doc, &eff_mask, out_mask, out_tfs)
    }

    /// Opens and validates a `DENSE_BITSET` container once so windowed executors can reuse the
    /// returned [`ScopedDenseBitset`] across all 1024-doc micro-batches and worker threads.
    #[inline]
    pub fn open_dense_bitset(
        &self,
        meta: TermPostingMeta,
    ) -> Result<ScopedDenseBitset<'a>, PostingsError> {
        let dense = self.reader.open_dense_bitset(meta)?;
        Ok(ScopedDenseBitset {
            dense,
            live_docs: self.live_docs.clone(),
        })
    }
}

/// Pre-opened, validated `DENSE_BITSET` reader bound to an [`EffectiveLiveDocs`] view.
///
/// Reused read-only across 1024-doc micro-batches and worker threads to avoid repeating header
/// validation and cache lookups while strictly preserving fail-closed DLS/tombstone filtering.
#[derive(Debug, Clone)]
pub struct ScopedDenseBitset<'a> {
    dense: DenseBitsetReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedDenseBitset<'a> {
    /// Returns `true` when this container stores an explicit per-posting TF stream.
    /// When `false`, every posting in this container has `tf == 1`.
    #[inline]
    #[must_use]
    pub const fn has_tf_stream(&self) -> bool {
        self.dense.header().has_tf_stream()
    }

    /// Upper-bound `(max_tf, min_norm)` over all postings of the directory chunk covering the
    /// window at `base_doc`, or `None` when this term has no posting there. Reads only the chunk
    /// directory entry, never document data, so it is safe to use before live-doc filtering.
    #[inline]
    #[must_use]
    pub fn window_impact_bound(&self, base_doc: u32) -> Option<(u32, u8)> {
        self.dense.window_impact_bound(base_doc)
    }

    /// Intersects `in_out_mask` with both `effective_live_docs` and this `DENSE_BITSET` window.
    #[inline]
    pub fn intersect_window_1024(
        &self,
        base_doc: u32,
        in_out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> u32 {
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, in_out_mask);
        if active == 0 {
            *in_out_mask = [0u64; SELECTION_MASK_WORDS];
            return 0;
        }
        *in_out_mask = eff_mask;
        self.dense.intersect_window_1024(base_doc, in_out_mask)
    }

    /// Extracts term frequencies for a `DENSE_BITSET` window restricted to
    /// `caller_mask & live_docs`.
    #[inline]
    pub fn extract_window_tfs_1024(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        out_tfs: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, PostingsError> {
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        self.dense
            .extract_window_tfs_1024(base_doc, &eff_mask, out_mask, out_tfs)
    }

    /// Writes the raw term-document mask and compact term frequencies of the 1024-aligned window
    /// `[base_doc, base_doc + 1024)` into `out_words` and `out_tfs[..count]`.
    ///
    /// Returns every term document (live or deleted) so callers can pass the decoded window
    /// straight to [`ScopedPositionsReader::read_window_positions_with_tfs`] without decoding the
    /// `tf` stream a second time.
    #[inline]
    pub fn window_term_tfs_1024(
        &self,
        base_doc: u32,
        out_words: &mut [u64; SELECTION_MASK_WORDS],
        out_tfs: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, PostingsError> {
        self.dense
            .window_term_tfs_1024(base_doc, out_words, out_tfs)
    }
}

/// Filtered postings cursor that never yields tombstoned or DLS-excluded documents.
#[derive(Debug)]
pub struct ScopedPostingCursor<'a> {
    inner: TermPostingCursor<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    meta: TermPostingMeta,
    started: bool,
    exhausted: bool,
    current_doc: u32,
    current_freq: u32,
    dense_shallow_impact: [Impact; 1],
    dense_shallow_has_impact: bool,
}

impl<'a> ScopedPostingCursor<'a> {
    /// Returns the current live document ID, or [`NO_MORE_DOCS`] before start or after EOF.
    #[inline]
    #[must_use]
    pub const fn doc(&self) -> u32 {
        self.current_doc
    }

    /// Returns the current term frequency, or `0` before start or after EOF.
    #[inline]
    #[must_use]
    pub const fn freq(&self) -> u32 {
        self.current_freq
    }

    /// Returns the posting metadata backing this cursor.
    #[inline]
    #[must_use]
    pub const fn meta(&self) -> TermPostingMeta {
        self.meta
    }

    /// Returns the effective live-doc mask bound to this cursor.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns the first deferred decoding error encountered during iteration, if any.
    #[inline]
    #[must_use]
    pub fn error(&self) -> Option<&PostingsError> {
        self.inner.error()
    }

    /// Advances to the next live and DLS-permitted document, returning [`NO_MORE_DOCS`] at EOF.
    pub fn next_doc(&mut self) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        let target = if self.started {
            match self.current_doc.checked_add(1) {
                Some(next) => next,
                None => return self.finish(),
            }
        } else {
            0
        };
        self.seek_live(target)
    }

    /// Advances forward-only to the first live and DLS-permitted document with `doc_id >= target`.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        if target == NO_MORE_DOCS {
            return self.finish();
        }
        if self.started && target <= self.current_doc {
            return self.current_doc;
        }
        self.seek_live(target)
    }

    /// Advances the shallow BMW skip window without decoding postings.
    pub fn advance_shallow(&mut self, target: u32) -> u32 {
        if self.exhausted || target == NO_MORE_DOCS || target >= self.live_docs.max_doc() {
            self.dense_shallow_has_impact = false;
            return NO_MORE_DOCS;
        }
        let eff_target = if self.started {
            target.max(self.current_doc)
        } else {
            target
        };
        match &mut self.inner {
            TermPostingCursor::Postings(cursor) => cursor.advance_shallow(eff_target),
            TermPostingCursor::DenseBitset(cursor) => {
                let last = cursor.header().last_doc_id;
                if eff_target > last {
                    self.dense_shallow_has_impact = false;
                    return NO_MORE_DOCS;
                }
                let chunk_id = eff_target >> DENSE_CHUNK_SHIFT;
                let chunk_end =
                    ((chunk_id << DENSE_CHUNK_SHIFT) | (DENSE_CHUNK_DOCS as u32 - 1)).min(last);
                if let Some(entry) = cursor.reader().find_chunk(chunk_id) {
                    self.dense_shallow_impact =
                        [Impact::new(entry.chunk_max_tf, entry.chunk_min_norm)];
                    self.dense_shallow_has_impact = true;
                } else {
                    self.dense_shallow_has_impact = false;
                }
                chunk_end
            }
        }
    }

    /// Returns the Pareto impact frontier for the current shallow window (or empty after
    /// exhaustion / on an unpopulated `DENSE_BITSET` chunk).
    #[must_use]
    pub fn impacts(&self) -> &[Impact] {
        if self.exhausted {
            return &[];
        }
        match &self.inner {
            TermPostingCursor::Postings(cursor) => cursor.impacts(),
            TermPostingCursor::DenseBitset(_) => {
                if self.dense_shallow_has_impact {
                    &self.dense_shallow_impact
                } else {
                    &[]
                }
            }
        }
    }

    /// Returns the number of posting blocks decoded from Section 2 so far (`0` for `DENSE_BITSET`).
    #[must_use]
    #[inline]
    pub fn decoded_block_count(&self) -> usize {
        match &self.inner {
            TermPostingCursor::Postings(cursor) => cursor.decoded_block_count(),
            TermPostingCursor::DenseBitset(_) => 0,
        }
    }

    /// Returns the total number of posting blocks (or populated `DENSE_BITSET` chunks).
    #[must_use]
    #[inline]
    pub fn total_blocks(&self) -> usize {
        match &self.inner {
            TermPostingCursor::Postings(cursor) => cursor.total_blocks(),
            TermPostingCursor::DenseBitset(cursor) => cursor.reader().chunk_count(),
        }
    }

    /// Returns `(superblock_up_to, superblock_impacts)` for coarse L1 pruning before L0 decode.
    #[must_use]
    #[inline]
    pub fn superblock_impacts(&self, target: u32) -> Option<(u32, &[Impact])> {
        if self.exhausted {
            return None;
        }
        match &self.inner {
            TermPostingCursor::Postings(cursor) => cursor.superblock_impacts(target),
            TermPostingCursor::DenseBitset(_) => None,
        }
    }

    /// Calls `f` with a sound set of Pareto [`Impact`]s covering all postings in
    /// `[from_doc, up_to]` (inclusive) for standard postings, tail-only terms, and `DENSE_BITSET`.
    pub fn for_each_impact_in_range(&self, from_doc: u32, up_to: u32, mut f: impl FnMut(Impact)) {
        if self.exhausted
            || from_doc > up_to
            || from_doc == NO_MORE_DOCS
            || from_doc >= self.live_docs.max_doc()
        {
            return;
        }
        let clamped_up_to = up_to.min(self.live_docs.max_doc().saturating_sub(1));
        match &self.inner {
            TermPostingCursor::Postings(cursor) => {
                cursor.for_each_impact_in_range(from_doc, clamped_up_to, f);
            }
            TermPostingCursor::DenseBitset(cursor) => {
                let reader = cursor.reader();
                if from_doc > reader.header().last_doc_id
                    || clamped_up_to < reader.header().first_doc_id
                {
                    return;
                }
                let start_chunk = from_doc >> DENSE_CHUNK_SHIFT;
                let end_chunk = clamped_up_to >> DENSE_CHUNK_SHIFT;
                let count = reader.chunk_count();
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let mid_id = reader.chunk_entry(mid).expect("mid < count").chunk_id;
                    if mid_id < start_chunk {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                for idx in lo..count {
                    let entry = reader.chunk_entry(idx).expect("idx < count");
                    if entry.chunk_id > end_chunk {
                        break;
                    }
                    f(Impact::new(entry.chunk_max_tf, entry.chunk_min_norm));
                }
            }
        }
    }

    /// Extracts the term frequencies of one `DENSE_BITSET` window restricted to
    /// `caller_mask & live_docs` without moving the cursor.
    ///
    /// `out_mask` receives the matching bits and `out_tfs[rel]` the frequency of each set bit.
    /// Returns `None` when this cursor does not iterate a `DENSE_BITSET` container.
    pub fn extract_dense_window_tfs_1024(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        out_tfs: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Option<Result<u32, PostingsError>> {
        let TermPostingCursor::DenseBitset(cursor) = &self.inner else {
            return None;
        };
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Some(Ok(0));
        }
        Some(
            cursor
                .reader()
                .extract_window_tfs_1024(base_doc, &eff_mask, out_mask, out_tfs),
        )
    }

    /// Intersects `in_out_mask` with `effective_live_docs` and the `DENSE_BITSET` window at
    /// `base_doc` without moving the cursor and without decoding any term frequency.
    ///
    /// Returns the number of remaining bits, or `None` when this cursor does not iterate a
    /// `DENSE_BITSET` container.
    pub fn intersect_dense_window_1024(
        &self,
        base_doc: u32,
        in_out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Option<u32> {
        let TermPostingCursor::DenseBitset(cursor) = &self.inner else {
            return None;
        };
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, in_out_mask);
        if active == 0 {
            *in_out_mask = [0u64; SELECTION_MASK_WORDS];
            return Some(0);
        }
        *in_out_mask = eff_mask;
        Some(cursor.reader().intersect_window_1024(base_doc, in_out_mask))
    }

    /// Like [`Self::intersect_dense_window_1024`] for a mask that is already a subset of the
    /// effective live documents of the window: the live words are neither computed nor
    /// intersected again.
    ///
    /// Returns the number of remaining bits, or `None` when this cursor does not iterate a
    /// `DENSE_BITSET` container.
    #[inline]
    pub fn intersect_dense_window_prefiltered_1024(
        &self,
        base_doc: u32,
        in_out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Option<u32> {
        let TermPostingCursor::DenseBitset(cursor) = &self.inner else {
            return None;
        };
        Some(cursor.reader().intersect_window_1024(base_doc, in_out_mask))
    }

    /// Like [`Self::extract_dense_window_tfs_1024`] for a `caller_mask` that is already a subset
    /// of the effective live documents of the window.
    pub fn extract_dense_window_tfs_prefiltered_1024(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        out_tfs: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Option<Result<u32, PostingsError>> {
        let TermPostingCursor::DenseBitset(cursor) = &self.inner else {
            return None;
        };
        Some(
            cursor
                .reader()
                .extract_window_tfs_1024(base_doc, caller_mask, out_mask, out_tfs),
        )
    }

    /// Decodes up to `BLOCK_LEN` live and DLS-permitted postings directly into `doc_out` and
    /// `tf_out`, transparently skipping excluded documents and fully-deleted blocks.
    pub fn decode_live_block(
        &mut self,
        doc_out: &mut [u32; BLOCK_LEN],
        tf_out: &mut [u32; BLOCK_LEN],
    ) -> usize {
        if self.exhausted {
            return 0;
        }
        match &mut self.inner {
            TermPostingCursor::Postings(cursor) => {
                if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
                    // Every posting is live: decode straight into the output.
                    let decoded = cursor.decode_current_block(doc_out, tf_out);
                    if decoded == 0 {
                        self.finish();
                        return 0;
                    }
                    self.started = true;
                    self.current_doc = doc_out[decoded - 1];
                    self.current_freq = tf_out[decoded - 1];
                    return decoded;
                }
                let mut raw_docs = [0u32; BLOCK_LEN];
                let mut raw_tfs = [0u32; BLOCK_LEN];
                loop {
                    let decoded = cursor.decode_current_block(&mut raw_docs, &mut raw_tfs);
                    if decoded == 0 {
                        self.finish();
                        return 0;
                    }
                    let mut written = 0usize;
                    for i in 0..decoded {
                        let d = raw_docs[i];
                        if self.live_docs.is_live(d) {
                            doc_out[written] = d;
                            tf_out[written] = raw_tfs[i];
                            written += 1;
                        }
                    }
                    if written > 0 {
                        self.started = true;
                        self.current_doc = doc_out[written - 1];
                        self.current_freq = tf_out[written - 1];
                        return written;
                    }
                }
            }
            TermPostingCursor::DenseBitset(_) => {
                let mut written = 0usize;
                while written < BLOCK_LEN {
                    let d = self.next_doc();
                    if d == NO_MORE_DOCS {
                        break;
                    }
                    doc_out[written] = d;
                    tf_out[written] = self.current_freq;
                    written += 1;
                }
                written
            }
        }
    }

    fn seek_live(&mut self, from_target: u32) -> u32 {
        let Some(mut target) = self.live_docs.next_live(from_target) else {
            return self.finish();
        };
        loop {
            let doc = self.inner.advance(target);
            if doc == NO_MORE_DOCS {
                return self.finish();
            }
            if self.live_docs.is_live(doc) {
                self.started = true;
                self.current_doc = doc;
                self.current_freq = self.inner.freq();
                return doc;
            }
            let Some(next) = doc
                .checked_add(1)
                .and_then(|from| self.live_docs.next_live(from))
            else {
                return self.finish();
            };
            target = next;
        }
    }

    #[inline]
    fn finish(&mut self) -> u32 {
        self.exhausted = true;
        self.current_doc = NO_MORE_DOCS;
        self.current_freq = 0;
        self.dense_shallow_has_impact = false;
        NO_MORE_DOCS
    }
}

/// DLS- and tombstone-filtered postings cursor over `SPARSE_WEIGHT` quantized float weight lists.
#[derive(Debug)]
pub struct ScopedSparsePostingCursor<'a> {
    inner: SparsePostingsCursor<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    meta: TermPostingMeta,
    started: bool,
    exhausted: bool,
    current_doc: u32,
    current_code: u32,
}

impl ScopedSparsePostingCursor<'_> {
    /// Returns the underlying [`TermPostingMeta`].
    #[must_use]
    #[inline]
    pub const fn meta(&self) -> TermPostingMeta {
        self.meta
    }

    /// Returns the quantization mode (`Byte1` or `Byte2`).
    #[must_use]
    #[inline]
    pub const fn quant(&self) -> SparseWeightQuant {
        self.inner.quant()
    }

    /// Returns the current live document ID, or [`NO_MORE_DOCS`] before start or after EOF.
    #[must_use]
    #[inline]
    pub const fn doc(&self) -> u32 {
        self.current_doc
    }

    /// Returns the current quantized weight code, or `0` before start or after EOF.
    #[must_use]
    #[inline]
    pub const fn weight_code(&self) -> u32 {
        self.current_code
    }

    /// Returns the current dequantized positive `f32` weight, or `0.0` before start or after EOF.
    #[must_use]
    #[inline]
    pub fn weight(&self) -> f32 {
        if !self.started || self.exhausted {
            0.0
        } else {
            self.inner.quant().dequantize_code(self.current_code)
        }
    }

    /// Returns the first deferred decoding error encountered, if any.
    #[must_use]
    #[inline]
    pub const fn error(&self) -> Option<&PostingsError> {
        self.inner.error()
    }

    /// Returns the number of posting blocks actually decoded so far.
    #[must_use]
    #[inline]
    pub const fn decoded_block_count(&self) -> usize {
        self.inner.decoded_block_count()
    }

    /// Returns the total number of posting blocks in this term list.
    #[must_use]
    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.inner.total_blocks()
    }

    /// Advances to the next live and DLS-permitted document, returning [`NO_MORE_DOCS`] at EOF.
    pub fn next_doc(&mut self) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        if !self.started {
            return self.seek_live(0);
        }
        let Some(next_target) = self.current_doc.checked_add(1) else {
            return self.finish();
        };
        self.seek_live(next_target)
    }

    /// Advances to the first live and DLS-permitted document with `doc_id >= target`.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        if self.started && self.current_doc >= target {
            return self.current_doc;
        }
        self.seek_live(target)
    }

    /// Advances shallow skip-list metadata to cover `target` without decoding posting blocks.
    pub fn advance_shallow(&mut self, target: u32) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        self.inner.advance_shallow(target)
    }

    /// Returns the Pareto impacts for the current shallow window.
    #[must_use]
    pub fn impacts(&self) -> &[Impact] {
        self.inner.impacts()
    }

    /// Visits all Pareto block upper-bound impacts overlapping `[from_doc, up_to]`.
    pub fn for_each_impact_in_range(&self, from_doc: u32, up_to: u32, f: impl FnMut(Impact)) {
        self.inner.for_each_impact_in_range(from_doc, up_to, f);
    }

    /// Returns the sound upper-bound weight for `[from_doc, up_to]`, or `None` if no overlap.
    #[must_use]
    pub fn max_weight_in_range(&self, from_doc: u32, up_to: u32) -> Option<f32> {
        self.inner.max_weight_in_range(from_doc, up_to)
    }

    /// Returns the sound upper-bound weight for the current shallow window without decoding.
    #[must_use]
    pub fn shallow_max_weight(&self) -> Option<f32> {
        self.inner.shallow_max_weight()
    }

    fn seek_live(&mut self, from_target: u32) -> u32 {
        let Some(mut target) = self.live_docs.next_live(from_target) else {
            return self.finish();
        };
        loop {
            let doc = self.inner.advance(target);
            if doc == NO_MORE_DOCS {
                return self.finish();
            }
            if self.live_docs.is_live(doc) {
                self.started = true;
                self.current_doc = doc;
                self.current_code = self.inner.weight_code();
                return doc;
            }
            let Some(next) = doc
                .checked_add(1)
                .and_then(|from| self.live_docs.next_live(from))
            else {
                return self.finish();
            };
            target = next;
        }
    }

    #[inline]
    fn finish(&mut self) -> u32 {
        self.exhausted = true;
        self.current_doc = NO_MORE_DOCS;
        self.current_code = 0;
        NO_MORE_DOCS
    }
}

/// Strictly scoped view over Section 3 (`POSITIONS_OFFSETS`) paired with Section 2 (`POSTINGS`)
/// for lockstep tombstone/DLS skipping without desyncing the flat occurrence stream.
#[derive(Debug, Clone)]
pub struct ScopedPositions<'a> {
    field_id: FieldId,
    reader: PositionsSectionReader<'a>,
    postings: Option<PostingsSectionReader<'a>>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedPositions<'a> {
    #[inline]
    pub(crate) const fn new(
        field_id: FieldId,
        reader: PositionsSectionReader<'a>,
        postings: Option<PostingsSectionReader<'a>>,
        live_docs: EffectiveLiveDocs<'a>,
    ) -> Self {
        Self {
            field_id,
            reader,
            postings,
            live_docs,
        }
    }

    /// Returns this view's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Opens a lockstep [`ScopedPositionsReader`] from a [`TermMeta`].
    pub fn open_term(&self, meta: &TermMeta) -> QuorixResult<ScopedPositionsReader<'a>> {
        self.open_term_with_metas(meta.to_term_posting_meta(), &meta.to_term_positions_meta())
    }

    /// Opens a lockstep [`ScopedPositionsReader`], reusing a pre-opened [`ScopedDenseBitset`]
    /// when available to avoid repeating header validation and postings lookups.
    pub fn open_term_with_dense(
        &self,
        meta: &TermMeta,
        dense: Option<ScopedDenseBitset<'a>>,
    ) -> QuorixResult<ScopedPositionsReader<'a>> {
        let Some(dense) = dense else {
            return self.open_term(meta);
        };
        if self.postings.is_none() {
            return Err(QuorixError::StorageCorruption {
                reason: "cannot open ScopedPositionsReader without Section 2 (POSTINGS)".to_owned(),
                caused_by: None,
            });
        }
        let posting_cursor = TermPostingCursor::DenseBitset(Box::new(dense.dense.cursor()));
        let pos_reader = self.reader.open_term(&meta.to_term_positions_meta())?;
        Ok(ScopedPositionsReader {
            postings: posting_cursor,
            pos_reader,
            live_docs: self.live_docs.clone(),
            started: false,
            exhausted: false,
            current_doc: NO_MORE_DOCS,
            current_freq: 0,
        })
    }

    /// Opens a lockstep [`ScopedPositionsReader`] from explicit posting and positions metadata.
    pub fn open_term_with_metas(
        &self,
        posting_meta: TermPostingMeta,
        pos_meta: &TermPositionsMeta,
    ) -> QuorixResult<ScopedPositionsReader<'a>> {
        let postings = self
            .postings
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "cannot open ScopedPositionsReader without Section 2 (POSTINGS)".to_owned(),
                caused_by: None,
            })?;
        let posting_cursor = postings.open_term_cursor(posting_meta)?;
        let pos_reader = self.reader.open_term(pos_meta)?;
        Ok(ScopedPositionsReader {
            postings: posting_cursor,
            pos_reader,
            live_docs: self.live_docs.clone(),
            started: false,
            exhausted: false,
            current_doc: NO_MORE_DOCS,
            current_freq: 0,
        })
    }
}

/// Lockstep postings + positions streaming reader that skips tombstoned and DLS-excluded
/// documents via `next_doc()` + `freq()` summation + `skip_occurrences()` (never desyncs).
#[derive(Debug)]
pub struct ScopedPositionsReader<'a> {
    postings: TermPostingCursor<'a>,
    pos_reader: PositionsReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    started: bool,
    exhausted: bool,
    current_doc: u32,
    current_freq: u32,
}

impl<'a> ScopedPositionsReader<'a> {
    /// Returns the current live document ID, or [`NO_MORE_DOCS`] before start or after EOF.
    #[inline]
    #[must_use]
    pub const fn doc(&self) -> u32 {
        self.current_doc
    }

    /// Returns the current document's term frequency, or `0` before start or after EOF.
    #[inline]
    #[must_use]
    pub const fn freq(&self) -> u32 {
        self.current_freq
    }

    /// Returns the [`IndexOptions`] mode of the opened term.
    #[inline]
    #[must_use]
    pub const fn index_options(&self) -> IndexOptions {
        self.pos_reader.index_options()
    }

    /// Returns the number of unread occurrences remaining for the current document.
    #[inline]
    #[must_use]
    pub const fn remaining_in_doc(&self) -> u32 {
        self.pos_reader.remaining_in_doc()
    }

    /// Returns the effective live-doc mask bound to this reader.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Advances to the next live and DLS-permitted document containing the term.
    pub fn next_doc(&mut self) -> QuorixResult<u32> {
        if self.exhausted {
            return Ok(NO_MORE_DOCS);
        }
        let target = if self.started {
            match self.current_doc.checked_add(1) {
                Some(next) => next,
                None => return Ok(self.finish()),
            }
        } else {
            0
        };
        self.advance_lockstep(target, false)
    }

    /// Advances forward-only to the first live and DLS-permitted document with `doc_id >= target`,
    /// preserving flat occurrence-stream alignment by summing intermediate `freq()` values.
    pub fn advance(&mut self, target: u32) -> QuorixResult<u32> {
        if self.exhausted {
            return Ok(NO_MORE_DOCS);
        }
        if target == NO_MORE_DOCS {
            return Ok(self.finish());
        }
        if self.started && target <= self.current_doc {
            return Ok(self.current_doc);
        }
        self.advance_lockstep(target, false)
    }

    /// Appends all remaining positions for the current live document into `out` without decoding
    /// UTF-16 offset streams.
    pub fn append_current_doc_positions(
        &mut self,
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        if self.current_doc == NO_MORE_DOCS {
            return Ok(());
        }
        self.pos_reader.append_remaining_positions(out)
    }

    /// Reads all positions (without offsets) for `target_doc_id`, appending into `out`.
    /// Returns `Ok(false)` immediately if `target_doc_id` is excluded or does not contain the term.
    pub fn read_doc_positions_into(
        &mut self,
        target_doc_id: u32,
        out: &mut Vec<u32>,
    ) -> QuorixResult<bool> {
        if !self.live_docs.is_live(target_doc_id) {
            return Ok(false);
        }
        self.read_live_doc_positions_into(target_doc_id, out)
    }

    /// Reads all positions (without offsets) for a document the caller has already verified as
    /// live and DLS-permitted at the window level, appending directly into `out`.
    pub fn read_live_doc_positions_into(
        &mut self,
        target_doc_id: u32,
        out: &mut Vec<u32>,
    ) -> QuorixResult<bool> {
        if self.exhausted || target_doc_id == NO_MORE_DOCS {
            return Ok(false);
        }
        let landed = if self.started && target_doc_id <= self.current_doc {
            self.current_doc
        } else {
            self.advance_lockstep(target_doc_id, true)?
        };
        if landed != target_doc_id {
            return Ok(false);
        }
        self.append_current_doc_positions(out)?;
        Ok(true)
    }

    /// Reads the positions of every document set in `candidates` (a bitmask over the 1024-doc window
    /// `[base_doc, base_doc + 1024)`, all of them live and DLS-permitted) and appends them to
    /// `out`, in ascending document order.
    ///
    /// For each candidate bit `rel`, `ranges[rel]` receives `(start, len)` locating the document's
    /// positions in `out`; `len` is `0` when the document does not contain the term. Entries of
    /// non-candidate bits are left untouched.
    ///
    /// For a `DENSE_BITSET` posting list and a 1024-aligned window, the occurrence offset of every
    /// candidate is derived from one decode of the window's term-frequency stream instead of one
    /// cursor advance per document, and the reader is left in the state a per-document read of
    /// the window's last document would leave it in. Other readers fall back to
    /// [`Self::read_live_doc_positions_into`] per candidate.
    pub fn read_window_positions_into(
        &mut self,
        base_doc: u32,
        candidates: &[u64; 16],
        out: &mut Vec<u32>,
        ranges: &mut [(u32, u32); 1024],
    ) -> QuorixResult<()> {
        if candidates.iter().all(|&word| word == 0) {
            return Ok(());
        }
        let dense = (base_doc & 1023) == 0
            && !self.exhausted
            && !(self.started && self.current_doc >= base_doc)
            && matches!(self.postings, TermPostingCursor::DenseBitset(_));
        if dense {
            let mut words = [0_u64; 16];
            let mut tfs = [0_u32; 1024];
            let count = match &self.postings {
                TermPostingCursor::DenseBitset(cursor) => {
                    cursor.window_term_tfs_1024(base_doc, &mut words, &mut tfs)? as usize
                }
                TermPostingCursor::Postings(_) => {
                    return self.read_window_positions_per_doc(base_doc, candidates, out, ranges);
                }
            };
            self.read_window_positions_dense_with_tfs(
                base_doc, candidates, &words, &tfs, count, out, ranges,
            )
        } else {
            self.read_window_positions_per_doc(base_doc, candidates, out, ranges)
        }
    }

    /// Like [`Self::read_window_positions_into`], reusing `predecoded_words`, `predecoded_tfs`,
    /// and `predecoded_count` obtained from [`ScopedDenseBitset::window_term_tfs_1024`] so the
    /// window's `tf` stream is decoded only once.
    #[allow(clippy::too_many_arguments)]
    pub fn read_window_positions_with_tfs(
        &mut self,
        base_doc: u32,
        candidates: &[u64; 16],
        predecoded_words: &[u64; 16],
        predecoded_tfs: &[u32; 1024],
        predecoded_count: usize,
        out: &mut Vec<u32>,
        ranges: &mut [(u32, u32); 1024],
    ) -> QuorixResult<()> {
        if candidates.iter().all(|&word| word == 0) {
            return Ok(());
        }
        let dense = (base_doc & 1023) == 0
            && !self.exhausted
            && !(self.started && self.current_doc >= base_doc)
            && matches!(self.postings, TermPostingCursor::DenseBitset(_));
        if dense {
            self.read_window_positions_dense_with_tfs(
                base_doc,
                candidates,
                predecoded_words,
                predecoded_tfs,
                predecoded_count,
                out,
                ranges,
            )
        } else {
            self.read_window_positions_per_doc(base_doc, candidates, out, ranges)
        }
    }

    fn read_window_positions_per_doc(
        &mut self,
        base_doc: u32,
        candidates: &[u64; 16],
        out: &mut Vec<u32>,
        ranges: &mut [(u32, u32); 1024],
    ) -> QuorixResult<()> {
        for (word_idx, &word) in candidates.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let rel = (word_idx << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let start = out.len();
                self.read_live_doc_positions_into(base_doc + rel as u32, out)?;
                ranges[rel] = position_range(start, out.len())?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_window_positions_dense_with_tfs(
        &mut self,
        base_doc: u32,
        candidates: &[u64; 16],
        words: &[u64; 16],
        tfs: &[u32; 1024],
        count: usize,
        out: &mut Vec<u32>,
        ranges: &mut [(u32, u32); 1024],
    ) -> QuorixResult<()> {
        let start = position_index(out.len())?;
        let mut targets = [0_u64; 16];
        for (word_idx, ((target, &cand), &term)) in targets
            .iter_mut()
            .zip(candidates.iter())
            .zip(words.iter())
            .enumerate()
        {
            *target = cand & term;
            let mut missing = cand & !term;
            while missing != 0 {
                ranges[(word_idx << 6) + missing.trailing_zeros() as usize] = (start, 0);
                missing &= missing - 1;
            }
        }
        if count == 0 || targets.iter().all(|&word| word == 0) {
            return Ok(());
        }

        // Land on the first term document of the window with the same bookkeeping as
        // `advance_lockstep`: unread occurrences of the current document plus every passed
        // document's tf are skipped in the flat occurrence stream.
        let mut pending_skip = u64::from(self.pos_reader.remaining_in_doc());
        let (first_doc, skipped_tf) = self.postings.advance_summing_tf(base_doc);
        pending_skip =
            pending_skip
                .checked_add(skipped_tf)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "position skip count overflowed u64".to_owned(),
                    caused_by: None,
                })?;
        if let Some(err) = self.postings.error().cloned() {
            self.finish();
            return Err(err.into());
        }
        if first_doc == NO_MORE_DOCS {
            self.finish();
            return Ok(());
        }
        let first_rel = words
            .iter()
            .position(|&word| word != 0)
            .map_or(0, |idx| (idx << 6) + words[idx].trailing_zeros() as usize);
        if first_doc != base_doc + first_rel as u32 {
            self.finish();
            return Err(QuorixError::StorageCorruption {
                reason: "dense window term mask disagrees with the posting cursor".to_owned(),
                caused_by: None,
            });
        }
        if pending_skip > 0 {
            self.pos_reader.skip_occurrences(pending_skip)?;
        }

        // Compute candidate occurrence offsets lazily so we avoid materializing an 8 KiB prefix
        // array or decoding non-candidate positions.
        let all_one = tfs[..count].iter().all(|&tf| tf == 1);
        let candidate_docs: u32 = targets.iter().map(|word| word.count_ones()).sum();
        if candidate_docs as usize == count {
            // Every term document in this window is a candidate: decode all positions directly.
            let base = position_index(out.len())?;
            self.pos_reader
                .append_window_positions(&tfs[..count], out)?;
            position_index(out.len())?;
            let mut at = base;
            let mut rank = 0_usize;
            for (word_idx, &term_word) in words.iter().enumerate() {
                let mut bits = term_word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let tf = tfs[rank];
                    ranges[(word_idx << 6) + bit] = (at, tf);
                    at += tf;
                    rank += 1;
                }
            }
        } else {
            // Gather only candidate runs using a stack-buffered single-pass decoder; non-candidate
            // docs never incur prefix sums or writes into `out`.
            let mut runs = self.pos_reader.take_run_buffer();
            let mut at = out.len() as u64;
            let mut rank_base = 0_usize;
            let mut cur_rank = 0_usize;
            let mut cur_occ = 0_u64;
            for (word_idx, &term_word) in words.iter().enumerate() {
                let mut bits = targets[word_idx];
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    let rank = rank_base + (term_word & ((1_u64 << bit) - 1)).count_ones() as usize;
                    let start_occ = if all_one {
                        rank as u64
                    } else {
                        while cur_rank < rank {
                            cur_occ += u64::from(tfs[cur_rank]);
                            cur_rank += 1;
                        }
                        cur_occ
                    };
                    let tf = tfs[rank];
                    runs.push((start_occ, tf));
                    ranges[(word_idx << 6) + bit as usize] = (at as u32, tf);
                    at += u64::from(tf);
                }
                rank_base += term_word.count_ones() as usize;
            }
            if at > u64::from(u32::MAX) {
                self.pos_reader.return_run_buffer(runs);
                return Err(QuorixError::StorageCorruption {
                    reason: "window position buffer exceeds u32 range".to_owned(),
                    caused_by: None,
                });
            }
            let window_total = if all_one {
                count as u64
            } else {
                while cur_rank < count {
                    cur_occ += u64::from(tfs[cur_rank]);
                    cur_rank += 1;
                }
                cur_occ
            };
            let result = self.pos_reader.append_window_runs(&runs, window_total, out);
            self.pos_reader.return_run_buffer(runs);
            result?;
            position_index(out.len())?;
        }

        // Every branch consumed the window's occurrences; park the posting cursor on its last
        // term document, so the next window starts with an empty gap.
        let last_rel = words.iter().rposition(|&word| word != 0).map_or(0, |idx| {
            (idx << 6) + 63 - words[idx].leading_zeros() as usize
        });
        let last_doc = base_doc + last_rel as u32;
        let landed = self.postings.advance(last_doc);
        if let Some(err) = self.postings.error().cloned() {
            self.finish();
            return Err(err.into());
        }
        if landed != last_doc {
            self.finish();
            return Err(QuorixError::StorageCorruption {
                reason: "dense window cursor failed to land on the last term document".to_owned(),
                caused_by: None,
            });
        }
        self.started = true;
        self.current_doc = last_doc;
        self.current_freq = tfs[count - 1];
        Ok(())
    }

    /// Decodes the next occurrence in the current live document.
    pub fn next_occurrence(&mut self) -> Result<Option<PositionOccurrence>, PositionsError> {
        if self.current_doc == NO_MORE_DOCS {
            return Ok(None);
        }
        self.pos_reader.next_occurrence()
    }

    /// Clears `out` and appends all remaining occurrences for the current live document.
    pub fn collect_current_doc_occurrences(
        &mut self,
        out: &mut Vec<PositionOccurrence>,
    ) -> Result<(), PositionsError> {
        out.clear();
        if self.current_doc == NO_MORE_DOCS {
            return Ok(());
        }
        out.reserve(self.pos_reader.remaining_in_doc() as usize);
        while let Some(occ) = self.pos_reader.next_occurrence()? {
            out.push(occ);
        }
        Ok(())
    }

    /// Reads all occurrences for `target_doc_id` if it is live, DLS-permitted, and contains the
    /// term. Returns `Ok(false)` immediately without touching streams for excluded documents.
    pub fn read_doc_occurrences(
        &mut self,
        target_doc_id: u32,
        out: &mut Vec<PositionOccurrence>,
    ) -> QuorixResult<bool> {
        out.clear();
        if !self.live_docs.is_live(target_doc_id) {
            return Ok(false);
        }
        let landed = self.advance(target_doc_id)?;
        if landed != target_doc_id {
            return Ok(false);
        }
        self.collect_current_doc_occurrences(out)?;
        Ok(true)
    }

    fn advance_lockstep(&mut self, target: u32, target_is_known_live: bool) -> QuorixResult<u32> {
        // Carry over unread occurrences from the previously opened live document.
        let mut pending_skip = u64::from(self.pos_reader.remaining_in_doc());

        // CRITICAL: Never call raw `advance()` here; `advance_summing_tf` accounts for every
        // passed document's term frequency in `pending_skip` (popcount / window-tf sums for dense
        // bitsets) so Section 3 never desyncs.
        let (mut doc, skipped_tf) = self.postings.advance_summing_tf(target);
        pending_skip =
            pending_skip
                .checked_add(skipped_tf)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "position skip count overflowed u64".to_owned(),
                    caused_by: None,
                })?;
        if let Some(err) = self.postings.error().cloned() {
            self.finish();
            return Err(err.into());
        }

        loop {
            if doc == NO_MORE_DOCS {
                return Ok(self.finish());
            }
            let freq = self.postings.freq();
            if let Some(err) = self.postings.error().cloned() {
                self.finish();
                return Err(err.into());
            }
            if doc >= target
                && ((target_is_known_live && doc == target) || self.live_docs.is_live(doc))
            {
                if pending_skip > 0 {
                    self.pos_reader.skip_occurrences(pending_skip)?;
                }
                self.pos_reader.begin_doc(freq);
                self.started = true;
                self.current_doc = doc;
                self.current_freq = freq;
                return Ok(doc);
            }
            pending_skip = pending_skip.checked_add(u64::from(freq)).ok_or_else(|| {
                QuorixError::StorageCorruption {
                    reason: "position skip count overflowed u64".to_owned(),
                    caused_by: None,
                }
            })?;
            doc = self.postings.next_doc();
            if let Some(err) = self.postings.error().cloned() {
                self.finish();
                return Err(err.into());
            }
        }
    }

    #[inline]
    fn finish(&mut self) -> u32 {
        self.exhausted = true;
        self.current_doc = NO_MORE_DOCS;
        self.current_freq = 0;
        NO_MORE_DOCS
    }
}

#[inline]
fn position_index(len: usize) -> QuorixResult<u32> {
    u32::try_from(len).map_err(|_| QuorixError::StorageCorruption {
        reason: "window position buffer exceeds u32 range".to_owned(),
        caused_by: None,
    })
}

#[inline]
fn position_range(start: usize, end: usize) -> QuorixResult<(u32, u32)> {
    Ok((position_index(start)?, position_index(end - start)?))
}

enum ScopedDocValuesInner<'a> {
    Numeric(NumericColumnReader<'a>),
    SortedKeyword(SortedKeywordColumnReader<'a>),
}

/// Strictly scoped view over a Section 4 (`DOC_VALUES`) numeric or sorted-keyword column.
///
/// Automatically intersects every batch/range/ordinal operation with `EffectiveLiveDocs`,
/// masks excluded per-doc lookups to empty, and never exposes raw slices or raw dictionaries.
pub struct ScopedDocValues<'a> {
    inner: ScopedDocValuesInner<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    dls_active: bool,
    /// `scaling_factor` of a `scaled_float` column stored as `round(value * factor)` longs.
    ///
    /// When set, [`Self::column_kind`] reports [`ColumnKind::NumericF64`] and every `f64`
    /// accessor returns the decoded `stored * (1.0 / factor)`; the `i64` accessors keep
    /// returning the stored longs for the predicate and sort paths.
    scale: Option<f64>,
    /// Aggregation view of a `date_nanos` column: [`Self::column_kind`] reports
    /// [`ColumnKind::DateMillis`] and the `i64` read accessors return epoch milliseconds
    /// (stored nanoseconds floor-divided by one million).
    nanos_as_millis: bool,
    /// Replaces every keyword value this view hands out (field masking).
    value_mask: Option<ValueMask>,
    /// Lazy masked-byte ordinal table built on first ordinal access when `value_mask` is set.
    masked_dict: OnceLock<Arc<MaskedDict>>,
    /// Canonical key of `value_mask` used with `segment_masked_dicts` / `request_masked_dicts`.
    masked_dict_key: Option<String>,
    /// Segment-scoped cache shared across non-DLS requests on the same segment snapshot.
    segment_masked_dicts: Option<Arc<MaskedDictCache>>,
    /// Request-scoped cache used when DLS is active so ordinal counts never cross users.
    request_masked_dicts: Option<Arc<MaskedDictCache>>,
    /// Optional circuit breaker registry charged before building a [`MaskedDict`].
    breakers: Option<CircuitBreakerRegistry>,
}

/// Flat-arena masked ordinal dictionary built for one `(segment, field, mask)` combination.
pub struct MaskedDict {
    /// Indexed by raw ordinal; `u32::MAX` for ordinals not referenced by any live document.
    raw_to_masked: Vec<u32>,
    /// Concatenated distinct masked terms in strictly ascending byte order.
    arena: Vec<u8>,
    /// Byte offsets into `arena`; length is `term_count + 1`.
    offsets: Vec<u64>,
    /// Fielddata breaker reservation held for the lifetime of this dictionary.
    _reservation: Option<MemoryReservation>,
}

impl std::fmt::Debug for MaskedDict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskedDict")
            .field("raw_ords", &self.raw_to_masked.len())
            .field("unique_terms", &self.term_count())
            .field("arena_bytes", &self.arena.len())
            .finish()
    }
}

impl MaskedDict {
    #[inline]
    fn term_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn term(&self, ord: u32) -> Option<&[u8]> {
        let idx = ord as usize;
        let start = *self.offsets.get(idx)? as usize;
        let end = *self.offsets.get(idx + 1)? as usize;
        self.arena.get(start..end)
    }

    /// Approximate heap bytes retained by this dictionary.
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        self.raw_to_masked
            .len()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(self.arena.len())
            .saturating_add(
                self.offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
    }
}

type MaskedDictKey = (FieldId, String);
type MaskedDictSlot = Arc<Mutex<Option<Arc<MaskedDict>>>>;

/// Segment-side cache storing [`MaskedDict`] instances keyed by `(FieldId, mask_key)`.
///
/// Allocates nothing until a masked keyword column actually builds an ordinal dictionary, and
/// drops all cached dictionaries (and their circuit-breaker reservations) with the segment.
#[derive(Debug, Default)]
pub struct MaskedDictCache {
    entries: OnceLock<Mutex<hashbrown::HashMap<MaskedDictKey, MaskedDictSlot>>>,
}

impl MaskedDictCache {
    /// Creates an empty, zero-allocation cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: OnceLock::new(),
        }
    }

    /// Approximate retained bytes across all cached dictionaries.
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let Some(map) = self.entries.get() else {
            return 0;
        };
        let Ok(guard) = map.lock() else {
            return 0;
        };
        guard
            .values()
            .filter_map(|slot| {
                slot.lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(|d| d.approx_bytes()))
            })
            .fold(0usize, usize::saturating_add)
    }

    /// Returns the cached dictionary for `key`, or runs `build` once per key (never caching errors).
    fn get_or_build(
        &self,
        key: MaskedDictKey,
        build: impl FnOnce() -> Result<MaskedDict, DocValuesError>,
    ) -> Result<Arc<MaskedDict>, DocValuesError> {
        let map = self.entries.get_or_init(Mutex::default);
        let slot = {
            let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                guard
                    .entry(key)
                    .or_insert_with(|| Arc::new(Mutex::new(None))),
            )
        };
        let mut cell = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cell.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let built = Arc::new(build()?);
        *cell = Some(Arc::clone(&built));
        Ok(built)
    }
}

fn to_dv_breaker_err(err: QuorixError) -> DocValuesError {
    match err {
        QuorixError::CircuitBreaking {
            reason,
            bytes_wanted,
            bytes_limit,
            durability,
        } => DocValuesError::CircuitBreaking {
            reason,
            bytes_wanted,
            bytes_limit,
            durability,
        },
        other => DocValuesError::Io {
            reason: other.to_string(),
        },
    }
}

struct MaskedDictBreaker {
    reservation: Option<MemoryReservation>,
    charged: u64,
}

impl MaskedDictBreaker {
    fn reserve(
        breakers: Option<&CircuitBreakerRegistry>,
        initial_bytes: u64,
    ) -> Result<Self, DocValuesError> {
        let Some(breakers) = breakers else {
            return Ok(Self {
                reservation: None,
                charged: 0,
            });
        };
        if initial_bytes == 0 {
            return Ok(Self {
                reservation: Some(
                    breakers
                        .reserve(BreakerKind::Fielddata, 0)
                        .map_err(to_dv_breaker_err)?,
                ),
                charged: 0,
            });
        }
        let res = breakers
            .reserve(BreakerKind::Fielddata, initial_bytes)
            .map_err(to_dv_breaker_err)?;
        Ok(Self {
            reservation: Some(res),
            charged: initial_bytes,
        })
    }

    fn ensure(&mut self, needed_bytes: u64) -> Result<(), DocValuesError> {
        const CHUNK: u64 = 1024 * 1024;
        if needed_bytes <= self.charged {
            return Ok(());
        }
        let Some(res) = self.reservation.as_mut() else {
            return Ok(());
        };
        let delta = (needed_bytes - self.charged).max(CHUNK);
        res.grow(delta).map_err(to_dv_breaker_err)?;
        self.charged = self.charged.saturating_add(delta);
        Ok(())
    }

    fn finish(mut self, retained_bytes: u64) -> Option<MemoryReservation> {
        let mut res = self.reservation.take()?;
        if self.charged > retained_bytes {
            res.shrink(self.charged - retained_bytes);
        }
        Some(res)
    }
}

fn build_masked_dict(
    kw: &SortedKeywordColumnReader<'_>,
    live_docs: &EffectiveLiveDocs<'_>,
    mask: &ValueMask,
    breakers: Option<&CircuitBreakerRegistry>,
) -> Result<MaskedDict, DocValuesError> {
    let term_count = kw.term_count() as usize;
    if term_count == 0 {
        return Ok(MaskedDict {
            raw_to_masked: Vec::new(),
            arena: Vec::new(),
            offsets: vec![0],
            _reservation: None,
        });
    }
    let words = term_count.div_ceil(64);
    let mut live_bits = vec![0u64; words];
    let live_count = if matches!(live_docs, EffectiveLiveDocs::AllLive { .. }) {
        live_bits.fill(u64::MAX);
        if let Some(last) = live_bits.last_mut() {
            let rem = term_count & 63;
            if rem != 0 {
                *last = (1u64 << rem) - 1;
            }
        }
        term_count
    } else {
        let limit = kw.doc_count().min(live_docs.max_doc());
        let mut base_doc = 0u32;
        let mut seen = 0usize;
        while base_doc < limit {
            let mut eff = [0u64; SELECTION_MASK_WORDS];
            if live_docs.fill_selection_mask_1024(base_doc, &mut eff) > 0 {
                kw.for_each_batch_1024_ordinals(base_doc, &eff, |_doc, ord| {
                    let idx = ord as usize;
                    if let Some(w) = live_bits.get_mut(idx >> 6) {
                        let bit = 1u64 << (idx & 63);
                        if (*w & bit) == 0 {
                            *w |= bit;
                            seen += 1;
                        }
                    }
                })?;
            }
            let Some(next) = base_doc.checked_add(SELECTION_MASK_DOCS) else {
                break;
            };
            base_doc = next;
        }
        seen
    };

    if live_count == 0 {
        return Ok(MaskedDict {
            raw_to_masked: Vec::new(),
            arena: Vec::new(),
            offsets: vec![0],
            _reservation: None,
        });
    }

    // Reserve working memory against the fielddata breaker before allocating the dictionary.
    let initial_unique = live_count.min(4096);
    let raw_map_bytes = term_count.saturating_mul(std::mem::size_of::<u32>()) as u64;
    let initial_bytes = raw_map_bytes
        .saturating_add(words.saturating_mul(8) as u64)
        .saturating_add(initial_unique.saturating_mul(24) as u64);
    let mut accounting = MaskedDictBreaker::reserve(breakers, initial_bytes)?;

    let mut raw_to_temp = vec![u32::MAX; term_count];
    let mut temp_arena: Vec<u8> = Vec::with_capacity(initial_unique.saturating_mul(16));
    let mut temp_offsets: Vec<u64> = Vec::with_capacity(initial_unique + 1);
    temp_offsets.push(0);
    let mut unique_table: HashTable<u32> = HashTable::with_capacity(initial_unique);
    let mut unique_hashes: Vec<u64> = Vec::with_capacity(initial_unique);

    let mut raw_buf = Vec::new();
    for (word_idx, mut word) in live_bits.into_iter().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let raw_ord = (word_idx << 6) + bit;
            kw.dict().decode_ord_into(raw_ord as u32, &mut raw_buf)?;
            let masked = mask(&raw_buf);
            let hash = xxhash_rust::xxh3::xxh3_64(&masked);
            let temp_id = if let Some(&existing) = unique_table.find(hash, |&id| {
                let s = temp_offsets[id as usize] as usize;
                let e = temp_offsets[id as usize + 1] as usize;
                temp_arena[s..e] == masked[..]
            }) {
                existing
            } else {
                let id = u32::try_from(unique_hashes.len()).map_err(|_| {
                    DocValuesError::LayoutOverflow {
                        reason: "masked dictionary exceeded u32::MAX unique terms",
                    }
                })?;
                let next_end = temp_arena.len().saturating_add(masked.len());
                let needed =
                    raw_map_bytes
                        .saturating_add(next_end as u64)
                        .saturating_add(
                            temp_offsets.len().saturating_add(1).saturating_mul(8) as u64
                        )
                        .saturating_add(
                            unique_hashes.len().saturating_add(1).saturating_mul(16) as u64
                        );
                accounting.ensure(needed)?;
                temp_arena.extend_from_slice(&masked);
                temp_offsets.push(temp_arena.len() as u64);
                unique_hashes.push(hash);
                let table_hashes = &unique_hashes;
                unique_table.insert_unique(hash, id, |&other| table_hashes[other as usize]);
                id
            };
            raw_to_temp[raw_ord] = temp_id;
        }
    }

    let unique_count = unique_hashes.len();
    drop(unique_table);
    drop(unique_hashes);

    // Sort unique ids by their masked byte slices and pack them into the final flat arena.
    let mut order: Vec<u32> = (0..unique_count as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        let sa = temp_offsets[a as usize] as usize;
        let ea = temp_offsets[a as usize + 1] as usize;
        let sb = temp_offsets[b as usize] as usize;
        let eb = temp_offsets[b as usize + 1] as usize;
        temp_arena[sa..ea].cmp(&temp_arena[sb..eb])
    });

    let retained_bytes = raw_map_bytes
        .saturating_add(temp_arena.len() as u64)
        .saturating_add(unique_count.saturating_add(1).saturating_mul(8) as u64);
    accounting.ensure(retained_bytes)?;

    let mut arena = Vec::with_capacity(temp_arena.len());
    let mut offsets = Vec::with_capacity(unique_count + 1);
    offsets.push(0);
    let mut temp_to_sorted = vec![0u32; unique_count];
    for (sorted_ord, temp_id) in order.into_iter().enumerate() {
        let s = temp_offsets[temp_id as usize] as usize;
        let e = temp_offsets[temp_id as usize + 1] as usize;
        arena.extend_from_slice(&temp_arena[s..e]);
        offsets.push(arena.len() as u64);
        temp_to_sorted[temp_id as usize] = sorted_ord as u32;
    }
    drop(temp_arena);
    drop(temp_offsets);

    for slot in &mut raw_to_temp {
        if *slot != u32::MAX {
            *slot = temp_to_sorted[*slot as usize];
        }
    }

    let reservation = accounting.finish(retained_bytes);
    Ok(MaskedDict {
        raw_to_masked: raw_to_temp,
        arena,
        offsets,
        _reservation: reservation,
    })
}

/// Rewrites a keyword value before it leaves a [`ScopedDocValues`].
pub type ValueMask = Arc<dyn Fn(&[u8]) -> Vec<u8> + Send + Sync>;

impl<'a> ScopedDocValues<'a> {
    #[inline]
    pub(crate) const fn new_numeric(
        reader: NumericColumnReader<'a>,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Self {
        Self {
            inner: ScopedDocValuesInner::Numeric(reader),
            live_docs,
            dls_active,
            scale: None,
            nanos_as_millis: false,
            value_mask: None,
            masked_dict: OnceLock::new(),
            masked_dict_key: None,
            segment_masked_dicts: None,
            request_masked_dicts: None,
            breakers: None,
        }
    }

    #[inline]
    pub(crate) const fn new_sorted_keyword(
        reader: SortedKeywordColumnReader<'a>,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Self {
        Self {
            inner: ScopedDocValuesInner::SortedKeyword(reader),
            live_docs,
            dls_active,
            scale: None,
            nanos_as_millis: false,
            value_mask: None,
            masked_dict: OnceLock::new(),
            masked_dict_key: None,
            segment_masked_dicts: None,
            request_masked_dicts: None,
            breakers: None,
        }
    }

    /// Marks this numeric column as a `scaled_float` with the mapped `scaling_factor`, so the
    /// `f64` accessors return decoded values.
    #[must_use]
    pub(crate) fn with_scaling_factor(mut self, scaling_factor: f64) -> Self {
        if self.is_numeric() && scaling_factor.is_finite() && scaling_factor > 0.0 {
            self.scale = Some(scaling_factor);
        }
        self
    }

    /// Turns this `date_nanos` column into its millisecond aggregation view.
    #[must_use]
    pub fn with_nanos_as_millis(mut self) -> Self {
        if matches!(self.raw_column_kind(), ColumnKind::NumericI64) {
            self.nanos_as_millis = true;
        }
        self
    }

    /// Makes a keyword column hand out `mask(value)` instead of the stored value. Ordinals are
    /// remapped to the ascending, deduplicated order of the masked bytes; a term cannot be looked
    /// up by its stored text.
    #[must_use]
    pub fn with_value_mask(mut self, mask: ValueMask) -> Self {
        self.value_mask = Some(mask);
        self.masked_dict = OnceLock::new();
        self.masked_dict_key = None;
        self.segment_masked_dicts = None;
        self.request_masked_dicts = None;
        self.breakers = None;
        self
    }

    /// Variant of [`Self::with_value_mask`] that caches the built [`MaskedDict`] beside the
    /// segment (for non-DLS views) or per request (when DLS is active) and charges its memory
    /// against `breakers` before building.
    #[must_use]
    pub fn with_value_mask_cached(
        mut self,
        mask: ValueMask,
        mask_key: String,
        segment_cache: Arc<MaskedDictCache>,
        request_cache: Arc<MaskedDictCache>,
        breakers: Option<CircuitBreakerRegistry>,
    ) -> Self {
        self.value_mask = Some(mask);
        self.masked_dict = OnceLock::new();
        self.masked_dict_key = Some(mask_key);
        self.segment_masked_dicts = Some(segment_cache);
        self.request_masked_dicts = Some(request_cache);
        self.breakers = breakers;
        self
    }

    fn masked_dict(
        &self,
        kw: &SortedKeywordColumnReader<'_>,
        mask: &ValueMask,
    ) -> Result<&MaskedDict, DocValuesError> {
        if let Some(dict) = self.masked_dict.get() {
            return Ok(dict.as_ref());
        }
        let built = if let Some(mask_key) = &self.masked_dict_key {
            let cache = if self.dls_active {
                self.request_masked_dicts.as_deref()
            } else {
                self.segment_masked_dicts.as_deref()
            };
            if let Some(cache) = cache {
                cache.get_or_build((self.field_id(), mask_key.clone()), || {
                    build_masked_dict(kw, &self.live_docs, mask, self.breakers.as_ref())
                })?
            } else {
                Arc::new(build_masked_dict(
                    kw,
                    &self.live_docs,
                    mask,
                    self.breakers.as_ref(),
                )?)
            }
        } else {
            Arc::new(build_masked_dict(
                kw,
                &self.live_docs,
                mask,
                self.breakers.as_ref(),
            )?)
        };
        Ok(self.masked_dict.get_or_init(|| built).as_ref())
    }

    fn masked(&self, mut value: Vec<u8>) -> Vec<u8> {
        if let Some(mask) = &self.value_mask {
            value = mask(&value);
        }
        value
    }

    /// Returns the `scaling_factor` when this column holds `scaled_float` longs.
    #[must_use]
    pub const fn scaling_factor(&self) -> Option<f64> {
        self.scale
    }

    /// Returns this column's [`FieldId`].
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        match &self.inner {
            ScopedDocValuesInner::Numeric(r) => r.field_id(),
            ScopedDocValuesInner::SortedKeyword(r) => r.field_id(),
        }
    }

    /// Returns this column's value-domain [`ColumnKind`]: [`ColumnKind::NumericF64`] for a
    /// `scaled_float` column, whose `f64` accessors decode the stored longs.
    #[must_use]
    pub const fn column_kind(&self) -> ColumnKind {
        match &self.inner {
            ScopedDocValuesInner::Numeric(_) if self.scale.is_some() => ColumnKind::NumericF64,
            ScopedDocValuesInner::Numeric(_) if self.nanos_as_millis => ColumnKind::DateMillis,
            ScopedDocValuesInner::Numeric(r) => r.column_kind(),
            ScopedDocValuesInner::SortedKeyword(_) => ColumnKind::SortedKeyword,
        }
    }

    /// Returns the stored [`ColumnKind`]: [`ColumnKind::NumericI64`] for a `scaled_float`
    /// column. Predicate and sort paths that work on the stored longs match on this kind.
    #[must_use]
    pub const fn raw_column_kind(&self) -> ColumnKind {
        match &self.inner {
            ScopedDocValuesInner::Numeric(r) => r.column_kind(),
            ScopedDocValuesInner::SortedKeyword(_) => ColumnKind::SortedKeyword,
        }
    }

    /// Returns `true` if this column stores multiple values per document.
    #[must_use]
    pub const fn is_multi_valued(&self) -> bool {
        match &self.inner {
            ScopedDocValuesInner::Numeric(r) => r.is_multi_valued(),
            ScopedDocValuesInner::SortedKeyword(r) => r.is_multi_valued(),
        }
    }

    /// Returns `true` if this view wraps a numeric, date, or boolean column.
    #[must_use]
    pub const fn is_numeric(&self) -> bool {
        matches!(self.inner, ScopedDocValuesInner::Numeric(_))
    }

    /// Returns `true` if this view wraps a front-coded sorted keyword column.
    #[must_use]
    pub const fn is_sorted_keyword(&self) -> bool {
        matches!(self.inner, ScopedDocValuesInner::SortedKeyword(_))
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    fn as_numeric(
        &self,
        expected: &'static str,
    ) -> Result<&NumericColumnReader<'a>, DocValuesError> {
        match &self.inner {
            ScopedDocValuesInner::Numeric(r) => Ok(r),
            ScopedDocValuesInner::SortedKeyword(kw) => Err(DocValuesError::ColumnKindMismatch {
                field_id: kw.field_id().as_u32(),
                expected,
                found: ColumnKind::SortedKeyword,
            }),
        }
    }

    fn as_sorted_keyword(&self) -> Result<&SortedKeywordColumnReader<'a>, DocValuesError> {
        match &self.inner {
            ScopedDocValuesInner::SortedKeyword(kw) => Ok(kw),
            ScopedDocValuesInner::Numeric(r) => Err(DocValuesError::ColumnKindMismatch {
                field_id: r.field_id().as_u32(),
                expected: "sorted_keyword",
                found: r.column_kind(),
            }),
        }
    }

    /// Returns all `i64`/`DateMillis` values for `doc_id` (empty if excluded).
    pub fn iter_doc_values_i64(&self, doc_id: u32) -> Result<DocValuesIter<i64>, DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(DocValuesIter::empty());
        }
        let values = reader.iter_doc_values_i64(doc_id)?;
        if self.nanos_as_millis {
            return Ok(DocValuesIter::many(
                values.map(|v| v.div_euclid(1_000_000)).collect(),
            ));
        }
        Ok(values)
    }

    /// Returns all `u64` values for `doc_id` (empty if excluded).
    pub fn iter_doc_values_u64(&self, doc_id: u32) -> Result<DocValuesIter<u64>, DocValuesError> {
        let reader = self.as_numeric("numeric_u64")?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(DocValuesIter::empty());
        }
        reader.iter_doc_values_u64(doc_id)
    }

    /// Returns all `f64` values for `doc_id` (empty if excluded).
    pub fn iter_doc_values_f64(&self, doc_id: u32) -> Result<DocValuesIter<f64>, DocValuesError> {
        let reader = self.as_numeric("numeric_f64")?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(DocValuesIter::empty());
        }
        if let Some(sf) = self.scale {
            return Ok(match reader.iter_doc_values_i64(doc_id)? {
                DocValuesIter::Empty => DocValuesIter::empty(),
                DocValuesIter::Single(v) => v.map_or_else(DocValuesIter::empty, |v| {
                    DocValuesIter::single(decode_scaled_float(v, sf))
                }),
                DocValuesIter::Many(it) => {
                    DocValuesIter::many(it.map(|v| decode_scaled_float(v, sf)).collect())
                }
            });
        }
        reader.iter_doc_values_f64(doc_id)
    }

    /// Returns all `bool` values for `doc_id` (empty if excluded).
    pub fn iter_doc_values_bool(&self, doc_id: u32) -> Result<DocValuesIter<bool>, DocValuesError> {
        let reader = self.as_numeric("boolean")?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(DocValuesIter::empty());
        }
        reader.iter_doc_values_bool(doc_id)
    }

    /// Returns `true` when neither deletions nor DLS exclude any document in this view.
    #[must_use]
    #[inline]
    pub const fn is_all_live(&self) -> bool {
        matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. })
    }

    /// Classifies the 1024-aligned window at `base_doc` against the inclusive sortable range
    /// `[lo_sortable, hi_sortable]` without exposing raw window bounds.
    #[must_use]
    #[inline]
    pub fn window_range_relation(
        &self,
        base_doc: u32,
        lo_sortable: u64,
        hi_sortable: u64,
    ) -> crate::doc_values::WindowRangeRelation {
        if self.scale.is_some() || self.nanos_as_millis {
            return crate::doc_values::WindowRangeRelation::Unknown;
        }
        let ScopedDocValuesInner::Numeric(reader) = &self.inner else {
            return crate::doc_values::WindowRangeRelation::Unknown;
        };
        let Some(bounds) = reader.window_bounds(base_doc) else {
            return crate::doc_values::WindowRangeRelation::Unknown;
        };
        bounds.range_relation(lo_sortable, hi_sortable)
    }

    /// Writes the effective live+present mask for the 1024-aligned window at `base_doc` without
    /// decoding values. Returns `Ok(None)` when unaligned or non-numeric/multi-valued.
    pub fn fill_present_words_1024(
        &self,
        base_doc: u32,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<Option<u32>, DocValuesError> {
        let ScopedDocValuesInner::Numeric(reader) = &self.inner else {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(None);
        };
        if reader.is_multi_valued() {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(None);
        }
        let Some(raw_count) = reader.fill_present_words_1024(base_doc, out_mask)? else {
            return Ok(None);
        };
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return Ok(Some(raw_count));
        }
        let mut live = [0_u64; SELECTION_MASK_WORDS];
        if self.live_docs.fill_selection_mask_1024(base_doc, &mut live) == 0 {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(Some(0));
        }
        let mut active = 0_u32;
        for (dst, &l) in out_mask.iter_mut().zip(live.iter()) {
            *dst &= l;
            active += dst.count_ones();
        }
        Ok(Some(active))
    }

    /// Returns whether the 1024-doc window starting at `base_doc` can contain any document that
    /// beats a full Top-K bottom `(bottom_sortable, bottom_seg, bottom_doc)` for a single-field
    /// numeric/date sort.
    ///
    /// Returns `true` conservatively when bounds are unavailable, `base_doc` is unaligned, or
    /// when `missing_first` is `true` and the window contains missing documents. Raw bounds are
    /// never exposed outside `quorix-index`.
    #[must_use]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn window_can_beat_sort_bottom(
        &self,
        base_doc: u32,
        desc: bool,
        missing_first: bool,
        bottom_sortable: u64,
        seg_idx: usize,
        bottom_seg: usize,
        bottom_doc: u32,
    ) -> bool {
        let ScopedDocValuesInner::Numeric(reader) = &self.inner else {
            return true;
        };
        let Some(bounds) = reader.window_bounds(base_doc) else {
            return true;
        };
        bounds.can_beat_bottom(
            desc,
            missing_first,
            bottom_sortable,
            seg_idx,
            base_doc,
            bottom_seg,
            bottom_doc,
        )
    }

    /// Returns `true` conservatively when any document in `[base_doc, base_doc + 1024)` may
    /// compare at or after `cursor_sortable` (`None` means `Missing`).
    #[must_use]
    #[inline]
    pub fn window_can_follow_cursor(
        &self,
        base_doc: u32,
        desc: bool,
        missing_first: bool,
        cursor_sortable: Option<u64>,
    ) -> bool {
        let ScopedDocValuesInner::Numeric(reader) = &self.inner else {
            return true;
        };
        let Some(bounds) = reader.window_bounds(base_doc) else {
            return true;
        };
        bounds.can_follow_cursor(desc, missing_first, cursor_sortable)
    }

    /// Extracts up to 1024 single-valued `i64`/`DateMillis` entries masked by `live_docs`.
    pub fn extract_batch_1024_i64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [i64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        let n = reader.extract_batch_1024_i64(base_doc, &eff_mask, out_presence, out_values)?;
        if self.nanos_as_millis {
            for v in out_values.iter_mut() {
                *v = v.div_euclid(1_000_000);
            }
        }
        Ok(n)
    }

    /// Counts values of a single-valued `i64`/`DateMillis` 1024-aligned window masked by
    /// `live_docs` directly from `Const` or `TableDict` encodings without expanding per-document
    /// values. Returns `Ok(None)` when the window is unaligned or uses another encoding.
    pub fn accumulate_terms_batch_1024_i64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u32>, DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        let nanos = self.nanos_as_millis;
        reader.accumulate_terms_batch_1024_i64(base_doc, &eff_mask, |v, count| {
            let mapped = if nanos { v.div_euclid(1_000_000) } else { v };
            on_value(mapped, count);
        })
    }

    /// Emits precomputed segment-level `(value, count)` pairs for a single-valued
    /// `i64`/`DateMillis` column when no deletions or DLS are active and every block is `CONST`,
    /// `ALL_MISSING`, or `TABLE_DICT`.
    pub fn accumulate_segment_terms_i64(
        &self,
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u64>, DocValuesError> {
        if !self.is_all_live() {
            return Ok(None);
        }
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let nanos = self.nanos_as_millis;
        reader.accumulate_segment_terms_i64(|v, count| {
            let mapped = if nanos { v.div_euclid(1_000_000) } else { v };
            on_value(mapped, count);
        })
    }

    /// Emits precomputed `(value, count)` pairs for the full 4096-doc block `block_idx` when no
    /// deletions or DLS are active and the block is `CONST`, `ALL_MISSING`, or `TABLE_DICT`.
    pub fn accumulate_block_terms_i64(
        &self,
        block_idx: usize,
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u64>, DocValuesError> {
        if !self.is_all_live() {
            return Ok(None);
        }
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let nanos = self.nanos_as_millis;
        reader.accumulate_block_terms_i64(block_idx, |v, count| {
            let mapped = if nanos { v.div_euclid(1_000_000) } else { v };
            on_value(mapped, count);
        })
    }

    /// Walks a sorted single-valued `i64`/`DateMillis` column in O(buckets * log(windows)) when no
    /// deletions or DLS are active, emitting full uniform bucket counts and reporting only
    /// crossing windows. Returns `Ok(false)` when inapplicable.
    pub fn for_each_sorted_fixed_bucket_runs_i64(
        &self,
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
        on_bucket: impl FnMut(i64, u64),
        on_crossing_window: impl FnMut(u32),
    ) -> Result<bool, DocValuesError> {
        if !self.is_all_live() || self.scale.is_some() || self.nanos_as_millis {
            return Ok(false);
        }
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        reader.for_each_sorted_fixed_bucket_runs_i64(
            interval_ms,
            offset_ms,
            hard_bounds,
            on_bucket,
            on_crossing_window,
        )
    }

    /// Counts live, present documents in the 1024-aligned window at `base_doc` when every value
    /// falls into one or two adjacent fixed-interval UTC buckets, splitting two-bucket windows via
    /// SIMD comparison directly on packed quotients.
    pub fn count_one_or_two_buckets_window_i64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
    ) -> Result<Option<crate::doc_values::TwoBucketCounts>, DocValuesError> {
        if self.scale.is_some() || self.nanos_as_millis {
            return Ok(None);
        }
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        if self.is_all_live() {
            return reader.count_one_or_two_buckets_window_i64(
                base_doc,
                caller_mask,
                interval_ms,
                offset_ms,
                hard_bounds,
            );
        }
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(Some(((0, 0), (0, 0))));
        }
        reader.count_one_or_two_buckets_window_i64(
            base_doc,
            &eff_mask,
            interval_ms,
            offset_ms,
            hard_bounds,
        )
    }

    /// Counts live, present documents of the 1024-aligned window at `base_doc` selected by
    /// `caller_mask` without decoding values, when the window's value range lies inside one
    /// bucket of `bucket_of`.
    ///
    /// Returns `Ok(None)` when the shortcut does not apply; the caller then decodes the window
    /// with [`Self::extract_batch_1024_i64`]. The stored value range is never returned.
    pub fn count_uniform_window_i64<B: Copy + PartialEq>(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        bucket_of: impl Fn(i64) -> Option<B>,
    ) -> Result<Option<(B, u32)>, DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        if self.nanos_as_millis {
            return Ok(None);
        }
        let Some(bucket) = reader.uniform_window_bucket_i64(base_doc, bucket_of)? else {
            return Ok(None);
        };
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(Some((bucket, 0)));
        }
        Ok(Some((
            bucket,
            reader.count_present_1024(base_doc, &eff_mask)?,
        )))
    }

    /// Extracts up to 1024 single-valued `u64` entries masked by `live_docs`.
    pub fn extract_batch_1024_u64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [u64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_u64")?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        reader.extract_batch_1024_u64(base_doc, &eff_mask, out_presence, out_values)
    }

    /// Extracts up to 1024 single-valued `f64` entries masked by `live_docs`.
    pub fn extract_batch_1024_f64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [f64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_f64")?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if let Some(sf) = self.scale {
            let mut raw = [0_i64; SELECTION_MASK_DOCS as usize];
            let present =
                reader.extract_batch_1024_i64(base_doc, &eff_mask, out_presence, &mut raw)?;
            let inv = 1.0 / sf;
            for (out, &stored) in out_values.iter_mut().zip(raw.iter()) {
                *out = (stored as f64) * inv;
            }
            return Ok(present);
        }
        reader.extract_batch_1024_f64(base_doc, &eff_mask, out_presence, out_values)
    }

    /// Extracts up to 1024 single-valued `bool` entries masked by `live_docs`.
    pub fn extract_batch_1024_bool(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [bool; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("boolean")?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        reader.extract_batch_1024_bool(base_doc, &eff_mask, out_presence, out_values)
    }

    /// Visits every live, present `i64`/`DateMillis` doc in `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_i64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        f: impl FnMut(u32, &[i64]),
    ) -> Result<(), DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        if self.nanos_as_millis {
            let mut converted: Vec<i64> = Vec::new();
            let mut f = f;
            return reader.for_each_batch_1024_i64(base_doc, &eff_mask, |doc, vals| {
                converted.clear();
                converted.extend(vals.iter().map(|v| v.div_euclid(1_000_000)));
                f(doc, &converted);
            });
        }
        reader.for_each_batch_1024_i64(base_doc, &eff_mask, f)
    }

    /// Visits every live, present `u64` doc in `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_u64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        f: impl FnMut(u32, &[u64]),
    ) -> Result<(), DocValuesError> {
        let reader = self.as_numeric("numeric_u64")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        reader.for_each_batch_1024_u64(base_doc, &eff_mask, f)
    }

    /// Visits every live, present `f64` doc in `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_f64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        f: impl FnMut(u32, &[f64]),
    ) -> Result<(), DocValuesError> {
        let reader = self.as_numeric("numeric_f64")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        if let Some(sf) = self.scale {
            let inv = 1.0 / sf;
            let mut decoded: Vec<f64> = Vec::new();
            let mut f = f;
            return reader.for_each_batch_1024_i64(base_doc, &eff_mask, |doc, vals| {
                decoded.clear();
                decoded.extend(vals.iter().map(|&v| (v as f64) * inv));
                f(doc, &decoded);
            });
        }
        reader.for_each_batch_1024_f64(base_doc, &eff_mask, f)
    }

    /// Visits every live, present `bool` doc in `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_bool(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        f: impl FnMut(u32, &[bool]),
    ) -> Result<(), DocValuesError> {
        let reader = self.as_numeric("boolean")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        reader.for_each_batch_1024_bool(base_doc, &eff_mask, f)
    }

    /// Directly evaluates an `i64`/`DateMillis` range predicate over `[base_doc, base_doc + 1024)`
    /// restricted to `caller_mask & live_docs`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_i64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<i64>,
        hi: Option<i64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_i64 or date_millis")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        reader.eval_range_1024_i64(
            base_doc,
            &eff_mask,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            out_mask,
        )
    }

    /// Directly evaluates a `u64` range predicate over `[base_doc, base_doc + 1024)` restricted
    /// to `caller_mask & live_docs`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_u64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<u64>,
        hi: Option<u64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_u64")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        reader.eval_range_1024_u64(
            base_doc,
            &eff_mask,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            out_mask,
        )
    }

    /// Directly evaluates an `f64` range predicate over `[base_doc, base_doc + 1024)` restricted
    /// to `caller_mask & live_docs`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_f64(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<f64>,
        hi: Option<f64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        let reader = self.as_numeric("numeric_f64")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        if let Some(sf) = self.scale {
            // Single-valued decoded comparison; the stored-long predicate path is
            // `eval_range_1024_i64`.
            let mut presence = [0u64; SELECTION_MASK_WORDS];
            let mut raw = [0_i64; SELECTION_MASK_DOCS as usize];
            reader.extract_batch_1024_i64(base_doc, &eff_mask, &mut presence, &mut raw)?;
            *out_mask = [0u64; SELECTION_MASK_WORDS];
            let mut hits = 0_u32;
            for (word, &bits) in presence.iter().enumerate() {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let v = decode_scaled_float(raw[(word << 6) + bit], sf);
                    let above = lo.is_none_or(|l| if lo_inclusive { v >= l } else { v > l });
                    let below = hi.is_none_or(|h| if hi_inclusive { v <= h } else { v < h });
                    if above && below {
                        out_mask[word] |= 1_u64 << bit;
                        hits += 1;
                    }
                }
            }
            return Ok(hits);
        }
        reader.eval_range_1024_f64(
            base_doc,
            &eff_mask,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
            out_mask,
        )
    }

    /// Returns `true` when this column applies a field masking function.
    #[must_use]
    pub const fn is_masked(&self) -> bool {
        self.value_mask.is_some()
    }

    /// Returns the raw sorted-keyword dictionary `term_count` only when DLS is inactive.
    pub fn term_count(&self) -> Result<Option<u32>, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        // A mask breaks the order of the dictionary and can give two terms one value.
        Ok((!self.dls_active && self.value_mask.is_none()).then_some(kw.term_count()))
    }

    /// Number of ordinals a `terms` aggregation can walk, to count them densely and to list the
    /// terms without documents: like [`Self::term_count`], but for a masked column the number of
    /// masked values that live documents hold. `None` under a document rule.
    pub fn dictionary_len(&self) -> Result<Option<u32>, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        if self.dls_active {
            return Ok(None);
        }
        let Some(mask) = &self.value_mask else {
            return Ok(Some(kw.term_count()));
        };
        let len = self.masked_dict(kw, mask)?.term_count();
        // Never more than the raw dictionary has.
        Ok(u32::try_from(len).ok())
    }

    /// Writes all ordinals for `doc_id` into `out` (cleared/empty if excluded). When a value
    /// mask is set, ordinals are sorted by masked bytes and deduplicated.
    pub fn doc_ordinals(&self, doc_id: u32, out: &mut Vec<u32>) -> Result<(), DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        out.clear();
        if !self.live_docs.is_live(doc_id) {
            return Ok(());
        }
        kw.doc_ordinals(doc_id, out)?;
        if let Some(mask) = &self.value_mask {
            let dict = self.masked_dict(kw, mask)?;
            for ord in out.iter_mut() {
                *ord = dict
                    .raw_to_masked
                    .get(*ord as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
            }
            out.retain(|&o| o != u32::MAX);
            out.sort_unstable();
            out.dedup();
        }
        Ok(())
    }

    /// Resolves and returns all keyword byte strings for `doc_id` (empty if excluded). When a
    /// value mask is set, terms are sorted by masked bytes and deduplicated.
    pub fn doc_terms(&self, doc_id: u32) -> Result<Vec<Vec<u8>>, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(Vec::new());
        }
        let mut ords = Vec::new();
        kw.doc_ordinals(doc_id, &mut ords)?;
        let mut terms = Vec::with_capacity(ords.len());
        for ord in ords {
            terms.push(self.masked(kw.dict().get_term_owned(ord)?));
        }
        if self.value_mask.is_some() {
            terms.sort_unstable();
            terms.dedup();
        }
        Ok(terms)
    }

    /// Extracts up to 1024 single-valued keyword ordinals masked by `caller_mask & live_docs`.
    pub fn extract_ordinals_batch_1024(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_ords: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        let (eff_mask, _) = intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        let count = kw.extract_ordinals_batch_1024(base_doc, &eff_mask, out_presence, out_ords)?;
        if let Some(mask) = &self.value_mask {
            let dict = self.masked_dict(kw, mask)?;
            for (word, &bits) in out_presence.iter().enumerate() {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let slot = (word << 6) + bit;
                    out_ords[slot] = dict
                        .raw_to_masked
                        .get(out_ords[slot] as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                }
            }
        }
        Ok(count)
    }

    /// Visits every live, present `(doc_id, ord)` pair in `[base_doc, base_doc + 1024)`. When a
    /// value mask is set, each document's ordinals are emitted sorted by masked bytes and
    /// deduplicated.
    pub fn for_each_batch_1024_ordinals(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        mut visitor: impl FnMut(u32, u32),
    ) -> Result<(), DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        if let Some(mask) = &self.value_mask {
            let dict = self.masked_dict(kw, mask)?;
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            kw.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, raw_ord| {
                if let Some(&mapped) = dict.raw_to_masked.get(raw_ord as usize)
                    && mapped != u32::MAX
                {
                    pairs.push((doc_id, mapped));
                }
            })?;
            pairs.sort_unstable();
            pairs.dedup();
            for (doc_id, ord) in pairs {
                visitor(doc_id, ord);
            }
            return Ok(());
        }
        kw.for_each_batch_1024_ordinals(base_doc, &eff_mask, visitor)
    }

    /// Looks up `term` in the sorted keyword dictionary, returning `Ok(None)` when absent or when
    /// no live and DLS-permitted document references that ordinal.
    pub fn lookup_term(&self, term: &[u8]) -> Result<Option<u32>, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        if self.value_mask.is_some() {
            return Ok(None);
        }
        let Ok(ord) = kw.lookup_term(term) else {
            return Ok(None);
        };
        if ord_is_live(kw, ord, &self.live_docs)? {
            Ok(Some(ord))
        } else {
            Ok(None)
        }
    }

    /// Decodes `ord` into `out` if `ord` is valid and referenced by at least one live and
    /// DLS-permitted document (always checks when deletions or DLS are active).
    pub fn decode_ord_into(&self, ord: u32, out: &mut Vec<u8>) -> Result<bool, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        if let Some(mask) = &self.value_mask {
            let dict = self.masked_dict(kw, mask)?;
            match dict.term(ord) {
                Some(bytes) => {
                    out.clear();
                    out.extend_from_slice(bytes);
                    return Ok(true);
                }
                None => {
                    out.clear();
                    return Ok(false);
                }
            }
        }
        if ord >= kw.term_count() {
            out.clear();
            return Ok(false);
        }
        if !ord_is_live(kw, ord, &self.live_docs)? {
            out.clear();
            return Ok(false);
        }
        kw.dict().decode_ord_into(ord, out)?;
        Ok(true)
    }

    /// Decodes a dictionary term at `ord` into `out` for `min_doc_count: 0` aggregations.
    ///
    /// When DLS or value masking is active, this fails closed to [`Self::decode_ord_into`] so
    /// terms belonging only to DLS-denied documents or raw dictionary positions are never disclosed.
    /// When neither is active, dictionary terms from deleted-only documents are included to match
    /// OpenSearch 3.10.1.
    pub fn decode_dict_ord_into(
        &self,
        ord: u32,
        out: &mut Vec<u8>,
    ) -> Result<bool, DocValuesError> {
        if self.dls_active || self.value_mask.is_some() {
            return self.decode_ord_into(ord, out);
        }
        let kw = self.as_sorted_keyword()?;
        if ord >= kw.term_count() {
            out.clear();
            return Ok(false);
        }
        kw.dict().decode_ord_into(ord, out)?;
        Ok(true)
    }

    /// Returns an owned copy of the term at `ord` if visible under `live_docs`.
    pub fn get_term_owned(&self, ord: u32) -> Result<Option<Vec<u8>>, DocValuesError> {
        let kw = self.as_sorted_keyword()?;
        if let Some(mask) = &self.value_mask {
            let dict = self.masked_dict(kw, mask)?;
            return Ok(dict.term(ord).map(<[u8]>::to_vec));
        }
        if ord >= kw.term_count() {
            return Ok(None);
        }
        if !ord_is_live(kw, ord, &self.live_docs)? {
            return Ok(None);
        }
        kw.dict().get_term_owned(ord).map(Some)
    }

    /// Returns all packed `geo_point` `(lat, lon)` values for `doc_id` stored as `NumericU64`
    /// big-endian quantized keys (empty if excluded by deletions or DLS).
    pub fn doc_geo_points(&self, doc_id: u32) -> Result<Vec<(f64, f64)>, DocValuesError> {
        let reader = self.as_numeric("numeric_u64 (packed geo_point)")?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(Vec::new());
        }
        let iter = reader.iter_doc_values_u64(doc_id)?;
        let mut points = Vec::new();
        for v in iter {
            points.push(decode_geo_point(v.to_be_bytes()));
        }
        Ok(points)
    }

    /// Visits every live, present `geo_point` document in `[base_doc, base_doc + 1024)` stored as
    /// `NumericU64` big-endian quantized keys, decoding each value to `(lat, lon)`.
    pub fn for_each_batch_1024_geo_points(
        &self,
        base_doc: u32,
        caller_mask: &[u64; SELECTION_MASK_WORDS],
        mut f: impl FnMut(u32, &[(f64, f64)]),
    ) -> Result<(), DocValuesError> {
        let reader = self.as_numeric("numeric_u64 (packed geo_point)")?;
        let (eff_mask, active) =
            intersect_effective_mask_1024(&self.live_docs, base_doc, caller_mask);
        if active == 0 {
            return Ok(());
        }
        let mut scratch = Vec::new();
        reader.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
            scratch.clear();
            scratch.reserve(vals.len());
            for &v in vals {
                scratch.push(decode_geo_point(v.to_be_bytes()));
            }
            f(doc_id, &scratch);
        })
    }
}

/// Strictly scoped view over a single field's Section 5 (`BKD_POINTS`) tree.
///
/// Disables min/max and O(1) subtree count shortcuts whenever DLS or deletions would leak
/// restricted documents.
#[derive(Debug, Clone)]
pub struct ScopedBkdReader<'a> {
    reader: BkdFieldReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    dls_active: bool,
}

impl<'a> ScopedBkdReader<'a> {
    #[inline]
    pub(crate) const fn new(
        reader: BkdFieldReader<'a>,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Self {
        Self {
            reader,
            live_docs,
            dls_active,
        }
    }

    /// Returns this field's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.reader.field_id()
    }

    /// Returns this field's [`BkdKeyKind`].
    #[inline]
    #[must_use]
    pub const fn key_kind(&self) -> BkdKeyKind {
        self.reader.key_kind()
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns the number of leaf blocks of this tree.
    #[inline]
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.reader.leaf_count()
    }

    /// Returns `true` when every indexed document holds exactly one point.
    #[inline]
    #[must_use]
    pub const fn is_single_valued(&self) -> bool {
        self.reader.is_single_valued()
    }

    /// Returns the leftmost leaf index that may contain a sortable key `>= target`.
    #[inline]
    #[must_use]
    pub fn find_first_leaf_ge(&self, target: u64) -> usize {
        self.reader.find_first_leaf_ge(target)
    }

    /// Returns the rightmost leaf index that may contain a sortable key `<= target`.
    #[inline]
    #[must_use]
    pub fn find_last_leaf_le(&self, target: u64) -> usize {
        self.reader.find_last_leaf_le(target)
    }

    /// Returns the inner-node split value `S` separating `left_leaf` (all keys `<= S`) from
    /// `left_leaf + 1` (all keys `>= S`), or `None` when `left_leaf + 1 >= self.leaf_count()`.
    #[inline]
    #[must_use]
    pub fn find_split_between(&self, left_leaf: usize) -> Option<u64> {
        self.reader.find_split_between(left_leaf)
    }

    /// Streams every live and DLS-permitted `doc_id` whose indexed point satisfies `query`
    /// without allocating a bitset or decoding keys on `CELL_INSIDE_QUERY` leaves.
    pub fn for_each_live_doc_in_range(
        &self,
        query: &BkdRangeQuery,
        mut on_doc: impl FnMut(u32),
    ) -> Result<(), BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.for_each_doc_in_range(query, on_doc);
        }
        let live_docs = &self.live_docs;
        self.reader.for_each_doc_in_range(query, |doc_id| {
            if live_docs.is_live(doc_id) {
                on_doc(doc_id);
            }
        })
    }

    /// Decodes the points of leaf `leaf_idx` (leaves ascend by key) into `docs` / `keys`, keeping
    /// only live and DLS-permitted documents, and returns how many points the leaf stores before
    /// that filtering. Both vectors stay index-aligned; points are in `(doc_id, key)` order.
    pub fn read_live_leaf_points(
        &self,
        leaf_idx: usize,
        docs: &mut Vec<u32>,
        keys: &mut Vec<u64>,
    ) -> Result<usize, BkdError> {
        let raw = self.reader.read_leaf_points(leaf_idx, docs, keys)?;
        if !matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            let mut write = 0_usize;
            for read in 0..docs.len() {
                if self.live_docs.is_live(docs[read]) {
                    docs[write] = docs[read];
                    keys[write] = keys[read];
                    write += 1;
                }
            }
            docs.truncate(write);
            keys.truncate(write);
        }
        Ok(raw)
    }

    /// Returns the segment-level minimum sortable key only when DLS is inactive.
    #[inline]
    #[must_use]
    pub const fn min_packed(&self) -> Option<[u8; BKD_KEY_BYTES_1D]> {
        if self.dls_active {
            None
        } else {
            Some(self.reader.min_packed())
        }
    }

    /// Returns the segment-level maximum sortable key only when DLS is inactive.
    #[inline]
    #[must_use]
    pub const fn max_packed(&self) -> Option<[u8; BKD_KEY_BYTES_1D]> {
        if self.dls_active {
            None
        } else {
            Some(self.reader.max_packed())
        }
    }

    /// Returns the raw segment point count shortcut only when no deletions or DLS are active.
    #[inline]
    #[must_use]
    pub const fn point_count_shortcut(&self) -> Option<u64> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            Some(self.reader.point_count())
        } else {
            None
        }
    }

    /// Returns the raw segment doc count shortcut only when no deletions or DLS are active.
    #[inline]
    #[must_use]
    pub const fn doc_count_shortcut(&self) -> Option<u32> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            Some(self.reader.doc_count())
        } else {
            None
        }
    }

    /// Returns raw `(doc_count, point_count)` only when DLS is inactive so callers can prove
    /// every live document carries exactly one indexed point without exposing DLS-scoped counts.
    #[inline]
    #[must_use]
    pub const fn raw_doc_and_point_count_if_no_dls(&self) -> Option<(u32, u64)> {
        if self.dls_active {
            None
        } else {
            Some((self.reader.doc_count(), self.reader.point_count()))
        }
    }

    /// Evaluates `query`, OR-ing only live and DLS-permitted matching document IDs into `out`.
    pub fn intersect_range_bitset(
        &self,
        query: &BkdRangeQuery,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_range_bitset(query, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self.reader.intersect_range_bitset(query, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Builds the bitset of matching documents by clearing the documents outside `query` from an
    /// all-ones bitset, visiting only the points outside the range.
    ///
    /// Returns `Ok(None)` when the result cannot be proven equal to
    /// [`Self::intersect_range_bitset`]: deletions or DLS are active, `max_doc` differs from the
    /// segment's document bound, the field is not single valued over every document, or more than
    /// `max_outside_points` points lie outside `query`. Callers then use the regular path.
    pub fn intersect_range_bitset_by_complement(
        &self,
        query: &BkdRangeQuery,
        max_doc: u32,
        max_outside_points: u64,
    ) -> Result<Option<(FixedBitset, BkdQueryStats)>, BkdError> {
        let EffectiveLiveDocs::AllLive { max_doc: live_max } = self.live_docs else {
            return Ok(None);
        };
        if live_max != max_doc {
            return Ok(None);
        }
        self.reader
            .intersect_range_bitset_by_complement(query, max_doc, max_outside_points)
    }

    /// Evaluates `query` for `[base_doc, base_doc + 1024)`, OR-ing only live and DLS-permitted
    /// relative document bits into `out_mask`.
    pub fn intersect_range_window_1024(
        &self,
        query: &BkdRangeQuery,
        base_doc: u32,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self
                .reader
                .intersect_range_window_1024(query, base_doc, out_mask);
        }
        let mut live_win = [0u64; SELECTION_MASK_WORDS];
        if self
            .live_docs
            .fill_selection_mask_1024(base_doc, &mut live_win)
            == 0
        {
            return Ok(BkdQueryStats::default());
        }
        let mut tmp = [0u64; SELECTION_MASK_WORDS];
        let mut stats = self
            .reader
            .intersect_range_window_1024(query, base_doc, &mut tmp)?;
        let mut newly_matched = 0u64;
        for (dst, (&t, &lw)) in out_mask.iter_mut().zip(tmp.iter().zip(live_win.iter())) {
            let masked = t & lw;
            let added = masked & !*dst;
            newly_matched += u64::from(added.count_ones());
            *dst |= masked;
        }
        stats.docs_matched = newly_matched;
        Ok(stats)
    }

    /// Counts matching live and DLS-permitted documents in `query` (falls back from O(1) subtree
    /// point-count shortcut whenever deletions or DLS are active).
    pub fn count_range(&self, query: &BkdRangeQuery) -> Result<u64, BkdError> {
        let (count, _) = self.count_range_with_stats(query)?;
        Ok(count)
    }

    /// Variant of [`Self::count_range`] returning traversal statistics.
    pub fn count_range_with_stats(
        &self,
        query: &BkdRangeQuery,
    ) -> Result<(u64, BkdQueryStats), BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.count_range_with_stats(query);
        }
        let mut bits = FixedBitset::new_empty(self.live_docs.max_doc());
        let mut stats = self.intersect_range_bitset(query, &mut bits)?;
        let count = u64::from(bits.count_ones());
        stats.docs_matched = count;
        Ok((count, stats))
    }
}

/// Strictly scoped view over a multi-dimensional (`2D` `geo_point`/`xy_point`, `4D`
/// tessellated `geo_shape`/`xy_shape`, or 16-byte `ip`) Section 5 (`BKD_POINTS`) tree.
///
/// Enforces `EffectiveLiveDocs = live_docs & dls_bitset` on every query and disables min/max and
/// raw count shortcuts whenever deletions or DLS would leak restricted documents.
#[derive(Debug, Clone)]
pub struct ScopedBkdNdReader<'a> {
    reader: BkdNdFieldReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
    dls_active: bool,
}

impl<'a> ScopedBkdNdReader<'a> {
    #[inline]
    pub(crate) const fn new(
        reader: BkdNdFieldReader<'a>,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Self {
        Self {
            reader,
            live_docs,
            dls_active,
        }
    }

    /// Returns this field's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.reader.field_id()
    }

    /// Returns this field's [`BkdNdKeyKind`].
    #[inline]
    #[must_use]
    pub const fn key_kind(&self) -> BkdNdKeyKind {
        self.reader.key_kind()
    }

    /// Returns the number of indexed dimensions (`1`, `2`, or `4`).
    #[inline]
    #[must_use]
    pub const fn num_dims(&self) -> usize {
        self.reader.num_dims()
    }

    /// Returns the byte width per dimension (`4` or `16`).
    #[inline]
    #[must_use]
    pub const fn bytes_per_dim(&self) -> usize {
        self.reader.bytes_per_dim()
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns the root minimum packed key only when DLS is inactive.
    #[inline]
    #[must_use]
    pub fn root_min_packed(&self) -> Option<&[u8]> {
        if self.dls_active {
            None
        } else {
            Some(self.reader.root_min_packed())
        }
    }

    /// Returns the root maximum packed key only when DLS is inactive.
    #[inline]
    #[must_use]
    pub fn root_max_packed(&self) -> Option<&[u8]> {
        if self.dls_active {
            None
        } else {
            Some(self.reader.root_max_packed())
        }
    }

    /// Returns the raw point/box count shortcut only when no deletions or DLS are active.
    #[inline]
    #[must_use]
    pub const fn point_count_shortcut(&self) -> Option<u64> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            Some(self.reader.point_count())
        } else {
            None
        }
    }

    /// Returns the raw distinct doc count shortcut only when no deletions or DLS are active.
    #[inline]
    #[must_use]
    pub const fn doc_count_shortcut(&self) -> Option<u32> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            Some(self.reader.doc_count())
        } else {
            None
        }
    }

    /// Evaluates a generic multi-dimensional query, OR-ing only live and DLS-permitted document
    /// IDs into `out`.
    pub fn intersect_query_bitset<R, M>(
        &self,
        relate_cell: R,
        match_point: M,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self
                .reader
                .intersect_query_bitset(relate_cell, match_point, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self
            .reader
            .intersect_query_bitset(relate_cell, match_point, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Walks the entire BKD tree once for live and DLS-permitted documents.
    pub fn visit_points_all<R, I, F>(
        &self,
        relate_cell: R,
        mut visit_inside: I,
        mut visit_point: F,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        I: FnMut(u32),
        F: FnMut(u32, &[u8]),
    {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self
                .reader
                .visit_points_all(relate_cell, visit_inside, visit_point);
        }
        self.reader.visit_points_all(
            relate_cell,
            |doc_id| {
                if self.live_docs.is_live(doc_id) {
                    visit_inside(doc_id);
                }
            },
            |doc_id, key| {
                if self.live_docs.is_live(doc_id) {
                    visit_point(doc_id, key);
                }
            },
        )
    }

    /// Visits every live and DLS-permitted `(doc_id, key)` inside `[base_doc, base_doc + 1024)`
    /// whose cell is not `CellOutsideQuery`.
    pub fn visit_points_window_1024<R, F>(
        &self,
        base_doc: u32,
        relate_cell: R,
        mut visit_point: F,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        F: FnMut(u32, &[u8]),
    {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self
                .reader
                .visit_points_window_1024(base_doc, relate_cell, visit_point);
        }
        let mut live_win = [0u64; SELECTION_MASK_WORDS];
        if self
            .live_docs
            .fill_selection_mask_1024(base_doc, &mut live_win)
            == 0
        {
            return Ok(());
        }
        let base = u64::from(base_doc);
        self.reader
            .visit_points_window_1024(base_doc, relate_cell, |doc_id, key| {
                let rel = (u64::from(doc_id) - base) as usize;
                if (live_win[rel >> 6] & (1_u64 << (rel & 63))) != 0 {
                    visit_point(doc_id, key);
                }
            })
    }

    /// Evaluates a generic multi-dimensional query for `[base_doc, base_doc + 1024)`, OR-ing
    /// only live and DLS-permitted relative document bits into `out_mask`.
    pub fn intersect_query_window_1024<R, M>(
        &self,
        base_doc: u32,
        relate_cell: R,
        match_point: M,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<BkdQueryStats, BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_query_window_1024(
                base_doc,
                relate_cell,
                match_point,
                out_mask,
            );
        }
        let mut live_win = [0u64; SELECTION_MASK_WORDS];
        if self
            .live_docs
            .fill_selection_mask_1024(base_doc, &mut live_win)
            == 0
        {
            return Ok(BkdQueryStats::default());
        }
        let mut tmp = [0u64; SELECTION_MASK_WORDS];
        let mut stats = self.reader.intersect_query_window_1024(
            base_doc,
            relate_cell,
            match_point,
            &mut tmp,
        )?;
        let mut newly_matched = 0u64;
        for (dst, (&t, &lw)) in out_mask.iter_mut().zip(tmp.iter().zip(live_win.iter())) {
            let masked = t & lw;
            let added = masked & !*dst;
            newly_matched += u64::from(added.count_ones());
            *dst |= masked;
        }
        stats.docs_matched = newly_matched;
        Ok(stats)
    }

    /// Evaluates a 16-byte [`IpRange`] query, masking out tombstoned and DLS-excluded docs.
    pub fn intersect_ip_range_bitset(
        &self,
        range: &IpRange,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_ip_range_bitset(range, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self.reader.intersect_ip_range_bitset(range, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Evaluates a 2D [`GeoBoundingBox`] query (including dateline wrapping), masking out
    /// tombstoned and DLS-excluded docs.
    pub fn intersect_geo_bbox_bitset(
        &self,
        bbox: &GeoBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_geo_bbox_bitset(bbox, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self.reader.intersect_geo_bbox_bitset(bbox, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Evaluates a 2D [`XyBoundingBox`] query, masking out tombstoned and DLS-excluded docs.
    pub fn intersect_xy_bbox_bitset(
        &self,
        bbox: &XyBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_xy_bbox_bitset(bbox, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self.reader.intersect_xy_bbox_bitset(bbox, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Evaluates a 4D bounding-box overlap query over a `geo_shape` field, masking out
    /// tombstoned and DLS-excluded docs.
    pub fn intersect_geo_shape_bbox_bitset(
        &self,
        bbox: &GeoBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_geo_shape_bbox_bitset(bbox, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self
            .reader
            .intersect_geo_shape_bbox_bitset(bbox, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }

    /// Evaluates a 4D bounding-box overlap query over an `xy_shape` field, masking out
    /// tombstoned and DLS-excluded docs.
    pub fn intersect_xy_shape_bbox_bitset(
        &self,
        bbox: &XyBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if matches!(self.live_docs, EffectiveLiveDocs::AllLive { .. }) {
            return self.reader.intersect_xy_shape_bbox_bitset(bbox, out);
        }
        let mut tmp = FixedBitset::new_empty(out.len_bits());
        let mut stats = self.reader.intersect_xy_shape_bbox_bitset(bbox, &mut tmp)?;
        tmp.and_with(&self.live_docs);
        let before = out.count_ones();
        out.or_with(&tmp);
        stats.docs_matched = u64::from(out.count_ones() - before);
        Ok(stats)
    }
}

#[derive(Debug, Clone, Copy)]
enum ScopedVectorSource<'a> {
    FlatFastScan(&'a FlatFastScanFieldReader),
    InMemoryHnsw(&'a HnswFieldReader),
    BinaryHamming(&'a BinaryHammingFieldReader),
    OnDiskQvec(&'a OnDiskQvecFieldRef),
    Empty,
}

/// Fail-closed scoped handle for vector/k-NN indexes (Section 6 / `.qvec`) enforcing mandatory
/// `effective_live_docs = live_docs & dls_bitset & user_filter_bitset`.
#[derive(Debug, Clone)]
pub struct ScopedVectorReader<'a> {
    field_id: FieldId,
    live_docs: EffectiveLiveDocs<'a>,
    source: ScopedVectorSource<'a>,
    section_file_offset: Option<u64>,
    section_bytes: Option<&'a [u8]>,
}

impl<'a> ScopedVectorReader<'a> {
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn new(field_id: FieldId, live_docs: EffectiveLiveDocs<'a>) -> Self {
        Self {
            field_id,
            live_docs,
            source: ScopedVectorSource::Empty,
            section_file_offset: None,
            section_bytes: None,
        }
    }

    #[inline]
    pub(crate) const fn from_flat(
        field_id: FieldId,
        live_docs: EffectiveLiveDocs<'a>,
        field: &'a FlatFastScanFieldReader,
        section_file_offset: Option<u64>,
    ) -> Self {
        Self {
            field_id,
            live_docs,
            source: ScopedVectorSource::FlatFastScan(field),
            section_file_offset,
            section_bytes: None,
        }
    }

    #[inline]
    pub(crate) const fn from_hnsw(
        field_id: FieldId,
        live_docs: EffectiveLiveDocs<'a>,
        field: &'a HnswFieldReader,
        section_file_offset: Option<u64>,
    ) -> Self {
        Self {
            field_id,
            live_docs,
            source: ScopedVectorSource::InMemoryHnsw(field),
            section_file_offset,
            section_bytes: None,
        }
    }

    #[inline]
    pub(crate) const fn from_binary(
        field_id: FieldId,
        live_docs: EffectiveLiveDocs<'a>,
        field: &'a BinaryHammingFieldReader,
        section_file_offset: Option<u64>,
    ) -> Self {
        Self {
            field_id,
            live_docs,
            source: ScopedVectorSource::BinaryHamming(field),
            section_file_offset,
            section_bytes: None,
        }
    }

    #[inline]
    pub(crate) const fn from_on_disk(
        field_id: FieldId,
        live_docs: EffectiveLiveDocs<'a>,
        field: &'a OnDiskQvecFieldRef,
        section_file_offset: Option<u64>,
    ) -> Self {
        Self {
            field_id,
            live_docs,
            source: ScopedVectorSource::OnDiskQvec(field),
            section_file_offset,
            section_bytes: None,
        }
    }

    /// Attaches the read-only `.qseg` Section 6 slice (immutable `MmapSlice`) for zero-copy
    /// synchronous FP32 rescoring of quantized HNSW fields.
    #[inline]
    #[must_use]
    pub const fn with_section_bytes(mut self, section_bytes: Option<&'a [u8]>) -> Self {
        self.section_bytes = section_bytes;
        self
    }

    /// Returns this vector index's [`FieldId`].
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this handle.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns the number of indexed vector entries (before DLS/tombstone masking).
    #[must_use]
    pub fn doc_count_with_vectors(&self) -> usize {
        match self.source {
            ScopedVectorSource::FlatFastScan(f) => f.doc_ids.len(),
            ScopedVectorSource::InMemoryHnsw(h) => h.doc_ids.len(),
            ScopedVectorSource::BinaryHamming(b) => b.doc_ids.len(),
            ScopedVectorSource::OnDiskQvec(q) => q.node_count as usize,
            ScopedVectorSource::Empty => 0,
        }
    }

    /// Returns the active [`HnswQuantization`] when backed by an `in_memory` HNSW index.
    #[must_use]
    pub fn quantization(&self) -> Option<HnswQuantization> {
        match self.source {
            ScopedVectorSource::InMemoryHnsw(h) => Some(h.index.config().quantization),
            _ => None,
        }
    }

    /// Returns the vector dimension when backed by an `in_memory` HNSW index.
    #[must_use]
    pub fn hnsw_dim(&self) -> Option<usize> {
        match self.source {
            ScopedVectorSource::InMemoryHnsw(h) => Some(h.index.dim()),
            _ => None,
        }
    }

    /// Returns `true` when this field carries a cold 4KB-aligned FP32 tail accessible through
    /// the segment's immutable `MmapSlice`.
    #[must_use]
    pub fn has_cold_fp32_mmap(&self) -> bool {
        match self.source {
            ScopedVectorSource::InMemoryHnsw(h) => {
                self.section_bytes.is_some() && h.fp32_section_rel_offset.is_some()
            }
            _ => false,
        }
    }

    /// Runs Stage-1 search in raw internal score space returning `(vec_idx, raw_score)` for
    /// shard-level rescore candidate reduction (`NativeEngineKnnVectorQuery.reduceToTopK`).
    pub fn stage1_vec_space(
        &self,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        self.search_filtered_vec_space(query, user_filter, params)
    }

    /// Validates query vector dimensions and value ranges for `byte` and `binary` fields using
    /// the exact error messages of OpenSearch k-NN 3.10.1.
    pub fn validate_query_vector(&self, query: &[f32]) -> QuorixResult<()> {
        match self.source {
            ScopedVectorSource::BinaryHamming(b) => {
                let _ =
                    BinaryHammingStore::decode_signed_byte_query(query, b.store.bytes_per_vec())?;
                Ok(())
            }
            ScopedVectorSource::InMemoryHnsw(h) => {
                if h.score_transform
                    .is_some_and(|t| t.data_type == KnnDataType::Byte)
                {
                    validate_byte_query_vector(query, h.index.dim())?;
                }
                Ok(())
            }
            ScopedVectorSource::FlatFastScan(f) => {
                if f.score_transform
                    .is_some_and(|t| t.data_type == KnnDataType::Byte)
                {
                    validate_byte_query_vector(query, f.store.dim())?;
                }
                Ok(())
            }
            ScopedVectorSource::OnDiskQvec(q) => {
                if q.score_transform
                    .is_some_and(|t| t.data_type == KnnDataType::Byte)
                {
                    validate_byte_query_vector(query, q.dim as usize)?;
                }
                Ok(())
            }
            ScopedVectorSource::Empty => Ok(()),
        }
    }

    /// Rescores Stage-1 `vec_idx` candidates directly from the segment's cold 4KB-aligned FP32
    /// tail in its immutable `MmapSlice`, enforcing `live_docs & dls_bitset` and returning
    /// `(doc_id, final_score)`.
    pub fn rescore_vec_indices_mmap(
        &self,
        query: &[f32],
        vec_indices: &[u32],
        params: &FilteredSearchParams,
    ) -> QuorixResult<Vec<(u32, f32)>> {
        self.validate_query_vector(query)?;
        let ScopedVectorSource::InMemoryHnsw(h) = self.source else {
            return Ok(Vec::new());
        };
        let (Some(sec), Some(fp32_rel)) = (self.section_bytes, h.fp32_section_rel_offset) else {
            return Ok(Vec::new());
        };
        let dim = h.index.dim();
        let row_bytes = dim
            .checked_mul(4)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "vector row byte length overflow".to_owned(),
            })?;
        let fp32_base = usize::try_from(fp32_rel).map_err(|_| QuorixError::IllegalArgument {
            reason: "Section 6 FP32 offset exceeds usize".to_owned(),
        })?;
        let fp32_len =
            usize::try_from(h.fp32_byte_len).map_err(|_| QuorixError::IllegalArgument {
                reason: "Section 6 FP32 byte length exceeds usize".to_owned(),
            })?;
        let fp32_end =
            fp32_base
                .checked_add(fp32_len)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "Section 6 FP32 region overflow".to_owned(),
                })?;
        let Some(fp32_bytes) = sec.get(fp32_base..fp32_end) else {
            return Ok(Vec::new());
        };
        let effective_transform = params.score_transform.or(h.score_transform);
        let compiled = match effective_transform {
            Some(t) => {
                t.validate()?;
                if t.internal_metric() != Some(h.metric) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "score_transform space [{}] does not match metric [{:?}]",
                            t.space_type.as_str(),
                            h.metric
                        ),
                    });
                }
                if t.space_type == KnnSpaceType::CosineSimil {
                    validate_non_zero_f32(query, "query")?;
                }
                match params.radial {
                    Some(r) => Some(t.compile_radial(r)?),
                    None => None,
                }
            }
            None => None,
        };
        if h.metric == DistanceMetric::Cosine {
            validate_non_zero_f32(query, "query")?;
        }
        let doc_ids = self.doc_ids();
        let backend = ExactSimdBackend::detect();
        let mut row_buf = vec![0.0f32; dim];
        let mut out = Vec::with_capacity(vec_indices.len());
        for &vec_idx in vec_indices {
            let Some(&doc_id) = doc_ids.get(vec_idx as usize) else {
                continue;
            };
            if !self.live_docs.is_live(doc_id) {
                continue;
            }
            let off = (vec_idx as usize).saturating_mul(row_bytes);
            let Some(raw_row) = fp32_bytes.get(off..off + row_bytes) else {
                continue;
            };
            for (dst, chunk) in row_buf.iter_mut().zip(raw_row.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            let raw_score = match h.metric {
                DistanceMetric::L2 => -l2_squared_f32_simd(query, &row_buf, backend),
                DistanceMetric::InnerProduct => dot_f32_simd(query, &row_buf, backend),
                DistanceMetric::Cosine => cosine_similarity_f32_simd(query, &row_buf, backend),
            };
            let keep = match (compiled, effective_transform, params.radial) {
                (Some(c), Some(t), _) => c.matches_internal_score(raw_score, t),
                (None, _, Some(r)) => r.matches_score(raw_score, h.metric),
                _ => true,
            };
            if keep {
                let out_score = match effective_transform {
                    Some(t) => t.score_from_internal(raw_score),
                    None => raw_score,
                };
                out.push((doc_id, out_score));
            }
        }
        Ok(out)
    }

    /// Rescores all live documents in `targets` directly from the segment's cold FP32 mmap tail.
    pub fn rescore_docs_mmap(
        &self,
        query: &[f32],
        targets: &RoaringBitmap,
        params: &FilteredSearchParams,
    ) -> QuorixResult<Vec<(u32, f32)>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut vec_indices = Vec::with_capacity(targets.len() as usize);
        for (vec_idx, &doc_id) in self.doc_ids().iter().enumerate() {
            if targets.contains(doc_id) && self.live_docs.is_live(doc_id) {
                vec_indices.push(vec_idx as u32);
            }
        }
        if vec_indices.is_empty() {
            return Ok(Vec::new());
        }
        self.rescore_vec_indices_mmap(query, &vec_indices, params)
    }

    /// Returns the configured [`DistanceMetric`] if backed by a float/byte vector section field.
    #[must_use]
    pub fn metric(&self) -> Option<DistanceMetric> {
        match self.source {
            ScopedVectorSource::FlatFastScan(f) => Some(f.metric),
            ScopedVectorSource::InMemoryHnsw(h) => Some(h.metric),
            ScopedVectorSource::OnDiskQvec(q) => Some(q.metric),
            ScopedVectorSource::BinaryHamming(_) | ScopedVectorSource::Empty => None,
        }
    }

    /// Returns the persisted OpenSearch 3.10.1 [`ScoreTransform`] for this field, if present.
    #[must_use]
    pub fn score_transform(&self) -> Option<ScoreTransform> {
        match self.source {
            ScopedVectorSource::FlatFastScan(f) => f.score_transform,
            ScopedVectorSource::InMemoryHnsw(h) => h.score_transform,
            ScopedVectorSource::BinaryHamming(b) => Some(b.score_transform),
            ScopedVectorSource::OnDiskQvec(q) => q.score_transform,
            ScopedVectorSource::Empty => None,
        }
    }

    fn doc_ids(&self) -> &[u32] {
        match self.source {
            ScopedVectorSource::FlatFastScan(f) => &f.doc_ids,
            ScopedVectorSource::InMemoryHnsw(h) => &h.doc_ids,
            ScopedVectorSource::BinaryHamming(b) => &b.doc_ids,
            ScopedVectorSource::OnDiskQvec(_) | ScopedVectorSource::Empty => &[],
        }
    }

    /// Builds a `RoaringBitmap` of vector indices whose documents satisfy `live_docs & dls_bitset`.
    #[must_use]
    pub fn build_mandatory_live_bitmap(&self) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        for (vec_idx, &doc_id) in self.doc_ids().iter().enumerate() {
            if self.live_docs.is_live(doc_id) {
                out.insert(vec_idx as u32);
            }
        }
        out
    }

    /// Computes the segment's effective delete ratio (`deleted_vectors / total_vectors`) over
    /// `self.doc_ids()` against `self.live_docs` (combining `.del` tombstones and active DLS).
    #[must_use]
    pub fn effective_delete_ratio(&self) -> f64 {
        let doc_ids = self.doc_ids();
        if doc_ids.is_empty() {
            return 0.0;
        }
        let mut live = 0usize;
        for &doc_id in doc_ids {
            if self.live_docs.is_live(doc_id) {
                live += 1;
            }
        }
        let deleted = doc_ids.len() - live;
        deleted as f64 / doc_ids.len() as f64
    }

    /// Builds a `RoaringBitmap` of vector indices satisfying
    /// `live_docs & dls_bitset & user_filter_bitset`.
    #[must_use]
    pub fn build_effective_vector_bitmap(
        &self,
        user_filter: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        for (vec_idx, &doc_id) in self.doc_ids().iter().enumerate() {
            if self.live_docs.is_live(doc_id) && user_filter.is_none_or(|f| f.contains(doc_id)) {
                out.insert(vec_idx as u32);
            }
        }
        out
    }

    fn build_user_vector_bitmap(&self, user_filter: &RoaringBitmap) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        for (vec_idx, &doc_id) in self.doc_ids().iter().enumerate() {
            if user_filter.contains(doc_id) {
                out.insert(vec_idx as u32);
            }
        }
        out
    }

    fn search_filtered_vec_space(
        &self,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        if let Some(cancel) = &params.base.cancel {
            cancel.check()?;
        }
        self.validate_query_vector(query)?;
        match self.source {
            ScopedVectorSource::OnDiskQvec(q) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "on_disk .qvec field '{}' requires async search_on_disk_filtered",
                    q.field_name
                ),
            }),
            ScopedVectorSource::Empty => Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: 0,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            )),
            ScopedVectorSource::InMemoryHnsw(h) => {
                let mut eff_params = params.clone();
                eff_params.score_transform = eff_params.score_transform.or(h.score_transform);
                eff_params.delete_ratio = eff_params
                    .delete_ratio
                    .or_else(|| Some(self.effective_delete_ratio()));
                if eff_params.filter_mode == FilterExecutionMode::PostFilter {
                    let mandatory = self.build_mandatory_live_bitmap();
                    let user_vec = user_filter.map(|f| self.build_user_vector_bitmap(f));
                    h.index
                        .search_post_filtered(query, &mandatory, user_vec.as_ref(), &eff_params)
                } else {
                    let effective = self.build_effective_vector_bitmap(user_filter);
                    h.index.search_filtered(query, &effective, &eff_params)
                }
            }
            ScopedVectorSource::FlatFastScan(f) => {
                let effective_transform = params.score_transform.or(f.score_transform);
                let compiled = match effective_transform {
                    Some(t) => {
                        t.validate()?;
                        if t.internal_metric() != Some(f.metric) {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "score_transform space [{}] does not match metric [{:?}]",
                                    t.space_type.as_str(),
                                    f.metric
                                ),
                            });
                        }
                        if t.space_type == KnnSpaceType::CosineSimil {
                            validate_non_zero_f32(query, "query")?;
                        }
                        match params.radial {
                            Some(r) => Some(t.compile_radial(r)?),
                            None => None,
                        }
                    }
                    None => None,
                };
                let effective = self.build_effective_vector_bitmap(user_filter);
                let eligible = effective.len();
                let limit = params.stage1_candidates();
                if eligible == 0 || limit == 0 {
                    return Ok((
                        Vec::new(),
                        FilteredSearchStats {
                            strategy: FilteredPlanStrategy::ExactBruteForce,
                            eligible_cardinality: eligible,
                            distance_computations: 0,
                            one_hop_checked: 0,
                            two_hop_expansions: 0,
                        },
                    ));
                }
                let raw = f
                    .store
                    .search_top_k_filtered(
                        query,
                        limit,
                        f.metric,
                        FastScanBackend::detect(),
                        |vec_idx| effective.contains(vec_idx as u32),
                    )
                    .map_err(|err| QuorixError::IllegalArgument {
                        reason: err.to_string(),
                    })?;
                let mut hits: Vec<(u32, f32)> = raw
                    .into_iter()
                    .filter(
                        |&(_, score)| match (compiled, effective_transform, params.radial) {
                            (Some(c), Some(t), _) => c.matches_internal_score(score, t),
                            (None, _, Some(r)) => {
                                RadialConstraint::matches_score(r, score, f.metric)
                            }
                            _ => true,
                        },
                    )
                    .map(|(vec_idx, score)| {
                        let final_score =
                            effective_transform.map_or(score, |t| t.score_from_internal(score));
                        (vec_idx as u32, final_score)
                    })
                    .collect();
                hits.truncate(limit);
                Ok((
                    hits,
                    FilteredSearchStats {
                        strategy: FilteredPlanStrategy::ExactBruteForce,
                        eligible_cardinality: eligible,
                        distance_computations: eligible as usize,
                        one_hop_checked: 0,
                        two_hop_expansions: 0,
                    },
                ))
            }
            ScopedVectorSource::BinaryHamming(b) => {
                let query_bytes =
                    BinaryHammingStore::decode_signed_byte_query(query, b.store.bytes_per_vec())?;
                let effective = self.build_effective_vector_bitmap(user_filter);
                let mut eff_params = params.clone();
                eff_params.score_transform =
                    Some(eff_params.score_transform.unwrap_or(b.score_transform));
                b.store
                    .search_filtered(&query_bytes, &effective, &eff_params)
            }
        }
    }

    /// Executes fail-closed filtered `on_disk` `.qvec` k-NN search enforcing FLS
    /// (`sec.is_field_allowed(field_name)`) and `effective_live_docs = live_docs & dls_bitset & user_filter`.
    ///
    /// Automatically selects the RAM RaBitQ `RoaringBitmap` fast-path (`0` graph-hop IOPS) when
    /// matching cardinality/selectivity is within threshold, or bitmap-filtered Vamana beam search
    /// with adaptive beam expansion above it.
    pub async fn search_on_disk_filtered<F: RandomReadWrite>(
        &self,
        field_name: &str,
        sec: &SecurityContext,
        segment: &DiskAnnSegment<F>,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredDiskAnnParams,
    ) -> QuorixResult<(Vec<BeamSearchHit>, FilteredDiskAnnStats)> {
        if !sec.is_field_allowed(field_name) {
            return Ok((Vec::new(), FilteredDiskAnnStats::default()));
        }
        if let Some(cancel) = params.cancel.as_ref() {
            cancel.check()?;
        }
        if let ScopedVectorSource::OnDiskQvec(qref) = self.source {
            let seg_field_id = segment
                .reader
                .fields()
                .get(segment.field_idx)
                .map(|m| m.field_id);
            if seg_field_id != Some(qref.field_id) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "on_disk .qvec field_id mismatch for '{}': scoped={:?}, segment={:?}",
                        qref.field_name, qref.field_id, seg_field_id
                    ),
                });
            }
        }
        let mut effective_nodes = RoaringBitmap::new();
        if let Some(doc_ids) = segment.reader.doc_ids(segment.field_idx) {
            for (node_idx, &doc_id) in doc_ids.iter().enumerate() {
                if self.live_docs.is_live(doc_id) && user_filter.is_none_or(|f| f.contains(doc_id))
                {
                    effective_nodes.insert(node_idx as u32);
                }
            }
        }
        let mut eff_params = params.clone();
        if eff_params.score_transform.is_none() {
            eff_params.score_transform = self.score_transform();
        }
        search_on_disk_filtered(segment, query, &effective_nodes, &eff_params).await
    }

    /// Computes the raw similarity score for a single `doc_id` without executing a k-NN graph
    /// search. Returns `Ok(None)` when `doc_id` has no vector or is hidden by live/DLS docs.
    pub fn score_single_doc(&self, query: &[f32], doc_id: u32) -> QuorixResult<Option<f32>> {
        self.validate_query_vector(query)?;
        if !self.live_docs.is_live(doc_id) {
            return Ok(None);
        }
        let Some(vec_idx) = self.doc_ids().iter().position(|&d| d == doc_id) else {
            return Ok(None);
        };
        let vec_idx_u32 = vec_idx as u32;
        match self.source {
            ScopedVectorSource::Empty => Ok(None),
            ScopedVectorSource::OnDiskQvec(q) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "on_disk .qvec field '{}' does not support synchronous single-doc scoring",
                    q.field_name
                ),
            }),
            ScopedVectorSource::InMemoryHnsw(h) => {
                if self.has_cold_fp32_mmap() {
                    let params = FilteredSearchParams::new(1);
                    let rescored = self.rescore_vec_indices_mmap(query, &[vec_idx_u32], &params)?;
                    Ok(rescored.first().map(|&(_, s)| s))
                } else {
                    h.index.score_node(query, vec_idx_u32, h.score_transform)
                }
            }
            ScopedVectorSource::FlatFastScan(_) | ScopedVectorSource::BinaryHamming(_) => {
                let mut only = RoaringBitmap::new();
                only.insert(doc_id);
                let params = FilteredSearchParams::new(1);
                let (hits, _) = self.search_filtered(query, Some(&only), &params)?;
                Ok(hits.first().map(|&(_, s)| s))
            }
        }
    }

    /// Scores every live document in `targets` in a single pass over `doc_ids`, returning
    /// `(doc_id, raw_score)` pairs with the segment's score transform applied when present.
    pub fn score_doc_ids(
        &self,
        query: &[f32],
        targets: &RoaringBitmap,
        cancel: Option<&quorix_common::CancellationToken>,
    ) -> QuorixResult<Vec<(u32, f32)>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(cancel) = cancel {
            cancel.check()?;
        }
        self.validate_query_vector(query)?;
        match self.source {
            ScopedVectorSource::Empty => Ok(Vec::new()),
            ScopedVectorSource::OnDiskQvec(q) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "on_disk .qvec field '{}' does not support synchronous batch doc scoring",
                    q.field_name
                ),
            }),
            ScopedVectorSource::InMemoryHnsw(h) => {
                if self.has_cold_fp32_mmap() {
                    let mut vec_indices = Vec::new();
                    for (vec_idx, &doc_id) in h.doc_ids.iter().enumerate() {
                        if let Some(cancel) = cancel {
                            cancel.check()?;
                        }
                        if !targets.contains(doc_id) || !self.live_docs.is_live(doc_id) {
                            continue;
                        }
                        vec_indices.push(vec_idx as u32);
                    }
                    let params = FilteredSearchParams::new(vec_indices.len());
                    return self.rescore_vec_indices_mmap(query, &vec_indices, &params);
                }
                let mut out = Vec::new();
                for (vec_idx, &doc_id) in h.doc_ids.iter().enumerate() {
                    if let Some(cancel) = cancel {
                        cancel.check()?;
                    }
                    if !targets.contains(doc_id) || !self.live_docs.is_live(doc_id) {
                        continue;
                    }
                    if let Some(score) =
                        h.index
                            .score_node(query, vec_idx as u32, h.score_transform)?
                    {
                        out.push((doc_id, score));
                    }
                }
                Ok(out)
            }
            ScopedVectorSource::FlatFastScan(_) | ScopedVectorSource::BinaryHamming(_) => {
                let mut params = FilteredSearchParams::new(targets.len() as usize);
                if let Some(cancel) = cancel {
                    params = params.with_cancel(cancel.clone());
                }
                let (hits, _) = self.search_filtered(query, Some(targets), &params)?;
                Ok(hits)
            }
        }
    }

    /// Runs filtered k-NN search enforcing `effective_live_docs = live_docs & dls_bitset`
    /// (and `user_filter` before evaluation in `PreFilter` mode or after mandatory DLS
    /// filtering in `PostFilter` mode), returning `(doc_id, score)` sorted by descending score.
    pub fn search_filtered(
        &self,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        let (hits, stats) = self.search_filtered_vec_space(query, user_filter, params)?;
        let doc_ids = self.doc_ids();
        let mapped = hits
            .into_iter()
            .map(|(vec_idx, score)| (doc_ids[vec_idx as usize], score))
            .collect();
        Ok((mapped, stats))
    }

    /// Runs filtered k-NN search with synchronous exact FP32 rescoring directly from the
    /// segment's immutable `.qseg` `MmapSlice` when a cold 4KB-aligned FP32 tail is present.
    ///
    /// Falls back to [`Self::search_filtered`] when no cold FP32 tail or section slice exists.
    pub fn search_filtered_mmap_rescored(
        &self,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        if self.has_cold_fp32_mmap() {
            let mut stage1_params = params.clone();
            if stage1_params.is_radial_only() {
                stage1_params.base.k = params.max_radial_results;
            }
            stage1_params.score_transform = None;
            stage1_params.radial = None;
            let (stage1, stats) =
                self.search_filtered_vec_space(query, user_filter, &stage1_params)?;
            let vec_indices: Vec<u32> = stage1.into_iter().map(|(vec_idx, _)| vec_idx).collect();
            let mut rescored = self.rescore_vec_indices_mmap(query, &vec_indices, params)?;
            rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rescored.truncate(params.final_limit());
            return Ok((rescored, stats));
        }
        self.search_filtered(query, user_filter, params)
    }

    /// Runs filtered Stage-1 k-NN search followed by single-`read_batch` exact FP32 rescoring
    /// when this field carries a cold 4KB-aligned FP32 tail region in `.qseg` Section 6.
    pub async fn search_filtered_rescored<F: RandomReadWrite>(
        &self,
        query: &[f32],
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
        file: &F,
        pool: &Arc<AlignedBufPool>,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats, RescoreStats)> {
        if let ScopedVectorSource::InMemoryHnsw(h) = self.source
            && let (Some(sec_off), Some(fp32_rel)) =
                (self.section_file_offset, h.fp32_section_rel_offset)
        {
            let effective_transform = params.score_transform.or(h.score_transform);
            // Fetch Stage-1 candidates in raw internal score space without radial pruning so
            // boundary candidates are rescored in exact FP32 and translated strictly once.
            let mut stage1_params = params.clone();
            if stage1_params.is_radial_only() {
                stage1_params.base.k = params.max_radial_results;
            }
            stage1_params.score_transform = None;
            stage1_params.radial = None;
            let (stage1, stats) =
                self.search_filtered_vec_space(query, user_filter, &stage1_params)?;
            let doc_ids = self.doc_ids();
            let fp32_base_offset =
                sec_off
                    .checked_add(fp32_rel)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "Section 6 FP32 base offset overflow".to_owned(),
                    })?;
            let rescorer = AsyncFp32Rescorer::new(file, pool, fp32_base_offset, h.index.dim());
            let (rescored, rstats) = rescorer
                .rescore_candidates_with_transform(
                    query,
                    &stage1,
                    params.final_limit(),
                    h.metric,
                    params.radial,
                    effective_transform,
                    params.base.cancel.as_ref(),
                )
                .await?;
            let mapped = rescored
                .into_iter()
                .map(|(vec_idx, score)| (doc_ids[vec_idx as usize], score))
                .collect();
            return Ok((mapped, stats, rstats));
        }
        let (stage1, stats) = self.search_filtered_vec_space(query, user_filter, params)?;
        let doc_ids = self.doc_ids();
        let mut out = stage1;
        out.truncate(params.final_limit());
        let mapped = out
            .into_iter()
            .map(|(vec_idx, score)| (doc_ids[vec_idx as usize], score))
            .collect();
        Ok((mapped, stats, RescoreStats::default()))
    }

    /// Runs parent-diversified nested k-NN search enforcing fail-closed `live_docs & dls_bitset`
    /// on **both** child chunk documents and their owning parent document.
    pub fn search_parent_diversified(
        &self,
        query: &[f32],
        parent_bitset: ParentBitset<'_>,
        user_filter: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
        inner_hits_per_parent: usize,
    ) -> QuorixResult<(Vec<ParentDiversifiedHit>, FilteredSearchStats)> {
        if let Some(cancel) = &params.base.cancel {
            cancel.check()?;
        }
        self.validate_query_vector(query)?;
        let doc_ids = self.doc_ids();
        let mut effective = RoaringBitmap::new();
        for (vec_idx, &child_doc_id) in doc_ids.iter().enumerate() {
            if !self.live_docs.is_live(child_doc_id) {
                continue;
            }
            if user_filter.is_some_and(|f| !f.contains(child_doc_id)) {
                continue;
            }
            let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id) else {
                continue;
            };
            if self.live_docs.is_live(parent_doc_id) {
                effective.insert(vec_idx as u32);
            }
        }
        let eligible = effective.len();
        if eligible == 0 || params.final_limit() == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: eligible,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }
        match self.source {
            ScopedVectorSource::OnDiskQvec(q) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "on_disk .qvec field '{}' requires async search_on_disk_filtered",
                    q.field_name
                ),
            }),
            ScopedVectorSource::Empty => Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: 0,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            )),
            ScopedVectorSource::InMemoryHnsw(h) => {
                let mut eff_params = params.clone();
                eff_params.score_transform = eff_params.score_transform.or(h.score_transform);
                h.index.search_parent_diversified(
                    query,
                    &h.doc_ids,
                    parent_bitset,
                    Some(&effective),
                    &eff_params,
                    inner_hits_per_parent,
                )
            }
            ScopedVectorSource::FlatFastScan(f) => {
                let effective_transform = params.score_transform.or(f.score_transform);
                let compiled = match effective_transform {
                    Some(t) => {
                        t.validate()?;
                        if t.internal_metric() != Some(f.metric) {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "score_transform space [{}] does not match metric [{:?}]",
                                    t.space_type.as_str(),
                                    f.metric
                                ),
                            });
                        }
                        if t.space_type == KnnSpaceType::CosineSimil {
                            validate_non_zero_f32(query, "query")?;
                        }
                        match params.radial {
                            Some(r) => Some(t.compile_radial(r)?),
                            None => None,
                        }
                    }
                    None => None,
                };
                let mut hits = f
                    .store
                    .search_parent_diversified(
                        query,
                        &f.doc_ids,
                        parent_bitset,
                        params.final_limit(),
                        f.metric,
                        FastScanBackend::detect(),
                        |vec_idx| effective.contains(vec_idx as u32),
                        inner_hits_per_parent,
                    )
                    .map_err(|err| QuorixError::IllegalArgument {
                        reason: err.to_string(),
                    })?;
                if params.radial.is_some() {
                    hits.retain_mut(|hit| {
                        hit.matched_children.retain(|&(_, _, s)| {
                            match (compiled, effective_transform, params.radial) {
                                (Some(c), Some(t), _) => c.matches_internal_score(s, t),
                                (None, _, Some(r)) => r.matches_score(s, f.metric),
                                _ => true,
                            }
                        });
                        if let Some(&(v, d, s)) = hit.matched_children.first() {
                            hit.best_child_vec_idx = v;
                            hit.best_child_doc_id = d;
                            hit.best_score = s;
                            true
                        } else {
                            false
                        }
                    });
                }
                if let Some(t) = effective_transform {
                    for hit in &mut hits {
                        hit.best_score = t.score_from_internal(hit.best_score);
                        for child in &mut hit.matched_children {
                            child.2 = t.score_from_internal(child.2);
                        }
                    }
                }
                Ok((
                    hits,
                    FilteredSearchStats {
                        strategy: FilteredPlanStrategy::ExactBruteForce,
                        eligible_cardinality: eligible,
                        distance_computations: eligible as usize,
                        one_hop_checked: 0,
                        two_hop_expansions: 0,
                    },
                ))
            }
            ScopedVectorSource::BinaryHamming(b) => {
                let query_bytes =
                    BinaryHammingStore::decode_signed_byte_query(query, b.store.bytes_per_vec())?;
                let mut eff_params = params.clone();
                eff_params.score_transform =
                    Some(eff_params.score_transform.unwrap_or(b.score_transform));
                b.store.search_parent_diversified(
                    &query_bytes,
                    &b.doc_ids,
                    parent_bitset,
                    Some(&effective),
                    &eff_params,
                    inner_hits_per_parent,
                    params.base.cancel.as_ref(),
                )
            }
        }
    }
}

/// Fail-closed scoped view over Section 11 (`STAR_TREE`) pre-aggregations.
///
/// Can only be obtained from [`crate::SegmentReader::star_tree`] when:
/// - the segment has zero tombstoned documents (`deleted_docs_count == 0`),
/// - no DLS predicate is active on `SecurityContext`, and
/// - no FLS or field masking rule affects any dimension or metric referenced by this star-tree.
#[derive(Debug, Clone)]
pub struct ScopedStarTree<'a> {
    reader: StarTreeReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedStarTree<'a> {
    #[inline]
    pub(crate) const fn new(reader: StarTreeReader<'a>, live_docs: EffectiveLiveDocs<'a>) -> Self {
        Self { reader, live_docs }
    }

    /// Returns this star-tree index's name.
    #[inline]
    #[must_use]
    pub fn name(&self) -> &str {
        self.reader.header().name.as_str()
    }

    /// Returns the decoded Protobuf [`StarTreeHeader`].
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &StarTreeHeader {
        self.reader.header()
    }

    /// Returns the total number of 32-byte nodes in this star-tree.
    #[inline]
    #[must_use]
    pub const fn node_count(&self) -> u32 {
        self.reader.node_count()
    }

    /// Returns the total number of pre-aggregated star-tree documents.
    #[inline]
    #[must_use]
    pub const fn agg_doc_count(&self) -> u32 {
        self.reader.agg_doc_count()
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this handle.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Returns the underlying validated [`StarTreeReader`].
    #[inline]
    #[must_use]
    pub const fn reader(&self) -> &StarTreeReader<'a> {
        &self.reader
    }

    /// Evaluates a metric aggregation with optional dimension equality/range filters.
    pub fn eval_metric(
        &self,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(u64, StarTreeMetricAgg, StarTreeEvalStats), StarTreeError> {
        self.reader.eval_metric(metric_field, filters)
    }

    /// Evaluates a `terms` aggregation on a keyword dimension with optional dimension filters.
    pub fn eval_terms(
        &self,
        group_dim_field: &str,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(Vec<StarTreeTermBucket>, StarTreeEvalStats), StarTreeError> {
        self.reader
            .eval_terms(group_dim_field, metric_field, filters)
    }

    /// Evaluates a `date_histogram` aggregation on a matching calendar-granularity date dimension.
    pub fn eval_date_histogram(
        &self,
        date_dim_field: &str,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(Vec<StarTreeDateBucket>, StarTreeEvalStats), StarTreeError> {
        self.reader
            .eval_date_histogram(date_dim_field, metric_field, filters)
    }
}
