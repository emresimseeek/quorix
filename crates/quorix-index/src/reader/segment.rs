//! `dyn`-compatible [`SegmentReader`] trait, [`DlsBitsetProvider`] hook, lock-free safe
//! DLS bitset cache, and concrete [`QsegSegmentReader`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use bytes::Bytes;
use quorix_common::{
    BitsetView, BoxFuture, CircuitBreakerRegistry, CoarseMap, DlsFilter, EffectiveLiveDocs,
    FieldId, FixedBitset, InternalSystemPrivilege, QuorixError, QuorixResult, SecurityContext,
    SegmentUlid, SliceBitsetView,
};
use quorix_storage::{AlignedBufPool, FileAdvice, OpenFlags, RandomReadWrite, StorageIo};
use xxhash_rust::xxh3::xxh3_64;

use crate::bkd::{BkdFieldDirEntry, BkdKeyKind, BkdNdKeyKind, BkdSectionReader};
use crate::block_join::{BlockJoinReader, ScopedBlockJoin};
use crate::doc_values::{ColumnKind, DocValuesSectionReader, FieldColumnDirEntry};
use crate::dwpt::{
    NORMS_DIR_ENTRY_LEN as DWPT_NORMS_DIR_ENTRY_LEN, NORMS_HEADER_LEN as DWPT_NORMS_HEADER_LEN,
    NormsSectionReader as DwptNormsSectionReader, QsfzSectionReader as DwptQsfzSectionReader,
    STORED_FIELDS_LZ4_MAGIC as DWPT_STORED_FIELDS_LZ4_MAGIC,
    STORED_FIELDS_SECTION_MAGIC as DWPT_STORED_FIELDS_MAGIC,
    STORED_FIELDS_ZSTD_MAGIC as DWPT_STORED_FIELDS_ZSTD_MAGIC,
    StoredFieldsSectionReader as DwptStoredFieldsSectionReader,
};
use crate::id_index::{
    BLOOM_BLOCK_BYTES, ID_PRIMARY_INDEX_HEADER_LEN, IdEntry, IdPrimaryIndexReader,
    SplitBlockBloomView,
};
use crate::index_sort::{EarlyTermScanResult, IndexSortField, IndexSortSpec};
use crate::merge::LiveDocs;
use crate::norms_positions::{NormsReader, POSITIONS_HEADER_LEN, PositionsSectionReader};
use crate::postings::PostingsSectionReader;
use crate::qseg::{FieldBm25Stats, FieldInfoEntry, FieldInfosProto, QsegReader, SectionKind};
use crate::reader::scoped::{
    ScopedBkdNdReader, ScopedBkdReader, ScopedDocValues, ScopedIdIndex, ScopedPositions,
    ScopedPostings, ScopedStarTree, ScopedTermDict, ScopedVectorReader,
};
use crate::reader::seq_no_column::{SEQ_NO_FIELD_ID, SeqNoColumn};
use crate::sidecar::{self, IdTableBacking, OwnedSectionBacking};
use crate::star_tree::StarTreeReader;
use crate::stored_fields::format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES, DecodedBlock,
    SOURCE_CODEC_ABSENT, SOURCE_CODEC_RAW_UTF8, STORED_FIELDS_HEADER_LEN as QSTF_HEADER_LEN,
    STORED_FIELDS_MAGIC as QSTF_MAGIC, StoredCompressionCodec, StoredFieldsHeader,
    ZSTD_DICT_HEADER_LEN, validate_zstd_dict_blob,
};
use crate::stored_fields::lz4_block::Lz4Scratch;
use crate::stored_fields::zstd_ctx::{self, PreparedDict};
use crate::stored_fields::{StoredFieldsIndex, StoredFieldsReader};
use crate::term_dict::{FieldTermDictReader, TermDictFieldDirEntry, TermDictSectionReader};
use crate::vectors::VectorSectionReader;

const DLS_CACHE_CHUNK_CAP: usize = 16;

/// `dyn`-compatible segment reader contract exposing only [`SecurityContext`]-scoped views
///.
///
/// Implementations must never leak raw unscoped section readers, unmasked `_source` payloads
/// when FLS/masking is active, or unverified metadata shortcuts under active DLS.
pub trait SegmentReader: Send + Sync {
    /// Returns this immutable segment's globally unique [`SegmentUlid`].
    fn segment_ulid(&self) -> SegmentUlid;

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) for `sec`.
    fn effective_live_docs(&self, sec: &SecurityContext) -> EffectiveLiveDocs<'_>;

    /// Returns the raw segment document count (including tombstoned and DLS-excluded docs).
    ///
    /// Requires an audited [`InternalSystemPrivilege`] token so callers cannot accidentally
    /// bypass DLS side-channel guards.
    fn doc_count_internal(&self, _priv: &InternalSystemPrivilege) -> u32;

    /// Returns a strictly scoped view over Section 10 (`ID_PRIMARY_INDEX`).
    fn id_primary_index(&self, sec: &SecurityContext) -> ScopedIdIndex<'_>;

    /// Returns the primary `_id` string for `doc_id` in O(1) time if visible under `sec`
    /// (`live_docs & dls_bitset`), or `None` if absent, invisible, or unindexed.
    fn primary_id_for_doc(&self, _doc_id: u32, _sec: &SecurityContext) -> Option<&str> {
        None
    }

    /// Resolves a batch of primary `_id` strings for `doc_ids`, preserving caller order.
    ///
    /// Implementations backed by block-compressed ID tables sort lookups by block so each
    /// compressed block is decoded at most once per call.
    fn primary_ids_for_docs(&self, doc_ids: &[u32], sec: &SecurityContext) -> Vec<Option<&str>> {
        doc_ids
            .iter()
            .map(|&doc_id| self.primary_id_for_doc(doc_id, sec))
            .collect()
    }

    /// Returns a strictly scoped view over `field_id` in Section 1 (`TERM_DICT_FST`), or `None`
    /// if absent or denied by FLS.
    fn term_dict(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedTermDict<'_>>;

    /// Returns the raw term dictionary and scoped postings of the hidden completion companion
    /// field for `parent_field`, checking FLS/masking on `parent_field`.
    ///
    /// The raw term dictionary is returned so summary terms remain visible even when their
    /// anchor document is deleted or excluded by DLS; callers must read doc IDs only through the
    /// returned [`ScopedPostings`].
    fn completion_companion(
        &self,
        _parent_field: &str,
        _sec: &SecurityContext,
    ) -> Option<(FieldTermDictReader<'_>, ScopedPostings<'_>)> {
        None
    }

    /// Returns a strictly scoped view over `field_id` in Section 2 (`POSTINGS`), or `None` if
    /// absent or denied by FLS.
    fn postings(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedPostings<'_>>;

    /// Returns a strictly scoped view over `field_id` in Section 3 (`POSITIONS_OFFSETS`), or
    /// `None` if absent or denied by FLS.
    fn positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedPositions<'_>>;

    /// Checked variant of [`Self::positions_offsets`] that propagates circuit-breaker (`429`) or
    /// corruption errors when a legacy compressed positions section must be materialized.
    fn try_positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<ScopedPositions<'_>>> {
        Ok(self.positions_offsets(field_id, sec))
    }

    /// Returns a strictly scoped view over `field_id` in Section 4 (`DOC_VALUES`), or `None` if
    /// absent or denied by FLS.
    fn doc_values(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedDocValues<'_>>;

    /// Returns the mapped explicit `format` of the `date` field `field_id`, if it has one.
    fn date_format(&self, _field_id: FieldId, _sec: &SecurityContext) -> Option<String> {
        None
    }

    /// Comma-separated normalizer filter list of the `keyword` field `field_id`, if it has a
    /// `normalizer`. Query literals on the field are normalized with it.
    fn keyword_normalizer(&self, _field_id: FieldId, _sec: &SecurityContext) -> Option<String> {
        None
    }

    /// `(field path, value)` of the mapped `constant_keyword` fields visible under `sec`. Every
    /// document carries these values whether or not it was indexed with them.
    fn constant_keywords(&self, _sec: &SecurityContext) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Per-shard salt of `random_score` (`index name hash << 10 | shard id`), `0` when unknown.
    fn random_score_salt(&self) -> i32 {
        0
    }

    /// Number of the index copy this segment is read from, different for every open index of the
    /// process; `0` when unknown. Segments with the same number belong to the same index.
    fn index_token(&self) -> u64 {
        0
    }

    /// Returns `false` when this segment applies per-user rules and must neither read nor write
    /// caches shared across users.
    fn allows_shared_caches(&self) -> bool {
        true
    }

    /// Unique instance id of this segment reader (shared across `try_with_live_docs` clones),
    /// used to scope and release cache entries when the reader drops. `0` means untracked.
    fn cache_id(&self) -> u64 {
        0
    }

    /// Opaque handle to the engine's per-node filter bitset cache, if bound.
    fn filter_cache_slot(&self) -> Option<&Arc<dyn std::any::Any + Send + Sync>> {
        None
    }

    /// Registers a callback invoked once when the last reader clone for this segment drops.
    /// Duplicate registrations for the same `token` are ignored.
    fn register_drop_hook(&self, _token: usize, _hook: Box<dyn FnOnce() + Send + Sync>) {}

    /// Doc Values view for aggregations: a `date_nanos` column reads as epoch milliseconds
    /// (OpenSearch aggregates `date_nanos` at millisecond resolution); every other column is
    /// [`Self::doc_values`].
    fn agg_doc_values(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedDocValues<'_>> {
        let dv = self.doc_values(field_id, sec)?;
        if dv.raw_column_kind() == ColumnKind::NumericI64
            && self
                .field_info(field_id, sec)
                .is_some_and(|info| info.field_type.as_str() == "date_nanos")
        {
            return Some(dv.with_nanos_as_millis());
        }
        Some(dv)
    }

    /// Returns a strictly scoped view over `field_id` in Section 5 (`BKD_POINTS`), or `None` if
    /// absent or denied by FLS.
    fn bkd_tree(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdReader<'_>>;

    /// Returns a strictly scoped view over a multi-dimensional (`2D`/`4D`) or 16-byte
    /// (`ip`) `field_id` in Section 5 (`BKD_POINTS`), or `None` if absent or denied by FLS.
    fn bkd_nd(&self, _field_id: FieldId, _sec: &SecurityContext) -> Option<ScopedBkdNdReader<'_>> {
        None
    }

    /// Returns a strictly scoped view over `field_id` in Section 6 / `.qvec`, or `None` if absent
    /// or denied by FLS.
    fn vector_index(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>>;

    /// Returns a strictly scoped view over `star_tree` `name`, or `None` if absent, if deletions
    /// exist (`deleted_docs > 0`), if DLS is active, or if FLS/masking touches any dimension or
    /// metric field referenced by the star-tree.
    fn star_tree(&self, _name: &str, _sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        None
    }

    /// Returns the default/primary `star_tree` view when eligible under the same mandatory
    /// fail-closed `.del` / DLS / FLS / masking gates as [`Self::star_tree`].
    fn star_tree_default(&self, _sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        None
    }

    /// Returns the zero-copy 1-byte Lucene `SmallFloat` norm slice for `field_id`, or `None` if
    /// absent or denied by FLS.
    fn norms(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&[u8]>;

    /// Fetches raw `_source` payloads in caller order for `doc_ids`, returning `None` for
    /// missing, tombstoned, or DLS-excluded documents and failing closed with
    /// [`QuorixError::Forbidden`] when FLS or field masking is active.
    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>>;

    /// Whether `field_id` is a derived field, which has no doc values of its own in scripts.
    fn is_derived_field(&self, _field_id: FieldId) -> bool {
        false
    }

    /// Returns FLS-gated Section 0 (`FIELD_INFOS`) metadata for `field_id`.
    fn field_info(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&FieldInfoEntry>;

    /// Resolves `field_name` to its [`FieldId`] if present and permitted by FLS.
    fn field_id_by_name(&self, field_name: &str, sec: &SecurityContext) -> Option<FieldId>;

    /// Returns the mapped `scaling_factor` when `field_id` holds `scaled_float` longs, `None` for
    /// every other column. Queries encode their values as `round(value * factor)` for these
    /// fields; the doc-values `f64` accessors decode them.
    fn scaling_factor(&self, _field_id: FieldId, _sec: &SecurityContext) -> Option<f64> {
        None
    }

    /// Returns FLS-gated segment-level BM25 statistics for `field_id`.
    ///
    /// Returns `None` when `sec.has_dls() && sec.strict_dls_idf`.
    fn field_bm25_stats(&self, field_id: FieldId, sec: &SecurityContext)
    -> Option<&FieldBm25Stats>;

    /// Returns a strictly scoped view over Section 9 (`BLOCK_JOIN_META`), or `None` if absent.
    ///
    /// Enforces `EffectiveLiveDocs = live_docs & dls_bitset` on every parent/child visibility query.
    fn block_join(&self, _sec: &SecurityContext) -> Option<ScopedBlockJoin<'_>> {
        None
    }

    /// Returns the names of all mapped fields permitted by `sec` (fail-closed under FLS).
    ///
    /// Used by `quorix-query` joining/relation resolvers to discover `join` fields and nested
    /// paths without exposing raw section metadata.
    fn scoped_field_names(&self, _sec: &SecurityContext) -> Vec<String> {
        Vec::new()
    }

    /// Returns the segment's persisted [`IndexSortSpec`], if configured and permitted by FLS.
    ///
    /// Fails closed (returns `None`) if any sort field is denied by active FLS rules.
    fn index_sort_spec(&self, _sec: &SecurityContext) -> Option<IndexSortSpec> {
        None
    }

    /// Prefix-compatible early-termination scanner.
    ///
    /// When `query_sort` is a non-empty prefix matching the segment's persisted [`IndexSortSpec`]
    /// and every sort field is permitted by FLS, iterates `EffectiveLiveDocs` using `tzcnt`
    /// (`next_live`) and terminates **immediately** after collecting `from + size` live documents.
    /// Returns `None` when the segment is unsorted, `query_sort` is incompatible, or FLS denies
    /// any sort field.
    fn scan_sorted_top_k(
        &self,
        _query_sort: &[IndexSortField],
        _from: usize,
        _size: usize,
        _sec: &SecurityContext,
    ) -> Option<EarlyTermScanResult> {
        None
    }

    /// Marks live documents in `[base_doc, base_doc + 1024)` that contain a value for `field_id`
    /// when value-bearing section readers are hidden by masking. Returns `true` when answered.
    fn fill_field_presence_window(
        &self,
        _field_id: FieldId,
        _base_doc: u32,
        _active_mask: &[u64; quorix_common::SELECTION_MASK_WORDS],
        _out_mask: &mut [u64; quorix_common::SELECTION_MASK_WORDS],
        _sec: &SecurityContext,
    ) -> QuorixResult<bool> {
        Ok(false)
    }
}

/// Optional per-context DLS bitset evaluator plugged into [`QsegSegmentReader`] without pulling
/// in `quorix-security`.
///
/// Returning `None` when `sec.has_dls()` is `true` causes [`QsegSegmentReader`] to fail closed
/// (zero visible documents).
pub trait DlsBitsetProvider: Send + Sync {
    /// Evaluates the effective DLS visibility bitset (`1 = permitted`, `0 = excluded`) for
    /// `(segment_ulid, sec)`.
    fn dls_bitset(
        &self,
        segment_ulid: SegmentUlid,
        sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>>;
}

#[derive(Debug, PartialEq, Eq)]
struct DlsCacheKey {
    expr_hash: u64,
    security_epoch: u64,
    raw_query_json: String,
}

impl DlsCacheKey {
    fn matches(&self, expr_hash: u64, security_epoch: u64, raw_query_json: &str) -> bool {
        self.expr_hash == expr_hash
            && self.security_epoch == security_epoch
            && self.raw_query_json == raw_query_json
    }
}

struct AppendChunk<T> {
    slots: [OnceLock<T>; DLS_CACHE_CHUNK_CAP],
    next: OnceLock<Box<AppendChunk<T>>>,
}

impl<T> AppendChunk<T> {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| OnceLock::new()),
            next: OnceLock::new(),
        }
    }
}

/// 100% safe lock-free-read append-only store enabling `&FixedBitset` borrows tied to `&self`.
struct AppendOnlyStore<T> {
    head: AppendChunk<T>,
    write_lock: Mutex<()>,
}

impl<T> AppendOnlyStore<T> {
    fn new() -> Self {
        Self {
            head: AppendChunk::new(),
            write_lock: Mutex::new(()),
        }
    }

    fn find(&self, pred: impl Fn(&T) -> bool) -> Option<&T> {
        let mut cur = &self.head;
        loop {
            for slot in &cur.slots {
                let val = slot.get()?;
                if pred(val) {
                    return Some(val);
                }
            }
            cur = cur.next.get()?;
        }
    }

    fn get_or_insert(
        &self,
        pred: impl Fn(&T) -> bool,
        make: impl FnOnce() -> Option<T>,
    ) -> Option<&T> {
        if let Some(hit) = self.find(&pred) {
            return Some(hit);
        }
        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = self.find(&pred) {
            return Some(hit);
        }
        let val = make()?;
        Some(self.append_locked(val))
    }

    fn append_locked(&self, val: T) -> &T {
        let mut cur = &self.head;
        loop {
            for slot in &cur.slots {
                if slot.get().is_none() {
                    let _ = slot.set(val);
                    return slot.get().expect("slot just initialized under write_lock");
                }
            }
            cur = cur.next.get_or_init(|| Box::new(AppendChunk::new()));
        }
    }
}

impl<T> Drop for AppendOnlyStore<T> {
    fn drop(&mut self) {
        // Iteratively drop linked chunks so long caches never overflow the call stack.
        let mut next = self.head.next.take();
        while let Some(mut chunk) = next {
            next = chunk.next.take();
        }
    }
}

enum ResolvedDlsBitset<'a> {
    Borrowed(&'a FixedBitset),
    Owned(Arc<FixedBitset>),
}

struct DlsBitsetCache {
    cached: AppendOnlyStore<(DlsCacheKey, Arc<FixedBitset>)>,
}

impl fmt::Debug for DlsBitsetCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DlsBitsetCache")
    }
}

impl DlsBitsetCache {
    fn new() -> Self {
        Self {
            cached: AppendOnlyStore::new(),
        }
    }

    fn resolve<'a>(
        &'a self,
        segment_ulid: SegmentUlid,
        sec: &SecurityContext,
        provider: &dyn DlsBitsetProvider,
    ) -> Option<ResolvedDlsBitset<'a>> {
        let DlsFilter::Predicate {
            expr_hash,
            raw_query_json,
            has_user_substitution,
        } = &sec.dls
        else {
            return None;
        };

        if !has_user_substitution {
            let entry = self.cached.get_or_insert(
                |(k, _)| k.matches(*expr_hash, sec.security_epoch, raw_query_json),
                || {
                    let bs = provider.dls_bitset(segment_ulid, sec)?;
                    Some((
                        DlsCacheKey {
                            expr_hash: *expr_hash,
                            security_epoch: sec.security_epoch,
                            raw_query_json: raw_query_json.clone(),
                        },
                        bs,
                    ))
                },
            )?;
            return Some(ResolvedDlsBitset::Borrowed(entry.1.as_ref()));
        }

        // High-cardinality `${user.*}` substitution bypasses the shared cache and hands ownership
        // to the caller's view so its memory is released when that view drops.
        provider
            .dls_bitset(segment_ulid, sec)
            .map(ResolvedDlsBitset::Owned)
    }
}

fn check_source_security(sec: &SecurityContext) -> QuorixResult<()> {
    if sec.has_fls() || sec.has_masking() {
        return Err(QuorixError::Forbidden {
            reason: "raw _source fetch denied when FLS or field masking is active; streaming _source projector is required".to_owned(),
        });
    }
    Ok(())
}

trait StoredFieldsBackend: Send + Sync {
    fn fetch<'a>(
        &'a self,
        doc_ids: &'a [u32],
        live_docs: EffectiveLiveDocs<'a>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>>;

    /// Heap bytes held by the digested compression dictionary (`0` until a fetch built it).
    fn dictionary_resident_bytes(&self) -> usize {
        0
    }
}

struct BufferedQstfBackend<F: RandomReadWrite>(StoredFieldsReader<F>);

impl<F: RandomReadWrite> StoredFieldsBackend for BufferedQstfBackend<F> {
    fn dictionary_resident_bytes(&self) -> usize {
        self.0.zstd_dictionary_resident_bytes()
    }

    fn fetch<'a>(
        &'a self,
        doc_ids: &'a [u32],
        live_docs: EffectiveLiveDocs<'a>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            let (sources, _) = self
                .0
                .fetch_stored_sources_filtered(doc_ids, Some(&live_docs), sec)
                .await?;
            Ok(sources)
        })
    }
}

struct QsrcStoredBackend {
    qseg: Arc<QsegReader>,
}

impl StoredFieldsBackend for QsrcStoredBackend {
    fn fetch<'a>(
        &'a self,
        doc_ids: &'a [u32],
        live_docs: EffectiveLiveDocs<'a>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            check_source_security(sec)?;
            let mut out = vec![None; doc_ids.len()];
            if doc_ids.is_empty() {
                return Ok(out);
            }
            let reader = DwptStoredFieldsSectionReader::from_qseg(&self.qseg)?;
            for (slot, &doc_id) in out.iter_mut().zip(doc_ids.iter()) {
                if !live_docs.is_live(doc_id) {
                    continue;
                }
                match reader.source_record(doc_id) {
                    Some((SOURCE_CODEC_RAW_UTF8, body)) => {
                        *slot = Some(Bytes::copy_from_slice(body));
                    }
                    Some((SOURCE_CODEC_ABSENT, _)) | None => {}
                    Some((tag, _)) => {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "unsupported QSRC _source codec tag {tag:#04x} for doc {doc_id}"
                            ),
                            caused_by: None,
                        });
                    }
                }
            }
            Ok(out)
        })
    }
}

struct QsfzStoredBackend {
    qseg: Arc<QsegReader>,
}

impl StoredFieldsBackend for QsfzStoredBackend {
    fn fetch<'a>(
        &'a self,
        doc_ids: &'a [u32],
        live_docs: EffectiveLiveDocs<'a>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            check_source_security(sec)?;
            let mut out = vec![None; doc_ids.len()];
            if doc_ids.is_empty() {
                return Ok(out);
            }
            let reader = DwptQsfzSectionReader::from_qseg(&self.qseg)?;
            let mut cached_block: Option<(u32, u32, u32, Vec<u8>)> = None;
            for (slot, &doc_id) in out.iter_mut().zip(doc_ids.iter()) {
                if !live_docs.is_live(doc_id) {
                    continue;
                }
                let Some(block_idx) = reader.find_block_for_doc(doc_id) else {
                    continue;
                };
                if cached_block
                    .as_ref()
                    .is_none_or(|(cached_idx, _, _, _)| *cached_idx != block_idx)
                {
                    let (first_doc, end_doc, raw) = reader.decompress_block(block_idx)?;
                    cached_block = Some((block_idx, first_doc, end_doc, raw));
                }
                let Some((_, first_doc, end_doc, raw)) = cached_block.as_ref() else {
                    continue;
                };
                match DwptQsfzSectionReader::record_in_block(*first_doc, *end_doc, raw, doc_id)? {
                    Some((SOURCE_CODEC_RAW_UTF8, body)) => {
                        *slot = Some(Bytes::copy_from_slice(body));
                    }
                    Some((SOURCE_CODEC_ABSENT, _)) | None => {}
                    Some((tag, _)) => {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "unsupported QSFZ _source codec tag {tag:#04x} for doc {doc_id}"
                            ),
                            caused_by: None,
                        });
                    }
                }
            }
            Ok(out)
        })
    }
}

/// In-memory `QSTF` reader used when callers construct [`QsegSegmentReader::from_qseg`]
/// without a separate [`RandomReadWrite`] handle (both heap-backed and read-only `mmap`
/// immutable bundles; per-block XXH3-64 is verified on every fetch).
struct InMemoryQstfBackend {
    qseg: Arc<QsegReader>,
    index: StoredFieldsIndex,
    /// Byte range of the shared `ZstdDict` dictionary inside the section payload.
    zstd_dict: Option<std::ops::Range<usize>>,
    /// Dictionary digested by the first fetch that needs it, shared by all later ones.
    zstd_prepared: zstd_ctx::LazyDict,
    /// Byte range of the shared LZ4 dictionary inside the section payload (borrowed per fetch).
    lz4_dict: Option<std::ops::Range<usize>>,
    /// One bit per block: set once the block's XXH3-64 has been verified against the index.
    ///
    /// The section is immutable and its blocks are checked against the index checksum the first
    /// time a fetch reads them; later fetches of the same open segment skip the hash.
    verified_blocks: Box<[AtomicU64]>,
}

impl InMemoryQstfBackend {
    fn block_verified(&self, block_idx: usize) -> bool {
        self.verified_blocks[block_idx / 64].load(Ordering::Relaxed) & (1 << (block_idx % 64)) != 0
    }

    fn mark_block_verified(&self, block_idx: usize) {
        self.verified_blocks[block_idx / 64].fetch_or(1 << (block_idx % 64), Ordering::Relaxed);
    }

    fn open(qseg: Arc<QsegReader>) -> QuorixResult<Self> {
        let payload = qseg
            .section_bytes(SectionKind::StoredFields)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: ".qseg section 'STORED_FIELDS' is missing".to_owned(),
                caused_by: None,
            })?;
        let header_arr: &[u8; QSTF_HEADER_LEN] = payload
            .get(..QSTF_HEADER_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "truncated QSTF header".to_owned(),
                caused_by: None,
            })?;
        let header = StoredFieldsHeader::decode(header_arr, payload.len() as u64)?;
        let block_count = header.block_count as usize;
        let index_start = header.block_index_offset as usize;
        let mut entries = Vec::with_capacity(block_count);
        for idx in 0..block_count {
            let start = index_start + idx * BLOCK_INDEX_ENTRY_LEN;
            let raw: &[u8; BLOCK_INDEX_ENTRY_LEN] = payload
                .get(start..start + BLOCK_INDEX_ENTRY_LEN)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "truncated QSTF block index entry".to_owned(),
                    caused_by: None,
                })?;
            entries.push(BlockIndexEntry::decode(raw));
        }
        let index = StoredFieldsIndex::from_validated(
            header,
            entries.into_boxed_slice(),
            payload.len() as u64,
            DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES,
        )?;
        let has_dict = index.compression().has_dictionary() && index.block_count() > 0;
        let dict_bytes = if has_dict {
            Some(validate_zstd_dict_blob(
                payload,
                header.data_offset,
                index.entries(),
            )?)
        } else {
            None
        };
        let zstd_dict = match dict_bytes {
            Some(dict_bytes) if index.compression() == StoredCompressionCodec::ZstdDict => {
                let start = header.data_offset as usize + ZSTD_DICT_HEADER_LEN;
                Some(start..start + dict_bytes.len())
            }
            _ => None,
        };
        let lz4_dict = match dict_bytes {
            Some(dict_bytes) if index.compression() == StoredCompressionCodec::Lz4Dict => {
                let start = header.data_offset as usize + ZSTD_DICT_HEADER_LEN;
                Some(start..start + dict_bytes.len())
            }
            _ => None,
        };
        let verified_blocks = (0..block_count.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect();

        Ok(Self {
            qseg,
            index,
            zstd_dict,
            zstd_prepared: zstd_ctx::LazyDict::new(),
            lz4_dict,
            verified_blocks,
        })
    }
}

impl StoredFieldsBackend for InMemoryQstfBackend {
    fn dictionary_resident_bytes(&self) -> usize {
        self.zstd_prepared.resident_bytes()
    }

    fn fetch<'a>(
        &'a self,
        doc_ids: &'a [u32],
        live_docs: EffectiveLiveDocs<'a>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            check_source_security(sec)?;
            let mut results = vec![None; doc_ids.len()];
            if doc_ids.is_empty() {
                return Ok(results);
            }
            let section = self
                .qseg
                .section_bytes(SectionKind::StoredFields)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: ".qseg section 'STORED_FIELDS' is missing".to_owned(),
                    caused_by: None,
                })?;

            let mut plan: Vec<(usize, u32, usize)> = Vec::with_capacity(doc_ids.len());
            for (caller_idx, &doc_id) in doc_ids.iter().enumerate() {
                if !live_docs.is_live(doc_id) {
                    continue;
                }
                if let Some(block_idx) = self.index.lookup_block(doc_id) {
                    plan.push((block_idx, doc_id, caller_idx));
                }
            }
            if plan.is_empty() {
                return Ok(results);
            }
            plan.sort_unstable_by_key(|&(b, d, c)| (b, d, c));

            let entries = self.index.entries();
            let codec = self.index.compression();
            let dict: Option<&PreparedDict> = if codec == StoredCompressionCodec::ZstdDict {
                let dict_bytes = self
                    .zstd_dict
                    .clone()
                    .and_then(|range| section.get(range))
                    .ok_or_else(|| QuorixError::StorageCorruption {
                        reason: "missing zstd dictionary for QSTF ZstdDict section".to_owned(),
                        caused_by: None,
                    })?;
                Some(self.zstd_prepared.get(dict_bytes).map_err(|reason| {
                    QuorixError::StorageCorruption {
                        reason: format!("failed to load QSTF zstd dictionary: {reason}"),
                        caused_by: None,
                    }
                })?)
            } else {
                None
            };
            let lz4_dict: Option<&[u8]> = match &self.lz4_dict {
                Some(range) => Some(section.get(range.clone()).ok_or_else(|| {
                    QuorixError::StorageCorruption {
                        reason: "QSTF Lz4Dict dictionary range exceeds the section".to_owned(),
                        caused_by: None,
                    }
                })?),
                None if codec == StoredCompressionCodec::Lz4Dict => {
                    return Err(QuorixError::StorageCorruption {
                        reason: "missing lz4 dictionary for QSTF Lz4Dict section".to_owned(),
                        caused_by: None,
                    });
                }
                None => None,
            };
            // One decompression context and one LZ4 buffer serve every block of this fetch.
            let mut zstd = zstd_ctx::FetchCtx::new();
            let mut lz4: Option<Lz4Scratch> = None;
            let mut start = 0usize;
            while start < plan.len() {
                let block_idx = plan[start].0;
                let mut end = start + 1;
                while end < plan.len() && plan[end].0 == block_idx {
                    end += 1;
                }
                let entry = &entries[block_idx];
                let b_start = entry.block_offset as usize;
                let b_end = b_start + entry.compressed_len as usize;
                let compressed = &section[b_start..b_end];
                if !self.block_verified(block_idx) {
                    let actual_hash = xxh3_64(compressed);
                    if actual_hash != entry.block_xxh3_64 {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "QSTF block {block_idx} XXH3-64 mismatch: stored {:#018x}, computed {actual_hash:#018x}",
                                entry.block_xxh3_64
                            ),
                            caused_by: None,
                        });
                    }
                    self.mark_block_verified(block_idx);
                }
                let expected_len = entry.uncompressed_len as usize;
                let payload: Cow<'_, [u8]> = match codec {
                    StoredCompressionCodec::None => {
                        if compressed.len() != expected_len {
                            return Err(QuorixError::StorageCorruption {
                                reason: format!(
                                    "QSTF block {block_idx} uncompressed length mismatch"
                                ),
                                caused_by: None,
                            });
                        }
                        Cow::Borrowed(compressed)
                    }
                    StoredCompressionCodec::Lz4 | StoredCompressionCodec::Lz4Dict => {
                        let dict = (codec == StoredCompressionCodec::Lz4Dict)
                            .then_some(lz4_dict)
                            .flatten();
                        let raw = lz4
                            .get_or_insert_with(Lz4Scratch::take)
                            .decompress(compressed, expected_len, dict)
                            .map_err(|err| QuorixError::StorageCorruption {
                                reason: format!(
                                    "QSTF block {block_idx} {codec} decompress failed: {err}"
                                ),
                                caused_by: None,
                            })?;
                        Cow::Borrowed(raw)
                    }
                    StoredCompressionCodec::Zstd => {
                        let raw =
                            zstd.decompress_plain(compressed, expected_len)
                                .map_err(|err| QuorixError::StorageCorruption {
                                    reason: format!(
                                        "QSTF block {block_idx} Zstd decompress failed: {err}"
                                    ),
                                    caused_by: None,
                                })?;
                        if raw.len() != expected_len {
                            return Err(QuorixError::StorageCorruption {
                                reason: format!(
                                    "QSTF block {block_idx} Zstd output length mismatch"
                                ),
                                caused_by: None,
                            });
                        }
                        Cow::Borrowed(raw)
                    }
                    StoredCompressionCodec::ZstdDict => {
                        let prepared = dict.ok_or_else(|| QuorixError::StorageCorruption {
                            reason: "missing zstd dictionary".to_owned(),
                            caused_by: None,
                        })?;
                        let raw = zstd
                            .decompress_with_dict(prepared, compressed, expected_len)
                            .map_err(|err| QuorixError::StorageCorruption {
                                reason: format!(
                                    "QSTF block {block_idx} ZstdDict decompress failed: {err}"
                                ),
                                caused_by: None,
                            })?;
                        if raw.len() != expected_len {
                            return Err(QuorixError::StorageCorruption {
                                reason: format!(
                                    "QSTF block {block_idx} ZstdDict output length mismatch"
                                ),
                                caused_by: None,
                            });
                        }
                        Cow::Borrowed(raw)
                    }
                };
                let decoded = DecodedBlock::parse_for_codec(
                    payload.as_ref(),
                    entry.doc_count,
                    block_idx,
                    codec,
                )?;
                let mut last_doc: Option<(u32, Option<Bytes>)> = None;
                for &(_, doc_id, caller_idx) in &plan[start..end] {
                    if let Some((prev_doc, ref cached)) = last_doc
                        && prev_doc == doc_id
                    {
                        results[caller_idx] = cached.clone();
                        continue;
                    }
                    let local_idx = (doc_id - entry.first_doc_id) as usize;
                    let value = decoded
                        .get_doc(local_idx, block_idx)?
                        .map(Bytes::copy_from_slice);
                    results[caller_idx] = value.clone();
                    last_doc = Some((doc_id, value));
                }
                start = end;
            }
            Ok(results)
        })
    }
}

/// Parses either 32B `NormsWriter` (`norms_positions`) or 16B `dwpt::flush` `QNRM` headers into
/// a sorted `(field_id, start_offset, len)` lookup table validated once at open time.
fn parse_norms_spans(
    bytes: &[u8],
    expected_doc_count: u32,
) -> QuorixResult<Box<[(u32, usize, usize)]>> {
    let v1_err = match NormsReader::open(bytes) {
        Ok(reader) => {
            if reader.doc_count() != expected_doc_count {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "NORMS v1 doc_count ({}) does not match segment doc_count ({expected_doc_count})",
                        reader.doc_count()
                    ),
                    caused_by: None,
                });
            }
            let mut spans = Vec::with_capacity(reader.field_count() as usize);
            for idx in 0..reader.field_count() as usize {
                let entry = reader.entry_at(idx).expect("validated NORMS v1 entry");
                spans.push((entry.field_id, entry.offset as usize, entry.len as usize));
            }
            return Ok(spans.into_boxed_slice());
        }
        Err(err) => err,
    };

    match DwptNormsSectionReader::open(bytes) {
        Ok(reader) => {
            if reader.doc_count() != expected_doc_count {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "DWPT NORMS doc_count ({}) does not match segment doc_count ({expected_doc_count})",
                        reader.doc_count()
                    ),
                    caused_by: None,
                });
            }
            let mut spans = Vec::with_capacity(usize::from(reader.field_count()));
            for idx in 0..usize::from(reader.field_count()) {
                let base = DWPT_NORMS_HEADER_LEN + idx * DWPT_NORMS_DIR_ENTRY_LEN;
                let field_id = u32::from_le_bytes([
                    bytes[base],
                    bytes[base + 1],
                    bytes[base + 2],
                    bytes[base + 3],
                ]);
                let len = u32::from_le_bytes([
                    bytes[base + 4],
                    bytes[base + 5],
                    bytes[base + 6],
                    bytes[base + 7],
                ]) as usize;
                let offset = u64::from_le_bytes([
                    bytes[base + 8],
                    bytes[base + 9],
                    bytes[base + 10],
                    bytes[base + 11],
                    bytes[base + 12],
                    bytes[base + 13],
                    bytes[base + 14],
                    bytes[base + 15],
                ]) as usize;
                spans.push((field_id, offset, len));
            }
            Ok(spans.into_boxed_slice())
        }
        Err(dwpt_err) => Err(QuorixError::StorageCorruption {
            reason: format!(
                "failed to decode NORMS section as either NormsReader ({v1_err}) or DWPT NormsSectionReader ({dwpt_err})"
            ),
            caused_by: None,
        }),
    }
}

enum CachedDocValuesEntry {
    Numeric {
        entry: FieldColumnDirEntry,
        kind: ColumnKind,
        block_offsets: Box<[u64]>,
        window_index: OnceLock<Option<Box<crate::doc_values::reader::NumericWindowIndex>>>,
        dict_stats: OnceLock<Option<Box<crate::doc_values::reader::TableDictStats>>>,
    },
    SortedKeyword {
        entry: FieldColumnDirEntry,
    },
}

type SegmentDropHook = (usize, Box<dyn FnOnce() + Send + Sync>);

struct QsegSegmentInner {
    cache_id: u64,
    qseg: Arc<QsegReader>,
    field_infos: Option<FieldInfosProto>,
    field_info_by_id: CoarseMap<u32, usize>,
    field_id_by_name: CoarseMap<String, FieldId>,
    bm25_stats_by_id: CoarseMap<u32, FieldBm25Stats>,
    has_term_dict: bool,
    term_dict_fields: BTreeSet<u32>,
    term_dict_entries: CoarseMap<u32, TermDictFieldDirEntry>,
    has_postings: bool,
    has_positions: bool,
    positions_backing: OnceLock<OwnedSectionBacking>,
    positions_init_lock: Mutex<()>,
    doc_values_backing: Option<OwnedSectionBacking>,
    doc_values_cache: CoarseMap<u32, CachedDocValuesEntry>,
    doc_values_doc_count: u32,
    /// `_seq_no` as a numeric column, built from the `_id` index on first use.
    seq_no_column: OnceLock<Option<SeqNoColumn>>,
    /// Field information the `_seq_no` column reports: a `long` read from doc values.
    seq_no_info: FieldInfoEntry,
    /// Circuit breakers consulted when falling back to heap allocations or building derived maps.
    breakers: OnceLock<CircuitBreakerRegistry>,
    /// Per-engine `QTD2` chunk and term-metadata caches bound by the owning engine.
    term_dict_caches: OnceLock<Arc<crate::term_dict::TermDictCaches>>,
    /// Opaque handle to the owning engine's segment filter bitset cache.
    filter_cache_slot: OnceLock<Arc<dyn std::any::Any + Send + Sync>>,
    /// Callbacks run once when the last reader clone for this segment drops.
    drop_hooks: Mutex<Vec<SegmentDropHook>>,
    /// `(field_id, scaling_factor)` of the `scaled_float` columns, supplied from the index
    /// mapping; empty until [`QsegSegmentReader::set_scaled_fields`] runs.
    scaled_fields: crate::arc_swap::ArcSwap<Vec<(u32, f64)>>,
    /// `alias path -> target path` of the mapping's `alias` fields; empty until
    /// [`QsegSegmentReader::set_field_aliases`] runs.
    field_aliases: crate::arc_swap::ArcSwap<std::collections::BTreeMap<String, String>>,
    /// `field path -> mapped date format` of `date` fields with an explicit `format`.
    date_formats: crate::arc_swap::ArcSwap<std::collections::BTreeMap<String, String>>,
    /// `field path -> normalizer filter list` of the mapping's normalized `keyword` fields.
    keyword_normalizers: crate::arc_swap::ArcSwap<std::collections::BTreeMap<String, String>>,
    /// `field path -> value` of the mapping's `constant_keyword` fields.
    constant_keywords: crate::arc_swap::ArcSwap<std::collections::BTreeMap<String, String>>,
    /// Shard salt mixed into `random_score` seeds.
    random_score_salt: std::sync::atomic::AtomicI32,
    /// Number of the open index this reader belongs to.
    index_token: std::sync::atomic::AtomicU64,
    bkd_entries: CoarseMap<u32, BkdFieldDirEntry>,
    bkd_nd_entries: CoarseMap<u32, BkdFieldDirEntry>,
    norms_backing: Option<OwnedSectionBacking>,
    norms_spans: Box<[(u32, usize, usize)]>,
    has_block_join: bool,
    index_sort_spec: Option<IndexSortSpec>,
    has_id_index: bool,
    /// Bloom filter geometry of the `_id` table `(block_count, bits_per_key)`, `None` without one.
    id_bloom: Option<(u32, u8)>,
    doc_id_to_primary_id: OnceLock<IdTableBacking>,
    id_table_init_lock: Mutex<()>,
    has_star_tree: bool,
    vector_section: Option<VectorSectionReader>,
    vector_section_offset: Option<u64>,
    stored_backend: Option<Box<dyn StoredFieldsBackend>>,
}

impl Drop for QsegSegmentInner {
    fn drop(&mut self) {
        if let Some(caches) = self.term_dict_caches.get() {
            caches.evict_segment(self.cache_id);
        }
        let hooks = self
            .drop_hooks
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for (_, hook) in hooks.drain(..) {
            hook();
        }
    }
}

impl fmt::Debug for QsegSegmentInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QsegSegmentInner")
            .field("ulid", &self.qseg.segment_ulid())
            .field("doc_count", &self.qseg.doc_count())
            .field("has_postings", &self.has_postings)
            .field("has_positions", &self.has_positions)
            .field("has_id_index", &self.has_id_index)
            .field("has_stored_backend", &self.stored_backend.is_some())
            .finish()
    }
}

impl QsegSegmentInner {
    fn build(
        qseg: Arc<QsegReader>,
        explicit_stored_backend: Option<Box<dyn StoredFieldsBackend>>,
        initial_breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<Self> {
        let field_infos = qseg.read_field_infos()?;
        let mut field_info_by_id = CoarseMap::new();
        let mut field_id_by_name = CoarseMap::new();
        if let Some(ref protos) = field_infos {
            for (idx, entry) in protos.fields.iter().enumerate() {
                field_info_by_id.insert(entry.field_id, idx);
                field_id_by_name.insert(entry.name.clone(), FieldId::new(entry.field_id));
            }
        }

        let mut bm25_stats_by_id = CoarseMap::new();
        for stat in &qseg.footer().field_stats {
            bm25_stats_by_id.insert(stat.field_id, stat.clone());
        }

        let has_term_dict = qseg.section_entry(SectionKind::TermDictFst).is_some();
        let mut term_dict_fields = BTreeSet::new();
        let mut term_dict_entries = CoarseMap::new();
        if has_term_dict {
            let td = TermDictSectionReader::open_from_qseg(&qseg)?;
            for &entry in td.directory() {
                term_dict_fields.insert(entry.field_id);
                term_dict_entries.insert(entry.field_id, entry);
            }
            if bm25_stats_by_id.is_empty() {
                for stat in td.field_bm25_stats() {
                    bm25_stats_by_id.insert(stat.field_id, stat);
                }
            }
        }

        let has_postings = qseg.section_entry(SectionKind::Postings).is_some();

        let has_positions = if let Some(pos_raw) = qseg.section_bytes(SectionKind::PositionsOffsets)
        {
            if sidecar::parse_zstd_wrapper(SectionKind::PositionsOffsets, pos_raw)?.is_some() {
                // Validate only the 32-byte `PositionsHeader` at open time instead of unpacking
                // multi-gigabyte legacy `QPOZ` payloads onto the heap.
                let mut prefix = [0u8; POSITIONS_HEADER_LEN];
                let _ =
                    sidecar::read_zstd_prefix(SectionKind::PositionsOffsets, pos_raw, &mut prefix)?;
                let _ = PositionsSectionReader::open(&prefix)?;
            } else {
                let _ = PositionsSectionReader::open(pos_raw)?;
            }
            true
        } else {
            false
        };
        let positions_backing = OnceLock::new();

        let mut doc_values_cache = CoarseMap::new();
        let mut doc_values_doc_count = qseg.doc_count();
        let doc_values_backing = if qseg.section_bytes(SectionKind::DocValues).is_some() {
            let backing =
                sidecar::load_owned_section(&qseg, SectionKind::DocValues, initial_breakers)?;
            {
                let dv_bytes =
                    backing
                        .as_slice(&qseg, SectionKind::DocValues)
                        .ok_or_else(|| QuorixError::StorageCorruption {
                            reason: "DOC_VALUES section backing unavailable".to_owned(),
                            caused_by: None,
                        })?;
                let dv = DocValuesSectionReader::open(dv_bytes)?;
                doc_values_doc_count = dv.doc_count();
                if doc_values_doc_count != qseg.doc_count() {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "DOC_VALUES doc_count ({doc_values_doc_count}) does not match segment doc_count ({})",
                            qseg.doc_count()
                        ),
                        caused_by: None,
                    });
                }
                // Verify column XXH3-64 checksums and pre-parse block offsets ONCE at open time.
                dv.verify_all_columns()?;
                for &entry in dv.directory() {
                    let kind = entry.kind()?;
                    if kind == ColumnKind::SortedKeyword {
                        let _ = DocValuesSectionReader::sorted_keyword_column_unverified(
                            dv_bytes,
                            doc_values_doc_count,
                            &entry,
                        )?;
                        doc_values_cache.insert(
                            entry.field_id,
                            CachedDocValuesEntry::SortedKeyword { entry },
                        );
                    } else {
                        let block_offsets = dv.parse_numeric_block_offsets(&entry)?;
                        doc_values_cache.insert(
                            entry.field_id,
                            CachedDocValuesEntry::Numeric {
                                entry,
                                kind,
                                block_offsets,
                                window_index: OnceLock::new(),
                                dict_stats: OnceLock::new(),
                            },
                        );
                    }
                }
            }
            Some(backing)
        } else {
            None
        };

        let mut bkd_entries = CoarseMap::new();
        let mut bkd_nd_entries = CoarseMap::new();
        if qseg.section_entry(SectionKind::BkdPoints).is_some() {
            let bkd = BkdSectionReader::open_from_qseg(&qseg)?;
            for entry in bkd.field_entries() {
                let fid = entry.field_id();
                // Verify each BKD field checksum and inner tree once at open time.
                if BkdKeyKind::try_from_u8(entry.key_kind).is_ok() {
                    let _ = bkd.field(fid)?;
                    bkd_entries.insert(fid.as_u32(), *entry);
                } else if BkdNdKeyKind::try_from_u8(entry.key_kind).is_ok() {
                    let _ = bkd.nd_field(fid)?;
                    bkd_nd_entries.insert(fid.as_u32(), *entry);
                } else {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "unknown BKD key_kind {} for field {}",
                            entry.key_kind, fid
                        ),
                        caused_by: None,
                    });
                }
            }
        }

        let (norms_backing, norms_spans) = if qseg.section_bytes(SectionKind::Norms).is_some() {
            let backing = sidecar::load_owned_section(&qseg, SectionKind::Norms, initial_breakers)?;
            let spans = {
                let slice = backing.as_slice(&qseg, SectionKind::Norms).ok_or_else(|| {
                    QuorixError::StorageCorruption {
                        reason: "NORMS section backing unavailable".to_owned(),
                        caused_by: None,
                    }
                })?;
                parse_norms_spans(slice, qseg.doc_count())?
            };
            (Some(backing), spans)
        } else {
            (None, Box::new([]) as Box<[(u32, usize, usize)]>)
        };

        let mut has_block_join = false;
        let mut index_sort_spec = if !qseg.footer().index_sort_spec.is_empty() {
            Some(IndexSortSpec::from_proto(&qseg.footer().index_sort_spec)?)
        } else {
            None
        };
        if qseg.section_entry(SectionKind::BlockJoinMeta).is_some() {
            let bj = BlockJoinReader::open_from_qseg(&qseg)?;
            has_block_join = true;
            if index_sort_spec.is_none()
                && let Some(spec) = bj.index_sort_spec()
            {
                index_sort_spec = Some(spec.clone());
            }
        }

        let (has_id_index, id_bloom) = if qseg.section_entry(SectionKind::IdPrimaryIndex).is_some()
        {
            let id_reader = IdPrimaryIndexReader::from_qseg(&qseg)?;
            let header = id_reader.header();
            (
                true,
                Some((header.bloom_block_count, header.bloom_bits_per_key)),
            )
        } else {
            (false, None)
        };

        let has_star_tree = if qseg.section_entry(SectionKind::StarTree).is_some() {
            let _ = StarTreeReader::open_from_qseg(&qseg)?;
            true
        } else {
            false
        };

        let (vector_section, vector_section_offset) = match qseg.section_entry(SectionKind::Vectors)
        {
            Some(entry) => {
                let reader =
                    VectorSectionReader::from_qseg_open_with_breakers(&qseg, initial_breakers)
                        .map_err(|err| match err {
                            crate::vectors::VectorSectionError::CircuitBreaking(cb) => cb,
                            other => QuorixError::StorageCorruption {
                                reason: other.to_string(),
                                caused_by: None,
                            },
                        })?;
                (reader, Some(entry.offset))
            }
            None => (None, None),
        };

        let stored_backend = match explicit_stored_backend {
            Some(backend) => Some(backend),
            None => match qseg.section_bytes(SectionKind::StoredFields) {
                None => None,
                Some(bytes) => match bytes.get(..4) {
                    Some(magic) if magic == QSTF_MAGIC => {
                        Some(Box::new(InMemoryQstfBackend::open(Arc::clone(&qseg))?)
                            as Box<dyn StoredFieldsBackend>)
                    }
                    Some(magic) if magic == DWPT_STORED_FIELDS_MAGIC => {
                        let _ = DwptStoredFieldsSectionReader::from_qseg(&qseg)?;
                        Some(Box::new(QsrcStoredBackend {
                            qseg: Arc::clone(&qseg),
                        }) as Box<dyn StoredFieldsBackend>)
                    }
                    Some(magic)
                        if magic == DWPT_STORED_FIELDS_LZ4_MAGIC
                            || magic == DWPT_STORED_FIELDS_ZSTD_MAGIC =>
                    {
                        let _ = DwptQsfzSectionReader::from_qseg(&qseg)?;
                        Some(Box::new(QsfzStoredBackend {
                            qseg: Arc::clone(&qseg),
                        }) as Box<dyn StoredFieldsBackend>)
                    }
                    _ => {
                        return Err(QuorixError::StorageCorruption {
                            reason:
                                "unrecognized STORED_FIELDS section magic (expected QSTF, QSRC, QSFZ, or QSF2)"
                                    .to_owned(),
                            caused_by: None,
                        });
                    }
                },
            },
        };

        qseg.advise_for_search();

        static NEXT_CACHE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let cache_id = NEXT_CACHE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            cache_id,
            qseg,
            field_infos,
            field_info_by_id,
            field_id_by_name,
            bm25_stats_by_id,
            has_term_dict,
            term_dict_fields,
            term_dict_entries,
            has_postings,
            has_positions,
            positions_backing,
            positions_init_lock: Mutex::new(()),
            doc_values_backing,
            doc_values_cache,
            doc_values_doc_count,
            seq_no_column: OnceLock::new(),
            seq_no_info: crate::reader::seq_no_column::seq_no_field_info(),
            breakers: {
                let cell = OnceLock::new();
                if let Some(reg) = initial_breakers {
                    let _ = cell.set(reg.clone());
                }
                cell
            },
            term_dict_caches: OnceLock::new(),
            filter_cache_slot: OnceLock::new(),
            drop_hooks: Mutex::new(Vec::new()),
            scaled_fields: crate::arc_swap::ArcSwap::from_pointee(Vec::new()),
            field_aliases: crate::arc_swap::ArcSwap::from_pointee(std::collections::BTreeMap::new()),
            date_formats: crate::arc_swap::ArcSwap::from_pointee(std::collections::BTreeMap::new()),
            keyword_normalizers: crate::arc_swap::ArcSwap::from_pointee(
                std::collections::BTreeMap::new(),
            ),
            constant_keywords: crate::arc_swap::ArcSwap::from_pointee(
                std::collections::BTreeMap::new(),
            ),
            random_score_salt: std::sync::atomic::AtomicI32::new(0),
            index_token: std::sync::atomic::AtomicU64::new(0),
            bkd_entries,
            bkd_nd_entries,
            norms_backing,
            norms_spans,
            has_block_join,
            index_sort_spec,
            has_id_index,
            id_bloom,
            doc_id_to_primary_id: OnceLock::new(),
            id_table_init_lock: Mutex::new(()),
            has_star_tree,
            vector_section,
            vector_section_offset,
            stored_backend,
        })
    }

    fn primary_id_for_doc(&self, doc_id: u32) -> Option<&str> {
        if !self.has_id_index {
            return None;
        }
        let reader = IdPrimaryIndexReader::from_qseg(&self.qseg).ok()?;
        if reader.has_doc_table() {
            return reader.id_for_doc_cached(self.qseg.segment_ulid(), doc_id);
        }
        let table = match self.doc_id_to_primary_id.get() {
            Some(t) => t,
            None => {
                let _guard = self
                    .id_table_init_lock
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if self.doc_id_to_primary_id.get().is_none() {
                    let loaded = sidecar::load_id_table(&self.qseg, &reader, self.breakers.get())
                        .ok()
                        .flatten()?;
                    let _ = self.doc_id_to_primary_id.set(loaded);
                }
                self.doc_id_to_primary_id.get()?
            }
        };
        let (offset, len) = table.get(doc_id)?;
        reader.id_from_offset(offset, len)
    }

    fn primary_ids_for_docs(
        &self,
        doc_ids: &[u32],
        live_docs: &EffectiveLiveDocs<'_>,
    ) -> Vec<Option<&str>> {
        let mut out = vec![None; doc_ids.len()];
        if !self.has_id_index || doc_ids.is_empty() {
            return out;
        }
        let Ok(reader) = IdPrimaryIndexReader::from_qseg(&self.qseg) else {
            return out;
        };
        if reader.has_doc_table() {
            let mut live_ids = Vec::with_capacity(doc_ids.len());
            let mut live_pos = Vec::with_capacity(doc_ids.len());
            for (pos, &doc_id) in doc_ids.iter().enumerate() {
                if live_docs.is_live(doc_id) {
                    live_ids.push(doc_id);
                    live_pos.push(pos);
                }
            }
            if !live_ids.is_empty() {
                let resolved = reader.ids_for_docs(self.qseg.segment_ulid(), &live_ids);
                for (pos, id) in live_pos.into_iter().zip(resolved) {
                    out[pos] = id;
                }
            }
            return out;
        }
        let table = match self.doc_id_to_primary_id.get() {
            Some(t) => t,
            None => {
                let _guard = self
                    .id_table_init_lock
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if self.doc_id_to_primary_id.get().is_none() {
                    let Ok(Some(loaded)) =
                        sidecar::load_id_table(&self.qseg, &reader, self.breakers.get())
                    else {
                        return out;
                    };
                    let _ = self.doc_id_to_primary_id.set(loaded);
                }
                let Some(t) = self.doc_id_to_primary_id.get() else {
                    return out;
                };
                t
            }
        };
        for (pos, &doc_id) in doc_ids.iter().enumerate() {
            if live_docs.is_live(doc_id)
                && let Some((offset, len)) = table.get(doc_id)
            {
                out[pos] = reader.id_from_offset(offset, len);
            }
        }
        out
    }

    fn norms_slice(&self, field_id: FieldId) -> Option<&[u8]> {
        let idx = self
            .norms_spans
            .binary_search_by_key(&field_id.as_u32(), |&(id, _, _)| id)
            .ok()?;
        let (_, offset, len) = self.norms_spans[idx];
        let bytes = self
            .norms_backing
            .as_ref()
            .and_then(|b| b.as_slice(&self.qseg, SectionKind::Norms))?;
        bytes.get(offset..offset + len)
    }

    fn positions_bytes_checked(&self) -> QuorixResult<Option<&[u8]>> {
        if let Some(backing) = self.positions_backing.get() {
            return Ok(backing.as_slice(&self.qseg, SectionKind::PositionsOffsets));
        }
        let _guard = self
            .positions_init_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(backing) = self.positions_backing.get() {
            return Ok(backing.as_slice(&self.qseg, SectionKind::PositionsOffsets));
        }
        if self
            .qseg
            .section_bytes(SectionKind::PositionsOffsets)
            .is_none()
        {
            return Ok(None);
        }
        let backing = sidecar::load_owned_section(
            &self.qseg,
            SectionKind::PositionsOffsets,
            self.breakers.get(),
        )?;
        let _ = self.positions_backing.set(backing);
        Ok(self
            .positions_backing
            .get()
            .and_then(|b| b.as_slice(&self.qseg, SectionKind::PositionsOffsets)))
    }
}

fn validate_live_docs(qseg: &QsegReader, live_docs: Option<&LiveDocs>) -> QuorixResult<()> {
    if let Some(ld) = live_docs {
        if ld.segment_ulid() != qseg.segment_ulid() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "LiveDocs ULID mismatch: segment={}, live_docs={}",
                    qseg.segment_ulid(),
                    ld.segment_ulid()
                ),
            });
        }
        if ld.doc_count() != qseg.doc_count() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "LiveDocs doc_count mismatch for {}: segment={}, live_docs={}",
                    qseg.segment_ulid(),
                    qseg.doc_count(),
                    ld.doc_count()
                ),
            });
        }
    }
    Ok(())
}

/// Concrete [`SegmentReader`] backed by an immutable `.qseg` [`QsegReader`] (`MmapSlice`),
/// optional `.del` [`LiveDocs`], optional [`StoredFieldsReader`] (`QSTF` with buffered
/// `QSRC`/`QSFZ`/`QSF2` fallback), and optional [`DlsBitsetProvider`] with lock-free bitset
/// caching.
#[derive(Clone)]
pub struct QsegSegmentReader {
    inner: Arc<QsegSegmentInner>,
    live_docs: Option<Arc<LiveDocs>>,
    dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
    dls_cache: Arc<DlsBitsetCache>,
    masked_dicts: Arc<crate::reader::MaskedDictCache>,
}

impl fmt::Debug for QsegSegmentReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QsegSegmentReader")
            .field("inner", &self.inner)
            .field("live_docs", &self.live_docs.as_ref().map(|ld| ld.del_gen()))
            .field("has_dls_provider", &self.dls_provider.is_some())
            .finish()
    }
}

impl QsegSegmentReader {
    /// Bytes of the segment file.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.inner.qseg.file_len()
    }

    /// Estimated heap bytes retained while holding this reader open in `flushed`:
    /// counts the reader's in-memory metadata tables and any heap section fallbacks, plus the full
    /// bundle length only when the segment is not file-backed (`mmap`).
    #[must_use]
    pub fn flushed_tracked_bytes(&self) -> u64 {
        let backing_heap = |b: &OwnedSectionBacking| match b {
            OwnedSectionBacking::Heap { bytes, .. } => bytes.len() as u64,
            OwnedSectionBacking::InQseg | OwnedSectionBacking::Sidecar(_) => 0,
        };
        let mut heap = (std::mem::size_of::<QsegSegmentInner>() as u64).saturating_add(4 * 1024);
        if let Some(ref protos) = self.inner.field_infos {
            for f in &protos.fields {
                heap = heap.saturating_add(f.name.len() as u64 + 128);
            }
        }
        heap = heap
            .saturating_add((self.inner.term_dict_fields.len() as u64) * 32)
            .saturating_add((self.inner.term_dict_entries.len() as u64) * 96)
            .saturating_add((self.inner.bkd_entries.len() as u64) * 96)
            .saturating_add((self.inner.bkd_nd_entries.len() as u64) * 96)
            .saturating_add((self.inner.norms_spans.len() as u64) * 24)
            .saturating_add((self.inner.bm25_stats_by_id.len() as u64) * 48);
        for entry in self.inner.doc_values_cache.values() {
            heap = heap.saturating_add(128);
            if let CachedDocValuesEntry::Numeric { block_offsets, .. } = entry {
                heap = heap.saturating_add((block_offsets.len() as u64) * 8);
            }
        }
        if let Some(ref b) = self.inner.doc_values_backing {
            heap = heap.saturating_add(backing_heap(b));
        }
        if let Some(ref b) = self.inner.norms_backing {
            heap = heap.saturating_add(backing_heap(b));
        }
        if let Some(b) = self.inner.positions_backing.get() {
            heap = heap.saturating_add(backing_heap(b));
        }
        if self.inner.qseg.source_path().is_none() {
            heap.saturating_add(self.inner.qseg.file_len())
        } else {
            heap = heap.saturating_add(self.masked_dicts.approx_bytes() as u64);
            heap
        }
    }

    /// Opens the segment's `_id` primary index without swallowing section decode errors.
    /// Returns `Ok(None)` only when the segment carries no `IdPrimaryIndex` section.
    pub fn try_id_primary_index(
        &self,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<ScopedIdIndex<'_>>> {
        if !self.inner.has_id_index {
            return Ok(None);
        }
        let inner = IdPrimaryIndexReader::from_qseg(&self.inner.qseg)?;
        let live_docs = self.effective_live_docs(sec);
        Ok(Some(ScopedIdIndex::new(Some(inner), live_docs)))
    }

    /// Number of live root documents in this segment, excluding nested child documents.
    #[must_use]
    pub fn live_root_doc_count(&self, _priv: &InternalSystemPrivilege) -> u64 {
        if !self.inner.has_block_join {
            let total = u64::from(self.inner.qseg.doc_count());
            let dead = self
                .live_docs()
                .map_or(0, |ld| u64::from(ld.deleted_count()));
            return total.saturating_sub(dead);
        }
        let Ok(bj) = BlockJoinReader::open_from_qseg(&self.inner.qseg) else {
            let total = u64::from(self.inner.qseg.doc_count());
            let dead = self
                .live_docs()
                .map_or(0, |ld| u64::from(ld.deleted_count()));
            return total.saturating_sub(dead);
        };
        let Some(roots) = bj.parent_bitset(0) else {
            let total = u64::from(self.inner.qseg.doc_count());
            let dead = self
                .live_docs()
                .map_or(0, |ld| u64::from(ld.deleted_count()));
            return total.saturating_sub(dead);
        };
        let Some(live) = self.live_docs() else {
            return u64::from(roots.count_ones());
        };
        let mut count = 0u64;
        let max_doc = self.inner.qseg.doc_count();
        let mut doc = 0u32;
        while doc < max_doc {
            let Some(parent) = roots.next_set_bit(doc) else {
                break;
            };
            if parent >= max_doc {
                break;
            }
            if live.is_live(parent) {
                count += 1;
            }
            doc = parent.saturating_add(1);
        }
        count
    }

    /// Minimum and maximum of a field over every document the segment was written with,
    /// deleted ones included. `None` when the segment holds no such statistics.
    #[must_use]
    pub fn field_min_max(&self, field_id: FieldId) -> Option<&crate::qseg::FieldMinMaxStats> {
        self.inner
            .qseg
            .footer()
            .min_max_stats
            .iter()
            .find(|stat| stat.field_id == field_id.as_u32())
    }

    /// Opens a segment from `io`, mapping immutable sections via `mmap_read_only` and opening
    /// `QSTF` stored fields through a non-`mmap` buffered [`StoredFieldsReader`].
    pub async fn open_from_storage<S: StorageIo>(
        io: &S,
        buf_pool: Arc<AlignedBufPool>,
        qseg_path: &Path,
        live_docs: Option<Arc<LiveDocs>>,
        dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
    ) -> QuorixResult<Self> {
        let qseg = Arc::new(QsegReader::open_from_storage(io, qseg_path).await?);
        validate_live_docs(&qseg, live_docs.as_deref())?;

        let is_qstf = qseg
            .section_bytes(SectionKind::StoredFields)
            .and_then(|b| b.get(..4))
            .is_some_and(|m| m == QSTF_MAGIC);

        if is_qstf {
            let entry = qseg
                .section_entry(SectionKind::StoredFields)
                .expect("QSTF section present");
            let file = io.open_buffered(qseg_path, OpenFlags::read_only()).await?;
            let _ = file.advise_read(FileAdvice::Random, 0, 0);
            let stored_reader =
                StoredFieldsReader::open_from_qseg_entry(file, entry, buf_pool).await?;
            Self::from_qseg_with_stored_reader(qseg, stored_reader, live_docs, dls_provider)
        } else {
            Self::from_qseg(qseg, live_docs, dls_provider)
        }
    }

    /// Constructs a reader over an already-opened [`QsegReader`].
    ///
    /// Supports `QSRC`/`QSFZ`/`QSF2` and `QSTF` sections directly, including read-only
    /// `mmap`-backed immutable `.qseg` bundles (QSTF block checksums are verified on fetch).
    pub fn from_qseg(
        qseg: Arc<QsegReader>,
        live_docs: Option<Arc<LiveDocs>>,
        dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
    ) -> QuorixResult<Self> {
        Self::from_qseg_with_breakers(qseg, live_docs, dls_provider, None)
    }

    /// Like [`Self::from_qseg`], binding `breakers` before opening so any legacy-section heap
    /// fallback counts against [`quorix_common::BreakerKind::Fielddata`].
    pub fn from_qseg_with_breakers(
        qseg: Arc<QsegReader>,
        live_docs: Option<Arc<LiveDocs>>,
        dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<Self> {
        validate_live_docs(&qseg, live_docs.as_deref())?;
        let inner = Arc::new(QsegSegmentInner::build(qseg, None, breakers)?);
        Ok(Self {
            inner,
            live_docs,
            dls_provider,
            dls_cache: Arc::new(DlsBitsetCache::new()),
            masked_dicts: Arc::new(crate::reader::MaskedDictCache::new()),
        })
    }

    /// Constructs a reader pairing `qseg` with an explicit non-`mmap` buffered
    /// [`StoredFieldsReader<F>`] for Section 7 (`QSTF`).
    pub fn from_qseg_with_stored_reader<F: RandomReadWrite>(
        qseg: Arc<QsegReader>,
        stored_reader: StoredFieldsReader<F>,
        live_docs: Option<Arc<LiveDocs>>,
        dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
    ) -> QuorixResult<Self> {
        validate_live_docs(&qseg, live_docs.as_deref())?;
        let has_qstf = qseg
            .section_bytes(SectionKind::StoredFields)
            .and_then(|b| b.get(..4))
            .is_some_and(|m| m == QSTF_MAGIC);
        if !has_qstf {
            return Err(QuorixError::IllegalArgument {
                reason: "from_qseg_with_stored_reader requires a QSTF Section 7 (STORED_FIELDS)"
                    .to_owned(),
            });
        }
        if stored_reader.doc_count() != qseg.doc_count() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "StoredFieldsReader doc_count ({}) does not match segment doc_count ({})",
                    stored_reader.doc_count(),
                    qseg.doc_count()
                ),
            });
        }
        let backend: Box<dyn StoredFieldsBackend> = Box::new(BufferedQstfBackend(stored_reader));
        let inner = Arc::new(QsegSegmentInner::build(qseg, Some(backend), None)?);
        Ok(Self {
            inner,
            live_docs,
            dls_provider,
            dls_cache: Arc::new(DlsBitsetCache::new()),
            masked_dicts: Arc::new(crate::reader::MaskedDictCache::new()),
        })
    }

    /// Marks this segment's mapping so clean page-cache pages of its backing file are dropped once
    /// the last snapshot holding this reader finishes and drops it.
    pub fn mark_evict_on_drop(&self) {
        self.inner.qseg.mark_evict_on_drop();
    }

    /// Returns a zero-copy clone with updated `.del` [`LiveDocs`], sharing all immutable section
    /// readers and the DLS cache.
    pub fn try_with_live_docs(&self, live_docs: Option<Arc<LiveDocs>>) -> QuorixResult<Self> {
        validate_live_docs(&self.inner.qseg, live_docs.as_deref())?;
        Ok(Self {
            inner: Arc::clone(&self.inner),
            live_docs,
            dls_provider: self.dls_provider.clone(),
            dls_cache: Arc::clone(&self.dls_cache),
            masked_dicts: Arc::new(crate::reader::MaskedDictCache::new()),
        })
    }

    /// Declares the `scaled_float` fields of this segment (`field name -> scaling_factor` from
    /// the index mapping). Their doc-values columns then decode to `stored * (1.0 / factor)`
    /// through every `f64` accessor of [`ScopedDocValues`]; the setting is shared by all clones
    /// of this reader and replaces any earlier one.
    pub fn set_scaled_fields(&self, factors: &std::collections::BTreeMap<String, f64>) {
        let mut resolved: Vec<(u32, f64)> = Vec::new();
        for (name, &factor) in factors {
            if let Some(fid) = self.inner.field_id_by_name.get(name) {
                resolved.push((fid.as_u32(), factor));
            }
        }
        self.inner.scaled_fields.store(Arc::new(resolved));
    }

    /// Declares the `alias` fields of the index mapping (`alias path -> target path`), so a
    /// field lookup by an alias name resolves to the column of its target. Shared by all clones
    /// of this reader and replaces any earlier setting.
    pub fn set_field_aliases(&self, aliases: &std::collections::BTreeMap<String, String>) {
        self.set_field_aliases_shared(&Arc::new(aliases.clone()));
    }

    /// Shares an existing `alias` map across readers without cloning the map per segment.
    pub fn set_field_aliases_shared(
        &self,
        aliases: &Arc<std::collections::BTreeMap<String, String>>,
    ) {
        self.inner.field_aliases.store(Arc::clone(aliases));
    }

    /// Sets the shard salt of `random_score`: `index name hash << 10 | shard id`. Shared by all
    /// clones of this reader.
    pub fn set_random_score_salt(&self, salt: i32) {
        self.inner
            .random_score_salt
            .store(salt, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets the number of the open index this reader belongs to. Shared by all clones of this
    /// reader. Published last with `Release` so readers that already carry this token have every
    /// other index setting visible.
    pub fn set_index_token(&self, token: u64) {
        self.inner
            .index_token
            .store(token, std::sync::atomic::Ordering::Release);
    }

    /// Binds circuit breakers for lazy fallback allocations and derived tables (first call wins).
    pub fn set_breakers(&self, breakers: CircuitBreakerRegistry) {
        let _ = self.inner.breakers.set(breakers);
    }

    /// Binds per-engine `QTD2` chunk and term-metadata caches (first call wins).
    pub fn set_term_dict_caches(&self, caches: Arc<crate::term_dict::TermDictCaches>) {
        let _ = self.inner.term_dict_caches.set(caches);
    }

    /// Binds the owning engine's opaque segment filter cache handle (first call wins).
    pub fn set_filter_cache_slot(&self, slot: Arc<dyn std::any::Any + Send + Sync>) {
        let _ = self.inner.filter_cache_slot.set(slot);
    }

    /// Unique instance id of this reader's immutable segment state.
    #[must_use]
    pub fn cache_id(&self) -> u64 {
        self.inner.cache_id
    }

    /// Registers a drop hook executed once when the last clone of this reader drops.
    pub fn register_drop_hook(&self, token: usize, hook: Box<dyn FnOnce() + Send + Sync>) {
        let mut hooks = self
            .inner
            .drop_hooks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if hooks.iter().any(|(existing, _)| *existing == token) {
            return;
        }
        hooks.push((token, hook));
    }

    /// Declares the explicit `format` of the mapping's `date` fields (`field path -> format`),
    /// used to render their values and bucket keys. Shared by all clones of this reader.
    pub fn set_date_formats(&self, formats: &std::collections::BTreeMap<String, String>) {
        self.set_date_formats_shared(&Arc::new(formats.clone()));
    }

    /// Shares an existing date-format map across readers without cloning the map per segment.
    pub fn set_date_formats_shared(
        &self,
        formats: &Arc<std::collections::BTreeMap<String, String>>,
    ) {
        self.inner.date_formats.store(Arc::clone(formats));
    }

    /// Declares the normalizer filter lists of the mapping's normalized `keyword` fields
    /// (`field path -> filters`). Shared by all clones of this reader.
    pub fn set_keyword_normalizers(
        &self,
        normalizers: &std::collections::BTreeMap<String, String>,
    ) {
        self.set_keyword_normalizers_shared(&Arc::new(normalizers.clone()));
    }

    /// Shares an existing keyword-normalizer map across readers without cloning the map per
    /// segment.
    pub fn set_keyword_normalizers_shared(
        &self,
        normalizers: &Arc<std::collections::BTreeMap<String, String>>,
    ) {
        self.inner
            .keyword_normalizers
            .store(Arc::clone(normalizers));
    }

    /// Declares the values of the mapping's `constant_keyword` fields (`field path -> value`).
    /// Shared by all clones of this reader.
    pub fn set_constant_keywords(&self, values: &std::collections::BTreeMap<String, String>) {
        self.set_constant_keywords_shared(&Arc::new(values.clone()));
    }

    /// Shares an existing `constant_keyword` map across readers without cloning the map per
    /// segment.
    pub fn set_constant_keywords_shared(
        &self,
        values: &Arc<std::collections::BTreeMap<String, String>>,
    ) {
        self.inner.constant_keywords.store(Arc::clone(values));
    }

    /// Panicking convenience wrapper around [`Self::try_with_live_docs`] for validated `.del`
    /// rotations.
    #[must_use]
    pub fn with_live_docs(&self, live_docs: Option<Arc<LiveDocs>>) -> Self {
        self.try_with_live_docs(live_docs)
            .expect("with_live_docs requires matching segment ULID and doc_count")
    }

    /// Returns a zero-copy clone bound to a new [`DlsBitsetProvider`], resetting the DLS cache.
    #[must_use]
    pub fn with_dls_provider(&self, dls_provider: Option<Arc<dyn DlsBitsetProvider>>) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            live_docs: self.live_docs.clone(),
            dls_provider,
            dls_cache: Arc::new(DlsBitsetCache::new()),
            masked_dicts: Arc::clone(&self.masked_dicts),
        }
    }

    /// Segment-side cache for masked keyword ordinal dictionaries, dropped with this snapshot.
    #[must_use]
    pub fn masked_dict_cache(&self) -> Arc<crate::reader::MaskedDictCache> {
        Arc::clone(&self.masked_dicts)
    }

    /// Heap bytes held by the digested stored-fields compression dictionary.
    ///
    /// The dictionary is digested once by the first stored-fields fetch that needs it; the
    /// result is `0` before that and for sections without a Zstd dictionary.
    #[must_use]
    pub fn stored_fields_dictionary_resident_bytes(&self) -> usize {
        self.inner
            .stored_backend
            .as_deref()
            .map_or(0, StoredFieldsBackend::dictionary_resident_bytes)
    }

    /// Returns the attached [`LiveDocs`] snapshot, if any.
    #[inline]
    #[must_use]
    pub fn live_docs(&self) -> Option<&Arc<LiveDocs>> {
        self.live_docs.as_ref()
    }

    /// Looks up the live document of `id` in the `_id` table for version resolution.
    ///
    /// `hash` must be [`hash_doc_id`](crate::id_index::hash_doc_id) of `id`. The Bloom filter is
    /// probed first from the cached geometry, so a segment that does not hold `id` costs one
    /// cache line and no table parsing. Documents deleted in this reader's [`LiveDocs`] are
    /// skipped. The audited privilege token marks the bypass of DLS: version resolution must see
    /// every document regardless of the caller's role.
    #[must_use]
    pub fn lookup_live_id(
        &self,
        _privilege: &InternalSystemPrivilege,
        id: &str,
        hash: u64,
    ) -> Option<IdEntry> {
        let (block_count, bits_per_key) = self.inner.id_bloom?;
        let section = self.inner.qseg.section_bytes(SectionKind::IdPrimaryIndex)?;
        let bloom_end = (block_count as usize)
            .checked_mul(BLOOM_BLOCK_BYTES)?
            .checked_add(ID_PRIMARY_INDEX_HEADER_LEN)?;
        let bloom = SplitBlockBloomView::from_bytes(
            section.get(ID_PRIMARY_INDEX_HEADER_LEN..bloom_end)?,
            bits_per_key,
        )
        .ok()?;
        if !bloom.might_contain_hash(hash) {
            return None;
        }
        let entry = IdPrimaryIndexReader::open(section).ok()?.lookup(id)?;
        self.live_docs
            .as_deref()
            .is_none_or(|live| live.is_live(entry.doc_id))
            .then_some(entry)
    }

    /// Returns `true` if this reader has one or more tombstoned documents.
    #[inline]
    #[must_use]
    pub fn has_deletions(&self) -> bool {
        self.live_docs
            .as_deref()
            .is_some_and(LiveDocs::has_deletions)
    }

    /// Returns the active `.del` generation (`0` when no deletions are attached).
    #[inline]
    #[must_use]
    pub fn del_gen(&self) -> u64 {
        self.live_docs.as_deref().map_or(0, LiveDocs::del_gen)
    }

    /// Returns whether the segment contains a Section 6 vector section.
    #[inline]
    #[must_use]
    pub fn has_vectors(&self) -> bool {
        self.inner.vector_section.is_some()
    }

    /// Returns resident memory breakdowns for all Section 6 vector fields permitted by `sec`.
    #[must_use]
    pub fn vector_cache_entries(
        &self,
        sec: &SecurityContext,
    ) -> Vec<(String, quorix_vector::KnnEntryBreakdown)> {
        let Some(vs) = self.inner.vector_section.as_ref() else {
            return Vec::new();
        };
        vs.field_memory_breakdowns(sec)
    }

    /// The `_seq_no` column, which is built on the first call.
    fn seq_no_doc_values(&self, sec: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        let column = self
            .inner
            .seq_no_column
            .get_or_init(|| {
                let ids = IdPrimaryIndexReader::from_qseg(&self.inner.qseg).ok()?;
                SeqNoColumn::build_from_qseg(
                    &self.inner.qseg,
                    &ids,
                    self.inner.qseg.doc_count(),
                    self.inner.breakers.get(),
                )
            })
            .as_ref()?;
        let num = DocValuesSectionReader::open_numeric_column_cached(
            column.bytes(),
            column.doc_count,
            &column.entry,
            ColumnKind::NumericI64,
            &column.block_offsets,
            &column.window_bounds,
        );
        Some(ScopedDocValues::new_numeric(
            num,
            self.effective_live_docs(sec),
            sec.has_dls(),
        ))
    }

    fn is_entry_allowed(entry: &FieldInfoEntry, sec: &SecurityContext) -> bool {
        sec.is_field_allowed(&entry.name)
            && !(entry.field_type == "flat_object" && sec.fls_may_hide_descendant(&entry.name))
    }

    /// Returns `true` when `field_name` is a mapped alias on this segment.
    #[must_use]
    pub fn is_field_alias(&self, field_name: &str) -> bool {
        !self.inner.field_id_by_name.contains_key(field_name)
            && self.inner.field_aliases.load().contains_key(field_name)
    }

    /// Returns the names of all field aliases registered on this segment.
    #[must_use]
    pub fn field_alias_names(&self) -> Vec<String> {
        self.inner.field_aliases.load().keys().cloned().collect()
    }

    fn is_field_id_allowed(&self, field_id: FieldId, sec: &SecurityContext) -> bool {
        if !sec.has_fls() {
            return true;
        }
        let Some(&idx) = self.inner.field_info_by_id.get(&field_id.as_u32()) else {
            return false;
        };
        let Some(ref protos) = self.inner.field_infos else {
            return false;
        };
        protos
            .fields
            .get(idx)
            .is_some_and(|entry| Self::is_entry_allowed(entry, sec))
    }

    fn resolve_dls_bitset(&self, sec: &SecurityContext) -> Option<ResolvedDlsBitset<'_>> {
        let provider = self.dls_provider.as_deref()?;
        self.dls_cache
            .resolve(self.inner.qseg.segment_ulid(), sec, provider)
    }

    fn postings_section_reader(&self) -> Option<PostingsSectionReader<'_>> {
        if !self.inner.has_postings {
            return None;
        }
        PostingsSectionReader::from_qseg(&self.inner.qseg).ok()
    }
}

impl SegmentReader for QsegSegmentReader {
    fn segment_ulid(&self) -> SegmentUlid {
        self.inner.qseg.segment_ulid()
    }

    fn cache_id(&self) -> u64 {
        self.inner.cache_id
    }

    fn filter_cache_slot(&self) -> Option<&Arc<dyn std::any::Any + Send + Sync>> {
        self.inner.filter_cache_slot.get()
    }

    fn register_drop_hook(&self, token: usize, hook: Box<dyn FnOnce() + Send + Sync>) {
        QsegSegmentReader::register_drop_hook(self, token, hook);
    }

    fn effective_live_docs(&self, sec: &SecurityContext) -> EffectiveLiveDocs<'_> {
        let max_doc = self.inner.qseg.doc_count();
        let live_view = self.live_docs.as_deref().and_then(LiveDocs::live_bitset);
        if !sec.has_dls() {
            return EffectiveLiveDocs::from_parts(max_doc, live_view, None);
        }
        match self.resolve_dls_bitset(sec) {
            // Fail closed: active DLS without a resolved bitset exposes zero documents.
            None => EffectiveLiveDocs::SingleMask {
                max_doc,
                mask: SliceBitsetView::empty(),
            },
            Some(ResolvedDlsBitset::Borrowed(bs)) => {
                EffectiveLiveDocs::from_parts(max_doc, live_view, Some(bs.as_view()))
            }
            Some(ResolvedDlsBitset::Owned(bs)) => {
                EffectiveLiveDocs::from_parts_owned(max_doc, live_view, bs)
            }
        }
    }

    fn doc_count_internal(&self, _priv: &InternalSystemPrivilege) -> u32 {
        self.inner.qseg.doc_count()
    }

    fn id_primary_index(&self, sec: &SecurityContext) -> ScopedIdIndex<'_> {
        let live_docs = self.effective_live_docs(sec);
        let inner = if self.inner.has_id_index {
            IdPrimaryIndexReader::from_qseg(&self.inner.qseg).ok()
        } else {
            None
        };
        ScopedIdIndex::new(inner, live_docs)
    }

    fn primary_id_for_doc(&self, doc_id: u32, sec: &SecurityContext) -> Option<&str> {
        if !self.inner.has_id_index {
            return None;
        }
        let live_docs = self.effective_live_docs(sec);
        if !live_docs.is_live(doc_id) {
            return None;
        }
        self.inner.primary_id_for_doc(doc_id)
    }

    fn primary_ids_for_docs(&self, doc_ids: &[u32], sec: &SecurityContext) -> Vec<Option<&str>> {
        if !self.inner.has_id_index || doc_ids.is_empty() {
            return vec![None; doc_ids.len()];
        }
        let live_docs = self.effective_live_docs(sec);
        self.inner.primary_ids_for_docs(doc_ids, &live_docs)
    }

    fn term_dict(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedTermDict<'_>> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        let &entry = self.inner.term_dict_entries.get(&field_id.as_u32())?;
        let section_bytes = self.inner.qseg.section_bytes(SectionKind::TermDictFst)?;
        let field_reader = FieldTermDictReader::from_entry_with_caches(
            section_bytes,
            entry,
            self.inner.cache_id,
            self.inner.term_dict_caches.get(),
        )
        .ok()?;
        let postings = self.postings_section_reader();
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedTermDict::new(
            field_id,
            field_reader,
            postings,
            live_docs,
            sec.has_dls(),
        ))
    }

    fn completion_companion(
        &self,
        parent_field: &str,
        sec: &SecurityContext,
    ) -> Option<(FieldTermDictReader<'_>, ScopedPostings<'_>)> {
        if parent_field.ends_with(crate::mapping::INDEX_COMPLETION_SUFFIX)
            || !sec.can_access_field_unmasked(parent_field)
        {
            return None;
        }
        let companion_name = format!("{parent_field}{}", crate::mapping::INDEX_COMPLETION_SUFFIX);
        let &fid = self.inner.field_id_by_name.get(&companion_name)?;
        if !self
            .inner
            .qseg
            .footer()
            .valid_completion_companions
            .contains(&fid.as_u32())
        {
            return None;
        }
        if !self.inner.has_postings {
            return None;
        }
        let &entry = self.inner.term_dict_entries.get(&fid.as_u32())?;
        let section_bytes = self.inner.qseg.section_bytes(SectionKind::TermDictFst)?;
        let field_reader = FieldTermDictReader::from_entry_with_caches(
            section_bytes,
            entry,
            self.inner.cache_id,
            self.inner.term_dict_caches.get(),
        )
        .ok()?;
        let postings = PostingsSectionReader::from_qseg(&self.inner.qseg).ok()?;
        let live_docs = self.effective_live_docs(sec);
        Some((field_reader, ScopedPostings::new(fid, postings, live_docs)))
    }

    fn postings(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedPostings<'_>> {
        if !self.is_field_id_allowed(field_id, sec) || !self.inner.has_postings {
            return None;
        }
        if self.inner.has_term_dict && !self.inner.term_dict_fields.contains(&field_id.as_u32()) {
            return None;
        }
        let reader = PostingsSectionReader::from_qseg(&self.inner.qseg).ok()?;
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedPostings::new(field_id, reader, live_docs))
    }

    fn positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedPositions<'_>> {
        self.try_positions_offsets(field_id, sec).ok().flatten()
    }

    fn try_positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<ScopedPositions<'_>>> {
        if !self.is_field_id_allowed(field_id, sec) || !self.inner.has_positions {
            return Ok(None);
        }
        if self.inner.has_term_dict && !self.inner.term_dict_fields.contains(&field_id.as_u32()) {
            return Ok(None);
        }
        if let Some(&idx) = self.inner.field_info_by_id.get(&field_id.as_u32())
            && let Some(entry) = self
                .inner
                .field_infos
                .as_ref()
                .and_then(|infos| infos.fields.get(idx))
            && !entry.has_positions
        {
            return Ok(None);
        }
        let Some(pos_bytes) = self.inner.positions_bytes_checked()? else {
            return Ok(None);
        };
        let reader = PositionsSectionReader::open(pos_bytes)?;
        let postings = self.postings_section_reader();
        let live_docs = self.effective_live_docs(sec);
        Ok(Some(ScopedPositions::new(
            field_id, reader, postings, live_docs,
        )))
    }

    fn doc_values(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        if field_id == SEQ_NO_FIELD_ID {
            return self.seq_no_doc_values(sec);
        }
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        let cached = self.inner.doc_values_cache.get(&field_id.as_u32())?;
        let dv_bytes = self
            .inner
            .doc_values_backing
            .as_ref()
            .and_then(|b| b.as_slice(&self.inner.qseg, SectionKind::DocValues))?;
        let live_docs = self.effective_live_docs(sec);
        let dls_active = sec.has_dls();
        match cached {
            CachedDocValuesEntry::SortedKeyword { entry } => {
                let kw = DocValuesSectionReader::sorted_keyword_column_unverified(
                    dv_bytes,
                    self.inner.doc_values_doc_count,
                    entry,
                )
                .ok()?;
                Some(ScopedDocValues::new_sorted_keyword(
                    kw, live_docs, dls_active,
                ))
            }
            CachedDocValuesEntry::Numeric {
                entry,
                kind,
                block_offsets,
                window_index,
                dict_stats,
            } => {
                let num = DocValuesSectionReader::open_numeric_column_lazy(
                    dv_bytes,
                    self.inner.doc_values_doc_count,
                    entry,
                    *kind,
                    block_offsets,
                    window_index,
                    dict_stats,
                );
                let dv = ScopedDocValues::new_numeric(num, live_docs, dls_active);
                if *kind != ColumnKind::NumericI64 {
                    return Some(dv);
                }
                let scaled = self.inner.scaled_fields.load();
                match scaled.iter().find(|(fid, _)| *fid == field_id.as_u32()) {
                    Some(&(_, sf)) => Some(dv.with_scaling_factor(sf)),
                    None => Some(dv),
                }
            }
        }
    }

    fn bkd_tree(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdReader<'_>> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        let &entry = self.inner.bkd_entries.get(&field_id.as_u32())?;
        let bytes = self.inner.qseg.section_bytes(SectionKind::BkdPoints)?;
        // Checksum and inner tree were verified once at open time.
        let field_reader = BkdSectionReader::open_entry_verified_before(bytes, entry).ok()?;
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedBkdReader::new(field_reader, live_docs, sec.has_dls()))
    }

    fn bkd_nd(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdNdReader<'_>> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        let &entry = self.inner.bkd_nd_entries.get(&field_id.as_u32())?;
        let bytes = self.inner.qseg.section_bytes(SectionKind::BkdPoints)?;
        // Checksum and inner tree were verified once at open time.
        let field_reader = BkdSectionReader::open_nd_entry_verified_before(bytes, entry).ok()?;
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedBkdNdReader::new(
            field_reader,
            live_docs,
            sec.has_dls(),
        ))
    }

    fn vector_index(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        let info = self.field_info(field_id, sec)?;
        let vs = self.inner.vector_section.as_ref()?;
        let live_docs = self.effective_live_docs(sec);
        vs.scoped_vector_reader(
            sec,
            live_docs,
            field_id,
            &info.name,
            self.inner.vector_section_offset,
        )
        .map(|r| r.with_section_bytes(self.inner.qseg.section_bytes(SectionKind::Vectors)))
    }

    fn star_tree(&self, name: &str, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        if !self.inner.has_star_tree || self.has_deletions() || sec.has_dls() {
            return None;
        }
        let reader = StarTreeReader::open_from_qseg(&self.inner.qseg).ok()?;
        if reader.header().name != name {
            return None;
        }
        if !sec.can_use_star_tree_for_fields(reader.header().referenced_fields()) {
            return None;
        }
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedStarTree::new(reader, live_docs))
    }

    fn star_tree_default(&self, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        if !self.inner.has_star_tree || self.has_deletions() || sec.has_dls() {
            return None;
        }
        let reader = StarTreeReader::open_from_qseg(&self.inner.qseg).ok()?;
        if !sec.can_use_star_tree_for_fields(reader.header().referenced_fields()) {
            return None;
        }
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedStarTree::new(reader, live_docs))
    }

    fn norms(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&[u8]> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        self.inner.norms_slice(field_id)
    }

    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        Box::pin(async move {
            check_source_security(sec)?;
            let Some(backend) = self.inner.stored_backend.as_deref() else {
                return Ok(vec![None; doc_ids.len()]);
            };
            let live_docs = self.effective_live_docs(sec);
            backend.fetch(doc_ids, live_docs, sec).await
        })
    }

    fn field_info(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&FieldInfoEntry> {
        if field_id == SEQ_NO_FIELD_ID {
            return self.inner.has_id_index.then_some(&self.inner.seq_no_info);
        }
        let &idx = self.inner.field_info_by_id.get(&field_id.as_u32())?;
        let entry = self.inner.field_infos.as_ref()?.fields.get(idx)?;
        if entry
            .name
            .ends_with(crate::mapping::INDEX_COMPLETION_SUFFIX)
        {
            return None;
        }
        Self::is_entry_allowed(entry, sec).then_some(entry)
    }

    fn field_id_by_name(&self, field_name: &str, sec: &SecurityContext) -> Option<FieldId> {
        if field_name.ends_with(crate::mapping::INDEX_COMPLETION_SUFFIX) {
            return None;
        }
        if !sec.is_field_allowed(field_name) {
            return None;
        }
        if let Some(&fid) = self.inner.field_id_by_name.get(field_name) {
            return self.is_field_id_allowed(fid, sec).then_some(fid);
        }
        if field_name == "_seq_no" && self.inner.has_id_index {
            return Some(SEQ_NO_FIELD_ID);
        }
        let aliases = self.inner.field_aliases.load();
        let target = aliases.get(field_name)?;
        if !sec.is_field_allowed(target) {
            return None;
        }
        let fid = self.inner.field_id_by_name.get(target.as_str()).copied()?;
        self.is_field_id_allowed(fid, sec).then_some(fid)
    }

    fn random_score_salt(&self) -> i32 {
        self.inner
            .random_score_salt
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn index_token(&self) -> u64 {
        self.inner
            .index_token
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn date_format(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        let formats = self.inner.date_formats.load();
        if formats.is_empty() {
            return None;
        }
        let name = &self.field_info(field_id, sec)?.name;
        formats.get(name.as_str()).cloned()
    }

    fn constant_keywords(&self, sec: &SecurityContext) -> Vec<(String, String)> {
        self.inner
            .constant_keywords
            .load()
            .iter()
            .filter(|(name, _)| sec.is_field_allowed(name))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    }

    fn keyword_normalizer(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        let normalizers = self.inner.keyword_normalizers.load();
        if normalizers.is_empty() {
            return None;
        }
        let name = &self.field_info(field_id, sec)?.name;
        normalizers.get(name.as_str()).cloned()
    }

    fn scaling_factor(&self, field_id: FieldId, sec: &SecurityContext) -> Option<f64> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        self.inner
            .scaled_fields
            .load()
            .iter()
            .find(|(fid, _)| *fid == field_id.as_u32())
            .map(|&(_, sf)| sf)
    }

    fn field_bm25_stats(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<&FieldBm25Stats> {
        if !self.is_field_id_allowed(field_id, sec) {
            return None;
        }
        if sec.has_dls() && sec.strict_dls_idf {
            return None;
        }
        self.inner.bm25_stats_by_id.get(&field_id.as_u32())
    }

    fn block_join(&self, sec: &SecurityContext) -> Option<ScopedBlockJoin<'_>> {
        if !self.inner.has_block_join {
            return None;
        }
        let reader = BlockJoinReader::open_from_qseg(&self.inner.qseg).ok()?;
        let live_docs = self.effective_live_docs(sec);
        Some(ScopedBlockJoin::new(reader, live_docs))
    }

    fn scoped_field_names(&self, sec: &SecurityContext) -> Vec<String> {
        let Some(ref protos) = self.inner.field_infos else {
            return Vec::new();
        };
        protos
            .fields
            .iter()
            .filter(|entry| {
                !crate::mapping::is_hidden_text_subfield(&entry.name)
                    && Self::is_entry_allowed(entry, sec)
            })
            .map(|entry| entry.name.clone())
            .collect()
    }

    fn index_sort_spec(&self, sec: &SecurityContext) -> Option<IndexSortSpec> {
        let spec = self.inner.index_sort_spec.as_ref()?;
        if sec.has_fls()
            && !spec
                .fields()
                .iter()
                .all(|f| sec.is_field_allowed(&f.field_name))
        {
            return None;
        }
        Some(spec.clone())
    }

    fn scan_sorted_top_k(
        &self,
        query_sort: &[IndexSortField],
        from: usize,
        size: usize,
        sec: &SecurityContext,
    ) -> Option<EarlyTermScanResult> {
        let spec = self.inner.index_sort_spec.as_ref()?;
        if !spec.is_prefix_compatible(query_sort) {
            return None;
        }
        if sec.has_fls()
            && !query_sort
                .iter()
                .all(|f| sec.is_field_allowed(&f.field_name))
        {
            return None;
        }
        let target = from.saturating_add(size);
        if target == 0 {
            return Some(EarlyTermScanResult {
                doc_ids: Vec::new(),
                docs_scanned: 0,
                terminated_early: self.inner.qseg.doc_count() > 0,
            });
        }

        let live_docs = self.effective_live_docs(sec);
        let max_doc = live_docs.max_doc();
        let mut doc_ids = Vec::with_capacity(size.min(target));
        let mut seen_live = 0usize;
        let mut docs_scanned = 0u32;
        let mut cursor = 0u32;
        let mut terminated_early = false;

        while let Some(doc_id) = live_docs.next_live(cursor) {
            docs_scanned = docs_scanned.saturating_add(1);
            if seen_live >= from && doc_ids.len() < size {
                doc_ids.push(doc_id);
            }
            seen_live += 1;
            if seen_live >= target {
                terminated_early = doc_id.saturating_add(1) < max_doc;
                break;
            }
            match doc_id.checked_add(1) {
                Some(next) => cursor = next,
                None => break,
            }
        }

        Some(EarlyTermScanResult {
            doc_ids,
            docs_scanned,
            terminated_early,
        })
    }
}
