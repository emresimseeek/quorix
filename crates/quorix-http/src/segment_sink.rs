//! Search-complete `.qseg` flush sink for the single-node engine.
//!
//! [`quorix_index::dwpt::build_qseg_writer`] emits `FIELD_INFOS`, `STORED_FIELDS`, `NORMS`, and
//! the `ID_PRIMARY_INDEX`. [`SearchSegmentSink`] extends every flushed DWPT with the sections the
//! query engine reads — `TERM_DICT_FST` + `POSTINGS` (analyzed `text`, `keyword`, `boolean`),
//! columnar `DOC_VALUES`, and `BKD_POINTS` (numeric / date) — then seals the bundle with
//! `QsegWriter::into_bytes` and re-opens it as an owned in-memory reader. When a
//! [`SegmentFileStore`] is attached the bundle is streamed straight to its durable file instead
//! and the reader maps that file.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::{Arc, RwLock};

use hashbrown::HashMap as HashBrownMap;

use quorix_common::{
    BitsetView, FieldId, FieldMapping, FieldType, IndexMapping, QuorixError, QuorixResult,
    SegmentUlid, SeqNo,
};
use quorix_index::bkd::{
    BkdFieldBuilder, BkdKeyKind, BkdNdFieldBuilder, BkdNdKeyKind, BkdSectionWriter,
    encode_geo_point,
};
use quorix_index::doc_values::DocValuesSectionWriter;
use quorix_index::dwpt::{
    DocValuesColumn, DwptBuffer, DwptFieldKind, DwptFlushSink, FieldBuffer, FlushedSegmentInfo,
    TermDecodeEvent, encode_norms_section, encode_stored_fields_qstf_shared,
};
use quorix_index::id_index::{IdEntry, IdPrimaryIndexWriter};
use quorix_index::norms_positions::{IndexOptions, PositionsSectionWriter};
use quorix_index::postings::{PostingInput, PostingsSectionWriter, encode_feature_code};
use quorix_index::qseg::{QsegReader, QsegWriteSummary, QsegWriter, SectionKind};
use quorix_index::stored_fields::StoredDictCache;
use quorix_index::term_dict::{TermDictSectionWriter, TermMeta};
use quorix_query::OMITTED_NORM_BYTE;

fn internal(reason: impl std::fmt::Display) -> QuorixError {
    QuorixError::Internal {
        reason: reason.to_string(),
        caused_by: None,
    }
}

/// Destination that streams a finished `.qseg` bundle straight to its durable file.
pub trait SegmentFileStore: Send + Sync {
    /// Streams `writer` to the segment's file: section payloads are written one by one to a
    /// temporary file and released as they go, then the file is synced, renamed into place and
    /// the directory is synced. Returns the write summary and a reader mapped on the final file.
    ///
    /// The segment is not part of any commit manifest yet; the caller commits it separately.
    fn write_segment(
        &self,
        writer: QsegWriter,
    ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)>;

    /// Removes a segment file written by [`Self::write_segment`] that was never committed.
    fn discard_segment(&self, ulid: SegmentUlid);

    /// Directory where in-progress merges may stage temporary `*.tmp` section files beside the
    /// final segment. Returns `None` for in-memory stores.
    fn spill_dir(&self) -> Option<&std::path::Path> {
        None
    }
}

/// Hook called after a flushed segment's documents are attached to the version map.
pub type SegmentAttachedHook = Arc<
    dyn Fn(
            SegmentUlid,
            Arc<QsegReader>,
            &mut quorix_index::dwpt::FlushedBatchSource<'_>,
            Option<&[u64]>,
        ) + Send
        + Sync,
>;

#[derive(Default)]
struct SinkRegistry {
    order: Vec<SegmentUlid>,
    readers: BTreeMap<SegmentUlid, Arc<QsegReader>>,
    captured: BTreeMap<SegmentUlid, (Arc<[u8]>, u128)>,
    /// `(file_len, file_xxh3_128)` of flushed segments until the engine registers them.
    flushed_meta: BTreeMap<SegmentUlid, (u64, u128)>,
    /// Flushed segments whose documents are not yet located in the version map; they are not
    /// offered for merging (see [`DwptFlushSink::segment_attached`]).
    attaching: std::collections::BTreeSet<SegmentUlid>,
    file_store: Option<Arc<dyn SegmentFileStore>>,
    capture_bytes: bool,
    field_types: BTreeMap<String, FieldType>,
    raw_field_types: BTreeMap<String, FieldType>,
    knn_configs: BTreeMap<String, quorix_common::KnnVectorConfig>,
    /// Maps nested `knn_vector` full path -> `(innermost_nested_path, relative_field_path)`.
    nested_knn_parents: BTreeMap<String, (String, String)>,
    /// Sort of the index; flushed segments are written in this order.
    index_sort: Option<Arc<quorix_index::IndexSortPlan>>,
    /// Decides whether flushed and merged segments write `QIDIDX02` v4 with an inline doc table.
    /// Defaults to `true` when unset (single-node behavior).
    id_doc_table_gate: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Called after a flushed segment's documents are attached to the version map so the engine
    /// can register its `_id` reader and retire its live entries before the next refresh.
    on_segment_attached: Option<SegmentAttachedHook>,
    /// Node-wide shared HNSW builder thread budget (prevents concurrent merges from multiplying
    /// `knn.algo_param.index_thread_qty`).
    hnsw_budget: Option<Arc<quorix_index::HnswThreadBudget>>,
    /// Reads the live node/cluster `knn.algo_param.index_thread_qty` setting.
    hnsw_thread_qty_fn: Option<Arc<dyn Fn() -> usize + Send + Sync>>,
    /// Cooperative cancel flag checked during flush HNSW builds (e.g. shutdown/detach).
    hnsw_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// [`DwptFlushSink`] producing fully searchable in-memory `.qseg` v1.2 bundles.
#[derive(Default)]
pub struct SearchSegmentSink {
    registry: RwLock<SinkRegistry>,
    /// Stored-field dictionary shared by every flush of this shard.
    stored_dicts: StoredDictCache,
}

impl std::fmt::Debug for SearchSegmentSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchSegmentSink")
            .field("flushed", &self.flushed_ulids().len())
            .finish()
    }
}

impl SearchSegmentSink {
    /// Creates an empty sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty sink that optionally captures raw `.qseg` bytes until taken by persistence.
    #[must_use]
    pub fn with_capture(capture_bytes: bool) -> Self {
        Self {
            registry: RwLock::new(SinkRegistry {
                capture_bytes,
                ..SinkRegistry::default()
            }),
            stored_dicts: StoredDictCache::new(),
        }
    }

    /// Creates an empty sink that streams every flushed bundle to `store`.
    #[must_use]
    pub fn with_file_store(store: Arc<dyn SegmentFileStore>) -> Self {
        Self {
            registry: RwLock::new(SinkRegistry {
                file_store: Some(store),
                ..SinkRegistry::default()
            }),
            stored_dicts: StoredDictCache::new(),
        }
    }

    /// Returns the file store flushed and merged bundles are streamed to, if any.
    #[must_use]
    pub fn file_store(&self) -> Option<Arc<dyn SegmentFileStore>> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .file_store
            .clone()
    }

    /// Installs the gate deciding whether new and merged segments write `QIDIDX02` v4.
    pub fn set_id_doc_table_gate(&self, gate: Arc<dyn Fn() -> bool + Send + Sync>) {
        self.registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .id_doc_table_gate = Some(gate);
    }

    /// Installs a hook invoked after a flushed segment's documents are attached to the version map.
    pub fn set_on_segment_attached(&self, hook: SegmentAttachedHook) {
        self.registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .on_segment_attached = Some(hook);
    }

    /// Configures node-wide HNSW parallel build controls (shared thread budget, dynamic thread
    /// limit reader, and cooperative shutdown cancellation flag).
    pub fn set_hnsw_build_controls(
        &self,
        budget: Arc<quorix_index::HnswThreadBudget>,
        thread_qty_fn: Arc<dyn Fn() -> usize + Send + Sync>,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) {
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        guard.hnsw_budget = Some(budget);
        guard.hnsw_thread_qty_fn = Some(thread_qty_fn);
        guard.hnsw_cancel = Some(cancel);
    }

    pub(crate) fn hnsw_build_controls(
        &self,
    ) -> (
        Option<Arc<quorix_index::HnswThreadBudget>>,
        usize,
        Option<Arc<std::sync::atomic::AtomicBool>>,
    ) {
        let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
        let max_threads = guard
            .hnsw_thread_qty_fn
            .as_ref()
            .map_or_else(
                || quorix_index::default_knn_index_thread_qty() as usize,
                |f| f(),
            )
            .max(1);
        (
            guard.hnsw_budget.clone(),
            max_threads,
            guard.hnsw_cancel.clone(),
        )
    }

    /// Returns `true` when new and merged segments may write `QIDIDX02` v4.
    #[must_use]
    pub fn id_doc_table_enabled(&self) -> bool {
        let gate = self
            .registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .id_doc_table_gate
            .clone();
        gate.is_none_or(|g| g())
    }

    /// Takes the `(file_len, file_xxh3_128)` recorded when `ulid` was flushed.
    pub fn take_flushed_meta(&self, ulid: SegmentUlid) -> Option<(u64, u128)> {
        self.registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .flushed_meta
            .remove(&ulid)
    }

    /// Returns every flushed segment ULID in flush order.
    #[must_use]
    pub fn flushed_ulids(&self) -> Vec<SegmentUlid> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .order
            .clone()
    }

    /// Returns the flushed segments no refresh has registered yet, in flush order, as
    /// `(ulid, doc_count, file_len)`. Segments whose documents are not yet located in the
    /// version map are left out: only the listed ones can be replaced by a merge.
    #[must_use]
    pub fn unregistered_segments(&self) -> Vec<(SegmentUlid, u32, u64)> {
        let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
        guard
            .order
            .iter()
            .filter(|ulid| !guard.attaching.contains(ulid))
            .filter_map(|ulid| {
                let (len, _) = guard.flushed_meta.get(ulid)?;
                let reader = guard.readers.get(ulid)?;
                Some((*ulid, reader.doc_count(), *len))
            })
            .collect()
    }

    /// Total byte length of all flushed segments not yet taken by a refresh.
    #[must_use]
    pub fn unregistered_bytes(&self) -> u64 {
        let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
        guard.flushed_meta.values().map(|&(len, _)| len).sum()
    }

    /// Whether every segment of `ulids` is flushed, unregistered and mergeable.
    #[must_use]
    pub fn all_unregistered(&self, ulids: &[SegmentUlid]) -> bool {
        let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
        ulids.iter().all(|ulid| {
            guard.flushed_meta.contains_key(ulid)
                && !guard.attaching.contains(ulid)
                && guard.readers.contains_key(ulid)
        })
    }

    /// Replaces the unregistered flushed segments `retired` by the merged segment `ulid`, which
    /// takes the place of the first of them in the flush order and is registered by the next
    /// refresh like a flushed segment. `captured` is the raw bundle for persistence layers that
    /// take it from the sink.
    ///
    /// Returns `false` and changes nothing when a segment of `retired` is not (or no longer)
    /// an unregistered flushed segment.
    pub fn replace_unregistered(
        &self,
        retired: &[SegmentUlid],
        ulid: SegmentUlid,
        reader: Arc<QsegReader>,
        meta: (u64, u128),
        captured: Option<Arc<[u8]>>,
    ) -> bool {
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        let mergeable = retired.iter().all(|r| {
            guard.flushed_meta.contains_key(r)
                && !guard.attaching.contains(r)
                && guard.readers.contains_key(r)
        });
        if !mergeable || retired.is_empty() {
            return false;
        }
        let slot = guard
            .order
            .iter()
            .position(|id| retired.contains(id))
            .unwrap_or(guard.order.len());
        guard.order.retain(|id| !retired.contains(id));
        let slot = slot.min(guard.order.len());
        guard.order.insert(slot, ulid);
        for r in retired {
            guard.readers.remove(r);
            guard.captured.remove(r);
            guard.flushed_meta.remove(r);
        }
        guard.readers.insert(ulid, reader);
        guard.flushed_meta.insert(ulid, meta);
        if let Some(bytes) = captured {
            guard.captured.insert(ulid, (bytes, meta.1));
        }
        true
    }

    /// Returns the opened [`QsegReader`] for `ulid`.
    #[must_use]
    pub fn reader(&self, ulid: SegmentUlid) -> Option<Arc<QsegReader>> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .readers
            .get(&ulid)
            .cloned()
    }

    /// Restores unregistered flush metadata (and captured heap bytes, if any) after a refresh
    /// failed before the manifest was committed.
    pub fn restore_flushed(
        &self,
        ulid: SegmentUlid,
        meta: (u64, u128),
        captured: Option<(Arc<[u8]>, u128)>,
    ) {
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        if guard.readers.contains_key(&ulid) {
            guard.flushed_meta.insert(ulid, meta);
            if let Some(bytes) = captured {
                guard.captured.insert(ulid, bytes);
            }
        }
    }

    /// Takes captured raw `.qseg` bytes and `file_xxh3_128` for `ulid` (if capture is enabled).
    pub fn take_captured(&self, ulid: SegmentUlid) -> Option<(Arc<[u8]>, u128)> {
        self.registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .captured
            .remove(&ulid)
    }

    /// Registers a segment recovered from disk so `flushed_ulids` / `reader` stay consistent.
    pub fn register_recovered(&self, ulid: SegmentUlid, reader: Arc<QsegReader>) {
        if let Some(section) = reader.section_bytes(SectionKind::StoredFields) {
            self.stored_dicts.seed_from_section(section);
        }
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        guard.order.push(ulid);
        guard.readers.insert(ulid, reader);
    }

    /// Replaces the opened [`QsegReader`] for `ulid` (e.g., swapping heap bytes for OS `mmap`).
    pub fn replace_reader(&self, ulid: SegmentUlid, reader: Arc<QsegReader>) {
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        if guard.readers.contains_key(&ulid) {
            guard.readers.insert(ulid, reader);
        }
    }

    /// Registers a merged/compacted segment reader so subsequent refreshes and searches see it.
    pub fn register_merged_segment(&self, ulid: SegmentUlid, reader: Arc<QsegReader>) {
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        guard.order.push(ulid);
        guard.readers.insert(ulid, reader);
    }

    /// Returns the configured `knn_vector` field `(field_name -> KnnVectorConfig)` map.
    pub fn knn_configs(&self) -> BTreeMap<String, quorix_common::KnnVectorConfig> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .knn_configs
            .clone()
    }

    /// Returns nested `knn_vector` field paths mapped to `(nested_parent_path, relative_path)`.
    pub fn nested_knn_parents(&self) -> BTreeMap<String, (String, String)> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .nested_knn_parents
            .clone()
    }

    /// Removes retired segment ULIDs from the sink registry after compaction.
    pub fn retire_segments(&self, ulids: &[SegmentUlid]) {
        if ulids.is_empty() {
            return;
        }
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        for ulid in ulids {
            guard.readers.remove(ulid);
            guard.captured.remove(ulid);
            guard.flushed_meta.remove(ulid);
            guard.attaching.remove(ulid);
        }
        guard.order.retain(|id| !ulids.contains(id));
    }

    /// Synchronizes canonical dotted `field_name -> FieldType` entries so flushed segments encode
    /// `geo_point` doc values and `geo_point`/`ip` ND BKD-Tree indices.
    pub fn sync_mapping(&self, mapping: &IndexMapping) {
        let mut map = BTreeMap::new();
        let mut raw_map = BTreeMap::new();
        let mut knn_configs = BTreeMap::new();
        let mut nested_knn_parents = BTreeMap::new();
        let mut stack: Vec<(String, &FieldMapping, Option<String>)> = mapping
            .fields
            .iter()
            .rev()
            .map(|(k, v)| (k.clone(), v, None))
            .collect();
        while let Some((path, field, nested_parent)) = stack.pop() {
            map.insert(path.clone(), field.field_type);
            if field.field_type == FieldType::Semantic {
                raw_map.insert(path.clone(), quorix_index::semantic_raw_field_type(field));
            }
            if field.field_type == FieldType::KnnVector
                && let Some(ref cfg) = field.knn
            {
                knn_configs.insert(path.clone(), *cfg);
                if let Some(ref parent) = nested_parent
                    && let Some(rel) = path.strip_prefix(parent).and_then(|s| s.strip_prefix('.'))
                {
                    nested_knn_parents.insert(path.clone(), (parent.clone(), rel.to_owned()));
                }
            }
            let next_nested = if field.field_type == FieldType::Nested {
                Some(path.clone())
            } else {
                nested_parent
            };
            for (sub_name, sub_field) in field.sub_fields.iter().rev() {
                stack.push((format!("{path}.{sub_name}"), sub_field, next_nested.clone()));
            }
        }
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        guard.field_types = map;
        guard.raw_field_types = raw_map;
        guard.knn_configs = knn_configs;
        guard.nested_knn_parents = nested_knn_parents;
    }

    /// Sets the index sort that flushed segments follow (`None` for an unsorted index).
    pub fn set_index_sort(&self, plan: Option<quorix_index::IndexSortPlan>) {
        let plan = plan.map(Arc::new);
        let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
        if guard.index_sort != plan {
            guard.index_sort = plan;
        }
    }

    /// The index sort that flushed and merged segments follow.
    #[must_use]
    pub fn index_sort(&self) -> Option<Arc<quorix_index::IndexSortPlan>> {
        self.registry
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .index_sort
            .clone()
    }

    fn snapshot_mapping_info(&self) -> MappingSnapshot {
        let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
        MappingSnapshot {
            field_types: guard.field_types.clone(),
            raw_field_types: guard.raw_field_types.clone(),
            knn_configs: guard.knn_configs.clone(),
            nested_knn_parents: guard.nested_knn_parents.clone(),
        }
    }
}

struct MappingSnapshot {
    field_types: BTreeMap<String, FieldType>,
    raw_field_types: BTreeMap<String, FieldType>,
    knn_configs: BTreeMap<String, quorix_common::KnnVectorConfig>,
    nested_knn_parents: BTreeMap<String, (String, String)>,
}

fn parse_geo_point_lat_lon(raw: &str) -> Option<(f64, f64)> {
    let (lat_s, lon_s) = raw.split_once(',')?;
    let lat = lat_s.trim().parse::<f64>().ok()?;
    let lon = lon_s.trim().parse::<f64>().ok()?;
    if lat.is_finite()
        && lon.is_finite()
        && (-90.0..=90.0).contains(&lat)
        && (-180.0..=180.0).contains(&lon)
    {
        Some((lat, lon))
    } else {
        None
    }
}

fn norm_for(field: &FieldBuffer, doc_id: u32) -> u8 {
    if field.kind() == DwptFieldKind::Text && field.text_options().norms {
        field
            .norms()
            .get(doc_id as usize)
            .copied()
            .unwrap_or(OMITTED_NORM_BYTE)
    } else {
        OMITTED_NORM_BYTE
    }
}

fn dense<T: Copy>(doc_count: u32, doc_ids: &[u32], values: &[T]) -> Vec<Option<T>> {
    let mut out = vec![None; doc_count as usize];
    for (doc_id, value) in doc_ids.iter().zip(values) {
        if let Some(slot) = out.get_mut(*doc_id as usize) {
            *slot = Some(*value);
        }
    }
    out
}

fn multi<T: Copy>(doc_count: u32, doc_ids: &[u32], values: &[T]) -> Vec<Vec<T>> {
    let mut out: Vec<Vec<T>> = vec![Vec::new(); doc_count as usize];
    for (doc_id, value) in doc_ids.iter().zip(values) {
        if let Some(slot) = out.get_mut(*doc_id as usize) {
            slot.push(*value);
        }
    }
    out
}

fn add_inverted_sections(
    dwpt: &DwptBuffer,
    writer: &mut quorix_index::qseg::QsegWriter,
) -> QuorixResult<()> {
    let doc_count = dwpt.doc_count();
    let mut postings = PostingsSectionWriter::new();
    let mut positions = PositionsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    let mut any = false;
    let mut inputs: Vec<PostingInput> = Vec::new();
    for field in dwpt.fields() {
        if matches!(
            field.kind(),
            DwptFieldKind::RankFeatures | DwptFieldKind::SparseVector
        ) {
            // Feature fields store the Lucene feature code as the term frequency.
            let Some(map) = field.sparse_postings() else {
                continue;
            };
            let mut tokens: Vec<&str> = map.keys().map(String::as_str).collect();
            tokens.sort_unstable();
            let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(tokens.len());
            for token in tokens {
                let Some(list) = map.get(token) else {
                    continue;
                };
                inputs.clear();
                inputs.extend(list.iter().map(|p| {
                    PostingInput::new(p.doc_id, encode_feature_code(p.weight), OMITTED_NORM_BYTE)
                }));
                if inputs.is_empty() {
                    continue;
                }
                let posting_meta = postings.write_term(&inputs, true).map_err(internal)?;
                entries.push((token.as_bytes().to_vec(), TermMeta::from(&posting_meta)));
            }
            if entries.is_empty() {
                continue;
            }
            term_dict
                .write_field(
                    field.field_id().as_u32(),
                    u64::from(doc_count),
                    entries.iter().map(|(k, m)| (k.as_slice(), *m)),
                )
                .map_err(internal)?;
            any = true;
            continue;
        }
        if !matches!(
            field.kind(),
            DwptFieldKind::Text | DwptFieldKind::Keyword | DwptFieldKind::Boolean
        ) {
            continue;
        }
        let arena = field.term_dict();
        if arena.term_count() == 0 {
            continue;
        }
        let emit_positions = field.kind() == DwptFieldKind::Text
            && field.stores_positions()
            && arena.position_count() > 0;
        let emit_offsets = emit_positions && field.stores_offsets() && arena.has_offsets();
        let index_options = if emit_offsets {
            IndexOptions::Offsets
        } else {
            IndexOptions::Positions
        };
        let is_completion_companion = field
            .name()
            .ends_with(quorix_index::INDEX_COMPLETION_SUFFIX);
        let has_freqs = !is_completion_companion
            && (field.kind() != DwptFieldKind::Text || field.text_options().freqs);
        let mut completion_summary =
            is_completion_companion.then(quorix_index::CompletionSummaryBuilder::new);
        let mut entries: Vec<(u32, TermMeta)> = Vec::with_capacity(arena.term_count());
        // Documents with a value; a field with one value per document has as many as postings.
        let mut field_docs = 0_u64;
        let mut seen = field
            .is_multi_valued()
            .then(|| quorix_common::FixedBitset::new_empty(doc_count));
        for term_id in arena.sorted_term_ids() {
            if arena.term_str(term_id).is_none() {
                continue;
            }
            if is_completion_companion
                && arena.term_bytes(term_id).and_then(|b| b.first())
                    != Some(&quorix_index::COMPLETION_LEAF_TAG)
            {
                continue;
            }
            let (posting_meta, pos_meta_opt) = if emit_positions {
                let mut p_stream = postings.begin_term(has_freqs);
                let mut pos_stream = positions.begin_term_mem(index_options).map_err(internal)?;
                let visited = arena.decode_term_by_id(term_id, |ev| match ev {
                    TermDecodeEvent::DocStart(doc_id) => {
                        pos_stream.begin_doc(doc_id).map_err(internal)
                    }
                    TermDecodeEvent::Occ(pos_delta, offset) => {
                        let off = emit_offsets.then(|| offset.unwrap_or((0, 0)));
                        pos_stream.push_delta(pos_delta, off).map_err(internal)
                    }
                    TermDecodeEvent::DocEnd(doc_id, tf) => {
                        match &mut seen {
                            Some(seen) => seen.set(doc_id),
                            None => field_docs += 1,
                        }
                        p_stream
                            .push(doc_id, tf, norm_for(field, doc_id))
                            .map_err(internal)
                    }
                })?;
                if visited == 0 {
                    continue;
                }
                let posting_meta = p_stream.finish().map_err(internal)?;
                let pos_meta = pos_stream.finish().map_err(internal)?;
                (
                    posting_meta,
                    (pos_meta.total_term_freq > 0).then_some(pos_meta),
                )
            } else {
                let mut p_stream = postings.begin_term(has_freqs);
                let mut err: Option<QuorixError> = None;
                let mut first_doc_id: Option<u32> = None;
                let visited = arena.for_each_posting_by_id(term_id, |doc_id, tf| {
                    if err.is_some() {
                        return;
                    }
                    if first_doc_id.is_none() {
                        first_doc_id = Some(doc_id);
                    }
                    match &mut seen {
                        Some(seen) => seen.set(doc_id),
                        None => field_docs += 1,
                    }
                    if let Err(e) = p_stream.push(doc_id, tf, norm_for(field, doc_id)) {
                        err = Some(internal(e));
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
                if visited == 0 {
                    continue;
                }
                if let Some(builder) = completion_summary.as_mut()
                    && let Some(first_doc) = first_doc_id
                    && let Some(term_bytes) = arena.term_bytes(term_id)
                    && let Some(weight) = quorix_index::completion_leaf_weight_auto(term_bytes)
                {
                    builder.push(&term_bytes[1..], weight, first_doc);
                }
                (p_stream.finish().map_err(internal)?, None)
            };
            let mut meta = TermMeta::from(&posting_meta);
            if let Some(pos_meta) = pos_meta_opt {
                meta = meta.with_positions_meta(&pos_meta).map_err(internal)?;
            }
            entries.push((term_id, meta));
        }
        if entries.is_empty() {
            continue;
        }
        let summary_entries: Vec<(Vec<u8>, TermMeta)> = match completion_summary {
            Some(builder) => {
                let mut out = Vec::new();
                for (summary_term, anchor_doc) in builder.finish() {
                    let mut p_stream = postings.begin_term(false);
                    p_stream.push(anchor_doc, 1, 0).map_err(internal)?;
                    if let Some(seen) = seen.as_mut() {
                        seen.set(anchor_doc);
                    }
                    let posting_meta = p_stream.finish().map_err(internal)?;
                    out.push((summary_term, TermMeta::from(&posting_meta)));
                }
                out
            }
            None => Vec::new(),
        };
        let field_docs = match (field.kind(), &seen) {
            (DwptFieldKind::Text, _) => u64::from(field.docs_with_field()),
            (_, Some(seen)) => u64::from(seen.count_ones()),
            (_, None) => field_docs,
        };
        term_dict
            .write_field(
                field.field_id().as_u32(),
                field_docs,
                entries
                    .iter()
                    .filter_map(|&(id, m)| arena.term_bytes(id).map(|b| (b, m)))
                    .chain(summary_entries.iter().map(|(b, m)| (b.as_slice(), *m))),
            )
            .map_err(internal)?;
        if is_completion_companion {
            writer.add_valid_completion_companion(field.field_id().as_u32());
        }
        any = true;
    }
    if any {
        let postings_bytes = postings.finish();
        let (term_dict_bytes, _) = term_dict.finish().map_err(internal)?;
        writer.add_section(SectionKind::Postings, postings_bytes)?;
        writer.add_section(SectionKind::TermDictFst, term_dict_bytes)?;
        if !positions.is_empty() {
            positions.finish_into_qseg(writer)?;
        }
    }
    Ok(())
}

/// Per-document analyzed terms of a `fielddata` text field, restricted by its frequency filter.
fn uninvert_text_terms<'a>(
    field: &'a FieldBuffer,
    filter: &quorix_index::FielddataFilter,
    doc_count: u32,
) -> Vec<Vec<&'a str>> {
    let arena = field.term_dict();
    let mut rows: Vec<Vec<&str>> = vec![Vec::new(); doc_count as usize];
    let docs_with_field = field.docs_with_field();
    for term_id in arena.sorted_term_ids() {
        let (Some(term), Some(entry)) = (arena.term_str(term_id), arena.term_entry(term_id)) else {
            continue;
        };
        if !filter.accepts(entry.doc_freq, docs_with_field) {
            continue;
        }
        arena.for_each_posting_by_id(term_id, |doc_id, _| {
            if let Some(row) = rows.get_mut(doc_id as usize) {
                row.push(term);
            }
        });
    }
    rows
}

fn add_doc_values_section(
    dwpt: &DwptBuffer,
    field_types: &BTreeMap<String, FieldType>,
    writer: &mut quorix_index::qseg::QsegWriter,
) -> QuorixResult<()> {
    let doc_count = dwpt.doc_count();
    let mut dv = DocValuesSectionWriter::new(doc_count).map_err(internal)?;
    let mut any = false;
    for field in dwpt.fields() {
        if field.kind() == DwptFieldKind::Text
            && let Some(filter) = field.text_options().fielddata
        {
            let rows = uninvert_text_terms(field, &filter, doc_count);
            let refs: Vec<Vec<&[u8]>> = rows
                .iter()
                .map(|row| row.iter().map(|t| t.as_bytes()).collect())
                .collect();
            dv.add_sorted_keyword_multi_column(field.field_id(), &refs)
                .map_err(internal)?;
            any = true;
            continue;
        }
        let Some(column) = field.doc_values() else {
            continue;
        };
        let id: FieldId = field.field_id();
        let multi_valued = field.is_multi_valued();
        let is_date = field.kind() == DwptFieldKind::Date;
        match column {
            DocValuesColumn::Long(nv) if multi_valued => {
                let rows = multi(doc_count, &nv.doc_ids, &nv.values);
                if is_date {
                    dv.add_multi_date_millis_column(id, &rows)
                } else {
                    dv.add_multi_i64_column(id, &rows)
                }
                .map_err(internal)?;
            }
            DocValuesColumn::Long(nv) => {
                let rows = dense(doc_count, &nv.doc_ids, &nv.values);
                if is_date {
                    dv.add_date_millis_column(id, &rows)
                } else {
                    dv.add_i64_column(id, &rows)
                }
                .map_err(internal)?;
            }
            DocValuesColumn::UnsignedLong(nv) if multi_valued => {
                dv.add_multi_u64_column(id, &multi(doc_count, &nv.doc_ids, &nv.values))
                    .map_err(internal)?;
            }
            DocValuesColumn::UnsignedLong(nv) => {
                dv.add_u64_column(id, &dense(doc_count, &nv.doc_ids, &nv.values))
                    .map_err(internal)?;
            }
            DocValuesColumn::Double(nv) if multi_valued => {
                dv.add_multi_f64_column(id, &multi(doc_count, &nv.doc_ids, &nv.values))
                    .map_err(internal)?;
            }
            DocValuesColumn::Double(nv) => {
                dv.add_f64_column(id, &dense(doc_count, &nv.doc_ids, &nv.values))
                    .map_err(internal)?;
            }
            DocValuesColumn::Boolean(nv) => {
                let bools: Vec<bool> = nv.values.iter().map(|v| *v != 0).collect();
                if multi_valued {
                    dv.add_multi_bool_column(id, &multi(doc_count, &nv.doc_ids, &bools))
                        .map_err(internal)?;
                } else {
                    dv.add_bool_column(id, &dense(doc_count, &nv.doc_ids, &bools))
                        .map_err(internal)?;
                }
            }
            DocValuesColumn::Keyword(kw) => {
                if matches!(
                    field_types.get(field.name()),
                    Some(FieldType::GeoShape | FieldType::XyShape)
                ) {
                    // Shape triangles live directly in the 7D BKD section; skip writing internal
                    // payloads into doc values so doc_values: false wastes no space.
                    continue;
                }
                if field_types.get(field.name()) == Some(&FieldType::GeoPoint) {
                    if multi_valued {
                        let mut rows: Vec<Vec<u64>> = vec![Vec::new(); doc_count as usize];
                        for (idx, doc_id) in kw.doc_ids.iter().enumerate() {
                            if let (Some(raw), Some(slot)) =
                                (kw.value_at(idx), rows.get_mut(*doc_id as usize))
                                && let Some((lat, lon)) = parse_geo_point_lat_lon(raw)
                                && let Ok(key) = encode_geo_point(lat, lon)
                            {
                                slot.push(u64::from_be_bytes(key));
                            }
                        }
                        dv.add_multi_u64_column(id, &rows).map_err(internal)?;
                    } else {
                        let mut single: Vec<Option<u64>> = vec![None; doc_count as usize];
                        for (idx, doc_id) in kw.doc_ids.iter().enumerate() {
                            if let (Some(raw), Some(slot)) =
                                (kw.value_at(idx), single.get_mut(*doc_id as usize))
                                && slot.is_none()
                                && let Some((lat, lon)) = parse_geo_point_lat_lon(raw)
                                && let Ok(key) = encode_geo_point(lat, lon)
                            {
                                *slot = Some(u64::from_be_bytes(key));
                            }
                        }
                        dv.add_u64_column(id, &single).map_err(internal)?;
                    }
                } else if multi_valued {
                    let mut rows: Vec<Vec<&[u8]>> = vec![Vec::new(); doc_count as usize];
                    for (idx, doc_id) in kw.doc_ids.iter().enumerate() {
                        if let (Some(value), Some(slot)) =
                            (kw.value_at(idx), rows.get_mut(*doc_id as usize))
                        {
                            slot.push(value.as_bytes());
                        }
                    }
                    dv.add_sorted_keyword_multi_column(id, &rows)
                        .map_err(internal)?;
                } else {
                    let mut single: Vec<Option<&[u8]>> = vec![None; doc_count as usize];
                    for (idx, doc_id) in kw.doc_ids.iter().enumerate() {
                        if let (Some(value), Some(slot)) =
                            (kw.value_at(idx), single.get_mut(*doc_id as usize))
                            && slot.is_none()
                        {
                            *slot = Some(value.as_bytes());
                        }
                    }
                    dv.add_sorted_keyword_column(id, &single)
                        .map_err(internal)?;
                }
            }
        }
        any = true;
    }
    if any {
        dv.write_to_qseg(writer)?;
    }
    Ok(())
}

fn add_bkd_section(
    dwpt: &DwptBuffer,
    field_types: &BTreeMap<String, FieldType>,
    writer: &mut quorix_index::qseg::QsegWriter,
) -> QuorixResult<()> {
    let mut bkd = BkdSectionWriter::new();
    let mut any = false;
    for field in dwpt.fields() {
        if !field.is_indexed() {
            continue;
        }
        if let Some(points) = field.bkd_points() {
            let kind = match field.kind() {
                DwptFieldKind::Long => BkdKeyKind::I64,
                DwptFieldKind::Date => BkdKeyKind::DateMillis,
                DwptFieldKind::UnsignedLong => BkdKeyKind::U64,
                DwptFieldKind::Double => BkdKeyKind::F64,
                _ => continue,
            };
            bkd.add_dwpt_buffer(field.field_id(), kind, points)
                .map_err(internal)?;
            any = true;
            continue;
        }
        // Build 1D numeric/date BKD trees straight from doc values when doc values are enabled
        // so DWPT does not buffer every point twice.
        if let Some(col) = field.doc_values() {
            match (field.kind(), col) {
                (DwptFieldKind::Long, DocValuesColumn::Long(nv)) if !nv.doc_ids.is_empty() => {
                    let mut builder = BkdFieldBuilder::new(field.field_id(), BkdKeyKind::I64);
                    for (&doc_id, &val) in nv.doc_ids.iter().zip(&nv.values) {
                        builder.add_i64(doc_id, val).map_err(internal)?;
                    }
                    bkd.add_field_builder(builder).map_err(internal)?;
                    any = true;
                    continue;
                }
                (DwptFieldKind::Date, DocValuesColumn::Long(nv)) if !nv.doc_ids.is_empty() => {
                    let mut builder =
                        BkdFieldBuilder::new(field.field_id(), BkdKeyKind::DateMillis);
                    for (&doc_id, &val) in nv.doc_ids.iter().zip(&nv.values) {
                        builder.add_date_millis(doc_id, val).map_err(internal)?;
                    }
                    bkd.add_field_builder(builder).map_err(internal)?;
                    any = true;
                    continue;
                }
                (DwptFieldKind::UnsignedLong, DocValuesColumn::UnsignedLong(nv))
                    if !nv.doc_ids.is_empty() =>
                {
                    let mut builder = BkdFieldBuilder::new(field.field_id(), BkdKeyKind::U64);
                    for (&doc_id, &val) in nv.doc_ids.iter().zip(&nv.values) {
                        builder.add_u64(doc_id, val).map_err(internal)?;
                    }
                    bkd.add_field_builder(builder).map_err(internal)?;
                    any = true;
                    continue;
                }
                (DwptFieldKind::Double, DocValuesColumn::Double(nv)) if !nv.doc_ids.is_empty() => {
                    let mut builder = BkdFieldBuilder::new(field.field_id(), BkdKeyKind::F64);
                    let mut count = 0usize;
                    for (&doc_id, &val) in nv.doc_ids.iter().zip(&nv.values) {
                        if builder.add_f64(doc_id, val).map_err(internal)? {
                            count += 1;
                        }
                    }
                    if count > 0 {
                        bkd.add_field_builder(builder).map_err(internal)?;
                        any = true;
                    }
                    continue;
                }
                _ => {}
            }
        }
        if field.kind() == DwptFieldKind::Keyword
            && let Some(DocValuesColumn::Keyword(kw)) = field.doc_values()
        {
            match field_types.get(field.name()) {
                Some(FieldType::GeoPoint) => {
                    let mut builder =
                        BkdNdFieldBuilder::new(field.field_id(), BkdNdKeyKind::GeoPoint)
                            .map_err(internal)?;
                    let mut count = 0usize;
                    for (idx, &doc_id) in kw.doc_ids.iter().enumerate() {
                        if let Some(raw) = kw.value_at(idx)
                            && let Some((lat, lon)) = parse_geo_point_lat_lon(raw)
                        {
                            builder.add_geo_point(doc_id, lat, lon).map_err(internal)?;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        bkd.add_nd_field_builder(builder).map_err(internal)?;
                        any = true;
                    }
                }
                Some(kind @ (FieldType::GeoShape | FieldType::XyShape)) => {
                    let cartesian = *kind == FieldType::XyShape;
                    let mut builder = BkdNdFieldBuilder::new(
                        field.field_id(),
                        if cartesian {
                            BkdNdKeyKind::XyShapeTri
                        } else {
                            BkdNdKeyKind::GeoShapeTri
                        },
                    )
                    .map_err(internal)?;
                    let coder = if cartesian {
                        quorix_index::lucene_shape::Coder::XY
                    } else {
                        quorix_index::lucene_shape::Coder::GEO
                    };
                    let mut count = 0usize;
                    for (idx, &doc_id) in kw.doc_ids.iter().enumerate() {
                        let Some(raw) = kw.value_at(idx) else {
                            continue;
                        };
                        if let Some(tris) = quorix_index::lucene_shape::decode_tris_payload(raw) {
                            for tri_bytes in tris {
                                builder
                                    .add_raw_key_28(doc_id, tri_bytes)
                                    .map_err(internal)?;
                                count += 1;
                            }
                            continue;
                        }
                        let Some(parts) =
                            quorix_index::lucene_shape::parts_of_stored(raw, cartesian)
                        else {
                            continue;
                        };
                        let Ok(tris) = quorix_index::lucene_shape::triangles_of(&parts, coder)
                        else {
                            continue;
                        };
                        for tri in tris {
                            let key = quorix_index::lucene_shape::encode_triangle(&tri);
                            builder.add_raw_key_28(doc_id, key).map_err(internal)?;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        bkd.add_nd_field_builder(builder).map_err(internal)?;
                        any = true;
                    }
                }
                Some(FieldType::XyPoint) => {
                    let mut builder =
                        BkdNdFieldBuilder::new(field.field_id(), BkdNdKeyKind::XyPoint)
                            .map_err(internal)?;
                    let mut count = 0usize;
                    for (idx, &doc_id) in kw.doc_ids.iter().enumerate() {
                        if let Some(raw) = kw.value_at(idx)
                            && let Some((x, y)) = raw.split_once(',')
                            && let (Ok(x), Ok(y)) = (x.parse::<f32>(), y.parse::<f32>())
                            && builder.add_xy_point(doc_id, x, y).map_err(internal)?
                        {
                            count += 1;
                        }
                    }
                    if count > 0 {
                        bkd.add_nd_field_builder(builder).map_err(internal)?;
                        any = true;
                    }
                }
                Some(FieldType::Ip) => {
                    let mut builder = BkdNdFieldBuilder::new(field.field_id(), BkdNdKeyKind::Ip)
                        .map_err(internal)?;
                    let mut count = 0usize;
                    for (idx, &doc_id) in kw.doc_ids.iter().enumerate() {
                        if let Some(raw) = kw.value_at(idx)
                            && let Ok(ip) = raw.parse::<IpAddr>()
                        {
                            builder.add_ip(doc_id, ip).map_err(internal)?;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        bkd.add_nd_field_builder(builder).map_err(internal)?;
                        any = true;
                    }
                }
                _ => {}
            }
        }
    }
    if any {
        let bytes = bkd.finish().map_err(internal)?;
        writer.add_section(SectionKind::BkdPoints, bytes)?;
    }
    Ok(())
}

fn extract_f32_vector<'a>(
    obj: &crate::sax::DedupObject<'a>,
    dotted_path: &str,
) -> Option<Vec<f32>> {
    let mut parts = dotted_path.split('.');
    let first = parts.next()?;
    let mut cur = obj.get(first)?;
    for part in parts {
        let crate::sax::ArenaValue::Object(child) = cur else {
            return None;
        };
        cur = child.get(part)?;
    }
    let crate::sax::ArenaValue::Array(items) = cur else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let crate::sax::ArenaValue::Number(num) = item else {
            return None;
        };
        let val = num.as_f64()? as f32;
        if !val.is_finite() {
            return None;
        }
        out.push(val);
    }
    Some(out)
}

fn extract_binary_vector<'a>(
    obj: &crate::sax::DedupObject<'a>,
    dotted_path: &str,
) -> Option<Vec<u8>> {
    let mut parts = dotted_path.split('.');
    let first = parts.next()?;
    let mut cur = obj.get(first)?;
    for part in parts {
        let crate::sax::ArenaValue::Object(child) = cur else {
            return None;
        };
        cur = child.get(part)?;
    }
    let crate::sax::ArenaValue::Array(items) = cur else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let crate::sax::ArenaValue::Number(num) = item else {
            return None;
        };
        let b = num.as_raw_str().parse::<i8>().ok()?;
        out.push(b as u8);
    }
    Some(out)
}

struct FieldVectorBatch<'a> {
    config: quorix_common::KnnVectorConfig,
    dimension: usize,
    space_type: &'a str,
    entries: Vec<(u32, Vec<f32>)>,
    binary_entries: Vec<(u32, Vec<u8>)>,
}

/// Resolves `(m, ef_construction)` matching OpenSearch k-NN 3.10.1.0 defaults:
/// `m = 16`, `ef_construction = 256` for `8x`/`16x`/`32x` (or `mode: on_disk`), else `100`.
pub(crate) fn resolved_hnsw_params(cfg: &quorix_common::KnnVectorConfig) -> (usize, usize) {
    use quorix_common::KnnCompressionLevel;
    let params = cfg.method.map(|m| m.parameters).unwrap_or_default();
    let m = params.m.unwrap_or(16) as usize;
    let default_ef = match cfg.effective_compression_level() {
        KnnCompressionLevel::X8 | KnnCompressionLevel::X16 | KnnCompressionLevel::X32 => 256,
        KnnCompressionLevel::X1 | KnnCompressionLevel::X2 | KnnCompressionLevel::X4 => 100,
    };
    let ef_construction = params.ef_construction.map_or(default_ef, |v| v as usize);
    (m, ef_construction)
}

fn add_vector_section(
    dwpt: &DwptBuffer,
    knn_configs: &BTreeMap<String, quorix_common::KnnVectorConfig>,
    nested_knn_parents: &BTreeMap<String, (String, String)>,
    writer: &mut quorix_index::qseg::QsegWriter,
    budget: Option<&quorix_index::HnswThreadBudget>,
    max_threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> QuorixResult<()> {
    if knn_configs.is_empty() {
        return Ok(());
    }
    let stored = dwpt.stored_sources();
    let doc_count = stored.doc_count();
    if doc_count == 0 {
        return Ok(());
    }
    let root_bits = dwpt.block_join_parent_bitset();
    let mut doc_nested_paths: Vec<Option<String>> = if nested_knn_parents.is_empty() {
        Vec::new()
    } else {
        let mut paths = vec![None; doc_count as usize];
        if let Some(path_buf) = dwpt
            .fields()
            .iter()
            .find(|f| f.name() == "_quorix_nested_path")
        {
            let unique_parents: std::collections::BTreeSet<&str> = nested_knn_parents
                .values()
                .map(|(p, _)| p.as_str())
                .collect();
            for parent in unique_parents {
                for (doc_id, _) in path_buf.postings_for_term(parent) {
                    if let Some(slot) = paths.get_mut(doc_id as usize) {
                        *slot = Some(parent.to_owned());
                    }
                }
            }
        }
        paths
    };
    let _ = &mut doc_nested_paths;
    let mut per_field: BTreeMap<&str, FieldVectorBatch<'_>> = BTreeMap::new();
    for (field_name, cfg) in knn_configs {
        per_field.insert(
            field_name.as_str(),
            FieldVectorBatch {
                config: *cfg,
                dimension: cfg.dimension as usize,
                space_type: cfg.space_type.as_str(),
                entries: Vec::new(),
                binary_entries: Vec::new(),
            },
        );
    }
    let mut pool = crate::sax::DocArenaPool::new();
    for doc_id in 0..doc_count {
        let Some(raw) = stored.raw_source(doc_id) else {
            continue;
        };
        let Ok(doc) = crate::sax::parse_document_dedup(raw, &mut pool) else {
            continue;
        };
        let doc_parent = doc_nested_paths
            .get(doc_id as usize)
            .and_then(Option::as_deref);
        let is_child = root_bits
            .as_ref()
            .is_some_and(|bits| !bits.contains(doc_id));
        for (&field_name, batch) in &mut per_field {
            let path = if let Some((parent, rel)) = nested_knn_parents.get(field_name) {
                (doc_parent == Some(parent.as_str())).then_some(rel.as_str())
            } else if is_child {
                // Nested child sources can share a field name with a root knn_vector regardless
                // of whether the nested field itself is mapped as knn_vector.
                None
            } else {
                Some(field_name)
            };
            let Some(path) = path else {
                continue;
            };
            if batch.config.data_type == quorix_common::KnnDataType::Binary {
                let bytes_per_vec = batch.dimension / 8;
                if let Some(vec) = extract_binary_vector(&doc.root, path)
                    && vec.len() == bytes_per_vec
                {
                    batch.binary_entries.push((doc_id, vec));
                }
            } else if let Some(vec) = extract_f32_vector(&doc.root, path)
                && vec.len() == batch.dimension
            {
                batch.entries.push((doc_id, vec));
            }
        }
    }
    let has_hnsw = per_field
        .values()
        .any(|b| b.config.data_type != quorix_common::KnnDataType::Binary && !b.entries.is_empty());
    let permit = if has_hnsw {
        match budget {
            Some(b) => Some(b.acquire(max_threads, cancel).map_err(|e| match e {
                quorix_index::KnnVectorError::Cancelled => QuorixError::TaskCancelled {
                    reason: "HNSW flush graph build cancelled".to_owned(),
                },
                other => internal(other),
            })?),
            None => None,
        }
    } else {
        None
    };
    let num_threads = permit
        .as_ref()
        .map_or_else(|| max_threads.max(1), |p| p.threads());
    let payload: Vec<quorix_query::KnnVectorFieldInput<'_>> = per_field
        .iter()
        .filter(|(_, batch)| !batch.entries.is_empty() || !batch.binary_entries.is_empty())
        .map(|(&name, batch)| {
            let (m, ef_construction) = resolved_hnsw_params(&batch.config);
            let docs = if batch.config.data_type == quorix_common::KnnDataType::Binary {
                quorix_query::KnnVectorDocs::Binary(batch.binary_entries.as_slice())
            } else {
                quorix_query::KnnVectorDocs::Float(batch.entries.as_slice())
            };
            quorix_query::KnnVectorFieldInput {
                field_name: name,
                dimension: batch.dimension,
                space_type: batch.space_type,
                engine: batch.config.effective_engine(),
                m,
                ef_construction,
                data_type: batch.config.data_type,
                compression_level: batch.config.effective_compression_level(),
                num_threads,
                cancel,
                docs,
            }
        })
        .collect();
    if payload.is_empty() {
        return Ok(());
    }
    let encoded = quorix_query::encode_knn_vector_section(&payload)?;
    drop(permit);
    if !encoded.is_empty() {
        writer.add_section(SectionKind::Vectors, encoded)?;
    }
    Ok(())
}

/// Vectors of one field collected from the input segments of a merge.
struct MergeVectorBatch {
    config: quorix_common::KnnVectorConfig,
    dimension: usize,
    space_type: String,
    entries: Vec<(u32, Vec<f32>)>,
    binary_entries: Vec<(u32, Vec<u8>)>,
}

struct SegmentNestedMasks {
    by_parent: BTreeMap<String, quorix_common::FixedBitset>,
    roots: Option<quorix_common::FixedBitset>,
}

/// Parses `raw` and appends its vector of every configured field to `per_field` under `new_doc`.
#[allow(clippy::too_many_arguments)]
fn push_merged_vectors(
    raw: &[u8],
    old_doc: u32,
    new_doc: u32,
    nested_knn_parents: &BTreeMap<String, (String, String)>,
    masks: &SegmentNestedMasks,
    only_fields: Option<&std::collections::BTreeSet<String>>,
    pool: &mut crate::sax::DocArenaPool,
    per_field: &mut BTreeMap<String, MergeVectorBatch>,
) {
    let Ok(doc) = crate::sax::parse_document_dedup(raw, pool) else {
        return;
    };
    let is_child = masks
        .roots
        .as_ref()
        .is_some_and(|bits| !bits.contains(old_doc));
    for (field_name, batch) in per_field.iter_mut() {
        if only_fields.is_some_and(|set| !set.contains(field_name)) {
            continue;
        }
        let path = if let Some((parent, rel)) = nested_knn_parents.get(field_name) {
            masks
                .by_parent
                .get(parent)
                .is_some_and(|bits| bits.contains(old_doc))
                .then_some(rel.as_str())
        } else if is_child {
            None
        } else {
            Some(field_name.as_str())
        };
        let Some(path) = path else {
            continue;
        };
        if batch.config.data_type == quorix_common::KnnDataType::Binary {
            let bytes_per_vec = batch.dimension / 8;
            if let Some(vec) = extract_binary_vector(&doc.root, path)
                && vec.len() == bytes_per_vec
            {
                batch.binary_entries.push((new_doc, vec));
            }
        } else if let Some(vec) = extract_f32_vector(&doc.root, path)
            && vec.len() == batch.dimension
        {
            batch.entries.push((new_doc, vec));
        }
    }
}

fn nested_bits_for_qseg(
    qseg: &Arc<QsegReader>,
    nested_knn_parents: &BTreeMap<String, (String, String)>,
) -> SegmentNestedMasks {
    let mut by_parent = BTreeMap::new();
    let Ok(reader) = quorix_index::QsegSegmentReader::from_qseg(Arc::clone(qseg), None, None)
    else {
        return SegmentNestedMasks {
            by_parent,
            roots: None,
        };
    };
    let sec = quorix_common::SecurityContext::unrestricted();
    let roots = quorix_index::SegmentReader::block_join(&reader, &sec).and_then(|bj| {
        let pb = bj.parent_bitset(0)?;
        let mut bits = quorix_common::FixedBitset::new_empty(qseg.doc_count());
        let mut next = pb.next_set_bit(0);
        while let Some(doc_id) = next {
            bits.set(doc_id);
            next = doc_id.checked_add(1).and_then(|n| pb.next_set_bit(n));
        }
        Some(bits)
    });
    if !nested_knn_parents.is_empty() {
        let unique_parents: std::collections::BTreeSet<&str> = nested_knn_parents
            .values()
            .map(|(p, _)| p.as_str())
            .collect();
        for parent in unique_parents {
            if let Ok(Some(bits)) = quorix_query::nested_path_bitset(&reader, &sec, parent) {
                by_parent.insert(parent.to_owned(), bits);
            }
        }
    }
    SegmentNestedMasks { by_parent, roots }
}

/// Rebuilds Section 6 (`Vectors`) for a compacted `.qseg` writer by reading exact live vectors
/// directly from each input segment's Section 6 when available (cold FP32 tail, `Fp32` HNSW store,
/// or `BinaryHamming`), falling back to JSON `_source` only for segments or fields that lack
/// lossless vectors in Section 6 (e.g. old 1.2.1 segments or quantized fields without an FP32 tail).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_merged_vectors_section(
    writer: &mut QsegWriter,
    inputs: &[quorix_index::MergeSegmentInput],
    remap: &quorix_index::DocIdRemap,
    knn_configs: &BTreeMap<String, quorix_common::KnnVectorConfig>,
    nested_knn_parents: &BTreeMap<String, (String, String)>,
    budget: Option<&quorix_index::HnswThreadBudget>,
    max_threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> QuorixResult<()> {
    if knn_configs.is_empty() {
        return Ok(());
    }
    let mut per_field: BTreeMap<String, MergeVectorBatch> = knn_configs
        .iter()
        .map(|(name, cfg)| {
            (
                name.clone(),
                MergeVectorBatch {
                    config: *cfg,
                    dimension: cfg.dimension as usize,
                    space_type: cfg.space_type.to_string(),
                    entries: Vec::new(),
                    binary_entries: Vec::new(),
                },
            )
        })
        .collect();
    let mut pool = crate::sax::DocArenaPool::new();
    for input in inputs {
        let qseg = &input.qseg;
        let ulid = qseg.segment_ulid();
        // Use a sequential mapping when available so reading the cold FP32 tail for checksum
        // verification and copy does not disturb the live search mapping's random-access advice.
        let seq_view = qseg
            .open_sequential_view()
            .map_err(|err| QuorixError::StorageCorruption {
                reason: format!("failed to open sequential view for segment {ulid}: {err}"),
                caused_by: None,
            })?
            .map(Arc::new);
        let active_qseg = seq_view.as_ref().unwrap_or(qseg);
        let masks = nested_bits_for_qseg(active_qseg, nested_knn_parents);
        let sec_bytes = active_qseg.section_bytes(SectionKind::Vectors);
        let sec_reader =
            quorix_index::VectorSectionReader::from_qseg(active_qseg).map_err(|err| {
                QuorixError::StorageCorruption {
                    reason: format!("corrupt Section 6 in segment {ulid}: {err}"),
                    caused_by: None,
                }
            })?;
        let mut fallback_fields = std::collections::BTreeSet::new();
        let mut required_fallback_docs: BTreeMap<String, std::collections::BTreeSet<u32>> =
            BTreeMap::new();
        for (field_name, batch) in &mut per_field {
            let Some(ref vs) = sec_reader else {
                fallback_fields.insert(field_name.clone());
                continue;
            };
            let is_nested = nested_knn_parents.get(field_name);
            let keep_doc = |old_doc: u32| -> bool {
                if let Some((parent, _)) = is_nested {
                    masks
                        .by_parent
                        .get(parent)
                        .is_some_and(|bits| bits.contains(old_doc))
                } else if let Some(ref roots) = masks.roots {
                    roots.contains(old_doc)
                } else {
                    true
                }
            };
            if batch.config.data_type == quorix_common::KnnDataType::Binary {
                let bytes_per_vec = batch.dimension / 8;
                if let Some(bin) = vs.binary_field(field_name)
                    && bin.store.bytes_per_vec() == bytes_per_vec
                {
                    bin.for_each_vector(|old_doc, vec| {
                        if !input.live_docs.is_live(old_doc) || !keep_doc(old_doc) {
                            return;
                        }
                        if let Some(new_doc) = remap.map(ulid, old_doc)
                            && new_doc != quorix_index::DELETED_DOC_ID
                        {
                            batch.binary_entries.push((new_doc, vec.to_vec()));
                        }
                    });
                } else {
                    fallback_fields.insert(field_name.clone());
                }
            } else if let Some(hnsw) = vs.hnsw_field(field_name)
                && hnsw.index.dim() == batch.dimension
            {
                let copied = hnsw.for_each_exact_f32_vector(sec_bytes, |old_doc, vec| {
                    if !input.live_docs.is_live(old_doc) || !keep_doc(old_doc) {
                        return;
                    }
                    if let Some(new_doc) = remap.map(ulid, old_doc)
                        && new_doc != quorix_index::DELETED_DOC_ID
                    {
                        batch.entries.push((new_doc, vec.to_vec()));
                    }
                });
                if !copied {
                    let req = required_fallback_docs
                        .entry(field_name.clone())
                        .or_default();
                    for &old_doc in &hnsw.doc_ids {
                        if !input.live_docs.is_live(old_doc) || !keep_doc(old_doc) {
                            continue;
                        }
                        if let Some(new_doc) = remap.map(ulid, old_doc)
                            && new_doc != quorix_index::DELETED_DOC_ID
                        {
                            req.insert(new_doc);
                        }
                    }
                    fallback_fields.insert(field_name.clone());
                }
            } else {
                fallback_fields.insert(field_name.clone());
            }
        }
        if fallback_fields.is_empty() {
            continue;
        }
        let Some(stored_bytes) = active_qseg.section_bytes(SectionKind::StoredFields) else {
            if let Some((field_name, docs)) = required_fallback_docs
                .iter()
                .find(|(_, docs)| !docs.is_empty())
            {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "cannot merge knn_vector field [{field_name}] in segment {ulid}: missing exact vectors in Section 6 and _source is unavailable for {} document(s)",
                        docs.len()
                    ),
                    caused_by: None,
                });
            }
            continue;
        };
        let magic = stored_bytes.get(..4);
        if magic == Some(&quorix_index::STORED_FIELDS_MAGIC) {
            quorix_index::for_each_source_in_section(
                stored_bytes,
                active_qseg.doc_count(),
                |old_doc, source| {
                    if !input.live_docs.is_live(old_doc) {
                        return Ok(());
                    }
                    let Some(new_doc) = remap.map(ulid, old_doc) else {
                        return Ok(());
                    };
                    if new_doc == quorix_index::DELETED_DOC_ID {
                        return Ok(());
                    }
                    if let Some(raw) = source {
                        push_merged_vectors(
                            raw,
                            old_doc,
                            new_doc,
                            nested_knn_parents,
                            &masks,
                            Some(&fallback_fields),
                            &mut pool,
                            &mut per_field,
                        );
                    }
                    Ok(())
                },
            )?;
        } else {
            let qsfz = if magic == Some(&quorix_index::STORED_FIELDS_LZ4_MAGIC)
                || magic == Some(&quorix_index::STORED_FIELDS_ZSTD_MAGIC)
            {
                Some(quorix_index::QsfzSectionReader::open(stored_bytes).map_err(|err| {
                    QuorixError::StorageCorruption {
                        reason: format!(
                            "corrupt QSFZ stored fields while merging knn_vector in segment {ulid}: {err}"
                        ),
                        caused_by: None,
                    }
                })?)
            } else {
                None
            };
            let qsrc = if magic == Some(&quorix_index::STORED_FIELDS_SECTION_MAGIC) {
                Some(
                    quorix_index::StoredFieldsSectionReader::open(stored_bytes).map_err(
                        |err| QuorixError::StorageCorruption {
                            reason: format!(
                                "corrupt QSRC stored fields while merging knn_vector in segment {ulid}: {err}"
                            ),
                            caused_by: None,
                        },
                    )?,
                )
            } else {
                None
            };
            if qsfz.is_none() && qsrc.is_none() {
                if let Some((field_name, docs)) = required_fallback_docs
                    .iter()
                    .find(|(_, docs)| !docs.is_empty())
                {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "cannot merge knn_vector field [{field_name}] in segment {ulid}: unrecognized stored fields section and missing exact vectors for {} document(s)",
                            docs.len()
                        ),
                        caused_by: None,
                    });
                }
                continue;
            }
            for old_doc in 0..active_qseg.doc_count() {
                if !input.live_docs.is_live(old_doc) {
                    continue;
                }
                let Some(new_doc) = remap.map(ulid, old_doc) else {
                    continue;
                };
                if new_doc == quorix_index::DELETED_DOC_ID {
                    continue;
                }
                let raw_source: Option<Vec<u8>> = if let Some(ref r) = qsfz {
                    r.source_record_owned(old_doc)?.map(|(_, body)| body)
                } else if let Some(ref r) = qsrc {
                    r.source_record(old_doc).map(|(_, body)| body.to_vec())
                } else {
                    None
                };
                let Some(raw) = raw_source else {
                    continue;
                };
                push_merged_vectors(
                    &raw,
                    old_doc,
                    new_doc,
                    nested_knn_parents,
                    &masks,
                    Some(&fallback_fields),
                    &mut pool,
                    &mut per_field,
                );
            }
        }
        // Fail the merge if a segment had quantized vectors without exact coordinates in Section 6
        // and `_source` failed to recover any live document's vector (e.g. `_source` excluded).
        for (field_name, req_docs) in required_fallback_docs {
            if req_docs.is_empty() {
                continue;
            }
            let Some(batch) = per_field.get(&field_name) else {
                continue;
            };
            let recovered: std::collections::BTreeSet<u32> =
                batch.entries.iter().map(|&(doc, _)| doc).collect();
            if let Some(&missing_doc) = req_docs.iter().find(|doc| !recovered.contains(doc)) {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "cannot merge knn_vector field [{field_name}] in segment {ulid}: segment lacks exact vectors and _source fallback is missing vector for remapped doc {missing_doc}"
                    ),
                    caused_by: None,
                });
            }
        }
    }
    for batch in per_field.values_mut() {
        batch.entries.sort_unstable_by_key(|(doc_id, _)| *doc_id);
        batch
            .binary_entries
            .sort_unstable_by_key(|(doc_id, _)| *doc_id);
    }
    let has_hnsw = per_field
        .values()
        .any(|b| b.config.data_type != quorix_common::KnnDataType::Binary && !b.entries.is_empty());
    let permit = if has_hnsw {
        match budget {
            Some(b) => Some(b.acquire(max_threads, cancel).map_err(|e| match e {
                quorix_index::KnnVectorError::Cancelled => QuorixError::TaskCancelled {
                    reason: "HNSW merge graph build cancelled".to_owned(),
                },
                other => internal(other),
            })?),
            None => None,
        }
    } else {
        None
    };
    let num_threads = permit
        .as_ref()
        .map_or_else(|| max_threads.max(1), |p| p.threads());
    let payload: Vec<quorix_query::KnnVectorFieldInput<'_>> = per_field
        .iter()
        .filter(|(_, batch)| !batch.entries.is_empty() || !batch.binary_entries.is_empty())
        .map(|(name, batch)| {
            let (m, ef_construction) = resolved_hnsw_params(&batch.config);
            let docs = if batch.config.data_type == quorix_common::KnnDataType::Binary {
                quorix_query::KnnVectorDocs::Binary(batch.binary_entries.as_slice())
            } else {
                quorix_query::KnnVectorDocs::Float(batch.entries.as_slice())
            };
            quorix_query::KnnVectorFieldInput {
                field_name: name,
                dimension: batch.dimension,
                space_type: batch.space_type.as_str(),
                engine: batch.config.effective_engine(),
                m,
                ef_construction,
                data_type: batch.config.data_type,
                compression_level: batch.config.effective_compression_level(),
                num_threads,
                cancel,
                docs,
            }
        })
        .collect();
    if payload.is_empty() {
        return Ok(());
    }
    let encoded = quorix_query::encode_knn_vector_section(&payload)?;
    drop(permit);
    if !encoded.is_empty() {
        writer.add_section(SectionKind::Vectors, encoded)?;
    }
    Ok(())
}

struct BuiltSegmentWriter {
    writer: QsegWriter,
    field_infos: quorix_index::qseg::FieldInfosProto,
    bm25_stats: Vec<quorix_index::qseg::FieldBm25Stats>,
    min_max_stats: Vec<quorix_index::qseg::FieldMinMaxStats>,
    superseded_doc_ids: Vec<u32>,
}

fn build_writer_with_mapping_types(
    dwpt: &DwptBuffer,
    field_types: &BTreeMap<String, FieldType>,
    raw_field_types: &BTreeMap<String, FieldType>,
    stored_dicts: &StoredDictCache,
    write_doc_table: bool,
) -> QuorixResult<BuiltSegmentWriter> {
    let mut field_infos = dwpt.build_field_infos();
    for entry in &mut field_infos.fields {
        match field_types.get(&entry.name) {
            Some(FieldType::Join) => entry.field_type = "join".to_owned(),
            Some(FieldType::Semantic) => {
                entry.field_type = raw_field_types
                    .get(&entry.name)
                    .copied()
                    .unwrap_or(FieldType::Text)
                    .as_str()
                    .to_owned();
            }
            Some(kind) => entry.field_type = kind.as_str().to_owned(),
            None => {}
        }
    }
    let bm25_stats = dwpt.build_bm25_stats();
    let min_max_stats = dwpt.build_min_max_stats();
    let mut writer = QsegWriter::new(dwpt.segment_ulid(), dwpt.doc_count())?;
    writer.add_field_infos(&field_infos)?;
    writer.add_section(
        SectionKind::StoredFields,
        encode_stored_fields_qstf_shared(dwpt, Some(stored_dicts))?,
    )?;
    writer.add_section(SectionKind::Norms, encode_norms_section(dwpt)?)?;

    let primary_ids = dwpt.primary_ids();
    // Last-write-wins dedup in first-seen (document) order so flush output stays deterministic.
    // Track every dropped doc_id so the segment is compacted before hitting disk: once omitted
    // from QIDIDX02, a live duplicate can never be found or deleted on replay, recovery, or merge.
    let mut dedup: Vec<(&str, IdEntry)> = Vec::with_capacity(primary_ids.len());
    let mut dedup_slots: HashBrownMap<&str, usize> = HashBrownMap::with_capacity(primary_ids.len());
    let mut superseded_doc_ids: Vec<u32> = Vec::new();
    for (id, entry) in primary_ids {
        if let Some(&slot) = dedup_slots.get(id.as_str()) {
            if (entry.seq_no, entry.doc_id) > (dedup[slot].1.seq_no, dedup[slot].1.doc_id) {
                superseded_doc_ids.push(dedup[slot].1.doc_id);
                dedup[slot].1 = *entry;
            } else {
                superseded_doc_ids.push(entry.doc_id);
            }
        } else {
            dedup_slots.insert(id.as_str(), dedup.len());
            dedup.push((id.as_str(), *entry));
        }
    }
    let mut id_writer = IdPrimaryIndexWriter::with_capacity(dedup.len());
    for (id, entry) in dedup {
        id_writer.add(id, entry)?;
    }
    id_writer.write_to_qseg_with_doc_table(&mut writer, write_doc_table)?;
    writer.set_field_stats(bm25_stats.clone());
    writer.set_min_max_stats(min_max_stats.clone());
    Ok(BuiltSegmentWriter {
        writer,
        field_infos,
        bm25_stats,
        min_max_stats,
        superseded_doc_ids,
    })
}

/// Rewrites a flushed bundle to drop intra-segment duplicate `doc_id`s and, when `plan` is set,
/// reorder documents by the index sort. Returns the rewritten writer and old-to-new doc map
/// (`DELETED_DOC_ID` for dropped duplicates).
#[allow(clippy::too_many_arguments)]
fn rewrite_flushed_segment(
    writer: QsegWriter,
    plan: Option<&quorix_index::IndexSortPlan>,
    knn_configs: &BTreeMap<String, quorix_common::KnnVectorConfig>,
    nested_knn_parents: &BTreeMap<String, (String, String)>,
    superseded_doc_ids: &[u32],
    write_doc_table: bool,
    budget: Option<&quorix_index::HnswThreadBudget>,
    max_threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> QuorixResult<(QsegWriter, Option<Vec<u32>>)> {
    let (bytes, summary) = writer.into_bytes()?;
    let qseg = Arc::new(QsegReader::open_owned(bytes)?);
    let mut live = quorix_index::LiveDocs::new_all_live(summary.segment_ulid, summary.doc_count)
        .map_err(internal)?;
    let mut dead_mask = vec![false; summary.doc_count as usize];
    for &doc_id in superseded_doc_ids {
        live.delete(doc_id).map_err(internal)?;
        if let Some(slot) = dead_mask.get_mut(doc_id as usize) {
            *slot = true;
        }
    }
    let inputs = [quorix_index::MergeSegmentInput::new(
        Arc::clone(&qseg),
        live,
    )?];
    let options = quorix_index::CompactionOptions {
        id_doc_table: write_doc_table,
        ..quorix_index::CompactionOptions::default()
    };
    let result = match plan {
        Some(plan) => {
            let keys = quorix_index::sort_keys_from_qseg(&qseg, plan)?;
            quorix_index::compact_segments_sorted(
                &inputs,
                summary.segment_ulid,
                &plan.spec,
                &[keys],
                &options,
            )?
        }
        None => quorix_index::compact_segments(&inputs, summary.segment_ulid, &options)?,
    };
    let quorix_index::CompactionResult::Merged {
        mut writer, remap, ..
    } = result
    else {
        return Err(internal(
            "rewriting a flushed segment dropped every document",
        ));
    };
    add_merged_vectors_section(
        &mut writer,
        &inputs,
        &remap,
        knn_configs,
        nested_knn_parents,
        budget,
        max_threads,
        cancel,
    )?;
    let doc_remap = (0..summary.doc_count)
        .map(|old| {
            if dead_mask.get(old as usize).copied().unwrap_or(false) {
                quorix_index::DELETED_DOC_ID
            } else {
                remap.map(summary.segment_ulid, old).unwrap_or(old)
            }
        })
        .collect();
    Ok((writer, Some(doc_remap)))
}

impl DwptFlushSink for SearchSegmentSink {
    fn flush_dwpt(&self, dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
        let bytes_flushed = dwpt.estimated_bytes();
        let MappingSnapshot {
            field_types,
            raw_field_types,
            knn_configs,
            nested_knn_parents,
        } = self.snapshot_mapping_info();
        let write_doc_table = self.id_doc_table_enabled();
        let BuiltSegmentWriter {
            mut writer,
            field_infos,
            bm25_stats,
            min_max_stats,
            superseded_doc_ids,
        } = build_writer_with_mapping_types(
            dwpt,
            &field_types,
            &raw_field_types,
            &self.stored_dicts,
            write_doc_table,
        )?;
        add_inverted_sections(dwpt, &mut writer)?;
        add_doc_values_section(dwpt, &field_types, &mut writer)?;
        add_bkd_section(dwpt, &field_types, &mut writer)?;
        let (hnsw_budget, hnsw_max_threads, hnsw_cancel) = self.hnsw_build_controls();
        add_vector_section(
            dwpt,
            &knn_configs,
            &nested_knn_parents,
            &mut writer,
            hnsw_budget.as_deref(),
            hnsw_max_threads,
            hnsw_cancel.as_deref(),
        )?;
        if let Some(root_bits) = dwpt.block_join_parent_bitset() {
            let mut bj = quorix_index::block_join::BlockJoinWriter::from_root_bitset(root_bits)
                .map_err(internal)?;
            for level in dwpt.block_join_nested_level_bitsets() {
                bj.add_nested_level_bitset(level).map_err(internal)?;
            }
            bj.write_to_qseg(&mut writer).map_err(internal)?;
        }
        let (writer, doc_remap) = match self.index_sort() {
            None if superseded_doc_ids.is_empty() => (writer, None),
            plan => rewrite_flushed_segment(
                writer,
                plan.as_deref(),
                &knn_configs,
                &nested_knn_parents,
                &superseded_doc_ids,
                write_doc_table,
                hnsw_budget.as_deref(),
                hnsw_max_threads,
                hnsw_cancel.as_deref(),
            )?,
        };
        let (file_store, capture_bytes) = {
            let guard = self.registry.read().unwrap_or_else(|p| p.into_inner());
            (guard.file_store.clone(), guard.capture_bytes)
        };
        let (summary, reader, captured) = if let Some(store) = file_store {
            let (summary, reader) = store.write_segment(writer)?;
            (summary, reader, None)
        } else if capture_bytes {
            let (bytes, summary) = writer.into_bytes()?;
            let shared_bytes: Arc<[u8]> = Arc::from(bytes);
            let reader = Arc::new(QsegReader::open_bytes(Arc::clone(&shared_bytes))?);
            (summary, reader, Some(shared_bytes))
        } else {
            let (bytes, summary) = writer.into_bytes()?;
            let reader = Arc::new(QsegReader::open_owned(bytes)?);
            (summary, reader, None)
        };
        {
            let mut guard = self.registry.write().unwrap_or_else(|p| p.into_inner());
            guard.order.push(summary.segment_ulid);
            guard.readers.insert(summary.segment_ulid, reader);
            guard.attaching.insert(summary.segment_ulid);
            if let Some(shared_bytes) = captured {
                guard
                    .captured
                    .insert(summary.segment_ulid, (shared_bytes, summary.file_xxh3_128));
            }
            guard.flushed_meta.insert(
                summary.segment_ulid,
                (summary.file_len, summary.file_xxh3_128),
            );
        }
        Ok(FlushedSegmentInfo {
            segment_ulid: summary.segment_ulid,
            doc_count: summary.doc_count,
            bytes_flushed,
            qseg_bytes_len: summary.file_len,
            field_infos,
            bm25_stats,
            min_max_stats,
            file_xxh3_128: summary.file_xxh3_128,
            path: None,
            doc_remap,
        })
    }

    fn segment_attached(&self, segment_ulid: SegmentUlid) {
        self.segment_attached_streaming(segment_ulid, &mut |_emit| {}, None);
    }

    fn segment_attached_with_docs(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(String, SeqNo, u32)],
        hashes: &[u64],
    ) {
        let batch_size = quorix_index::dwpt::FLUSH_DOC_BATCH;
        let single_batch_hashes =
            (hashes.len() == docs.len() && hashes.len() <= batch_size).then_some(hashes);
        let mut refs = Vec::with_capacity(docs.len().min(batch_size));
        self.segment_attached_streaming(
            segment_ulid,
            &mut |emit| {
                for (doc_chunk, hash_chunk) in
                    docs.chunks(batch_size).zip(hashes.chunks(batch_size))
                {
                    refs.clear();
                    refs.extend(
                        doc_chunk
                            .iter()
                            .map(|(id, seq_no, doc_id)| (id.as_str(), *seq_no, *doc_id)),
                    );
                    emit(&refs, hash_chunk);
                }
            },
            single_batch_hashes,
        );
    }

    fn segment_attached_streaming(
        &self,
        segment_ulid: SegmentUlid,
        for_each_batch: &mut quorix_index::dwpt::FlushedBatchSource<'_>,
        single_batch_hashes: Option<&[u64]>,
    ) {
        let (hook, qseg) = {
            let reg = self.registry.read().unwrap_or_else(|p| p.into_inner());
            (
                reg.on_segment_attached.clone(),
                reg.readers.get(&segment_ulid).cloned(),
            )
        };
        // Keep `segment_ulid` in `attaching` until the hook registers it with `PublishedReaders`
        // so an unregistered merge cannot replace it while the hook is still running.
        struct ClearAttaching<'a> {
            registry: &'a RwLock<SinkRegistry>,
            ulid: SegmentUlid,
        }
        impl Drop for ClearAttaching<'_> {
            fn drop(&mut self) {
                self.registry
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .attaching
                    .remove(&self.ulid);
            }
        }
        let _clear = ClearAttaching {
            registry: &self.registry,
            ulid: segment_ulid,
        };
        if let (Some(hook), Some(qseg)) = (hook, qseg) {
            hook(segment_ulid, qseg, for_each_batch, single_batch_hashes);
        }
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{PrimaryTerm, SeqNo};
    use quorix_index::dwpt::{ConcurrencyCheck, DocOpType, DwptDocument, DwptFieldValue};
    use quorix_index::id_index::DocumentId;

    use super::*;

    #[test]
    fn flush_20k_docs_sharing_common_terms_keeps_doc_count() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([1u8; 16]));
        let fid = FieldId::new(1);
        let doc_count = 20_000u32;
        for i in 0..doc_count {
            let fields = [(
                fid,
                "body",
                DwptFieldValue::Text("common shared token repeated alpha beta"),
            )];
            let id = format!("doc-{i}");
            let doc = DwptDocument {
                id: DocumentId::user_provided(&id).expect("valid id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: br#"{"body":"common shared token repeated alpha beta"}"#,
            };
            dwpt.index_document(&doc, SeqNo::new(u64::from(i)).expect("seq"), 1)
                .expect("index doc");
        }
        let sink = SearchSegmentSink::new();
        let info = sink.flush_dwpt(&dwpt).expect("flush dwpt");
        assert_eq!(info.doc_count, doc_count);
    }

    fn flush_small_segment(sink: &SearchSegmentSink, seed: u8, docs: u32) -> SegmentUlid {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([seed; 16]));
        let fid = FieldId::new(1);
        for i in 0..docs {
            let fields = [(fid, "body", DwptFieldValue::Text("alpha beta"))];
            let id = format!("doc-{seed}-{i}");
            let doc = DwptDocument {
                id: DocumentId::user_provided(&id).expect("valid id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: br#"{"body":"alpha beta"}"#,
            };
            dwpt.index_document(&doc, SeqNo::new(u64::from(i)).expect("seq"), 1)
                .expect("index doc");
        }
        sink.flush_dwpt(&dwpt).expect("flush dwpt").segment_ulid
    }

    #[test]
    fn a_flushed_segment_is_offered_for_merging_once_its_documents_are_attached() {
        let sink = SearchSegmentSink::new();
        let first = flush_small_segment(&sink, 1, 3);
        assert!(
            sink.unregistered_segments().is_empty(),
            "a segment whose documents are not located yet must not be merged"
        );
        assert!(!sink.all_unregistered(&[first]));
        sink.segment_attached(first);
        let listed = sink.unregistered_segments();
        assert_eq!(listed.len(), 1);
        assert_eq!((listed[0].0, listed[0].1), (first, 3));
        assert!(sink.all_unregistered(&[first]));
        // Registering takes the metadata: the segment stops being unregistered.
        assert!(sink.take_flushed_meta(first).is_some());
        assert!(sink.unregistered_segments().is_empty());
    }

    #[test]
    fn replacing_unregistered_segments_keeps_the_place_of_the_first_one() {
        let sink = SearchSegmentSink::new();
        let a = flush_small_segment(&sink, 1, 2);
        let b = flush_small_segment(&sink, 2, 2);
        let c = flush_small_segment(&sink, 3, 2);
        let d = flush_small_segment(&sink, 4, 2);
        for ulid in [a, b, c, d] {
            sink.segment_attached(ulid);
        }
        let merged = SegmentUlid::from_bytes([9u8; 16]);
        let reader = sink.reader(b).expect("reader");
        assert!(sink.replace_unregistered(&[b, c], merged, reader, (123, 456), None));
        assert_eq!(sink.flushed_ulids(), vec![a, merged, d]);
        assert!(sink.reader(b).is_none() && sink.reader(c).is_none());
        let listed: Vec<SegmentUlid> = sink
            .unregistered_segments()
            .into_iter()
            .map(|(ulid, _, _)| ulid)
            .collect();
        assert_eq!(listed, vec![a, merged, d]);
        assert_eq!(sink.take_flushed_meta(merged), Some((123, 456)));
    }

    #[test]
    fn replacing_segments_that_a_refresh_registered_changes_nothing() {
        let sink = SearchSegmentSink::new();
        let a = flush_small_segment(&sink, 1, 2);
        let b = flush_small_segment(&sink, 2, 2);
        sink.segment_attached(a);
        sink.segment_attached(b);
        // A refresh registers `a` by taking its flush metadata.
        assert!(sink.take_flushed_meta(a).is_some());
        let merged = SegmentUlid::from_bytes([9u8; 16]);
        let reader = sink.reader(b).expect("reader");
        assert!(!sink.replace_unregistered(&[a, b], merged, reader, (1, 2), None));
        assert_eq!(sink.flushed_ulids(), vec![a, b]);
        assert!(sink.reader(merged).is_none());
    }

    #[test]
    fn flushing_duplicate_ids_drops_superseded_doc_from_segment_and_remap() {
        let sink = SearchSegmentSink::new();
        let ulid = SegmentUlid::from_bytes([7u8; 16]);
        let mut dwpt = DwptBuffer::new(ulid);
        let fid = FieldId::new(1);
        for (id, seq, body, raw) in [
            ("dup", 0, "old value", br#"{"body":"old value"}"#.as_slice()),
            ("keep", 1, "solo", br#"{"body":"solo"}"#.as_slice()),
            ("dup", 2, "new value", br#"{"body":"new value"}"#.as_slice()),
        ] {
            let fields = [(fid, "body", DwptFieldValue::Text(body))];
            let doc = DwptDocument {
                id: DocumentId::user_provided(id).expect("valid id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: raw,
            };
            dwpt.index_document(&doc, SeqNo::new(seq).expect("seq"), 1)
                .expect("index doc");
        }
        let info = sink.flush_dwpt(&dwpt).expect("flush dwpt");
        assert_eq!(
            info.doc_count, 2,
            "superseded intra-segment doc must be dropped"
        );
        let remap = info.doc_remap.expect("doc_remap");
        assert_eq!(remap[0], quorix_index::DELETED_DOC_ID);
        assert_ne!(remap[1], quorix_index::DELETED_DOC_ID);
        assert_ne!(remap[2], quorix_index::DELETED_DOC_ID);
        let reader = sink.reader(ulid).expect("reader");
        let id_bytes = reader
            .section_bytes(SectionKind::IdPrimaryIndex)
            .expect("id index");
        let id_index = quorix_index::IdPrimaryIndexReader::open(id_bytes).expect("open id index");
        assert_eq!(id_index.entry_count(), 2);
        let dup_entry = id_index.lookup("dup").expect("dup present");
        assert_eq!(dup_entry.seq_no, SeqNo::new(2).expect("seq 2"));
        assert_eq!(dup_entry.doc_id, remap[2]);
    }

    #[test]
    fn merge_stops_on_corrupt_section6_and_corrupt_stored_fields() {
        use quorix_common::{
            KnnCompressionLevel, KnnDataType, KnnSpaceType, KnnVectorConfig, KnnVectorMode,
        };
        use quorix_index::{DocIdRemap, LiveDocs, MergeSegmentInput};

        let dim = 64usize;
        let entries: Vec<(u32, Vec<f32>)> = (0..8u32)
            .map(|i| {
                (
                    i,
                    (0..dim)
                        .map(|d| ((i as usize * 37 + d * 13) % 97) as f32 / 10.0)
                        .collect(),
                )
            })
            .collect();
        let cfg = KnnVectorConfig {
            dimension: dim as u32,
            data_type: KnnDataType::Float,
            space_type: KnnSpaceType::L2,
            mode: KnnVectorMode::OnDisk,
            compression_level: Some(KnnCompressionLevel::X32),
            method: None,
        };
        let encoded =
            quorix_query::encode_knn_vector_section(&[quorix_query::KnnVectorFieldInput {
                field_name: "v",
                dimension: dim,
                space_type: "l2",
                engine: cfg.effective_engine(),
                m: 8,
                ef_construction: 32,
                data_type: cfg.data_type,
                compression_level: cfg.effective_compression_level(),
                num_threads: 1,
                cancel: None,
                docs: quorix_query::KnnVectorDocs::Float(&entries),
            }])
            .expect("encode section 6");

        let mut knn_configs = BTreeMap::new();
        knn_configs.insert("v".to_owned(), cfg);
        let nested = BTreeMap::new();

        // 1. Corrupt Section 6 MUST stop the merge with StorageCorruption (not silently drop vectors).
        let mut sec_bytes = encoded;
        let last = sec_bytes.len() - 1;
        sec_bytes[last] ^= 0xff;
        let ulid1 = SegmentUlid::from_bytes([1; 16]);
        let mut qw1 = QsegWriter::new(ulid1, 8).expect("qseg writer");
        qw1.add_section(SectionKind::Vectors, sec_bytes)
            .expect("add vectors");
        let (bytes1, _) = qw1.into_bytes().expect("bytes1");
        let qseg1 = Arc::new(QsegReader::open_owned(bytes1).expect("open1"));
        let out_ulid1 = SegmentUlid::from_bytes([2; 16]);
        let remap1 =
            DocIdRemap::new(out_ulid1, 8, vec![(ulid1, (0..8).collect())]).expect("remap1");
        let input1 = MergeSegmentInput {
            qseg: qseg1,
            live_docs: LiveDocs::new_all_live(ulid1, 8).expect("live1"),
        };
        let mut out_w1 = QsegWriter::new(out_ulid1, 8).expect("out1");
        let err1 = add_merged_vectors_section(
            &mut out_w1,
            &[input1],
            &remap1,
            &knn_configs,
            &nested,
            None,
            1,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err1, QuorixError::StorageCorruption { .. }),
            "expected StorageCorruption for corrupt Section 6, got {err1:?}"
        );

        // 2. Missing Section 6 with corrupt QSFZ _source fallback MUST stop the merge.
        let ulid2 = SegmentUlid::from_bytes([3; 16]);
        let mut qw2 = QsegWriter::new(ulid2, 8).expect("qseg writer 2");
        let mut bad_qsfz = quorix_index::STORED_FIELDS_ZSTD_MAGIC.to_vec();
        bad_qsfz.extend_from_slice(&[0xff; 32]);
        qw2.add_section(SectionKind::StoredFields, bad_qsfz)
            .expect("add bad stored fields");
        let (bytes2, _) = qw2.into_bytes().expect("bytes2");
        let qseg2 = Arc::new(QsegReader::open_owned(bytes2).expect("open2"));
        let out_ulid2 = SegmentUlid::from_bytes([4; 16]);
        let remap2 =
            DocIdRemap::new(out_ulid2, 8, vec![(ulid2, (0..8).collect())]).expect("remap2");
        let input2 = MergeSegmentInput {
            qseg: qseg2,
            live_docs: LiveDocs::new_all_live(ulid2, 8).expect("live2"),
        };
        let mut out_w2 = QsegWriter::new(out_ulid2, 8).expect("out2");
        let err2 = add_merged_vectors_section(
            &mut out_w2,
            &[input2],
            &remap2,
            &knn_configs,
            &nested,
            None,
            1,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err2, QuorixError::StorageCorruption { .. }),
            "expected StorageCorruption for corrupt _source fallback, got {err2:?}"
        );
    }
}
