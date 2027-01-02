//! Derived fields as real fields of a segment.
//!
//! A derived field has no data of its own: its script computes the values from `_source`. The
//! first time a search touches one of them in a segment, the scripts run over the live documents
//! and the emitted values are indexed into a small in-memory segment with the same document
//! numbers. Queries, aggregations, sorts and scripts then read the derived fields like any other
//! field.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use hyper::body::Bytes;
use quorix_common::{
    BoxFuture, EffectiveLiveDocs, FieldId, FieldType, IndexMapping, InternalSystemPrivilege,
    QuorixError, QuorixResult, SecurityContext, SegmentUlid, ShardId,
};
use quorix_common::{DynamicMappingMode, FieldMapping};
use quorix_index::block_join::ScopedBlockJoin;
use quorix_index::index_sort::{EarlyTermScanResult, IndexSortField, IndexSortSpec};
use quorix_index::qseg::{FieldBm25Stats, FieldInfoEntry};
use quorix_index::{
    DerivedFieldSpec, DerivedFieldType, DocOpType, DocumentId, DwptDocument, DwptFlushSink,
    DwptPool, DwptPoolConfig, FieldIdRegistry, MappingEngine, QsegSegmentReader, ScopedBkdNdReader,
    ScopedBkdReader, ScopedDocValues, ScopedIdIndex, ScopedPositions, ScopedPostings,
    ScopedStarTree, ScopedTermDict, ScopedVectorReader, SegmentReader,
};
use quorix_query::{AnalyzerRegistry, DerivedFieldEvaluator, ScriptValue};

use crate::engine::block_on_ready;
use crate::segment_sink::SearchSegmentSink;

/// Field ids of the derived segment are shifted by this offset so that they never collide with
/// the ids of the real segment.
const FIELD_ID_OFFSET: u32 = 1 << 30;

/// Documents of one segment above which derived fields are refused instead of materialized.
const MAX_DERIVED_DOCS: u32 = 2_000_000;

/// The real field type of a derived field type.
fn indexed_type(ty: DerivedFieldType) -> FieldType {
    match ty {
        DerivedFieldType::Keyword => FieldType::Keyword,
        DerivedFieldType::Text => FieldType::Text,
        DerivedFieldType::Long => FieldType::Long,
        DerivedFieldType::Float => FieldType::Float,
        DerivedFieldType::Double => FieldType::Double,
        DerivedFieldType::Boolean => FieldType::Boolean,
        DerivedFieldType::Date => FieldType::Date,
        DerivedFieldType::Ip => FieldType::Ip,
        DerivedFieldType::GeoPoint => FieldType::GeoPoint,
        DerivedFieldType::Object => FieldType::Object,
    }
}

fn typed_field(name: &str, spec: &DerivedFieldSpec) -> FieldMapping {
    typed_field_with(name, spec, &BTreeMap::new())
}

/// The field of a derived field; `inferred` holds the sub-fields of an `object` that its
/// `properties` do not declare.
fn typed_field_with(
    name: &str,
    spec: &DerivedFieldSpec,
    inferred: &BTreeMap<String, DerivedFieldType>,
) -> FieldMapping {
    let mut field = FieldMapping::new(name, indexed_type(spec.field_type));
    if spec.field_type == DerivedFieldType::Object {
        for (sub, ty) in inferred {
            field
                .sub_fields
                .insert(sub.clone(), FieldMapping::new(sub, indexed_type(*ty)));
        }
        for (sub, ty) in &spec.properties {
            if let Ok(ty) = DerivedFieldType::parse(ty) {
                field
                    .sub_fields
                    .insert(sub.clone(), FieldMapping::new(sub, indexed_type(ty)));
            }
        }
    }
    field
}

/// The type a value of an undeclared property gets, like dynamic mapping does.
fn infer_type(value: &serde_json::Value) -> Option<DerivedFieldType> {
    match value {
        serde_json::Value::Bool(_) => Some(DerivedFieldType::Boolean),
        serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => Some(DerivedFieldType::Long),
        serde_json::Value::Number(_) => Some(DerivedFieldType::Float),
        serde_json::Value::String(s) => Some(if looks_like_date(s) {
            DerivedFieldType::Date
        } else {
            DerivedFieldType::Keyword
        }),
        serde_json::Value::Array(items) => items.iter().find_map(infer_type),
        _ => None,
    }
}

/// `yyyy-MM-dd` with an optional time part, the format dynamic date detection accepts.
fn looks_like_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 10
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
        && (b.len() == 10 || b[10] == b'T')
}

/// `mapping` with its derived fields replaced by the real fields they are indexed as, so that
/// queries are prepared for the type of the values.
pub(crate) fn mapping_with_derived_types(
    mapping: &IndexMapping,
    derived: &BTreeMap<String, DerivedFieldSpec>,
) -> IndexMapping {
    let mut out = mapping.clone();
    for (name, spec) in derived {
        out.fields.insert(name.clone(), typed_field(name, spec));
    }
    out
}

fn collect_names(prefix: &str, field: &FieldMapping, out: &mut BTreeSet<String>) {
    out.insert(prefix.to_owned());
    for (sub, child) in &field.sub_fields {
        collect_names(&format!("{prefix}.{sub}"), child, out);
    }
}

fn json_of(value: &ScriptValue) -> serde_json::Value {
    match value {
        ScriptValue::Null => serde_json::Value::Null,
        ScriptValue::Bool(b) => serde_json::Value::Bool(*b),
        ScriptValue::Int(i) => serde_json::Value::from(*i),
        ScriptValue::Float(f) => serde_json::Number::from_f64(*f)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ScriptValue::String(s) => serde_json::Value::String(s.clone()),
        ScriptValue::Array(items) => serde_json::Value::Array(items.iter().map(json_of).collect()),
        ScriptValue::Object(map) => {
            serde_json::Value::Object(map.iter().map(|(k, v)| (k.clone(), json_of(v))).collect())
        }
    }
}

/// The value one emit puts into the document of the derived segment.
fn emitted_json(ty: DerivedFieldType, value: &ScriptValue) -> Option<serde_json::Value> {
    match (ty, value) {
        (_, ScriptValue::Null) => None,
        (DerivedFieldType::GeoPoint, ScriptValue::Array(pair)) if pair.len() == 2 => {
            Some(serde_json::json!({
                "lat": json_of(&pair[0]),
                "lon": json_of(&pair[1]),
            }))
        }
        (DerivedFieldType::Object, ScriptValue::String(raw)) => {
            // A trailing remainder after the first value is ignored.
            serde_json::Deserializer::from_str(raw)
                .into_iter::<serde_json::Value>()
                .next()
                .and_then(Result::ok)
                .filter(serde_json::Value::is_object)
        }
        (DerivedFieldType::Object, ScriptValue::Object(_)) => Some(json_of(value)),
        (DerivedFieldType::Object, _) => None,
        _ => Some(json_of(value)),
    }
}

/// Room for the field ids of one derived field and its sub-fields.
const SLOT_WIDTH: u32 = 1 << 16;

/// One derived field with the segment its values are indexed in.
struct Slot {
    name: String,
    spec: DerivedFieldSpec,
    overlay: OnceLock<Option<Arc<dyn SegmentReader>>>,
}

/// A segment whose derived fields are real fields.
pub(crate) struct DerivedOverlaySegment {
    inner: Arc<dyn SegmentReader>,
    slots: Vec<Slot>,
    /// Field name (also of sub-fields) to the slot that holds it.
    by_name: BTreeMap<String, usize>,
    analyzers: Arc<AnalyzerRegistry>,
    index_name: String,
    /// Per-index field and masking rules (without DLS, already enforced by `inner`).
    rules: Option<Arc<SecurityContext>>,
}

impl DerivedOverlaySegment {
    /// Wraps `inner`; returns it unchanged when there are no derived fields.
    pub(crate) fn wrap(
        inner: Arc<dyn SegmentReader>,
        specs: &BTreeMap<String, DerivedFieldSpec>,
        analyzers: Arc<AnalyzerRegistry>,
        index_name: &str,
        rules: Option<Arc<SecurityContext>>,
    ) -> Arc<dyn SegmentReader> {
        if specs.is_empty() {
            return inner;
        }
        let mut slots = Vec::with_capacity(specs.len());
        let mut by_name = BTreeMap::new();
        for (name, spec) in specs {
            if let Some(rules) = rules.as_deref() {
                let rules = crate::field_rules::FieldRules::from_resolved(rules);
                let visible = if spec.field_type == DerivedFieldType::Object {
                    rules.allows_object_or_descendant(name)
                } else {
                    rules.is_allowed(name)
                };
                if !visible {
                    continue;
                }
            }
            let mut names = BTreeSet::new();
            collect_names(name, &typed_field(name, spec), &mut names);
            for field in names {
                if rules.as_deref().is_none_or(|r| {
                    crate::field_rules::FieldRules::from_resolved(r).is_allowed(&field)
                }) {
                    by_name.insert(field, slots.len());
                }
            }
            slots.push(Slot {
                name: name.clone(),
                spec: spec.clone(),
                overlay: OnceLock::new(),
            });
        }
        if slots.is_empty() {
            return inner;
        }
        Arc::new(Self {
            inner,
            slots,
            by_name,
            analyzers,
            index_name: index_name.to_owned(),
            rules,
        })
    }

    fn overlay(&self, slot: usize, sec: &SecurityContext) -> Option<&Arc<dyn SegmentReader>> {
        let entry = self.slots.get(slot)?;
        entry
            .overlay
            .get_or_init(|| self.build(entry, sec).ok())
            .as_ref()
    }

    fn build(
        &self,
        slot: &Slot,
        sec: &SecurityContext,
    ) -> Result<Arc<dyn SegmentReader>, QuorixError> {
        let token = InternalSystemPrivilege::acquire_audited_internal("derived_field_overlay");
        let max_doc = self.inner.doc_count_internal(&token);
        if max_doc > MAX_DERIVED_DOCS {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "derived fields cannot be computed over a segment of [{max_doc}] documents"
                ),
            });
        }
        let live: EffectiveLiveDocs<'_> = self.inner.effective_live_docs(sec);
        let block_join = self.inner.block_join(sec);
        let root_parents = block_join.as_ref().and_then(|bj| bj.parent_bitset(0));
        let mut eval = DerivedFieldEvaluator::compile(slot.name.as_str(), slot.spec.clone())?;
        let needs_source = eval.references_source();
        let ty = slot.spec.field_type;
        let name = slot.name.as_str();

        // Pass one: the values of every live root document (nested child docs are skipped).
        let mut per_doc: Vec<Vec<serde_json::Value>> = Vec::with_capacity(max_doc as usize);
        let mut chunk_start = 0u32;
        while chunk_start < max_doc {
            let chunk_end = (chunk_start + 512).min(max_doc);
            let doc_ids: Vec<u32> = (chunk_start..chunk_end)
                .filter(|&d| live.is_live(d) && root_parents.is_none_or(|pb| pb.is_parent(d)))
                .collect();
            let sources: Vec<Option<Bytes>> = if needs_source && !doc_ids.is_empty() {
                block_on_ready(self.inner.fetch_stored_sources(&doc_ids, sec))?
            } else {
                vec![None; doc_ids.len()]
            };
            let mut by_doc: BTreeMap<u32, Option<Vec<u8>>> = BTreeMap::new();
            for (doc, source) in doc_ids.iter().zip(sources) {
                let projected = source
                    .map(|b| quorix_search::derived::project_source_for_script(&b, sec))
                    .transpose()?;
                by_doc.insert(*doc, projected);
            }
            for doc in chunk_start..chunk_end {
                let mut values = Vec::new();
                if let Some(source) = by_doc.get(&doc) {
                    let emitted = quorix_search::derived::eval_derived_for_doc(
                        self.inner.as_ref(),
                        doc,
                        &mut eval,
                        sec,
                        source.as_deref(),
                    )?;
                    values = emitted.iter().filter_map(|v| emitted_json(ty, v)).collect();
                }
                per_doc.push(values);
            }
            chunk_start = chunk_end;
        }

        // Properties that an `object` does not declare get the type of their first value.
        let mut inferred: BTreeMap<String, DerivedFieldType> = BTreeMap::new();
        if ty == DerivedFieldType::Object {
            for object in per_doc.iter().flatten() {
                let Some(map) = object.as_object() else {
                    continue;
                };
                for (key, value) in map {
                    if !slot.spec.properties.contains_key(key)
                        && !inferred.contains_key(key)
                        && let Some(found) = infer_type(value)
                    {
                        inferred.insert(key.clone(), found);
                    }
                }
            }
        }

        let mut mapping = IndexMapping::new();
        mapping.dynamic = DynamicMappingMode::False;
        mapping.fields.insert(
            slot.name.clone(),
            typed_field_with(&slot.name, &slot.spec, &inferred),
        );
        let sink = Arc::new(SearchSegmentSink::with_capture(false));
        sink.sync_mapping(&mapping);
        let config = DwptPoolConfig::new(&self.index_name, ShardId::new(0), usize::MAX / 4)
            .with_max_active_dwpts(1);
        let mut pool = DwptPool::new(config, Arc::clone(&sink) as Arc<dyn DwptFlushSink>)?;
        let mut registry = FieldIdRegistry::from_mapping(&mapping);
        for (path, field) in flatten(&mapping) {
            let Some(id) = registry.get(&path) else {
                continue;
            };
            if matches!(field.field_type, FieldType::Text)
                && let Ok(analyzer) = self.analyzers.resolve("default")
            {
                pool.register_field_analyzer(id, "default", analyzer);
            }
        }
        let engine = MappingEngine::new();
        for (doc, values) in per_doc.into_iter().enumerate() {
            let mut fields = serde_json::Map::new();
            if !values.is_empty() {
                fields.insert(name.to_owned(), serde_json::Value::Array(values));
            }
            let raw = serde_json::to_vec(&serde_json::Value::Object(fields)).map_err(|err| {
                QuorixError::Internal {
                    reason: format!("derived document: {err}"),
                    caused_by: None,
                }
            })?;
            let prepared = engine.prepare_document(&self.index_name, &mapping, 0, &raw)?;
            let tuples = prepared.to_dwpt_fields(&mut registry);
            pool.index_document(&DwptDocument {
                id: DocumentId::user_provided(doc.to_string()).map_err(|e| {
                    QuorixError::Internal {
                        reason: e.to_string(),
                        caused_by: None,
                    }
                })?,
                op_type: DocOpType::Index,
                concurrency: quorix_index::ConcurrencyCheck::None,
                primary_term: quorix_common::PrimaryTerm::INITIAL,
                fields: &tuples,
                raw_source: &raw,
            })?;
        }
        let flushed = pool.refresh()?;
        let [segment] = flushed.as_slice() else {
            return Err(QuorixError::Internal {
                reason: format!("derived segment has [{}] parts", flushed.len()),
                caused_by: None,
            });
        };
        let qseg = sink
            .reader(segment.segment_ulid)
            .ok_or_else(|| QuorixError::Internal {
                reason: "derived segment is missing".to_owned(),
                caused_by: None,
            })?;
        let reader = QsegSegmentReader::from_qseg(qseg, None, None)?;
        if let Some(rules) = &self.rules {
            let field_rules = Arc::new(
                rules
                    .as_ref()
                    .clone()
                    .with_dls(quorix_common::DlsFilter::Unrestricted),
            );
            Ok(Arc::new(quorix_search::RestrictedSegment::new(
                &reader,
                field_rules,
                None,
            )))
        } else {
            Ok(Arc::new(reader))
        }
    }

    /// The segment and local field id of a derived field id.
    fn route(&self, field_id: FieldId) -> Option<(&Arc<dyn SegmentReader>, FieldId)> {
        let raw = field_id.as_u32();
        if raw < FIELD_ID_OFFSET {
            return None;
        }
        let relative = raw - FIELD_ID_OFFSET;
        let slot = (relative / SLOT_WIDTH) as usize;
        let overlay = self.slots.get(slot)?.overlay.get()?.as_ref()?;
        Some((overlay, FieldId::new(relative % SLOT_WIDTH)))
    }
}

fn flatten(mapping: &IndexMapping) -> Vec<(String, &FieldMapping)> {
    fn walk<'a>(
        prefix: &str,
        fields: &'a BTreeMap<String, FieldMapping>,
        out: &mut Vec<(String, &'a FieldMapping)>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            out.push((path.clone(), field));
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = Vec::new();
    walk("", &mapping.fields, &mut out);
    out
}

impl SegmentReader for DerivedOverlaySegment {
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
        match self.route(field_id) {
            Some((overlay, id)) => overlay.term_dict(id, sec),
            None => self.inner.term_dict(field_id, sec),
        }
    }

    fn completion_companion(
        &self,
        parent_field: &str,
        sec: &SecurityContext,
    ) -> Option<(quorix_index::FieldTermDictReader<'_>, ScopedPostings<'_>)> {
        self.inner.completion_companion(parent_field, sec)
    }

    fn postings(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedPostings<'_>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.postings(id, sec),
            None => self.inner.postings(field_id, sec),
        }
    }

    fn positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedPositions<'_>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.positions_offsets(id, sec),
            None => self.inner.positions_offsets(field_id, sec),
        }
    }

    fn try_positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<ScopedPositions<'_>>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.try_positions_offsets(id, sec),
            None => self.inner.try_positions_offsets(field_id, sec),
        }
    }

    fn doc_values(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.doc_values(id, sec),
            None => self.inner.doc_values(field_id, sec),
        }
    }

    fn date_format(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.date_format(id, sec),
            None => self.inner.date_format(field_id, sec),
        }
    }

    fn keyword_normalizer(&self, field_id: FieldId, sec: &SecurityContext) -> Option<String> {
        match self.route(field_id) {
            Some(_) => None,
            None => self.inner.keyword_normalizer(field_id, sec),
        }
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
        match self.route(field_id) {
            Some((overlay, id)) => overlay.agg_doc_values(id, sec),
            None => self.inner.agg_doc_values(field_id, sec),
        }
    }

    fn bkd_tree(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdReader<'_>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.bkd_tree(id, sec),
            None => self.inner.bkd_tree(field_id, sec),
        }
    }

    fn bkd_nd(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdNdReader<'_>> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.bkd_nd(id, sec),
            None => self.inner.bkd_nd(field_id, sec),
        }
    }

    fn vector_index(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>> {
        match self.route(field_id) {
            Some(_) => None,
            None => self.inner.vector_index(field_id, sec),
        }
    }

    fn star_tree(&self, name: &str, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        self.inner.star_tree(name, sec)
    }

    fn star_tree_default(&self, sec: &SecurityContext) -> Option<ScopedStarTree<'_>> {
        self.inner.star_tree_default(sec)
    }

    fn norms(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&[u8]> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.norms(id, sec),
            None => self.inner.norms(field_id, sec),
        }
    }

    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        self.inner.fetch_stored_sources(doc_ids, sec)
    }

    fn is_derived_field(&self, field_id: FieldId) -> bool {
        field_id.as_u32() >= FIELD_ID_OFFSET
    }

    fn field_info(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&FieldInfoEntry> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.field_info(id, sec),
            None => self.inner.field_info(field_id, sec),
        }
    }

    fn field_id_by_name(&self, field_name: &str, sec: &SecurityContext) -> Option<FieldId> {
        let slot = self.by_name.get(field_name).copied().or_else(|| {
            // A property of an `object` that its mapping does not declare.
            self.slots.iter().position(|slot| {
                slot.spec.field_type == DerivedFieldType::Object
                    && field_name
                        .strip_prefix(slot.name.as_str())
                        .is_some_and(|rest| rest.starts_with('.'))
            })
        });
        if let Some(slot) = slot {
            let overlay = self.overlay(slot, sec)?;
            let id = overlay.field_id_by_name(field_name, sec)?;
            let slot = u32::try_from(slot).ok()?;
            return Some(FieldId::new(
                FIELD_ID_OFFSET + slot * SLOT_WIDTH + id.as_u32(),
            ));
        }
        self.inner.field_id_by_name(field_name, sec)
    }

    fn scaling_factor(&self, field_id: FieldId, sec: &SecurityContext) -> Option<f64> {
        match self.route(field_id) {
            Some(_) => None,
            None => self.inner.scaling_factor(field_id, sec),
        }
    }

    fn field_bm25_stats(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<&FieldBm25Stats> {
        match self.route(field_id) {
            Some((overlay, id)) => overlay.field_bm25_stats(id, sec),
            None => self.inner.field_bm25_stats(field_id, sec),
        }
    }

    fn block_join(&self, sec: &SecurityContext) -> Option<ScopedBlockJoin<'_>> {
        self.inner.block_join(sec)
    }

    fn scoped_field_names(&self, sec: &SecurityContext) -> Vec<String> {
        let mut names = self.inner.scoped_field_names(sec);
        names.extend(self.by_name.keys().cloned());
        names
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

impl crate::engine::SingleNodeEngine {
    /// `scope` with the derived fields of its indices readable: the segments of an index with
    /// derived fields (mapped, or defined by the request in `request_derived`) are wrapped.
    pub(crate) fn with_derived_overlays(
        &self,
        scope: Arc<crate::engine::SearchScope>,
        request_derived: &BTreeMap<String, DerivedFieldSpec>,
    ) -> Arc<crate::engine::SearchScope> {
        let raw = scope.snapshot.as_ref();
        let mut per_target: Vec<Option<Arc<BTreeMap<String, DerivedFieldSpec>>>> =
            Vec::with_capacity(raw.shards.len());
        for (owner, shard) in raw.shards.iter().enumerate() {
            let mut specs =
                crate::engine::extract_mapped_derived_fields(&shard.unscoped_mapping.load());
            for (name, spec) in request_derived {
                specs.insert(name.clone(), spec.clone());
            }
            if let Some(rules) = raw.rules.get(owner) {
                let rules = crate::field_rules::FieldRules::from_resolved(rules);
                specs.retain(|name, spec| {
                    if spec.field_type == DerivedFieldType::Object {
                        rules.allows_object_or_descendant(name)
                    } else {
                        rules.is_allowed(name)
                    }
                });
            }
            per_target.push((!specs.is_empty()).then(|| Arc::new(specs)));
        }
        if per_target.iter().all(Option::is_none) {
            return scope;
        }
        let analyzers: Vec<Arc<AnalyzerRegistry>> = scope
            .indices
            .iter()
            .map(|index| self.analyzers_for_targets(std::slice::from_ref(index)))
            .collect();
        let segments = raw
            .segments
            .iter()
            .zip(&raw.owners)
            .map(|(segment, &owner)| match per_target.get(owner) {
                Some(Some(specs)) => DerivedOverlaySegment::wrap(
                    Arc::clone(segment),
                    specs,
                    Arc::clone(&analyzers[owner]),
                    &scope.indices[owner],
                    raw.rules.get(owner).cloned(),
                ),
                _ => Arc::clone(segment),
            })
            .collect();
        let snapshot = crate::engine::TargetSnapshot {
            segments,
            ..raw.clone()
        };
        Arc::new(crate::engine::SearchScope {
            resolved: scope.resolved.clone(),
            snapshot: Arc::new(snapshot),
            request_derived: Arc::new(request_derived.clone()),
            stats_groups: scope.stats_groups.clone(),
            counted: scope.counted.clone(),
            shard_bases: scope.shard_bases.clone(),
            slice_shards: scope.slice_shards.clone(),
        })
    }
}

type HitValues = BTreeMap<String, Vec<quorix_search::FieldValue>>;

/// An `object` is emitted as JSON text: projects it under `rules` when the object itself is
/// requested, and replaces or augments it with the properties that `patterns` ask for.
fn expand_object_values(
    values: &mut HitValues,
    specs: &BTreeMap<String, DerivedFieldSpec>,
    patterns: &[&str],
    rules: &crate::field_rules::FieldRules<'_>,
) {
    use quorix_search::FieldValue;
    /// A string that dynamic date detection reads as a date is written in the object's `format`.
    fn date_text(text: &str, format: Option<&str>) -> Option<String> {
        let format = format?;
        if !looks_like_date(text) {
            return None;
        }
        let ms = quorix_index::mapping::date::parse_date_with_format(
            text,
            "strict_date_optional_time||epoch_millis",
        )?;
        quorix_index::mapping::date::format_epoch_millis_with_format(ms, format)
    }
    fn leaves(value: &serde_json::Value, format: Option<&str>, out: &mut Vec<FieldValue>) {
        match value {
            serde_json::Value::Bool(b) => out.push(FieldValue::Bool(*b)),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(i) => out.push(FieldValue::I64(i)),
                None => out.extend(n.as_f64().map(FieldValue::F64)),
            },
            serde_json::Value::String(s) => out.push(FieldValue::Keyword(
                date_text(s, format).unwrap_or_else(|| s.clone()),
            )),
            serde_json::Value::Array(items) => items.iter().for_each(|v| leaves(v, format, out)),
            _ => {}
        }
    }
    let objects: Vec<String> = values
        .keys()
        .filter(|name| {
            specs
                .get(*name)
                .is_some_and(|spec| spec.field_type == DerivedFieldType::Object)
        })
        .cloned()
        .collect();
    for name in objects {
        let Some(found) = values.get(&name).cloned() else {
            continue;
        };
        let wants_root = patterns
            .iter()
            .any(|p| crate::fetch_fields::simple_match(p, &name));
        let object = found.iter().find_map(|v| match v {
            FieldValue::Keyword(raw) => serde_json::Deserializer::from_str(raw)
                .into_iter::<serde_json::Value>()
                .next()
                .and_then(Result::ok)
                .filter(serde_json::Value::is_object),
            _ => None,
        });
        if !wants_root {
            values.remove(&name);
        } else if let Some(ref obj) = object
            && (!rules.is_allowed(&name)
                || rules.masking_rule_for(&name).is_some()
                || rules.may_hide_or_mask_descendant(&name))
        {
            match project_derived_object(&name, obj, rules) {
                Some(projected) => {
                    values.insert(
                        name.clone(),
                        vec![FieldValue::Keyword(projected.to_string())],
                    );
                }
                None => {
                    values.remove(&name);
                }
            }
        }
        let Some(object) = object else {
            continue;
        };
        let prefix = format!("{name}.");
        for pattern in patterns {
            let Some(path) = pattern.strip_prefix(&prefix) else {
                continue;
            };
            let mut current = Some(&object);
            for part in path.split('.') {
                current = current.and_then(|v| v.get(part));
            }
            let mut out = Vec::new();
            if let Some(leaf) = current {
                let format = specs.get(&name).and_then(|spec| spec.format.as_deref());
                leaves(leaf, format, &mut out);
            }
            if !out.is_empty() {
                values.insert((*pattern).to_owned(), out);
            }
        }
    }
}

/// The values of the derived fields whose names match one of `patterns`, for each hit.
fn derived_values(
    scope: &crate::engine::SearchScope,
    patterns: &[&str],
    request_derived: &BTreeMap<String, DerivedFieldSpec>,
    hits: &[quorix_search::SearchHitDocument],
    expand_objects: bool,
    sec: &SecurityContext,
) -> QuorixResult<Vec<HitValues>> {
    let mut per_shard: BTreeMap<usize, (BTreeMap<String, DerivedFieldSpec>, Vec<String>)> =
        BTreeMap::new();
    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let mut values = HitValues::new();
        let found = (
            scope.snapshot.owners.get(hit.segment_index),
            scope.snapshot.segments.get(hit.segment_index),
        );
        if let (Some(&index), Some(segment)) = found
            && let Some(shard) = scope.snapshot.shards.get(index)
        {
            let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, index);
            let (specs, wanted) = per_shard.entry(index).or_insert_with(|| {
                let mut specs =
                    crate::engine::extract_mapped_derived_fields(&shard.unscoped_mapping.load());
                specs.extend(request_derived.iter().map(|(k, v)| (k.clone(), v.clone())));
                let wanted = specs
                    .iter()
                    .filter(|(name, spec)| {
                        let visible = if spec.field_type == DerivedFieldType::Object {
                            rules.allows_object_or_descendant(name)
                        } else {
                            rules.is_allowed(name)
                        };
                        visible
                            && (expand_objects
                                || spec.field_type == DerivedFieldType::Object
                                || rules.is_unmasked(name))
                            && patterns.iter().any(|p| {
                                crate::fetch_fields::simple_match(p, name)
                                    || p.strip_prefix(name.as_str())
                                        .is_some_and(|rest| rest.starts_with('.'))
                            })
                    })
                    .map(|(name, _)| name.clone())
                    .collect();
                (specs, wanted)
            });
            if !wanted.is_empty() {
                quorix_search::extract_derived_fields(
                    segment.as_ref(),
                    hit.doc_id,
                    specs,
                    wanted,
                    sec,
                    &mut values,
                )?;
                if expand_objects {
                    expand_object_values(&mut values, specs, patterns, &rules);
                    values.retain(|name, _| {
                        rules.is_allowed(name)
                            || specs.get(name).is_some_and(|spec| {
                                spec.field_type == DerivedFieldType::Object
                                    && rules.allows_object_or_descendant(name)
                            })
                    });
                }
                for (name, found) in &mut values {
                    if specs
                        .get(name)
                        .is_some_and(|spec| spec.field_type == DerivedFieldType::GeoPoint)
                    {
                        // Each emit of a geo point is a `lat, lon` pair.
                        *found = found
                            .chunks(2)
                            .filter_map(|pair| {
                                let degrees = |v: &quorix_search::FieldValue| match v {
                                    quorix_search::FieldValue::F64(f) => Some(*f),
                                    quorix_search::FieldValue::I64(i) => Some(*i as f64),
                                    _ => None,
                                };
                                let [lat, lon] = pair else {
                                    return None;
                                };
                                Some(quorix_search::FieldValue::Map(vec![
                                    (
                                        "lat".to_owned(),
                                        quorix_search::FieldValue::F64(degrees(lat)?),
                                    ),
                                    (
                                        "lon".to_owned(),
                                        quorix_search::FieldValue::F64(degrees(lon)?),
                                    ),
                                ]))
                            })
                            .collect();
                        continue;
                    }
                    let Some(spec) = specs
                        .get(name)
                        .filter(|spec| spec.field_type == DerivedFieldType::Date)
                    else {
                        continue;
                    };
                    let format = spec
                        .format
                        .as_deref()
                        .unwrap_or("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'");
                    for value in found.iter_mut() {
                        if let quorix_search::FieldValue::I64(ms) = value
                            && let Some(text) =
                                quorix_index::mapping::date::format_epoch_millis_with_format(
                                    *ms, format,
                                )
                        {
                            *value = quorix_search::FieldValue::Keyword(text);
                        }
                    }
                }
                if expand_objects {
                    for (name, found) in &mut values {
                        if specs
                            .get(name)
                            .is_some_and(|spec| spec.field_type == DerivedFieldType::Object)
                        {
                            continue;
                        }
                        if let Some(rule) = rules.masking_rule_for(name) {
                            let mask =
                                quorix_search::source_filter::doc_value_mask(&rule.algorithm);
                            *found = found
                                .iter()
                                .filter_map(|v| match (mask.as_deref(), v) {
                                    (Some(f), quorix_search::FieldValue::Keyword(s)) => {
                                        Some(quorix_search::FieldValue::Keyword(
                                            String::from_utf8_lossy(&f(s.as_bytes())).into_owned(),
                                        ))
                                    }
                                    (Some(f), quorix_search::FieldValue::I64(i)) => {
                                        Some(quorix_search::FieldValue::Keyword(
                                            String::from_utf8_lossy(&f(i.to_string().as_bytes()))
                                                .into_owned(),
                                        ))
                                    }
                                    (Some(f), quorix_search::FieldValue::F64(n)) => {
                                        Some(quorix_search::FieldValue::Keyword(
                                            String::from_utf8_lossy(&f(n.to_string().as_bytes()))
                                                .into_owned(),
                                        ))
                                    }
                                    (Some(f), quorix_search::FieldValue::Bool(b)) => {
                                        Some(quorix_search::FieldValue::Keyword(
                                            String::from_utf8_lossy(&f(b.to_string().as_bytes()))
                                                .into_owned(),
                                        ))
                                    }
                                    (Some(f), quorix_search::FieldValue::Map(entries)) => {
                                        let lat = entries.iter().find(|(k, _)| k == "lat");
                                        let lon = entries.iter().find(|(k, _)| k == "lon");
                                        match (lat, lon) {
                                            (
                                                Some((_, quorix_search::FieldValue::F64(la))),
                                                Some((_, quorix_search::FieldValue::F64(lo))),
                                            ) => {
                                                let text = format!("{la},{lo}");
                                                Some(quorix_search::FieldValue::Keyword(
                                                    String::from_utf8_lossy(&f(text.as_bytes()))
                                                        .into_owned(),
                                                ))
                                            }
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                })
                                .collect();
                        }
                    }
                    values.retain(|_, found| !found.is_empty());
                }
            }
        }
        out.push(values);
    }
    Ok(out)
}

/// Adds the values of the derived fields that `requests` ask for to the `fields` of each hit.
/// `request_derived` holds the fields the request defines; mapped ones come from the shard.
pub(crate) fn populate_fields(
    scope: &crate::engine::SearchScope,
    requests: &[crate::fetch_fields::FieldAndFormat],
    request_derived: &BTreeMap<String, DerivedFieldSpec>,
    result: &mut crate::engine::EngineSearchResult,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let patterns: Vec<&str> = requests.iter().map(|r| r.field.as_str()).collect();
    let values = derived_values(
        scope,
        &patterns,
        request_derived,
        &result.response.hits,
        true,
        sec,
    )?;
    for (hit, found) in result.response.hits.iter_mut().zip(values) {
        hit.fields.extend(found);
    }
    Ok(())
}

/// The text values of the derived fields that a highlight asks for, for each hit, shaped like
/// `_source` so that the highlighter reads them like stored fields.
pub(crate) fn highlight_sources(
    scope: &crate::engine::SearchScope,
    highlight_fields: &[String],
    request_derived: &BTreeMap<String, DerivedFieldSpec>,
    hits: &[quorix_search::SearchHitDocument],
    sec: &SecurityContext,
) -> QuorixResult<Vec<serde_json::Map<String, serde_json::Value>>> {
    let patterns: Vec<&str> = highlight_fields.iter().map(String::as_str).collect();
    Ok(
        derived_values(scope, &patterns, request_derived, hits, false, sec)?
            .into_iter()
            .zip(hits)
            .map(|(found, hit)| {
                let rules = scope
                    .indices
                    .iter()
                    .position(|n| n == &hit.index)
                    .map(|owner| {
                        crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner)
                    });
                found
                    .into_iter()
                    .filter_map(|(name, values)| {
                        // An `object` is emitted as JSON text; its properties are highlighted.
                        let prefix = format!("{name}.");
                        if highlight_fields.iter().any(|f| f.starts_with(&prefix)) {
                            let object = values.iter().find_map(|v| match v {
                                quorix_search::FieldValue::Keyword(raw) => {
                                    serde_json::Deserializer::from_str(raw)
                                        .into_iter::<serde_json::Value>()
                                        .next()
                                        .and_then(Result::ok)
                                        .filter(serde_json::Value::is_object)
                                }
                                _ => None,
                            })?;
                            let object = match rules.as_ref() {
                                Some(r) if r.has_fls() || r.has_masking() => {
                                    project_derived_object(&name, &object, r)?
                                }
                                _ => object,
                            };
                            return Some((name, object));
                        }
                        let texts: Vec<serde_json::Value> = values
                            .into_iter()
                            .filter_map(|v| match v {
                                quorix_search::FieldValue::Keyword(text) => {
                                    Some(serde_json::Value::String(text))
                                }
                                _ => None,
                            })
                            .collect();
                        (!texts.is_empty()).then_some((name, serde_json::Value::Array(texts)))
                    })
                    .collect()
            })
            .collect(),
    )
}

/// Projects a derived `object` value under `rules` using `SourceProjector` at root field `name`.
fn project_derived_object(
    name: &str,
    object: &serde_json::Value,
    rules: &crate::field_rules::FieldRules<'_>,
) -> Option<serde_json::Value> {
    let mut wrapped = serde_json::Map::new();
    wrapped.insert(name.to_owned(), object.clone());
    let raw = serde_json::to_vec(&serde_json::Value::Object(wrapped)).ok()?;
    let projector = quorix_search::source_filter::SourceProjector::compile(
        &quorix_search::SourceFilter::All,
        rules.as_security_context(),
    )
    .ok()?;
    let projected = projector.project(&Bytes::from(raw)).ok()??;
    let parsed: serde_json::Value = serde_json::from_slice(&projected).ok()?;
    let val = parsed.get(name)?.clone();
    if val.as_object().is_some_and(serde_json::Map::is_empty) {
        None
    } else {
        Some(val)
    }
}
