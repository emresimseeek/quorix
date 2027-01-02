//! Zero-DOM streaming `sonic-rs` SAX document flattener, OpenSearch 3.10.1 Dynamic Mapping
//! engine, deterministic [`FieldIdRegistry`], and `MetadataStore` `PutMappingDelta` commit
//! helpers.
//!
//! Hard invariants:
//! - Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! - Zero hot-path JSON DOM allocation (`sonic_rs::Value`, `sonic_rs::Object`, `sonic_rs::Array`,
//!   and `serde_json::Value` are never used).
//! - Iterative container stack and traversal (`O(1)` Rust call stack up to [`MAX_JSON_DEPTH`]).
//! - Unescaped JSON strings and numbers borrow zero-copy spans from the input byte slice; escaped
//!   strings are copied into a single reusable [`MappingScratch`] arena.
//! - Last-key-wins duplicate-key deduplication at every object nesting depth.
//! - Floating-point JSON literals dynamically infer **`FieldType::Float`** (matching OpenSearch 3.10.1 default).

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::rc::Rc;

use quorix_common::metadata::DynamicTemplate;
use quorix_common::{
    ApplyOutcome, CausedBy, ClusterStateDelta, CoarseMap, DocMappingGroup, DynamicMappingMode,
    FieldId, FieldMapping, FieldType, IndexMapping, IndexSettings, IndexUuid, MetadataStore,
    PutMappingDelta, QuorixError, QuorixResult,
};
use regex::Regex;
use sonic_rs::Read;
use sonic_rs::parser::{Parser, Reference};
use xxhash_rust::xxh3::xxh3_64;

use crate::dwpt::DwptFieldValue;
use crate::mapping::codecs::{
    RangeBoundsSpec, encode_scaled_float, encode_version_sortable,
    generate_search_as_you_type_tokens, is_range_field_type, quantize_half_float,
    validate_base64_rfc4648,
};
use crate::mapping::completion::{
    CompletionContextDef, CompletionContextKind, completion_contexts, completion_max_input_length,
    encode_completion_term, geohash_encode, parse_lat_lon,
};
use crate::mapping::date::{
    is_default_dynamic_date, parse_date_with_format, parse_dynamic_date_with_formats,
    parse_explicit_date_epoch_millis, parse_explicit_date_str, parse_slash_date,
    parse_strict_iso_date,
};
use crate::mapping::date_pattern::parse_date_format_bounds;
use crate::mapping::geo_point::{PointRules, PointValue, Points, read_points};
use crate::mapping::schema::{field_date_format, field_ignore_z, field_positive_score_impact};
use crate::mapping::value_error;

/// Maximum JSON container nesting depth accepted before returning `400 parsing_exception`.
pub const MAX_JSON_DEPTH: usize = 128;

/// Default OpenSearch `ignore_above` UTF-16 code-unit cutoff on dynamically created `.keyword` sub-fields.
pub const DEFAULT_KEYWORD_IGNORE_ABOVE: u32 = 256;

const SMALL_OBJECT_LINEAR_LIMIT: usize = 16;
const NONE_IDX: u32 = u32::MAX;

/// Typed scalar value ready to be passed to `DwptBuffer` / `DwptPool` without JSON DOM allocation.
#[derive(Debug, Clone, PartialEq)]
pub enum MappedValue<'a> {
    /// Analyzed full-text field value (`text`).
    Text(Cow<'a, str>),
    /// Unanalyzed exact-match string value (`keyword`).
    Keyword(Cow<'a, str>),
    /// Signed 64-bit integer (`long`, `integer`).
    Long(i64),
    /// Unsigned 64-bit integer (`unsigned_long`).
    UnsignedLong(u64),
    /// IEEE-754 double-precision float (`double`, `float`).
    Double(f64),
    /// Boolean flag (`boolean`).
    Boolean(bool),
    /// Timestamp encoded as Unix epoch milliseconds (`date`).
    DateEpochMillis(i64),
    /// Feature name to positive weight entries (`rank_feature`, `rank_features`,
    /// `sparse_vector`).
    Sparse(Vec<(Cow<'a, str>, f32)>),
}

impl MappedValue<'_> {
    /// Borrows this value as a [`DwptFieldValue`] ready for `DwptDocument`.
    #[inline]
    #[must_use]
    pub fn as_dwpt_value(&self) -> DwptFieldValue<'_> {
        match self {
            Self::Text(s) => DwptFieldValue::Text(s.as_ref()),
            Self::Keyword(s) => DwptFieldValue::Keyword(s.as_ref()),
            Self::Long(v) => DwptFieldValue::Long(*v),
            Self::UnsignedLong(v) => DwptFieldValue::UnsignedLong(*v),
            Self::Double(v) => DwptFieldValue::Double(*v),
            Self::Boolean(v) => DwptFieldValue::Boolean(*v),
            Self::DateEpochMillis(v) => DwptFieldValue::DateEpochMillis(*v),
            Self::Sparse(entries) => DwptFieldValue::RankFeatures(entries.as_slice()),
        }
    }

    /// Converts any borrowed slices into owned `'static` values.
    #[must_use]
    pub fn into_owned(self) -> MappedValue<'static> {
        match self {
            Self::Text(s) => MappedValue::Text(Cow::Owned(s.into_owned())),
            Self::Keyword(s) => MappedValue::Keyword(Cow::Owned(s.into_owned())),
            Self::Long(v) => MappedValue::Long(v),
            Self::UnsignedLong(v) => MappedValue::UnsignedLong(v),
            Self::Double(v) => MappedValue::Double(v),
            Self::Boolean(v) => MappedValue::Boolean(v),
            Self::DateEpochMillis(v) => MappedValue::DateEpochMillis(v),
            Self::Sparse(entries) => MappedValue::Sparse(
                entries
                    .into_iter()
                    .map(|(k, w)| (Cow::Owned(k.into_owned()), w))
                    .collect(),
            ),
        }
    }
}

/// Flattened canonical `(field_name, value)` pair emitted by [`MappingEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct MappedFieldValue<'a> {
    /// Canonical dotted field path (e.g., `"title"`, `"title.keyword"`, `"user.age"`).
    pub field_name: String,
    /// Validated/coerced scalar value for this field.
    pub value: MappedValue<'a>,
}

impl MappedFieldValue<'_> {
    /// Resolves `self.field_name` in `registry` and returns the borrowed `DwptDocument` tuple.
    #[inline]
    pub fn to_dwpt_tuple(
        &self,
        registry: &mut FieldIdRegistry,
    ) -> (FieldId, &str, DwptFieldValue<'_>) {
        let field_id = registry.get_or_assign(&self.field_name);
        (
            field_id,
            self.field_name.as_str(),
            self.value.as_dwpt_value(),
        )
    }

    /// Converts any borrowed slices into owned `'static` values.
    #[must_use]
    pub fn into_owned(self) -> MappedFieldValue<'static> {
        MappedFieldValue {
            field_name: self.field_name,
            value: self.value.into_owned(),
        }
    }
}

/// Output of [`MappingEngine::prepare_document`]: flattened DWPT-ready field values plus any
/// newly discovered dynamic field mappings (or monotonic `multi_valued` upgrades) to commit via
/// [`PutMappingDelta`].
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedDocument<'a> {
    /// Validated, coerced, and flattened leaf/multi-field values ready for DWPT indexing.
    pub fields: Vec<MappedFieldValue<'a>>,
    /// Atomic per-document mapping delta to commit, or `None` when the schema already covers all
    /// observed fields and `multi_valued` flags.
    pub discovered_delta: Option<DocMappingGroup>,
}

impl PreparedDocument<'_> {
    /// Converts all prepared fields into borrowed `(FieldId, &str, DwptFieldValue<'_>)` tuples
    /// suitable for [`crate::dwpt::DwptDocument::fields`].
    #[must_use]
    pub fn to_dwpt_fields(
        &self,
        registry: &mut FieldIdRegistry,
    ) -> Vec<(FieldId, &str, DwptFieldValue<'_>)> {
        self.fields
            .iter()
            .map(|field| field.to_dwpt_tuple(registry))
            .collect()
    }

    /// Converts any borrowed slices into owned `'static` values.
    #[must_use]
    pub fn into_owned(self) -> PreparedDocument<'static> {
        PreparedDocument {
            fields: self
                .fields
                .into_iter()
                .map(MappedFieldValue::into_owned)
                .collect(),
            discovered_delta: self.discovered_delta,
        }
    }
}

/// Highest field id a stored segment may bring into a registry.
const MAX_STORED_FIELD_ID: u32 = 1 << 20;

/// Deterministic bidirectional registry assigning stable [`FieldId`]s to canonical dotted field
/// paths (e.g., `"title"`, `"title.keyword"`, `"user.age"`).
#[derive(Debug, Default, Clone)]
pub struct FieldIdRegistry {
    by_name: CoarseMap<String, FieldId>,
    by_id: Vec<String>,
}

impl FieldIdRegistry {
    /// Creates an empty [`FieldIdRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a registry pre-populated in deterministic alphabetical order from `mapping`.
    #[must_use]
    pub fn from_mapping(mapping: &IndexMapping) -> Self {
        let mut reg = Self::new();
        reg.sync_from_mapping(mapping);
        reg
    }

    /// Builds a registry that keeps the ids that stored segments already use, then adds the
    /// fields of `mapping` that have none. Ids are handed out in the order fields are first
    /// written, which differs from copy to copy and from the alphabetical order of a mapping,
    /// so the ids of the segments on disk are the only ones that can be trusted. An entry that
    /// clashes with an earlier one (same id or same name) is left out.
    #[must_use]
    pub fn seeded(stored: &[(u32, String)], mapping: &IndexMapping) -> Self {
        let mut reg = Self::new();
        let mut taken: BTreeMap<u32, &str> = BTreeMap::new();
        let mut names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for (id, name) in stored {
            if *id < MAX_STORED_FIELD_ID
                && !taken.contains_key(id)
                && !names.contains(name.as_str())
            {
                taken.insert(*id, name);
                names.insert(name);
            }
        }
        let width = taken.keys().next_back().map_or(0, |max| *max as usize + 1);
        reg.by_id = vec![String::new(); width];
        for (id, name) in taken {
            reg.by_id[id as usize] = name.to_owned();
            reg.by_name.insert(name.to_owned(), FieldId::new(id));
        }
        reg.sync_from_mapping(mapping);
        reg
    }

    /// Registers every leaf and multi-field path present in `mapping` in deterministic
    /// alphabetical order, preserving IDs already assigned.
    pub fn sync_from_mapping(&mut self, mapping: &IndexMapping) {
        let mut stack: Vec<(String, &FieldMapping)> = Vec::new();
        for (name, field) in mapping.fields.iter().rev() {
            stack.push((name.clone(), field));
        }
        while let Some((path, field)) = stack.pop() {
            if field.field_type != FieldType::Object {
                let _ = self.get_or_assign(&path);
                if field.field_type == FieldType::Completion {
                    let _ = self.get_or_assign(&format!(
                        "{path}{}",
                        crate::mapping::INDEX_COMPLETION_SUFFIX
                    ));
                }
                if field.field_type == FieldType::SearchAsYouType && field.indexed {
                    let max = crate::mapping::schema::field_max_shingle_size(field).clamp(2, 4);
                    for size in 2..=max {
                        let _ = self.get_or_assign(&format!("{path}._{size}gram"));
                    }
                    let _ = self
                        .get_or_assign(&format!("{path}{}", crate::mapping::INDEX_PREFIX_SUFFIX));
                }
                if field.field_type == FieldType::Text && field.indexed {
                    let params = crate::mapping::field_params(field);
                    if params.index_phrases {
                        let _ = self.get_or_assign(&format!(
                            "{path}{}",
                            crate::mapping::FAST_PHRASE_SUFFIX
                        ));
                    }
                    if params.index_prefixes.is_some() {
                        let _ = self.get_or_assign(&format!(
                            "{path}{}",
                            crate::mapping::INDEX_PREFIX_SUFFIX
                        ));
                    }
                }
            }
            for (sub_name, sub_field) in field.sub_fields.iter().rev() {
                stack.push((join_path(&path, sub_name), sub_field));
            }
        }
    }

    /// Returns the existing [`FieldId`] for `field_name` or assigns the next sequential ID.
    pub fn get_or_assign(&mut self, field_name: &str) -> FieldId {
        if let Some(&id) = self.by_name.get(field_name) {
            return id;
        }
        let id = FieldId::new(
            u32::try_from(self.by_id.len()).expect("FieldIdRegistry exceeded u32::MAX fields"),
        );
        self.by_id.push(field_name.to_owned());
        self.by_name.insert(field_name.to_owned(), id);
        id
    }

    /// Looks up the [`FieldId`] assigned to `field_name`, if registered.
    #[must_use]
    pub fn get(&self, field_name: &str) -> Option<FieldId> {
        self.by_name.get(field_name).copied()
    }

    /// Looks up the canonical dotted field name for `field_id`, if registered.
    #[must_use]
    pub fn name_of(&self, field_id: FieldId) -> Option<&str> {
        self.by_id
            .get(field_id.as_u32() as usize)
            .map(String::as_str)
    }

    /// Returns the number of registered field paths.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Returns `true` if no field paths are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }
}

/// Lifetime-free reusable scratch buffers for zero-DOM streaming `sonic-rs` SAX parsing.
#[derive(Debug, Default)]
pub struct MappingScratch {
    nodes: Vec<SaxNode>,
    obj_entries: Vec<ObjEntry>,
    arr_items: Vec<ArrItem>,
    escaped_buf: String,
    str_scratch: Vec<u8>,
    hash_tables: Vec<CoarseMap<u64, u32>>,
    parse_stack: Vec<OpenContainer>,
    has_duplicate_keys: bool,
}

impl MappingScratch {
    /// Creates an empty reusable [`MappingScratch`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the most recently parsed document overwrote any duplicate object key.
    #[inline]
    #[must_use]
    pub const fn has_duplicate_keys(&self) -> bool {
        self.has_duplicate_keys
    }

    fn reset(&mut self) {
        self.nodes.clear();
        self.obj_entries.clear();
        self.arr_items.clear();
        self.escaped_buf.clear();
        self.str_scratch.clear();
        self.has_duplicate_keys = false;
        for table in &mut self.hash_tables {
            if !table.is_empty() {
                table.clear();
            }
        }
        self.parse_stack.clear();
    }

    fn resolve_str<'a>(&'a self, span: StrSpan, raw: &'a str) -> &'a str {
        match span {
            StrSpan::Input(s) => &raw[s.start as usize..(s.start + s.len) as usize],
            StrSpan::Escaped(s) => &self.escaped_buf[s.start as usize..(s.start + s.len) as usize],
        }
    }

    fn resolve_str_cow<'a>(&self, span: StrSpan, raw: &'a str) -> Cow<'a, str> {
        match span {
            StrSpan::Input(s) => Cow::Borrowed(&raw[s.start as usize..(s.start + s.len) as usize]),
            StrSpan::Escaped(s) => Cow::Owned(
                self.escaped_buf[s.start as usize..(s.start + s.len) as usize].to_owned(),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ByteSpan {
    start: u32,
    len: u32,
}

#[derive(Debug, Clone, Copy)]
enum StrSpan {
    Input(ByteSpan),
    Escaped(ByteSpan),
}

#[derive(Debug, Clone, Copy)]
enum SaxNode {
    Null,
    Bool(bool),
    Number(ByteSpan),
    Str(StrSpan),
    Array { head: u32 },
    Object { head: u32 },
}

#[derive(Debug, Clone, Copy)]
struct ObjEntry {
    key: StrSpan,
    value: u32,
    next: u32,
    next_hash: u32,
}

#[derive(Debug, Clone, Copy)]
struct ArrItem {
    value: u32,
    next: u32,
}

#[derive(Debug)]
enum OpenContainer {
    Object {
        depth: usize,
        head: u32,
        tail: u32,
        count: u32,
        pending_key: StrSpan,
    },
    Array {
        head: u32,
        tail: u32,
        len: u32,
    },
}

enum ParseStep {
    StartObject,
    StartArray,
    ParseValue(Option<u8>),
    CompleteValue(u32),
}

/// Stateless Dynamic Mapping engine (`text` + `.keyword`, `long`, `float`, `boolean`,
/// ISO-8601 `date`, `object`).
///
/// Floating-point JSON literals dynamically infer **`FieldType::Float`** (matching OpenSearch
/// 3.10.1 default dynamic mapping behavior).
#[derive(Debug, Clone, Copy)]
pub struct MappingEngine {
    /// Strict validation is enabled for live client writes and disabled for lenient internal
    /// re-parsing paths (WAL replay, peer recovery, replica apply, `_split`/`_shrink`/`_clone`
    /// resize copies, and term vectors) so already-acknowledged records always stay readable.
    strict_validation: bool,
}

impl Default for MappingEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MappingEngine {
    /// Creates a new [`MappingEngine`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strict_validation: true,
        }
    }

    /// Enables or disables strict index-time validation.
    ///
    /// Live primary writes keep this enabled. Lenient internal re-parsing paths — replicated
    /// writes, WAL replay, peer recovery, `_split`/`_shrink`/`_clone` resize copies, and term
    /// vectors — disable it so records accepted by a primary or written by an older release
    /// always open and copy cleanly (covering unmapped percolator fields, `constant_keyword`
    /// nulls, refused scalar shapes, `geo_point`/`xy_point` parsing, and `copy_to` target checks).
    #[must_use]
    pub const fn with_strict_validation(mut self, strict: bool) -> Self {
        self.strict_validation = strict;
        self
    }

    /// Streams, validates, coerces, and flattens `raw_json` against `mapping` using a fresh
    /// [`MappingScratch`] buffer and default [`IndexSettings`].
    pub fn prepare_document<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        doc_group_id: u32,
        raw_json: &'a [u8],
    ) -> QuorixResult<PreparedDocument<'a>> {
        let mut scratch = MappingScratch::new();
        self.prepare_document_with_scratch(
            index_name,
            mapping,
            doc_group_id,
            raw_json,
            &mut scratch,
        )
    }

    /// Streams, validates, coerces, and flattens `raw_json` against `mapping` and explicit
    /// `settings` (`depth.limit`, `total_fields.limit`, `ignore_malformed`, `coerce`).
    pub fn prepare_document_with_settings<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_json: &'a [u8],
    ) -> QuorixResult<PreparedDocument<'a>> {
        let mut scratch = MappingScratch::new();
        self.prepare_document_with_scratch_and_settings(
            index_name,
            mapping,
            settings,
            doc_group_id,
            raw_json,
            &mut scratch,
        )
    }

    /// Streams, validates, coerces, and flattens `raw_json` against `mapping` reusing `scratch`
    /// across documents (zero steady-state parser heap allocation) and default [`IndexSettings`].
    pub fn prepare_document_with_scratch<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        doc_group_id: u32,
        raw_json: &'a [u8],
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        // Legacy no-settings entrypoints preserve MAX_JSON_DEPTH (128) for backward compatibility;
        // callers with explicit IndexSettings enforce `settings.mapping_depth_limit` (default 20).
        let defaults = IndexSettings {
            mapping_depth_limit: MAX_JSON_DEPTH,
            ..IndexSettings::default()
        };
        self.prepare_document_with_scratch_and_settings(
            index_name,
            mapping,
            &defaults,
            doc_group_id,
            raw_json,
            scratch,
        )
    }

    /// Streams, validates, coerces, and flattens `raw_json` against `mapping` and explicit
    /// `settings`, reusing `scratch` across documents.
    pub fn prepare_document_with_scratch_and_settings<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_json: &'a [u8],
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        let raw_str = std::str::from_utf8(raw_json).map_err(|err| {
            parsing_error(raw_json, err.valid_up_to(), format!("invalid UTF-8: {err}"))
        })?;
        self.prepare_document_utf8_with_scratch_and_settings(
            index_name,
            mapping,
            settings,
            doc_group_id,
            raw_str,
            scratch,
        )
    }

    /// Like [`Self::prepare_document_with_scratch_and_settings`] for an already-validated UTF-8
    /// document string, avoiding a redundant UTF-8 scan.
    pub fn prepare_document_utf8_with_scratch_and_settings<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_str: &'a str,
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        let raw_json = raw_str.as_bytes();
        if raw_json.len() > u32::MAX as usize {
            return Err(parsing_error(
                raw_json,
                u32::MAX as usize,
                "JSON document exceeds maximum supported size (u32::MAX bytes)",
            ));
        }

        let root_node = parse_root_object_sax(raw_json, raw_str, scratch)?;
        self.prepare_document_from_root(
            index_name,
            mapping,
            settings,
            doc_group_id,
            raw_str,
            root_node,
            scratch,
        )
    }

    /// Streams, validates a mandatory data stream timestamp field, coerces, and flattens
    /// `raw_json` in a single SAX pass while reusing `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_document_for_data_stream<'a>(
        &self,
        index_name: &str,
        data_stream_name: &str,
        timestamp_field: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_json: &'a [u8],
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        let raw_str = std::str::from_utf8(raw_json).map_err(|err| {
            parsing_error(raw_json, err.valid_up_to(), format!("invalid UTF-8: {err}"))
        })?;
        self.prepare_document_utf8_for_data_stream(
            index_name,
            data_stream_name,
            timestamp_field,
            mapping,
            settings,
            doc_group_id,
            raw_str,
            scratch,
        )
    }

    /// Like [`Self::prepare_document_for_data_stream`] for an already-validated UTF-8 document
    /// string, avoiding a redundant UTF-8 scan.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_document_utf8_for_data_stream<'a>(
        &self,
        index_name: &str,
        data_stream_name: &str,
        timestamp_field: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_str: &'a str,
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        let raw_json = raw_str.as_bytes();
        if raw_json.len() > u32::MAX as usize {
            return Err(parsing_error(
                raw_json,
                u32::MAX as usize,
                "JSON document exceeds maximum supported size (u32::MAX bytes)",
            ));
        }

        let root_node = parse_root_object_sax(raw_json, raw_str, scratch)?;
        validate_timestamp_in_root(
            scratch,
            root_node,
            raw_str,
            timestamp_field,
            data_stream_name,
        )?;
        self.prepare_document_from_root(
            index_name,
            mapping,
            settings,
            doc_group_id,
            raw_str,
            root_node,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_document_from_root<'a>(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        settings: &IndexSettings,
        doc_group_id: u32,
        raw_str: &'a str,
        root_node: u32,
        scratch: &mut MappingScratch,
    ) -> QuorixResult<PreparedDocument<'a>> {
        let mut ctx = EvalContext {
            index_name,
            mapping,
            settings,
            strict_validation: self.strict_validation,
            raw_str,
            scratch,
            staged: BTreeMap::new(),
            emitted: Vec::new(),
            leaf_counts: hashbrown::HashTable::new(),
            hash_builder: hashbrown::DefaultHashBuilder::default(),
            multi_valued_paths: Vec::new(),
            path_buf: String::new(),
            pending_buf: Vec::new(),
            ignored_fields: Vec::new(),
            current_field_count: mapping.total_field_count(),
            completions: Vec::new(),
        };

        ctx.eval_object_iterative(root_node)?;
        ctx.finalize_completions()?;
        ctx.finalize_multi_valued();

        let discovered_delta = if ctx.staged.is_empty() {
            None
        } else {
            Some(DocMappingGroup::new(
                doc_group_id,
                ctx.staged.into_values().collect(),
            ))
        };

        Ok(PreparedDocument {
            fields: ctx.emitted,
            discovered_delta,
        })
    }
}

/// Validates that `timestamp_field` (dotted path) exists as a single-valued date string or
/// integer epoch timestamp inside the deduplicated SAX tree rooted at `root_node`.
fn validate_timestamp_in_root(
    scratch: &MappingScratch,
    root_node: u32,
    raw_str: &str,
    timestamp_field: &str,
    data_stream: &str,
) -> QuorixResult<()> {
    let mut current = Some(root_node);
    for seg in timestamp_field.split('.') {
        current = match current.and_then(|idx| scratch.nodes.get(idx as usize)) {
            Some(SaxNode::Object { head }) => {
                let mut cursor = *head;
                let mut found = None;
                while cursor != NONE_IDX {
                    let entry = scratch.obj_entries[cursor as usize];
                    if scratch.resolve_str(entry.key, raw_str) == seg {
                        found = Some(entry.value);
                        break;
                    }
                    cursor = entry.next;
                }
                found
            }
            _ => None,
        };
    }
    let valid = match current.and_then(|idx| scratch.nodes.get(idx as usize)) {
        Some(SaxNode::Str(span)) => {
            crate::data_streams::is_valid_timestamp_str(scratch.resolve_str(*span, raw_str))
        }
        Some(SaxNode::Number(span)) => {
            let raw_num = &raw_str[span.start as usize..(span.start + span.len) as usize];
            raw_num
                .parse::<i64>()
                .ok()
                .is_some_and(crate::data_streams::is_valid_timestamp_i64)
        }
        _ => false,
    };
    if !valid {
        return Err(QuorixError::MapperParsing {
            reason: "failed to parse".to_owned(),
            index: Some(data_stream.to_owned()),
            caused_by: Some(Box::new(CausedBy::new(
                "illegal_argument_exception",
                format!(
                    "documents must contain a single-valued timestamp field '{timestamp_field}' of date type"
                ),
            ))),
        });
    }
    Ok(())
}

/// Commits one or more [`DocMappingGroup`]s atomically per group via `MetadataStore::apply_delta`
/// (`ClusterStateDelta::PutMappingDelta`).
pub async fn commit_dynamic_mapping<M: MetadataStore + ?Sized>(
    store: &M,
    index_uuid: IndexUuid,
    groups: Vec<DocMappingGroup>,
) -> QuorixResult<ApplyOutcome> {
    let delta = PutMappingDelta::new(index_uuid, groups);
    store
        .apply_delta(ClusterStateDelta::PutMappingDelta(delta))
        .await
}

/// Per-document outcome returned by [`prepare_and_commit_bulk_batch`].
#[derive(Debug)]
pub enum BulkDocOutcome<'a> {
    /// Document passed dynamic mapping validation and its group (if any) was committed.
    Ready(PreparedDocument<'a>),
    /// Document failed dynamic mapping validation or its `DocMappingGroup` was atomically
    /// rejected during `PutMappingDelta` partial-apply.
    Rejected(QuorixError),
}

/// Result of preparing a batch of raw `_bulk` JSON documents and committing ONE canonical
/// `PutMappingDelta` across the entire batch.
#[derive(Debug)]
pub struct BulkMappingBatchResult<'a> {
    /// Per-document outcomes aligned 1:1 with the input `raw_docs` slice.
    pub docs: Vec<BulkDocOutcome<'a>>,
    /// Outcome returned by `MetadataStore::apply_delta`, or `None` when no document introduced
    /// new fields or `multi_valued` upgrades.
    pub commit_outcome: Option<ApplyOutcome>,
    /// Committed [`IndexMapping`] snapshot after the batch delta completed.
    pub updated_mapping: IndexMapping,
}

/// Prepares a `_bulk` batch of raw JSON documents against a single snapshot of `ClusterState`,
/// commits ONE canonical `PutMappingDelta` covering all discovered groups, and maps any atomic
/// per-group rejections back to the corresponding document slot.
pub async fn prepare_and_commit_bulk_batch<'a, M: MetadataStore + ?Sized>(
    engine: &MappingEngine,
    store: &M,
    index_uuid: IndexUuid,
    raw_docs: &[&'a [u8]],
) -> QuorixResult<BulkMappingBatchResult<'a>> {
    let state = store.current_state();
    let Some(index_meta) = state.index_by_uuid(&index_uuid) else {
        return Err(QuorixError::IndexNotFound {
            index: index_uuid.to_string(),
            index_uuid: Some(index_uuid.to_string()),
        });
    };
    let index_name = index_meta.name.clone();
    let baseline_mapping = index_meta.mapping.clone();
    let baseline_settings = index_meta.settings.clone();
    drop(state);

    let mut scratch = MappingScratch::new();
    let mut docs: Vec<BulkDocOutcome<'a>> = Vec::with_capacity(raw_docs.len());
    let mut groups: Vec<DocMappingGroup> = Vec::new();

    for (idx, &raw_doc) in raw_docs.iter().enumerate() {
        let doc_group_id = u32::try_from(idx).map_err(|_| QuorixError::IllegalArgument {
            reason: "bulk batch size exceeded u32::MAX documents".to_owned(),
        })?;
        match engine.prepare_document_with_scratch_and_settings(
            &index_name,
            &baseline_mapping,
            &baseline_settings,
            doc_group_id,
            raw_doc,
            &mut scratch,
        ) {
            Ok(prepared) => {
                if let Some(group) = &prepared.discovered_delta {
                    groups.push(group.clone());
                }
                docs.push(BulkDocOutcome::Ready(prepared));
            }
            Err(err) => {
                docs.push(BulkDocOutcome::Rejected(err));
            }
        }
    }

    let commit_outcome = if groups.is_empty() {
        None
    } else {
        let outcome = commit_dynamic_mapping(store, index_uuid, groups).await?;
        for rej in &outcome.rejected_groups {
            let slot = rej.doc_group_id as usize;
            if slot < docs.len() {
                docs[slot] = BulkDocOutcome::Rejected(QuorixError::MapperParsing {
                    reason: rej.reason.to_string(),
                    index: Some(index_name.clone()),
                    caused_by: None,
                });
            }
        }
        Some(outcome)
    };

    let updated_mapping = store
        .current_state()
        .index_by_uuid(&index_uuid)
        .map_or(baseline_mapping, |meta| meta.mapping.clone());

    Ok(BulkMappingBatchResult {
        docs,
        commit_outcome,
        updated_mapping,
    })
}

struct EvalContext<'m, 'r, 's> {
    index_name: &'m str,
    mapping: &'m IndexMapping,
    settings: &'m IndexSettings,
    strict_validation: bool,
    raw_str: &'r str,
    scratch: &'s MappingScratch,
    staged: BTreeMap<String, FieldMapping>,
    emitted: Vec<MappedFieldValue<'r>>,
    /// `(index into emitted of the first value of a path, number of values)` keyed by the path.
    leaf_counts: hashbrown::HashTable<(u32, u32)>,
    hash_builder: hashbrown::DefaultHashBuilder,
    multi_valued_paths: Vec<String>,
    /// Reused buffer for the full dotted path of the value being evaluated.
    path_buf: String,
    /// Reused work list of array/value nodes of `apply_value_at_leaf`.
    pending_buf: Vec<u32>,
    ignored_fields: Vec<String>,
    current_field_count: usize,
    /// Completion inputs of this document, indexed once the whole document has been read.
    completions: Vec<PendingCompletionField>,
}

/// Completion inputs collected for one completion field of the current document.
struct PendingCompletionField {
    path: String,
    defs: Vec<CompletionContextDef>,
    max_len: usize,
    /// `(input, weight, contexts given inline)`.
    entries: Vec<PendingCompletionInput>,
}

type PendingCompletionInput = (String, u32, Vec<(String, String)>);

struct EvalFrame {
    parent_path: Rc<str>,
    effective_dynamic: DynamicMappingMode,
    entry_idx: u32,
    depth: usize,
    /// Byte length of the enclosing `disable_objects` scope in `parent_path` (`0` for root).
    flat_scope_len: Option<usize>,
}

/// Name used for a parent path in error texts: the document root is `_doc`.
#[inline]
fn ctx_of(path: &str) -> &str {
    if path.is_empty() { "_doc" } else { path }
}

impl<'m, 'r> EvalContext<'m, 'r, '_> {
    fn eval_object_iterative(&mut self, root_node_idx: u32) -> QuorixResult<()> {
        let SaxNode::Object { head, .. } = self.scratch.nodes[root_node_idx as usize] else {
            unreachable!("root node is always an object");
        };

        let mut stack = vec![EvalFrame {
            parent_path: Rc::from(""),
            effective_dynamic: self.mapping.dynamic,
            entry_idx: head,
            depth: 1,
            flat_scope_len: self.mapping.disable_objects.then_some(0),
        }];

        while let Some(frame) = stack.last_mut() {
            if frame.entry_idx == NONE_IDX {
                stack.pop();
                continue;
            }
            let entry = self.scratch.obj_entries[frame.entry_idx as usize];
            frame.entry_idx = entry.next;

            let raw_key = self.scratch.resolve_str(entry.key, self.raw_str);
            let parent_path = Rc::clone(&frame.parent_path);
            let parent_ctx = ctx_of(&parent_path);
            let parent_dynamic = frame.effective_dynamic;
            let parent_depth = frame.depth;
            let flat_scope_len = frame.flat_scope_len;

            if raw_key.is_empty() {
                return Err(mapper_err(
                    self.index_name,
                    format!("empty field name within [{parent_ctx}]"),
                ));
            }

            let legacy_exact = flat_scope_len.is_none()
                && raw_key.ends_with('.')
                && self
                    .lookup_field(&join_path(&parent_path, raw_key))
                    .is_some();
            if flat_scope_len.is_none() && raw_key.contains('.') && !legacy_exact {
                // Match Java `String.split("\\.")`, which drops trailing empty segments.
                let trimmed = raw_key.trim_end_matches('.');
                if trimmed.is_empty() {
                    return Err(QuorixError::MapperParsing {
                        reason: "failed to parse".to_owned(),
                        index: Some(self.index_name.to_owned()),
                        caused_by: Some(Box::new(CausedBy::new(
                            "illegal_argument_exception",
                            "field name cannot contain only the character [.]",
                        ))),
                    });
                }
                let segments: Vec<&str> = trimmed.split('.').collect();
                if segments.iter().any(|s| s.is_empty()) {
                    return Err(QuorixError::MapperParsing {
                        reason: "failed to parse".to_owned(),
                        index: Some(self.index_name.to_owned()),
                        caused_by: Some(Box::new(CausedBy::new(
                            "illegal_argument_exception",
                            format!(
                                "object field starting or ending with a [.] makes object resolution ambiguous: [{raw_key}]"
                            ),
                        ))),
                    });
                }
                self.eval_path_value(
                    &parent_path,
                    parent_dynamic,
                    parent_depth,
                    flat_scope_len,
                    &segments,
                    entry.value,
                    &mut stack,
                )?;
            } else {
                self.eval_path_value(
                    &parent_path,
                    parent_dynamic,
                    parent_depth,
                    flat_scope_len,
                    &[raw_key],
                    entry.value,
                    &mut stack,
                )?;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_path_value(
        &mut self,
        base_path: &str,
        base_dynamic: DynamicMappingMode,
        base_depth: usize,
        flat_scope_len: Option<usize>,
        segments: &[&str],
        value_node_idx: u32,
        stack: &mut Vec<EvalFrame>,
    ) -> QuorixResult<()> {
        let mut cur_path: Cow<'_, str> = Cow::Borrowed(base_path);
        let mut cur_dynamic = base_dynamic;
        let mut cur_depth = base_depth;

        // Walk intermediate segments for dotted field keys (e.g., `"user.address.city"`).
        for &seg in &segments[..segments.len() - 1] {
            self.check_depth_limit(cur_depth)?;
            let next_path = join_path(&cur_path, seg);
            if let Some(existing) = self.lookup_field(&next_path) {
                if !matches!(existing.field_type, FieldType::Object | FieldType::Nested) {
                    return Err(mapper_err(
                        self.index_name,
                        format!(
                            "object mapping for [{next_path}] tried to parse field [{seg}] as object, but found a concrete [{}] mapping",
                            existing.field_type
                        ),
                    ));
                }
                if existing.enabled == Some(false) {
                    return Ok(());
                }
                cur_dynamic = existing.dynamic.unwrap_or(cur_dynamic);
            } else {
                // Skip null or empty-array leaves without creating intermediate objects or failing strict.
                if is_null_or_empty_array(value_node_idx, self.scratch) {
                    return Ok(());
                }
                let mode = cur_dynamic;
                let allowed = mode.allows_templates()
                    && self
                        .match_dynamic_template(seg, &next_path, "object", FieldType::Object)
                        .is_some();
                match mode.resolved(allowed) {
                    DynamicMappingMode::False | DynamicMappingMode::FalseAllowTemplates => {
                        return Ok(());
                    }
                    DynamicMappingMode::Strict | DynamicMappingMode::StrictAllowTemplates => {
                        return Err(strict_err(self.index_name, mode, seg, ctx_of(&cur_path)));
                    }
                    DynamicMappingMode::True => {
                        self.stage_object_path(&next_path)?;
                    }
                }
            }
            cur_path = Cow::Owned(next_path);
            cur_depth = cur_depth.saturating_add(1);
        }

        self.check_depth_limit(cur_depth)?;
        let raw_leaf = segments[segments.len() - 1];
        let mut full_path = std::mem::take(&mut self.path_buf);
        full_path.clear();
        if !cur_path.is_empty() {
            full_path.push_str(&cur_path);
            full_path.push('.');
        }
        full_path.push_str(raw_leaf);
        let leaf_key = match flat_scope_len {
            Some(0) => full_path.as_str(),
            Some(scope_len) => full_path.get(scope_len + 1..).unwrap_or(raw_leaf),
            None => raw_leaf,
        };
        let parent_ctx = match flat_scope_len {
            Some(0) => "_doc",
            Some(scope_len) => full_path.get(..scope_len).unwrap_or(ctx_of(&cur_path)),
            None => ctx_of(&cur_path),
        };
        let result = self.apply_value_at_leaf(
            parent_ctx,
            cur_dynamic,
            cur_depth,
            flat_scope_len,
            leaf_key,
            &full_path,
            value_node_idx,
            stack,
        );
        self.path_buf = full_path;
        result
    }

    #[inline]
    fn check_depth_limit(&self, depth: usize) -> QuorixResult<()> {
        if depth > self.settings.mapping_depth_limit {
            return Err(mapper_err(
                self.index_name,
                format!(
                    "Limit of mapping depth [{}] has been exceeded while parsing document",
                    self.settings.mapping_depth_limit
                ),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_value_at_leaf(
        &mut self,
        parent_ctx: &str,
        parent_dynamic: DynamicMappingMode,
        cur_depth: usize,
        flat_scope_len: Option<usize>,
        leaf_key: &str,
        full_path: &str,
        value_node_idx: u32,
        stack: &mut Vec<EvalFrame>,
    ) -> QuorixResult<()> {
        // Flatten arrays iteratively so nested arrays (`[[1, 2], [3]]`) work in O(1) Rust stack.
        let mut pending = std::mem::take(&mut self.pending_buf);
        pending.clear();
        pending.push(value_node_idx);
        let result = self.apply_pending_nodes(
            &mut pending,
            parent_ctx,
            parent_dynamic,
            cur_depth,
            flat_scope_len,
            leaf_key,
            full_path,
            stack,
        );
        self.pending_buf = pending;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_pending_nodes(
        &mut self,
        pending: &mut Vec<u32>,
        parent_ctx: &str,
        parent_dynamic: DynamicMappingMode,
        cur_depth: usize,
        flat_scope_len: Option<usize>,
        leaf_key: &str,
        full_path: &str,
        stack: &mut Vec<EvalFrame>,
    ) -> QuorixResult<()> {
        let mut deferred_frames = Vec::new();
        while let Some(node_idx) = pending.pop() {
            let node = self.scratch.nodes[node_idx as usize];
            let found = self.lookup_field_cow(full_path);
            if let Some(existing) = found.as_deref() {
                if existing.field_type == FieldType::GeoPoint && !matches!(node, SaxNode::Null) {
                    self.emit_geo_point_node(full_path, existing, node_idx)?;
                    continue;
                }
                if matches!(
                    existing.field_type,
                    FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
                ) {
                    self.emit_shape_node(full_path, existing, node_idx)?;
                    continue;
                }
                if existing.field_type == FieldType::KnnVector
                    && matches!(node, SaxNode::Array { .. })
                {
                    self.validate_knn_vector_node(full_path, existing, node_idx)?;
                    if existing.indexed || existing.doc_values {
                        self.record_emitted(full_path, MappedValue::Keyword(Cow::Borrowed("[]")));
                    }
                    continue;
                }
            }
            if let Some(existing) = found.as_deref() {
                match (existing.field_type, node) {
                    (
                        FieldType::RankFeatures,
                        SaxNode::Number(_) | SaxNode::Str(_) | SaxNode::Bool(_) | SaxNode::Null,
                    ) => {
                        let got = match node {
                            SaxNode::Number(_) => "VALUE_NUMBER",
                            SaxNode::Str(_) => "VALUE_STRING",
                            SaxNode::Null => "VALUE_NULL",
                            _ => "VALUE_BOOLEAN",
                        };
                        return Err(mapper_err(
                            self.index_name,
                            format!(
                                "[rank_features] fields must be json objects, expected a START_OBJECT but got: {got}"
                            ),
                        ));
                    }
                    (FieldType::RankFeature, SaxNode::Array { head, .. })
                        if head != NONE_IDX
                            && self.scratch.arr_items[head as usize].next != NONE_IDX =>
                    {
                        return Err(mapper_err(
                            self.index_name,
                            format!(
                                "[rank_feature] fields do not support indexing multiple values for the same field [{full_path}] in the same document"
                            ),
                        ));
                    }
                    _ => {}
                }
            }
            match node {
                SaxNode::Null => {
                    if let Some(existing) = found.as_deref() {
                        if let Some(nv) = existing.null_value.as_deref() {
                            self.emit_null_value(full_path, existing, nv);
                        } else if existing.field_type == FieldType::ConstantKeyword
                            && self.strict_validation
                        {
                            let err = mapper_err(self.index_name, String::new());
                            return Err(self.value_failed(full_path, existing, node, err));
                        }
                    }
                    continue;
                }
                SaxNode::Array { head, .. } => {
                    // Push array items in reverse order so processing preserves original order.
                    let first_pushed = pending.len();
                    let mut cursor = head;
                    while cursor != NONE_IDX {
                        let item = self.scratch.arr_items[cursor as usize];
                        pending.push(item.value);
                        cursor = item.next;
                    }
                    pending[first_pushed..].reverse();
                }
                SaxNode::Object { head, .. } => {
                    if let Some(existing) = found.as_deref() {
                        match existing.field_type {
                            FieldType::Object => {
                                if existing.enabled == Some(false) {
                                    continue;
                                }
                                let obj_dynamic = existing.dynamic.unwrap_or(parent_dynamic);
                                let next_depth = cur_depth.saturating_add(1);
                                let child_flat = if existing.disable_objects == Some(true) {
                                    Some(full_path.len())
                                } else {
                                    flat_scope_len
                                };
                                deferred_frames.push(EvalFrame {
                                    parent_path: Rc::from(full_path),
                                    effective_dynamic: obj_dynamic,
                                    entry_idx: head,
                                    depth: next_depth,
                                    flat_scope_len: child_flat,
                                });
                            }
                            FieldType::FlatObject => {
                                self.flatten_flat_object(full_path, existing, head)?;
                            }
                            FieldType::Nested => {
                                let obj_dynamic = existing.dynamic.unwrap_or(parent_dynamic);
                                let next_depth = cur_depth.saturating_add(1);
                                let child_flat = if existing.disable_objects == Some(true) {
                                    Some(full_path.len())
                                } else {
                                    flat_scope_len
                                };
                                deferred_frames.push(EvalFrame {
                                    parent_path: Rc::from(full_path),
                                    effective_dynamic: obj_dynamic,
                                    entry_idx: head,
                                    depth: next_depth,
                                    flat_scope_len: child_flat,
                                });
                            }
                            ft if is_range_field_type(ft) => {
                                self.emit_range_object(full_path, existing, head)?;
                            }
                            FieldType::GeoPoint => {
                                self.emit_geo_point_node(full_path, existing, node_idx)?;
                            }
                            FieldType::Completion => {
                                self.emit_completion_object(full_path, existing, head)?;
                            }
                            FieldType::RankFeatures | FieldType::SparseVector => {
                                self.validate_and_emit_sparse_object(full_path, existing, head)?;
                            }
                            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint => {
                                let mut json = String::new();
                                self.node_json(SaxNode::Object { head }, &mut json, 0);
                                self.emit_shape_text(full_path, existing, &json)?;
                            }
                            FieldType::Percolator => {
                                let map_unmapped_as_text = self
                                    .settings
                                    .extra
                                    .get("index.percolator.map_unmapped_fields_as_text")
                                    .or_else(|| {
                                        self.settings
                                            .extra
                                            .get("percolator.map_unmapped_fields_as_text")
                                    })
                                    .is_some_and(|v| v.eq_ignore_ascii_case("true"));
                                if self.strict_validation && !map_unmapped_as_text {
                                    let mut json = String::new();
                                    self.node_json(SaxNode::Object { head }, &mut json, 0);
                                    if let Some(name) =
                                        super::percolator_fields::first_unmapped_field(
                                            &json,
                                            |name| {
                                                self.mapping.get_field_path(name).is_some()
                                                    || super::codecs::is_flat_object_ancestor(
                                                        self.mapping,
                                                        name,
                                                    )
                                                    .is_some()
                                            },
                                        )
                                    {
                                        return Err(super::percolator_fields::unmapped_error(
                                            self.index_name,
                                            &name,
                                        ));
                                    }
                                }
                                if existing.indexed || existing.doc_values {
                                    self.record_emitted(
                                        full_path,
                                        MappedValue::Keyword(Cow::Borrowed("{}")),
                                    );
                                }
                            }
                            FieldType::Join => {
                                if existing.indexed || existing.doc_values {
                                    self.record_emitted(
                                        full_path,
                                        MappedValue::Keyword(Cow::Borrowed("{}")),
                                    );
                                }
                            }
                            other => {
                                let err = mapper_err(
                                    self.index_name,
                                    format!(
                                        "object mapping for [{full_path}] tried to parse field [{leaf_key}] as object, but found a concrete [{other}] value"
                                    ),
                                );
                                return Err(self.value_failed(full_path, existing, node, err));
                            }
                        }
                    } else if flat_scope_len.is_some() {
                        // Inside `disable_objects`, never stage an intermediate object;
                        // recurse so leaves are staged with their flat dotted name.
                        deferred_frames.push(EvalFrame {
                            parent_path: Rc::from(full_path),
                            effective_dynamic: parent_dynamic,
                            entry_idx: head,
                            depth: cur_depth.saturating_add(1),
                            flat_scope_len,
                        });
                    } else {
                        let allowed = parent_dynamic.allows_templates()
                            && self
                                .match_dynamic_template(
                                    leaf_key,
                                    full_path,
                                    "object",
                                    FieldType::Object,
                                )
                                .is_some();
                        match parent_dynamic.resolved(allowed) {
                            DynamicMappingMode::False | DynamicMappingMode::FalseAllowTemplates => {
                                continue;
                            }
                            DynamicMappingMode::Strict
                            | DynamicMappingMode::StrictAllowTemplates => {
                                return Err(strict_err(
                                    self.index_name,
                                    parent_dynamic,
                                    leaf_key,
                                    parent_ctx,
                                ));
                            }
                            DynamicMappingMode::True => {
                                if let Some(tpl_obj) = self.match_dynamic_template(
                                    leaf_key,
                                    full_path,
                                    "object",
                                    FieldType::Object,
                                ) {
                                    let enabled = tpl_obj.enabled;
                                    let obj_dynamic =
                                        tpl_obj.dynamic.unwrap_or(DynamicMappingMode::True);
                                    let ft = tpl_obj.field_type;
                                    if !matches!(
                                        ft,
                                        FieldType::Object
                                            | FieldType::Nested
                                            | FieldType::FlatObject
                                    ) {
                                        let err = mapper_err(
                                            self.index_name,
                                            format!(
                                                "object mapping for [{full_path}] tried to parse field [{leaf_key}] as object, but found a concrete [{ft}] value"
                                            ),
                                        );
                                        return Err(
                                            self.value_failed(full_path, &tpl_obj, node, err)
                                        );
                                    }
                                    self.stage_leaf_field(full_path, tpl_obj.clone())?;
                                    if ft == FieldType::FlatObject {
                                        self.flatten_flat_object(full_path, &tpl_obj, head)?;
                                    } else if enabled != Some(false) {
                                        deferred_frames.push(EvalFrame {
                                            parent_path: Rc::from(full_path),
                                            effective_dynamic: obj_dynamic,
                                            entry_idx: head,
                                            depth: cur_depth.saturating_add(1),
                                            flat_scope_len: None,
                                        });
                                    }
                                } else {
                                    self.stage_object_path(full_path)?;
                                    deferred_frames.push(EvalFrame {
                                        parent_path: Rc::from(full_path),
                                        effective_dynamic: DynamicMappingMode::True,
                                        entry_idx: head,
                                        depth: cur_depth.saturating_add(1),
                                        flat_scope_len: None,
                                    });
                                }
                            }
                        }
                    }
                }
                scalar => {
                    if let Some(existing) = found.as_deref() {
                        if existing.field_type == FieldType::Object {
                            if existing.enabled == Some(false) {
                                continue;
                            }
                            return Err(mapper_err(
                                self.index_name,
                                format!(
                                    "object mapping for [{full_path}] tried to parse field [{leaf_key}] as object, but found a concrete value"
                                ),
                            ));
                        }
                        self.emit_for_field(full_path, existing, scalar)?;
                    } else {
                        let allowed = parent_dynamic.allows_templates()
                            && self.scalar_matches_template(leaf_key, full_path, scalar);
                        match parent_dynamic.resolved(allowed) {
                            DynamicMappingMode::False | DynamicMappingMode::FalseAllowTemplates => {
                                continue;
                            }
                            DynamicMappingMode::Strict
                            | DynamicMappingMode::StrictAllowTemplates => {
                                return Err(strict_err(
                                    self.index_name,
                                    parent_dynamic,
                                    leaf_key,
                                    parent_ctx,
                                ));
                            }
                            DynamicMappingMode::True => {
                                let inferred =
                                    self.infer_dynamic_field(leaf_key, full_path, scalar)?;
                                self.stage_leaf_field(full_path, inferred.clone())?;
                                self.emit_for_field(full_path, &inferred, scalar)?;
                            }
                        }
                    }
                }
            }
        }
        for frame in deferred_frames.into_iter().rev() {
            stack.push(frame);
        }
        Ok(())
    }

    /// Whether a dynamic template matches the scalar `node` of an unmapped field.
    fn scalar_matches_template(&self, leaf_key: &str, full_path: &str, node: SaxNode) -> bool {
        self.scalar_dynamic_type(full_path, node)
            .ok()
            .and_then(|(name, default)| {
                self.match_dynamic_template(leaf_key, full_path, name, default)
            })
            .is_some()
    }

    /// The dynamic type name of a scalar and the field type it maps to without a template.
    fn scalar_dynamic_type(
        &self,
        full_path: &str,
        node: SaxNode,
    ) -> QuorixResult<(&'static str, FieldType)> {
        Ok(match node {
            SaxNode::Bool(_) => ("boolean", FieldType::Boolean),
            SaxNode::Number(span) => {
                let raw_num = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                if is_float_lexical(raw_num) {
                    let parsed = raw_num.parse::<f64>().ok().filter(|v| v.is_finite());
                    if parsed.is_none() {
                        return Err(mapper_err(
                            self.index_name,
                            format!(
                                "failed to parse field [{full_path}] of type [float]: invalid or non-finite number [{raw_num}]"
                            ),
                        ));
                    }
                    ("float", FieldType::Float)
                } else if raw_num.parse::<i64>().is_ok() {
                    ("long", FieldType::Long)
                } else if raw_num.parse::<f64>().is_ok_and(f64::is_finite) {
                    ("float", FieldType::Float)
                } else {
                    return Err(mapper_err(
                        self.index_name,
                        format!(
                            "failed to parse field [{full_path}] of type [float]: invalid number [{raw_num}]"
                        ),
                    ));
                }
            }
            SaxNode::Str(span) => {
                let s = self.scratch.resolve_str(span, self.raw_str);
                let is_date = if self.mapping.date_detection {
                    match self.mapping.dynamic_date_formats.as_deref() {
                        Some(formats) => parse_dynamic_date_with_formats(s, formats).is_some(),
                        None => is_default_dynamic_date(s).is_some(),
                    }
                } else {
                    false
                };
                if is_date {
                    ("date", FieldType::Date)
                } else if self.mapping.numeric_detection && is_strict_numeric_literal(s) {
                    if is_float_lexical(s) {
                        ("float", FieldType::Float)
                    } else if s.parse::<i64>().is_ok() {
                        ("long", FieldType::Long)
                    } else {
                        ("float", FieldType::Float)
                    }
                } else {
                    ("string", FieldType::Text)
                }
            }
            SaxNode::Null | SaxNode::Array { .. } | SaxNode::Object { .. } => {
                unreachable!("only scalar nodes reach infer_dynamic_field")
            }
        })
    }

    fn infer_dynamic_field(
        &self,
        leaf_key: &str,
        full_path: &str,
        node: SaxNode,
    ) -> QuorixResult<FieldMapping> {
        let (dynamic_type_name, default_type) = self.scalar_dynamic_type(full_path, node)?;

        if let Some(templated) =
            self.match_dynamic_template(leaf_key, full_path, dynamic_type_name, default_type)
        {
            return Ok(templated);
        }

        let field = match default_type {
            FieldType::Text => FieldMapping::new(leaf_key, FieldType::Text).with_sub_field(
                FieldMapping::new("keyword", FieldType::Keyword)
                    .with_ignore_above(DEFAULT_KEYWORD_IGNORE_ABOVE),
            ),
            other => FieldMapping::new(leaf_key, other),
        };
        Ok(field)
    }

    fn match_dynamic_template(
        &self,
        leaf_key: &str,
        full_path: &str,
        dynamic_type: &str,
        default_field_type: FieldType,
    ) -> Option<FieldMapping> {
        for tpl in &self.mapping.dynamic_templates {
            if !dynamic_template_matches(tpl, leaf_key, full_path, dynamic_type) {
                continue;
            }
            return Some(instantiate_template_mapping(
                tpl,
                leaf_key,
                dynamic_type,
                default_field_type,
            ));
        }
        None
    }

    fn emit_for_field(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        node: SaxNode,
    ) -> QuorixResult<()> {
        let mut visited = Vec::new();
        self.emit_for_field_inner(full_path, field, node, &mut visited)
    }

    fn emit_for_field_inner(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        node: SaxNode,
        visited: &mut Vec<String>,
    ) -> QuorixResult<()> {
        if field.field_type == FieldType::Completion {
            return match node {
                SaxNode::Str(_) => {
                    let input = self.scalar_as_cow(node).into_owned();
                    self.add_completion_input(full_path, field, input, 1, Vec::new(), true)
                }
                other => Err(completion_failed(
                    self.index_name,
                    "parsing_exception",
                    format!(
                        "failed to parse [{full_path}]: expected text or object, but got {}",
                        sax_token_name(other)
                    ),
                )),
            };
        }
        if field.field_type == FieldType::FlatObject {
            let err = mapper_err(self.index_name, String::new());
            return Err(self.value_failed(full_path, field, node, err));
        }
        if self.is_missing_number(field, node) {
            if let Some(null_value) = field.null_value.as_deref() {
                self.emit_null_value(full_path, field, null_value);
            }
            // The other fields below this one still read the empty string.
            for (name, sub_field) in &field.sub_fields {
                self.emit_for_field(&join_path(full_path, name), sub_field, node)?;
            }
            return Ok(());
        }
        let mut ignored = false;
        let coerced = self.coerce_scalar(full_path, field, node, &mut ignored)?;
        if ignored {
            self.record_ignored(full_path);
        }
        let Some(val) = coerced else {
            return Ok(());
        };

        // Emit primary field value when indexed (or doc_values enabled for non-text fields).
        let eff_type = super::semantic::semantic_raw_field_type(field);
        let emit_primary = match eff_type {
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
                field.indexed
            }
            FieldType::Keyword | FieldType::Wildcard | FieldType::FlatObject => {
                let negative_ignore_above = field
                    .meta
                    .as_ref()
                    .and_then(|m| m.get(super::schema::FIELD_META_IGNORE_ABOVE_NEG))
                    .is_some();
                let within_limit = if negative_ignore_above {
                    false
                } else {
                    match (&val, field.ignore_above) {
                        (MappedValue::Keyword(s), Some(limit)) => {
                            s.encode_utf16().count() <= limit as usize
                        }
                        _ => true,
                    }
                };
                within_limit && (field.indexed || field.doc_values)
            }
            FieldType::Binary => field.doc_values || field.stored,
            FieldType::Alias | FieldType::Derived => false,
            _ => field.indexed || field.doc_values,
        };

        let val_needed_later = !field.copy_to.is_empty()
            || !field.sub_fields.is_empty()
            || (eff_type == FieldType::SearchAsYouType && field.indexed);
        let val = if emit_primary {
            if val_needed_later {
                self.record_emitted(full_path, val.clone());
                val
            } else {
                self.record_emitted(full_path, val);
                return Ok(());
            }
        } else {
            val
        };

        // Propagate `copy_to` targets (cycle-safe; never alters `_source`).
        if !field.copy_to.is_empty() {
            let pushed = !visited.iter().any(|v| v == full_path);
            if pushed {
                visited.push(full_path.to_owned());
            }
            let res = self.emit_copy_to(&field.copy_to, node, visited);
            if pushed {
                visited.pop();
            }
            res?;
        }

        // Legacy (< 1.3.1) indices emit pre-tokenized keyword sub-fields here; newer indices
        // emit analyzer-aware text sub-fields in `DwptBuffer::index_text_field`.
        if field.field_type == FieldType::SearchAsYouType
            && field.indexed
            && quorix_analysis::parse_analysis_version(&self.settings.extra)
                < quorix_analysis::CURRENT_ANALYSIS_VERSION
            && let MappedValue::Text(s) = &val
        {
            let sayt = generate_search_as_you_type_tokens(
                s,
                crate::mapping::schema::field_max_shingle_size(field),
            );
            for (i, grams) in sayt.shingles.into_iter().enumerate() {
                let path = join_path(full_path, &format!("_{}gram", i + 2));
                for g in grams {
                    self.record_emitted(&path, MappedValue::Keyword(Cow::Owned(g)));
                }
            }
            let pp = join_path(full_path, "_index_prefix");
            for pref in sayt.index_prefixes {
                self.record_emitted(&pp, MappedValue::Keyword(Cow::Owned(pref)));
            }
        }

        // Emit multi-fields (e.g., `title.keyword` with `ignore_above: 256`).
        if !field.sub_fields.is_empty() {
            let as_str = match &val {
                MappedValue::Text(s) => Some(s.clone()),
                MappedValue::Keyword(s)
                    if crate::mapping::schema::field_normalizer(field).is_none() =>
                {
                    Some(s.clone())
                }
                _ => None,
            };
            for (mf_name, mf_def) in &field.sub_fields {
                let mf_path = join_path(full_path, mf_name);
                if mf_def.field_type == FieldType::Completion {
                    // The value of the parent is an input of the completion field.
                    if let SaxNode::Str(_) = node {
                        let input = self.scalar_as_cow(node).into_owned();
                        self.add_completion_input(&mf_path, mf_def, input, 1, Vec::new(), true)?;
                    }
                    continue;
                }
                if self.is_missing_number(mf_def, node) {
                    if let Some(null_value) = mf_def.null_value.as_deref() {
                        self.emit_null_value(&mf_path, mf_def, null_value);
                    }
                    continue;
                }
                let mut mf_ignored = false;
                let modern_sayt = mf_def.field_type == FieldType::SearchAsYouType
                    && quorix_analysis::parse_analysis_version(&self.settings.extra)
                        >= quorix_analysis::CURRENT_ANALYSIS_VERSION;
                let mf_val = if matches!(mf_def.field_type, FieldType::Text | FieldType::Keyword)
                    || modern_sayt
                {
                    if let Some(s) = as_str.clone() {
                        Some(
                            if matches!(mf_def.field_type, FieldType::Text) || modern_sayt {
                                MappedValue::Text(s)
                            } else {
                                MappedValue::Keyword(self.normalize_keyword(mf_def, s))
                            },
                        )
                    } else {
                        self.coerce_scalar(&mf_path, mf_def, node, &mut mf_ignored)?
                    }
                } else {
                    self.coerce_scalar(&mf_path, mf_def, node, &mut mf_ignored)?
                };
                if mf_ignored {
                    self.record_ignored(&mf_path);
                }
                let Some(mf_val) = mf_val else {
                    continue;
                };
                let emit_mf = match mf_def.field_type {
                    FieldType::Text => mf_def.indexed,
                    FieldType::Keyword => {
                        let within_limit = match (&mf_val, mf_def.ignore_above) {
                            (MappedValue::Keyword(s), Some(limit)) => {
                                s.encode_utf16().count() <= limit as usize
                            }
                            _ => true,
                        };
                        within_limit && (mf_def.indexed || mf_def.doc_values)
                    }
                    _ => mf_def.indexed || mf_def.doc_values,
                };
                if emit_mf {
                    self.record_emitted(&mf_path, mf_val.clone());
                }
                if !mf_def.copy_to.is_empty() {
                    let pushed = !visited.iter().any(|v| v == &mf_path);
                    if pushed {
                        visited.push(mf_path.clone());
                    }
                    let res = self.emit_copy_to(&mf_def.copy_to, node, visited);
                    if pushed {
                        visited.pop();
                    }
                    res?;
                }
            }
        }

        Ok(())
    }

    fn emit_copy_to(
        &mut self,
        targets: &[String],
        node: SaxNode,
        visited: &mut Vec<String>,
    ) -> QuorixResult<()> {
        for target in targets {
            if target.is_empty() || visited.iter().any(|v| v == target) {
                continue;
            }
            visited.push(target.clone());
            let target_field = self.lookup_field_cow(target).map(Cow::into_owned);
            let res = if let Some(tf) = target_field {
                self.emit_for_field_inner(target, &tf, node, visited)
            } else {
                let (parents, leaf_key) = self.split_path_for_disable_objects(target);
                let mut cur_dynamic = self.mapping.dynamic;
                let mut parent_path = String::new();
                let mut disabled = false;
                for seg in &parents {
                    parent_path = join_path(&parent_path, seg);
                    if let Some(pf) = self.lookup_field(&parent_path) {
                        if pf.enabled == Some(false) {
                            disabled = true;
                            break;
                        }
                        if let Some(d) = pf.dynamic {
                            cur_dynamic = d;
                        }
                    }
                }
                if disabled {
                    Ok(())
                } else {
                    let allowed = cur_dynamic.allows_templates()
                        && self.scalar_matches_template(leaf_key, target, node);
                    match cur_dynamic.resolved(allowed) {
                        DynamicMappingMode::False | DynamicMappingMode::FalseAllowTemplates => {
                            Ok(())
                        }
                        DynamicMappingMode::Strict | DynamicMappingMode::StrictAllowTemplates => {
                            let ctx_path = if parents.is_empty() {
                                ""
                            } else {
                                parent_path.as_str()
                            };
                            Err(strict_err(
                                self.index_name,
                                cur_dynamic,
                                leaf_key,
                                ctx_of(ctx_path),
                            ))
                        }
                        DynamicMappingMode::True => {
                            let inferred = self.infer_dynamic_field(leaf_key, target, node)?;
                            self.stage_leaf_field(target, inferred.clone())?;
                            self.emit_for_field_inner(target, &inferred, node, visited)
                        }
                    }
                }
            };
            visited.pop();
            if let Err(err) = res {
                // WAL replay, peer recovery, replica apply, and resize copies run with
                // `strict_validation == false`. A record accepted before stricter `copy_to` checks
                // (unmapped target under `dynamic: "strict"` or value rejected by the mapped
                // target) must not fail recovery or resize and leave the shard closed.
                if self.strict_validation {
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Reads `node` as a value of `field`; a value that does not fit is an error that says why.
    fn coerce_scalar(
        &self,
        full_path: &str,
        field: &FieldMapping,
        node: SaxNode,
        ignored: &mut bool,
    ) -> QuorixResult<Option<MappedValue<'r>>> {
        let result = if self.strict_validation && self.is_refused_scalar(field.field_type, node) {
            Err(mapper_err(self.index_name, String::new()))
        } else {
            self.coerce_scalar_inner(full_path, field, node, ignored)
        };
        result.map_err(|err| self.value_failed(full_path, field, node, err))
    }

    /// Range fields take objects only, apart from the CIDR text of `ip_range`. Documents that are
    /// already in the index keep being read.
    fn is_refused_scalar(&self, field_type: FieldType, node: SaxNode) -> bool {
        is_range_field_type(field_type)
            && !(field_type == FieldType::IpRange && self.scalar_as_cow(node).contains('/'))
    }

    /// Whether `node` is the empty string that counts as a missing value of a numeric field.
    fn is_missing_number(&self, field: &FieldMapping, node: SaxNode) -> bool {
        value_error::is_number(field.field_type)
            && field.field_type != FieldType::RankFeature
            && field.coerce.unwrap_or(self.settings.coerce)
            && matches!(node, SaxNode::Str(span)
                if self.scratch.resolve_str(span, self.raw_str).is_empty())
    }

    /// The error of a value that does not fit `field`. `err` is what the reader of the type said.
    fn value_failed(
        &self,
        full_path: &str,
        field: &FieldMapping,
        node: SaxNode,
        err: QuorixError,
    ) -> QuorixError {
        if !value_error::covers(field.field_type) {
            return err;
        }
        let mut text = String::new();
        self.node_preview(node, &mut text);
        let token = match node {
            SaxNode::Str(_) => value_error::Token::Str,
            SaxNode::Number(_) if is_float_lexical(&text) => value_error::Token::Fraction,
            SaxNode::Number(_) => value_error::Token::Int,
            SaxNode::Bool(true) => value_error::Token::True,
            SaxNode::Bool(false) => value_error::Token::False,
            SaxNode::Null => value_error::Token::Null,
            _ => value_error::Token::Object,
        };
        let known = match err {
            QuorixError::MapperParsing { caused_by, .. } => caused_by.map(|cause| *cause),
            _ => None,
        };
        let cause = known.unwrap_or_else(|| {
            value_error::cause_of(
                field,
                full_path,
                full_path.rsplit('.').next().unwrap_or(full_path),
                token,
                &text,
                field.coerce.unwrap_or(self.settings.coerce),
                field_date_format(field).unwrap_or("strict_date_optional_time||epoch_millis"),
            )
        });
        value_error::failed(full_path, field.field_type, &text, cause)
    }

    /// The value as errors show it: `{a=1, b=[x, y]}`.
    fn node_preview(&self, node: SaxNode, out: &mut String) {
        match node {
            SaxNode::Null => out.push_str("null"),
            SaxNode::Bool(_) | SaxNode::Number(_) | SaxNode::Str(_) => {
                out.push_str(&self.scalar_as_cow(node));
            }
            SaxNode::Array { head } => {
                out.push('[');
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let item = self.scratch.arr_items[cursor as usize];
                    self.node_preview(self.scratch.nodes[item.value as usize], out);
                    cursor = item.next;
                    if cursor != NONE_IDX {
                        out.push_str(", ");
                    }
                }
                out.push(']');
            }
            SaxNode::Object { head } => {
                out.push('{');
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let entry = self.scratch.obj_entries[cursor as usize];
                    out.push_str(self.scratch.resolve_str(entry.key, self.raw_str));
                    out.push('=');
                    self.node_preview(self.scratch.nodes[entry.value as usize], out);
                    cursor = entry.next;
                    if cursor != NONE_IDX {
                        out.push_str(", ");
                    }
                }
                out.push('}');
            }
        }
    }

    fn coerce_scalar_inner(
        &self,
        full_path: &str,
        field: &FieldMapping,
        node: SaxNode,
        ignored: &mut bool,
    ) -> QuorixResult<Option<MappedValue<'r>>> {
        let coerce = field.coerce.unwrap_or(self.settings.coerce);
        let ignore_malformed = field
            .ignore_malformed
            .unwrap_or(self.settings.ignore_malformed);
        let mut fail_or_skip = |msg: String| -> QuorixResult<Option<MappedValue<'r>>> {
            if ignore_malformed {
                *ignored = true;
                Ok(None)
            } else {
                Err(mapper_err(self.index_name, msg))
            }
        };

        let eff_type = super::semantic::semantic_raw_field_type(field);
        match eff_type {
            FieldType::Text => match node {
                SaxNode::Str(span) => Ok(Some(MappedValue::Text(
                    self.scratch.resolve_str_cow(span, self.raw_str),
                ))),
                SaxNode::Number(span) => {
                    let s = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    Ok(Some(MappedValue::Text(Cow::Borrowed(s))))
                }
                SaxNode::Bool(b) => Ok(Some(MappedValue::Text(Cow::Borrowed(if b {
                    "true"
                } else {
                    "false"
                })))),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Keyword => {
                let raw = match node {
                    SaxNode::Str(span) => Some(MappedValue::Keyword(
                        self.scratch.resolve_str_cow(span, self.raw_str),
                    )),
                    SaxNode::Number(span) => {
                        let s =
                            &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                        Some(MappedValue::Keyword(Cow::Borrowed(s)))
                    }
                    SaxNode::Bool(b) => Some(MappedValue::Keyword(Cow::Borrowed(if b {
                        "true"
                    } else {
                        "false"
                    }))),
                    _ => unreachable!("non-scalar in coerce_scalar"),
                };
                Ok(raw.map(|val| match val {
                    MappedValue::Keyword(s) => {
                        MappedValue::Keyword(self.normalize_keyword(field, s))
                    }
                    other => other,
                }))
            }
            FieldType::Long => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match parse_i64_from_number(raw, coerce) {
                        Some(v) => Ok(Some(MappedValue::Long(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [long] in value [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_i64_from_str(s) {
                        Some(v) => Ok(Some(MappedValue::Long(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [long] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [long]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Bool(b) => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [long] from boolean [{b}]"
                )),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Integer => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match parse_i64_from_number(raw, coerce).and_then(|v| i32::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [integer] in value [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_i64_from_str(s).and_then(|v| i32::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [integer] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [integer]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Bool(b) => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [integer] from boolean [{b}]"
                )),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::UnsignedLong => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match parse_u64_from_number(raw, coerce) {
                        Some(v) => Ok(Some(MappedValue::UnsignedLong(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [unsigned_long] in value [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_u64_from_str(s) {
                        Some(v) => Ok(Some(MappedValue::UnsignedLong(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [unsigned_long] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [unsigned_long]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Bool(b) => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [unsigned_long] from boolean [{b}]"
                )),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Double => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match raw.parse::<f64>().ok().filter(|v| v.is_finite()) {
                        Some(v) => Ok(Some(MappedValue::Double(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [double]: non-finite number [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_finite_f64_str(s) {
                        Some(v) => Ok(Some(MappedValue::Double(v))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [double] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [double]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Bool(b) => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [double] from boolean [{b}]"
                )),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Float => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match raw.parse::<f32>().ok().filter(|v| v.is_finite()) {
                        Some(v) => Ok(Some(MappedValue::Double(f64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [float]: non-finite number [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_finite_f32_str(s) {
                        Some(v) => Ok(Some(MappedValue::Double(f64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [float] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [float]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Bool(b) => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [float] from boolean [{b}]"
                )),
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Boolean => match node {
                SaxNode::Bool(b) => Ok(Some(MappedValue::Boolean(b))),
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match s {
                        "true" => Ok(Some(MappedValue::Boolean(true))),
                        "false" | "" => Ok(Some(MappedValue::Boolean(false))),
                        _ => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [boolean] from string [{s}]"
                        )),
                    }
                }
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [boolean]: string coercion disabled for [{s}]"
                    ))
                }
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [boolean] from number [{raw}]"
                    ))
                }
                _ => unreachable!("non-scalar in coerce_scalar"),
            },
            FieldType::Date => {
                let explicit_format = field_date_format(field);
                match node {
                    SaxNode::Str(span) => {
                        let s = self.scratch.resolve_str(span, self.raw_str);
                        let parsed = if let Some(fmt) = explicit_format {
                            parse_date_with_format(s, fmt)
                        } else {
                            parse_explicit_date_str(s)
                                .or_else(|| parse_slash_date(s))
                                .or_else(|| {
                                    self.mapping
                                        .dynamic_date_formats
                                        .as_deref()
                                        .and_then(|fmts| parse_dynamic_date_with_formats(s, fmts))
                                })
                        };
                        match parsed {
                            Some(ms) => Ok(Some(MappedValue::DateEpochMillis(ms))),
                            None => fail_or_skip(format!(
                                "failed to parse field [{full_path}] of type [date] in value [{s}]"
                            )),
                        }
                    }
                    SaxNode::Number(span) => {
                        let raw =
                            &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                        let parsed = if let Some(fmt) = explicit_format {
                            // Numbers are read as text: `20210203` fits `yyyyMMdd`.
                            parse_date_with_format(raw, fmt)
                        } else if !is_float_lexical(raw) {
                            // Four digits are a year.
                            if raw.trim_start_matches('-').len() == 4 {
                                parse_strict_iso_date(raw)
                            } else {
                                parse_explicit_date_epoch_millis(raw)
                            }
                        } else {
                            // A fraction is read by `epoch_millis`.
                            parse_date_with_format(raw, "strict_date_optional_time||epoch_millis")
                        };
                        match parsed {
                            Some(ms) => Ok(Some(MappedValue::DateEpochMillis(ms))),
                            None => fail_or_skip(format!(
                                "failed to parse field [{full_path}] of type [date] from number [{raw}]"
                            )),
                        }
                    }
                    SaxNode::Bool(b) => fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [date] from boolean [{b}]"
                    )),
                    _ => unreachable!("non-scalar in coerce_scalar"),
                }
            }
            FieldType::ConstantKeyword => {
                let expected = field.constant_value.as_deref().unwrap_or("");
                let actual = self.scalar_as_cow(node);
                if actual.as_ref() != expected {
                    return fail_or_skip(format!(
                        "constant_keyword field [{full_path}] cannot accept value [{actual}] (expected [{expected}])"
                    ));
                }
                Ok(Some(MappedValue::Keyword(Cow::Owned(expected.to_owned()))))
            }
            FieldType::Wildcard => Ok(Some(MappedValue::Keyword(
                self.normalize_keyword(field, self.scalar_as_cow(node)),
            ))),
            FieldType::FlatObject | FieldType::Completion => {
                Ok(Some(MappedValue::Keyword(self.scalar_as_cow(node))))
            }
            FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
                Ok(Some(MappedValue::Text(self.scalar_as_cow(node))))
            }
            FieldType::TokenCount => {
                let text = self.scalar_as_cow(node);
                let count = text
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .count() as i64;
                Ok(Some(MappedValue::Long(count)))
            }
            FieldType::Byte => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match parse_i64_from_number(raw, coerce).and_then(|v| i8::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [byte] in value [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_i64_from_str(s).and_then(|v| i8::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [byte] from string [{s}]"
                        )),
                    }
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [byte]"
                )),
            },
            FieldType::Short => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match parse_i64_from_number(raw, coerce).and_then(|v| i16::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [short] in value [{raw}]"
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_i64_from_str(s).and_then(|v| i16::try_from(v).ok()) {
                        Some(v) => Ok(Some(MappedValue::Long(i64::from(v)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [short] from string [{s}]"
                        )),
                    }
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [short]"
                )),
            },
            FieldType::HalfFloat | FieldType::RankFeature => match node {
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    match raw.parse::<f32>().ok().filter(|v| v.is_finite()) {
                        Some(v) => match finish_half_or_rank(field.field_type, v) {
                            Some(d) => Ok(Some(rank_or_half_value(full_path, field, v, d))),
                            None => fail_or_skip(format!(
                                "failed to parse field [{full_path}] of type [{}]: value out of range",
                                field.field_type
                            )),
                        },
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [{}] in value [{raw}]",
                            field.field_type
                        )),
                    }
                }
                SaxNode::Str(span) if coerce => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match parse_finite_f32_str(s) {
                        Some(v) => match finish_half_or_rank(field.field_type, v) {
                            Some(d) => Ok(Some(rank_or_half_value(full_path, field, v, d))),
                            None => fail_or_skip(format!(
                                "failed to parse field [{full_path}] of type [{}]: value out of range",
                                field.field_type
                            )),
                        },
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [{}] from string [{s}]",
                            field.field_type
                        )),
                    }
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [{}]",
                    field.field_type
                )),
            },
            FieldType::ScaledFloat => {
                let sf = field.scaling_factor.unwrap_or(1.0);
                let parsed = match node {
                    SaxNode::Number(span) => {
                        let raw =
                            &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                        raw.parse::<f64>().ok().filter(|v| v.is_finite())
                    }
                    SaxNode::Str(span) if coerce => {
                        let s = self.scratch.resolve_str(span, self.raw_str);
                        parse_finite_f64_str(s)
                    }
                    _ => None,
                };
                match parsed.and_then(|v| encode_scaled_float(v, sf)) {
                    Some(scaled) => Ok(Some(MappedValue::Long(scaled))),
                    None => fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [scaled_float] with scaling_factor [{sf}]"
                    )),
                }
            }
            FieldType::DateNanos => match node {
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match read_date_nanos_checked(s, field_date_format(field)) {
                        Ok(ns) => Ok(Some(MappedValue::Long(ns))),
                        Err(Some(cause)) if !ignore_malformed => Err(QuorixError::MapperParsing {
                            reason: format!(
                                "failed to parse field [{full_path}] of type [date_nanos] in value [{s}]"
                            ),
                            index: Some(self.index_name.to_owned()),
                            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                                "illegal_argument_exception",
                                cause,
                            ))),
                        }),
                        Err(_) => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [date_nanos] in value [{s}]"
                        )),
                    }
                }
                SaxNode::Number(span) => {
                    let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    let parsed = read_date_nanos(raw, field_date_format(field));
                    match parsed {
                        Some(ns) => Ok(Some(MappedValue::Long(ns))),
                        None => match nanos_out_of_range(raw, field_date_format(field)) {
                            Some(cause) if !ignore_malformed => Err(date_nanos_failed(
                                self.index_name,
                                format!(
                                    "failed to parse field [{full_path}] of type [date_nanos] from number [{raw}]"
                                ),
                                cause,
                            )),
                            _ => fail_or_skip(format!(
                                "failed to parse field [{full_path}] of type [date_nanos] from number [{raw}]"
                            )),
                        },
                    }
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [date_nanos]"
                )),
            },
            // Without a stored value or doc values nothing reads it.
            FieldType::Binary if !field.stored && !field.doc_values => Ok(None),
            FieldType::Binary => match node {
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str_cow(span, self.raw_str);
                    if !validate_base64_rfc4648(s.as_ref()) {
                        return fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [binary]: invalid RFC 4648 Base64"
                        ));
                    }
                    Ok(Some(MappedValue::Keyword(s)))
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [binary]: expected Base64 string"
                )),
            },
            FieldType::Version => match node {
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str(span, self.raw_str);
                    match encode_version_sortable(s) {
                        Some(encoded) => Ok(Some(MappedValue::Keyword(Cow::Owned(encoded)))),
                        None => fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [version] in value [{s}]"
                        )),
                    }
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [version]: expected string"
                )),
            },
            FieldType::Ip => match node {
                SaxNode::Str(span) => {
                    let s = self.scratch.resolve_str_cow(span, self.raw_str);
                    if s.parse::<std::net::IpAddr>().is_err() {
                        return fail_or_skip(format!(
                            "failed to parse field [{full_path}] of type [ip] in value [{s}]"
                        ));
                    }
                    Ok(Some(MappedValue::Keyword(s)))
                }
                _ => fail_or_skip(format!(
                    "failed to parse field [{full_path}] of type [ip]: expected IP string"
                )),
            },
            FieldType::Alias => Err(mapper_err(
                self.index_name,
                format!("cannot index values directly into alias field [{full_path}]"),
            )),
            FieldType::GeoPoint => {
                let s = self.scalar_as_cow(node);
                let rules = self.point_rules(field);
                let read = read_points(full_path, &PointValue::Text(s.as_ref()), rules);
                match (read.points.first(), read.failure) {
                    (Some((lat, lon)), _) => Ok(Some(MappedValue::Keyword(Cow::Owned(format!(
                        "{lat},{lon}"
                    ))))),
                    (None, cause) => {
                        if self.ignores_malformed(field) {
                            *ignored = true;
                            return Ok(None);
                        }
                        let cause = cause.unwrap_or_else(|| {
                            Box::new(quorix_common::CausedBy::new(
                                "parse_exception",
                                "geo_point expected",
                            ))
                        });
                        Err(geo_point_failed(self.index_name, full_path, cause))
                    }
                }
            }
            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint => {
                let s = self.scalar_as_cow(node);
                let SaxNode::Str(_) = node else {
                    return fail_or_skip(format!(
                        "failed to parse field [{full_path}] of type [{}]",
                        field.field_type
                    ));
                };
                self.shape_value(full_path, field, s.as_ref(), ignored)
            }
            FieldType::KnnVector
            | FieldType::SparseVector
            | FieldType::RankFeatures
            | FieldType::Derived
            | FieldType::Percolator
            | FieldType::Join => Ok(Some(MappedValue::Keyword(self.scalar_as_cow(node)))),
            other if is_range_field_type(other) => {
                // Scalar shorthand for a range field (e.g., exact point stored as [v,v], or
                // CIDR notation like "10.0.0.0/8" for `ip_range`).
                let s = self.scalar_as_cow(node);
                if other == FieldType::IpRange && s.contains('/') {
                    let ip_range = crate::IpRange::parse_cidr(s.as_ref()).map_err(|_| {
                        QuorixError::MapperParsing {
                            reason: format!("invalid ip_range CIDR [{s}]"),
                            index: None,
                            caused_by: None,
                        }
                    })?;
                    let lo = crate::decode_ip_key(ip_range.min);
                    let hi = crate::decode_ip_key(ip_range.max);
                    Ok(Some(MappedValue::Keyword(Cow::Owned(format!(
                        "[{lo},{hi}]"
                    )))))
                } else {
                    let spec = RangeBoundsSpec {
                        lower: Some(s.clone().into_owned()),
                        lower_inclusive: true,
                        upper: Some(s.into_owned()),
                        upper_inclusive: true,
                    };
                    let encoded = spec.validate_and_encode(other, field_date_format(field))?;
                    Ok(Some(MappedValue::Keyword(Cow::Owned(encoded))))
                }
            }
            other => Err(mapper_err(
                self.index_name,
                format!("unsupported field type [{other}] for field [{full_path}]"),
            )),
        }
    }

    fn scalar_as_cow(&self, node: SaxNode) -> Cow<'r, str> {
        match node {
            SaxNode::Str(span) => self.scratch.resolve_str_cow(span, self.raw_str),
            SaxNode::Number(span) => {
                Cow::Borrowed(&self.raw_str[span.start as usize..(span.start + span.len) as usize])
            }
            SaxNode::Bool(b) => Cow::Borrowed(if b { "true" } else { "false" }),
            _ => Cow::Borrowed(""),
        }
    }

    fn emit_null_value(&mut self, full_path: &str, field: &FieldMapping, null_val: &str) {
        if !(field.indexed || field.doc_values) {
            return;
        }
        let val = match field.field_type {
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
                MappedValue::Text(Cow::Owned(null_val.to_owned()))
            }
            FieldType::Long
            | FieldType::Integer
            | FieldType::Byte
            | FieldType::Short
            | FieldType::TokenCount => {
                if let Ok(v) = null_val.parse::<i64>() {
                    MappedValue::Long(v)
                } else {
                    return;
                }
            }
            FieldType::UnsignedLong => {
                if let Ok(v) = null_val.parse::<u64>() {
                    MappedValue::UnsignedLong(v)
                } else {
                    return;
                }
            }
            FieldType::Double => {
                if let Some(v) = parse_finite_f64_str(null_val) {
                    MappedValue::Double(v)
                } else {
                    return;
                }
            }
            // Same precision as a regular value: float is rounded to 32 bits, half_float to
            // binary16, so null-valued documents sort, page, and match like explicit ones.
            FieldType::Float | FieldType::HalfFloat => {
                match parse_finite_f32_str(null_val)
                    .and_then(|v| finish_half_or_rank(field.field_type, v))
                {
                    Some(d) => MappedValue::Double(d),
                    None => return,
                }
            }
            FieldType::ScaledFloat => {
                let sf = field.scaling_factor.unwrap_or(1.0);
                match parse_finite_f64_str(null_val).and_then(|v| encode_scaled_float(v, sf)) {
                    Some(scaled) => MappedValue::Long(scaled),
                    None => return,
                }
            }
            FieldType::Boolean => match null_val {
                "true" => MappedValue::Boolean(true),
                "false" => MappedValue::Boolean(false),
                _ => return,
            },
            FieldType::Version => match encode_version_sortable(null_val) {
                Some(e) => MappedValue::Keyword(Cow::Owned(e)),
                None => return,
            },
            _ => MappedValue::Keyword(Cow::Owned(null_val.to_owned())),
        };
        self.record_emitted(full_path, val);
    }

    fn flatten_flat_object(
        &mut self,
        root_path: &str,
        field: &FieldMapping,
        head_entry: u32,
    ) -> QuorixResult<()> {
        if !(field.indexed || field.doc_values) {
            return Ok(());
        }
        let mut stack = vec![(root_path.to_owned(), head_entry)];
        while let Some((cur_path, mut entry_idx)) = stack.pop() {
            while entry_idx != NONE_IDX {
                let entry = self.scratch.obj_entries[entry_idx as usize];
                entry_idx = entry.next;
                let key = self.scratch.resolve_str(entry.key, self.raw_str);
                let child_path = join_path(&cur_path, key);

                let mut val_stack = vec![entry.value];
                while let Some(v_idx) = val_stack.pop() {
                    let node = self.scratch.nodes[v_idx as usize];
                    match node {
                        SaxNode::Null => {}
                        SaxNode::Object { head } => {
                            stack.push((child_path.clone(), head));
                        }
                        SaxNode::Array { head } => {
                            let mut cursor = head;
                            while cursor != NONE_IDX {
                                let item = self.scratch.arr_items[cursor as usize];
                                val_stack.push(item.value);
                                cursor = item.next;
                            }
                        }
                        scalar => {
                            let val_cow = self.scalar_as_cow(scalar);
                            let within_limit = field
                                .ignore_above
                                .is_none_or(|lim| val_cow.len() <= lim as usize);
                            if within_limit {
                                // Emit under BOTH root flat_object field and full dotted sub-path
                                // WITHOUT creating any dynamic FieldMapping entries!
                                self.record_emitted(
                                    root_path,
                                    MappedValue::Keyword(val_cow.clone()),
                                );
                                self.record_emitted(&child_path, MappedValue::Keyword(val_cow));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_range_object(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        head_entry: u32,
    ) -> QuorixResult<()> {
        let mut spec = RangeBoundsSpec {
            lower: None,
            lower_inclusive: true,
            upper: None,
            upper_inclusive: true,
        };
        let mut entry_idx = head_entry;
        while entry_idx != NONE_IDX {
            let entry = self.scratch.obj_entries[entry_idx as usize];
            entry_idx = entry.next;
            let key = self.scratch.resolve_str(entry.key, self.raw_str);
            let node = self.scratch.nodes[entry.value as usize];
            let val = self.scalar_as_cow(node).into_owned();
            match key {
                "gte" => {
                    spec.lower = Some(val);
                    spec.lower_inclusive = true;
                }
                "gt" => {
                    spec.lower = Some(val);
                    spec.lower_inclusive = false;
                }
                "lte" => {
                    spec.upper = Some(val);
                    spec.upper_inclusive = true;
                }
                "lt" => {
                    spec.upper = Some(val);
                    spec.upper_inclusive = false;
                }
                other => {
                    return Err(mapper_err(
                        self.index_name,
                        format!("unknown range parameter [{other}] on field [{full_path}]"),
                    ));
                }
            }
        }
        let encoded = spec.validate_and_encode(field.field_type, field_date_format(field))?;
        if field.indexed || field.doc_values {
            self.record_emitted(full_path, MappedValue::Keyword(Cow::Owned(encoded)));
        }
        Ok(())
    }

    fn validate_and_emit_sparse_object(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        head_entry: u32,
    ) -> QuorixResult<()> {
        let mut entry_idx = head_entry;
        let mut features: Vec<(Cow<'r, str>, f32)> = Vec::new();
        while entry_idx != NONE_IDX {
            let entry = self.scratch.obj_entries[entry_idx as usize];
            entry_idx = entry.next;
            let key = self.scratch.resolve_str(entry.key, self.raw_str);
            if key.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("sparse field [{full_path}] does not allow empty token keys"),
                });
            }
            let node = self.scratch.nodes[entry.value as usize];
            let weight = match node {
                SaxNode::Number(span) => {
                    let s = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
                    s.parse::<f32>().map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "sparse field [{full_path}] feature [{key}] has invalid number [{s}]"
                        ),
                    })?
                }
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "sparse field [{full_path}] feature [{key}] requires a positive numeric weight"
                        ),
                    });
                }
            };
            crate::postings::validate_sparse_weight(weight).map_err(|_| {
                QuorixError::IllegalArgument {
                    reason: format!(
                        "sparse field [{full_path}] feature [{key}] weight must be finite and strictly positive (> 0.0), got [{weight}]"
                    ),
                }
            })?;
            let weight = if field.field_type == FieldType::RankFeatures
                && !field_positive_score_impact(field)
            {
                (1.0 / weight).max(f32::MIN_POSITIVE)
            } else {
                weight
            };
            features.push((Cow::Owned(key.to_owned()), weight));
        }
        if (field.indexed || field.doc_values) && !features.is_empty() {
            self.record_emitted(full_path, MappedValue::Sparse(features));
        }
        Ok(())
    }

    fn normalize_keyword<'a>(&self, field: &FieldMapping, value: Cow<'a, str>) -> Cow<'a, str> {
        let Some(normalizer) = crate::mapping::schema::field_normalizer(field) else {
            return value;
        };
        let key = format!("__quorix_normalizer.{normalizer}");
        let filters = self.settings.extra.get(&key).map_or_else(
            || crate::mapping::schema::default_normalizer_filters(normalizer),
            String::as_str,
        );
        crate::mapping::schema::apply_normalizer_filters(filters, value)
    }

    fn validate_knn_vector_node(
        &self,
        full_path: &str,
        field: &FieldMapping,
        node_idx: u32,
    ) -> QuorixResult<()> {
        let knn_cfg = field.knn.as_ref();
        let dim = knn_cfg.map_or(0usize, |cfg| cfg.dimension as usize);
        let data_type = knn_cfg.map_or(quorix_common::KnnDataType::Float, |cfg| cfg.data_type);
        let expected = match data_type {
            quorix_common::KnnDataType::Binary => dim / 8,
            quorix_common::KnnDataType::Float | quorix_common::KnnDataType::Byte => dim,
        };
        let node = self.scratch.nodes[node_idx as usize];
        let SaxNode::Array { head, .. } = node else {
            return Err(mapper_err(
                self.index_name,
                format!(
                    "failed to parse field [{full_path}] of type [knn_vector]: expected an array of numbers"
                ),
            ));
        };
        let mut len = 0usize;
        let mut cursor = head;
        while cursor != NONE_IDX {
            let item = self.scratch.arr_items[cursor as usize];
            cursor = item.next;
            let value_node = self.scratch.nodes[item.value as usize];
            let SaxNode::Number(span) = value_node else {
                return Err(mapper_err(
                    self.index_name,
                    format!(
                        "failed to parse field [{full_path}] of type [knn_vector]: vector values must be numeric"
                    ),
                ));
            };
            let raw = &self.raw_str[span.start as usize..(span.start + span.len) as usize];
            match data_type {
                quorix_common::KnnDataType::Float => match raw.parse::<f32>() {
                    Ok(v) if v.is_finite() => {}
                    _ => {
                        return Err(mapper_err(
                            self.index_name,
                            format!(
                                "failed to parse field [{full_path}] of type [knn_vector]: non-finite vector value [{raw}]"
                            ),
                        ));
                    }
                },
                quorix_common::KnnDataType::Byte | quorix_common::KnnDataType::Binary => {
                    if raw.parse::<i8>().is_err() {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "failed to parse field [{full_path}] of type [knn_vector]: [data_type] field was set as [{}] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]",
                                data_type.as_str()
                            ),
                        });
                    }
                }
            }
            len += 1;
        }
        if expected > 0 && len != expected {
            if data_type == quorix_common::KnnDataType::Binary {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "failed to parse field [{full_path}] of type [knn_vector]: The dimension of the binary vector must be 8 times the length of the provided vector. Expected: {dim}, Given: {}",
                        len.saturating_mul(8)
                    ),
                });
            }
            return Err(mapper_err(
                self.index_name,
                format!(
                    "failed to parse field [{full_path}] of type [knn_vector]: expected vector dimension [{expected}], got [{len}]"
                ),
            ));
        }
        Ok(())
    }

    /// Reads one node of a shape field; arrays hold several values.
    fn emit_shape_node(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        node_idx: u32,
    ) -> QuorixResult<()> {
        let node = self.scratch.nodes[node_idx as usize];
        match node {
            SaxNode::Null => Ok(()),
            SaxNode::Array { head, .. } => {
                if field.field_type == FieldType::XyPoint {
                    let mut items = Vec::new();
                    let mut cursor = head;
                    while cursor != NONE_IDX {
                        let item = self.scratch.arr_items[cursor as usize];
                        items.push(item.value);
                        cursor = item.next;
                    }
                    let numbers: Vec<Option<f64>> =
                        items.iter().map(|&i| self.node_as_f64(i)).collect();
                    if (2..=3).contains(&numbers.len()) && numbers.iter().all(Option::is_some) {
                        let text = format!(
                            "{},{}",
                            numbers[0].unwrap_or(0.0),
                            numbers[1].unwrap_or(0.0)
                        );
                        return self.emit_shape_text(full_path, field, &text);
                    }
                    for item in items {
                        self.emit_shape_node(full_path, field, item)?;
                    }
                    return Ok(());
                }
                let mut cursor = head;
                let mut count = 0usize;
                while cursor != NONE_IDX {
                    let item = self.scratch.arr_items[cursor as usize];
                    cursor = item.next;
                    count += 1;
                    if count == 2 && field.field_type != FieldType::XyPoint {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "DocValuesField \"{full_path}\" appears more than once in this document (only one value is allowed per field)"
                            ),
                        });
                    }
                    self.emit_shape_node(full_path, field, item.value)?;
                }
                Ok(())
            }
            SaxNode::Object { head } => {
                let mut json = String::new();
                self.node_json(SaxNode::Object { head }, &mut json, 0);
                self.emit_shape_text(full_path, field, &json)
            }
            SaxNode::Str(span) => {
                let text = self.scratch.resolve_str(span, self.raw_str).to_owned();
                self.emit_shape_text(full_path, field, &text)
            }
            _ => self.emit_shape_text(full_path, field, "\u{0}"),
        }
    }

    fn emit_shape_text(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        text: &str,
    ) -> QuorixResult<()> {
        let mut ignored = false;
        if let Some(value) = self.shape_value(full_path, field, text, &mut ignored)? {
            self.record_emitted(full_path, value);
        } else if ignored {
            self.record_ignored(full_path);
        }
        Ok(())
    }

    fn shape_value(
        &self,
        full_path: &str,
        field: &FieldMapping,
        text: &str,
        ignored: &mut bool,
    ) -> QuorixResult<Option<MappedValue<'r>>> {
        let cartesian = field.field_type != FieldType::GeoShape;
        let result = if field.field_type == FieldType::XyPoint {
            crate::mapping::shape_field::xy_point_text(
                text,
                crate::mapping::schema::field_ignore_z(field),
            )
            .map(Some)
            .ok_or_else(|| "expected a point as x,y or POINT (x y)".to_owned())
        } else {
            crate::mapping::shape_field::canonical_shape(text, field, cartesian)
        };
        match result {
            Ok(value) => Ok(value.map(|v| MappedValue::Keyword(Cow::Owned(v)))),
            Err(cause) => {
                if field
                    .ignore_malformed
                    .unwrap_or(self.settings.ignore_malformed)
                {
                    *ignored = true;
                    return Ok(None);
                }
                Err(QuorixError::MapperParsing {
                    reason: format!(
                        "failed to parse field [{full_path}] of type [{}]",
                        field.field_type
                    ),
                    index: Some(self.index_name.to_owned()),
                    caused_by: Some(Box::new(quorix_common::CausedBy::new(
                        "parse_exception",
                        cause,
                    ))),
                })
            }
        }
    }

    fn emit_geo_point_node(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        node_idx: u32,
    ) -> QuorixResult<()> {
        let node = self.scratch.nodes[node_idx as usize];
        let mut read = self.geo_points(full_path, field, node_idx);
        if let Some(cause) = read.failure {
            if !self.ignores_malformed(field) {
                return Err(geo_point_failed(self.index_name, full_path, cause));
            }
            self.record_ignored(full_path);
            if read.points.is_empty() {
                return Ok(());
            }
        }
        if field.indexed || field.doc_values {
            if read.points.len() > 1 {
                // Doc values are read in this order.
                read.points
                    .sort_by_key(|(lat, lon)| crate::bkd::encode_geo_point_order(*lat, *lon));
            }
            for (lat, lon) in read.points {
                self.record_emitted(
                    full_path,
                    MappedValue::Keyword(Cow::Owned(format!("{lat},{lon}"))),
                );
            }
        }
        // A completion multi-field takes the text of the value, a geohash for instance.
        if let SaxNode::Str(_) = node {
            for (name, sub) in &field.sub_fields {
                if sub.field_type == FieldType::Completion {
                    let input = self.scalar_as_cow(node).into_owned();
                    let sub_path = join_path(full_path, name);
                    self.add_completion_input(&sub_path, sub, input, 1, Vec::new(), true)?;
                }
            }
        }
        Ok(())
    }

    fn ignores_malformed(&self, field: &FieldMapping) -> bool {
        field
            .ignore_malformed
            .unwrap_or(self.settings.ignore_malformed)
    }

    fn point_rules(&self, field: &FieldMapping) -> PointRules {
        PointRules {
            ignore_z: field_ignore_z(field),
            ignore_malformed: self.ignores_malformed(field),
            lenient: !self.strict_validation,
        }
    }

    fn geo_points(&self, full_path: &str, field: &FieldMapping, node_idx: u32) -> Points {
        if let Some(point) = self.plain_point(node_idx) {
            return Points {
                points: vec![point],
                failure: None,
            };
        }
        let value = self.point_value(node_idx, 0);
        read_points(full_path, &value, self.point_rules(field))
    }

    /// The common forms `{"lat": 1, "lon": 2}` and `[2, 1]` with coordinates inside of the range.
    fn plain_point(&self, node_idx: u32) -> Option<(f64, f64)> {
        let number = |idx: u32| match self.scratch.nodes[idx as usize] {
            SaxNode::Number(_) => self.node_as_f64(idx),
            _ => None,
        };
        let (lat, lon) = match self.scratch.nodes[node_idx as usize] {
            SaxNode::Object { head } if head != NONE_IDX => {
                let first = self.scratch.obj_entries[head as usize];
                if first.next == NONE_IDX {
                    return None;
                }
                let second = self.scratch.obj_entries[first.next as usize];
                if second.next != NONE_IDX {
                    return None;
                }
                let first_key = self.scratch.resolve_str(first.key, self.raw_str);
                let second_key = self.scratch.resolve_str(second.key, self.raw_str);
                match (first_key, second_key) {
                    ("lat", "lon") => (number(first.value)?, number(second.value)?),
                    ("lon", "lat") => (number(second.value)?, number(first.value)?),
                    _ => return None,
                }
            }
            SaxNode::Array { head, .. } if head != NONE_IDX => {
                let first = self.scratch.arr_items[head as usize];
                if first.next == NONE_IDX {
                    return None;
                }
                let second = self.scratch.arr_items[first.next as usize];
                if second.next != NONE_IDX {
                    return None;
                }
                (number(second.value)?, number(first.value)?)
            }
            _ => return None,
        };
        ((-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon)).then_some((lat, lon))
    }

    fn point_value(&self, node_idx: u32, depth: usize) -> PointValue<'_> {
        /// Points nest lists and objects only a few levels deep.
        const DEEPEST: usize = 8;
        match self.scratch.nodes[node_idx as usize] {
            SaxNode::Null => PointValue::Null,
            SaxNode::Bool(value) => PointValue::Bool(value),
            SaxNode::Number(_) => {
                PointValue::Number(self.node_as_f64(node_idx).unwrap_or(f64::INFINITY))
            }
            SaxNode::Str(span) => PointValue::Text(self.scratch.resolve_str(span, self.raw_str)),
            SaxNode::Array { head, .. } => {
                let mut items = Vec::new();
                let mut cursor = head;
                while cursor != NONE_IDX && depth < DEEPEST {
                    let item = self.scratch.arr_items[cursor as usize];
                    items.push(self.point_value(item.value, depth + 1));
                    cursor = item.next;
                }
                PointValue::Array(items)
            }
            SaxNode::Object { head } => {
                let mut entries = Vec::new();
                let mut cursor = head;
                while cursor != NONE_IDX && depth < DEEPEST {
                    let entry = self.scratch.obj_entries[cursor as usize];
                    let key = self.scratch.resolve_str(entry.key, self.raw_str);
                    entries.push((key, self.point_value(entry.value, depth + 1)));
                    cursor = entry.next;
                }
                PointValue::Object(entries)
            }
        }
    }

    /// Geohash contexts of one geo value of a completion document. A string is cut to the
    /// precision as it is and coordinates outside the valid range are clamped, like OpenSearch.
    fn collect_completion_geo(
        &self,
        node_idx: u32,
        precision: usize,
        top: bool,
        out: &mut Vec<String>,
    ) -> QuorixResult<()> {
        let node = self.scratch.nodes[node_idx as usize];
        let encode = |lat: f64, lon: f64| {
            geohash_encode(lat.clamp(-90.0, 90.0), lon.clamp(-180.0, 180.0), precision)
        };
        let invalid = || {
            completion_failed(
                self.index_name,
                "parse_exception",
                "field must be either [lat], [lon] or [geohash]",
            )
        };
        match node {
            SaxNode::Str(span) => {
                let text = self.scratch.resolve_str(span, self.raw_str);
                out.push(text.chars().take(precision).collect());
            }
            SaxNode::Object { head } => {
                let (mut lat, mut lon) = (None, None);
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let entry = self.scratch.obj_entries[cursor as usize];
                    cursor = entry.next;
                    match self.scratch.resolve_str(entry.key, self.raw_str) {
                        "lat" => lat = self.node_as_f64(entry.value),
                        "lon" => lon = self.node_as_f64(entry.value),
                        _ => {}
                    }
                }
                let (Some(lat), Some(lon)) = (lat, lon) else {
                    return Err(invalid());
                };
                out.push(encode(lat, lon));
            }
            SaxNode::Array { head } => {
                let mut items = Vec::new();
                let mut item = head;
                while item != NONE_IDX {
                    let it = self.scratch.arr_items[item as usize];
                    items.push(it.value);
                    item = it.next;
                }
                items.reverse();
                let numbers: Vec<Option<f64>> =
                    items.iter().map(|i| self.node_as_f64(*i)).collect();
                let is_pair = top
                    && items.len() == 2
                    && items
                        .iter()
                        .all(|i| matches!(self.scratch.nodes[*i as usize], SaxNode::Number(_)));
                if is_pair {
                    if let (Some(lon), Some(lat)) = (numbers[0], numbers[1]) {
                        out.push(encode(lat, lon));
                    }
                } else {
                    for value in items {
                        self.collect_completion_geo(value, precision, false, out)?;
                    }
                }
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }

    fn node_as_f64(&self, node_idx: u32) -> Option<f64> {
        let node = self.scratch.nodes[node_idx as usize];
        match node {
            SaxNode::Number(span) => self.raw_str
                [span.start as usize..(span.start + span.len) as usize]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite()),
            SaxNode::Str(span) => self
                .scratch
                .resolve_str(span, self.raw_str)
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite()),
            _ => None,
        }
    }

    /// Writes `node` as JSON text; nesting beyond a small depth is cut off.
    fn node_json(&self, node: SaxNode, out: &mut String, depth: usize) {
        use std::fmt::Write as _;
        if depth > 16 {
            out.push_str("null");
            return;
        }
        match node {
            SaxNode::Null => out.push_str("null"),
            SaxNode::Bool(b) => out.push_str(if b { "true" } else { "false" }),
            SaxNode::Number(span) => {
                out.push_str(&self.raw_str[span.start as usize..(span.start + span.len) as usize]);
            }
            SaxNode::Str(span) => {
                let text = self.scratch.resolve_str(span, self.raw_str);
                let _ = write!(out, "{}", serde_json::Value::String(text.to_owned()));
            }
            SaxNode::Array { head } => {
                out.push('[');
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let item = self.scratch.arr_items[cursor as usize];
                    self.node_json(self.scratch.nodes[item.value as usize], out, depth + 1);
                    cursor = item.next;
                    if cursor != NONE_IDX {
                        out.push(',');
                    }
                }
                out.push(']');
            }
            SaxNode::Object { head } => {
                out.push('{');
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let entry = self.scratch.obj_entries[cursor as usize];
                    let key = self.scratch.resolve_str(entry.key, self.raw_str);
                    let _ = write!(out, "{}:", serde_json::Value::String(key.to_owned()));
                    self.node_json(self.scratch.nodes[entry.value as usize], out, depth + 1);
                    cursor = entry.next;
                    if cursor != NONE_IDX {
                        out.push(',');
                    }
                }
                out.push('}');
            }
        }
    }

    fn add_completion_input(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        input: String,
        weight: u32,
        inline: Vec<(String, String)>,
        plain: bool,
    ) -> QuorixResult<()> {
        if let Some((position, unit)) = input
            .encode_utf16()
            .enumerate()
            .find(|(_, unit)| matches!(unit, 0x00 | 0x1E | 0x1F))
        {
            return Err(completion_illegal(
                self.index_name,
                format!(
                    "Illegal input [{input}] UTF-16 codepoint [0x{unit:x}] at position {position} is a reserved character"
                ),
            ));
        }
        if !(field.indexed || field.doc_values) {
            return Ok(());
        }
        let slot = match self.completions.iter().position(|c| c.path == full_path) {
            Some(slot) => slot,
            None => {
                self.completions.push(PendingCompletionField {
                    path: full_path.to_owned(),
                    defs: completion_contexts(field),
                    max_len: completion_max_input_length(field),
                    entries: Vec::new(),
                });
                self.completions.len() - 1
            }
        };
        if plain {
            // A plain string replaces an earlier entry of the same input whatever its weight.
            self.completions[slot].entries.retain(|e| e.0 != input);
        }
        self.completions[slot]
            .entries
            .push((input.clone(), weight, inline.clone()));
        // Multi-fields read the same value: another completion field takes it with its own
        // contexts, keyword and text fields take a plain input.
        for (name, sub) in &field.sub_fields {
            let sub_path = join_path(full_path, name);
            match sub.field_type {
                FieldType::Completion => {
                    let sub_inline = if completion_contexts(sub).is_empty() {
                        Vec::new()
                    } else {
                        inline.clone()
                    };
                    self.add_completion_input(
                        &sub_path,
                        sub,
                        input.clone(),
                        weight,
                        sub_inline,
                        plain,
                    )?;
                }
                FieldType::Keyword if plain && (sub.indexed || sub.doc_values) => {
                    if sub
                        .ignore_above
                        .is_none_or(|max| input.encode_utf16().count() <= max as usize)
                    {
                        self.record_emitted(
                            &sub_path,
                            MappedValue::Keyword(Cow::Owned(input.clone())),
                        );
                    }
                }
                FieldType::Text if plain && sub.indexed => {
                    self.record_emitted(&sub_path, MappedValue::Text(Cow::Owned(input.clone())));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Parses `{"input": .., "weight": .., "contexts": {..}}` of a completion field.
    fn emit_completion_object(
        &mut self,
        full_path: &str,
        field: &FieldMapping,
        head: u32,
    ) -> QuorixResult<()> {
        let defs = completion_contexts(field);
        let mut inputs: Vec<String> = Vec::new();
        let mut weight: u32 = 1;
        let mut inline: Vec<(String, String)> = Vec::new();
        let mut cursor = head;
        while cursor != NONE_IDX {
            let entry = self.scratch.obj_entries[cursor as usize];
            cursor = entry.next;
            let key = self.scratch.resolve_str(entry.key, self.raw_str);
            let node = self.scratch.nodes[entry.value as usize];
            match key {
                "input" => match node {
                    SaxNode::Str(_) => inputs.push(self.scalar_as_cow(node).into_owned()),
                    SaxNode::Array { head } => {
                        let mut item = head;
                        while item != NONE_IDX {
                            let it = self.scratch.arr_items[item as usize];
                            item = it.next;
                            let value = self.scratch.nodes[it.value as usize];
                            if let SaxNode::Str(_) = value {
                                inputs.push(self.scalar_as_cow(value).into_owned());
                            } else {
                                return Err(completion_failed(
                                    self.index_name,
                                    "parsing_exception",
                                    format!(
                                        "unexpected token [{}] in [input] array",
                                        sax_token_name(value)
                                    ),
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(completion_failed(
                            self.index_name,
                            "parsing_exception",
                            format!("unexpected token [{}] for [input]", sax_token_name(node)),
                        ));
                    }
                },
                "weight" => {
                    let text = self.scalar_as_cow(node);
                    let parsed = match node {
                        SaxNode::Str(_) | SaxNode::Number(_) => text.trim().parse::<i64>().ok(),
                        _ => None,
                    };
                    let Some(value) = parsed else {
                        return Err(completion_illegal(
                            self.index_name,
                            format!("weight must be an integer, but was [{text}]"),
                        ));
                    };
                    weight = u32::try_from(value)
                        .ok()
                        .filter(|w| *w <= i32::MAX as u32)
                        .ok_or_else(|| {
                            completion_illegal(
                                self.index_name,
                                format!(
                                    "weight must be in the interval [0..2147483647], but was [{value}]"
                                ),
                            )
                        })?;
                }
                "contexts" => {
                    if defs.is_empty() {
                        return Err(completion_illegal(
                            self.index_name,
                            format!("contexts field is not supported for field: [{full_path}]"),
                        ));
                    }
                    let SaxNode::Object { head } = node else {
                        return Err(completion_failed(
                            self.index_name,
                            "parse_exception",
                            format!(
                                "contexts must be an object, but was [{}]",
                                sax_token_name(node)
                            ),
                        ));
                    };
                    inline = self.parse_inline_completion_contexts(&defs, head)?;
                }
                other => {
                    return Err(completion_illegal(
                        self.index_name,
                        format!(
                            "unknown field name [{other}], must be one of [input, weight, contexts]"
                        ),
                    ));
                }
            }
        }
        for input in inputs {
            self.add_completion_input(full_path, field, input, weight, inline.clone(), false)?;
        }
        Ok(())
    }

    fn parse_inline_completion_contexts(
        &self,
        defs: &[CompletionContextDef],
        head: u32,
    ) -> QuorixResult<Vec<(String, String)>> {
        let mut out = Vec::new();
        let mut cursor = head;
        while cursor != NONE_IDX {
            let entry = self.scratch.obj_entries[cursor as usize];
            cursor = entry.next;
            let name = self.scratch.resolve_str(entry.key, self.raw_str);
            let Some(def) = defs.iter().find(|d| d.name == name) else {
                let mut names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
                names.sort_unstable();
                return Err(completion_illegal(
                    self.index_name,
                    format!(
                        "Unknown context name [{name}], must be one of [{}]",
                        names.join(", ")
                    ),
                ));
            };
            match def.kind {
                CompletionContextKind::Category => {
                    let mut stack = vec![entry.value];
                    let mut first = true;
                    while let Some(idx) = stack.pop() {
                        let node = self.scratch.nodes[idx as usize];
                        match node {
                            SaxNode::Str(_) | SaxNode::Number(_) | SaxNode::Bool(_) => {
                                out.push((name.to_owned(), self.scalar_as_cow(node).into_owned()));
                            }
                            SaxNode::Array { head } if first => {
                                let mut item = head;
                                let mut items = Vec::new();
                                while item != NONE_IDX {
                                    let it = self.scratch.arr_items[item as usize];
                                    items.push(it.value);
                                    item = it.next;
                                }
                                items.reverse();
                                stack.extend(items);
                            }
                            _ => {
                                return Err(completion_failed(
                                    self.index_name,
                                    "parse_exception",
                                    format!(
                                        "contexts must be a string, number or boolean or a list of string, number or boolean, but was [{}]",
                                        sax_token_name(node)
                                    ),
                                ));
                            }
                        }
                        first = false;
                    }
                }
                CompletionContextKind::Geo => {
                    let mut hashes = Vec::new();
                    self.collect_completion_geo(
                        entry.value,
                        usize::from(def.precision),
                        true,
                        &mut hashes,
                    )?;
                    out.extend(hashes.into_iter().map(|hash| (name.to_owned(), hash)));
                }
            }
        }
        Ok(out)
    }

    /// Indexes the completion inputs of the document: one term per distinct input, carrying the
    /// weight and the contexts (inline ones plus those read from the `path` fields).
    fn finalize_completions(&mut self) -> QuorixResult<()> {
        let fields = std::mem::take(&mut self.completions);
        for field in fields {
            // The first entry with the highest weight wins for each distinct input.
            let mut chosen: Vec<PendingCompletionInput> = Vec::new();
            for (input, weight, inline) in field.entries {
                match chosen.iter_mut().find(|c| c.0 == input) {
                    Some(existing) if existing.1 < weight => *existing = (input, weight, inline),
                    Some(_) => {}
                    None => chosen.push((input, weight, inline)),
                }
            }
            for entry in &mut chosen {
                entry.0 = truncate_utf16(&entry.0, field.max_len);
            }
            let before = chosen.len();
            chosen.retain(|entry| !entry.0.trim().is_empty());
            if chosen.len() != before {
                self.record_ignored(&field.path);
            }
            if chosen.is_empty() {
                continue;
            }
            let mut from_paths: Vec<(String, String)> = Vec::new();
            for def in &field.defs {
                let Some(path) = def.path.as_deref() else {
                    continue;
                };
                for emitted in &self.emitted {
                    if emitted.field_name != path {
                        continue;
                    }
                    let (MappedValue::Keyword(v) | MappedValue::Text(v)) = &emitted.value else {
                        continue;
                    };
                    match def.kind {
                        CompletionContextKind::Category => {
                            from_paths.push((def.name.clone(), v.to_string()));
                        }
                        CompletionContextKind::Geo => {
                            if let Some((lat, lon)) = parse_lat_lon(v) {
                                from_paths.push((
                                    def.name.clone(),
                                    geohash_encode(lat, lon, usize::from(def.precision)),
                                ));
                            }
                        }
                    }
                }
            }
            for (input, weight, inline) in chosen {
                let mut contexts = inline;
                contexts.extend(from_paths.iter().cloned());
                contexts.sort();
                contexts.dedup();
                if !field.defs.is_empty() && contexts.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Contexts are mandatory in context enabled completion field [{}]",
                            field.path
                        ),
                    });
                }
                let term = encode_completion_term(&input, weight, &contexts);
                self.record_emitted(&field.path, MappedValue::Keyword(Cow::Owned(term)));
            }
        }
        Ok(())
    }

    fn record_ignored(&mut self, field_name: &str) {
        if !self.ignored_fields.iter().any(|f| f == field_name) {
            self.ignored_fields.push(field_name.to_owned());
            self.emitted.push(MappedFieldValue {
                field_name: "_ignored".to_owned(),
                value: MappedValue::Keyword(Cow::Owned(field_name.to_owned())),
            });
        }
    }

    fn record_emitted(&mut self, field_name: &str, value: MappedValue<'r>) {
        use std::hash::BuildHasher;
        let hash = self.hash_builder.hash_one(field_name);
        let first_of_path = {
            let emitted = &self.emitted;
            self.leaf_counts
                .find_mut(hash, |&(first, _)| {
                    emitted[first as usize].field_name == field_name
                })
                .map(|(_, count)| {
                    *count = count.saturating_add(1);
                    *count
                })
        };
        match first_of_path {
            Some(2) => self.multi_valued_paths.push(field_name.to_owned()),
            Some(_) => {}
            None => {
                let first = u32::try_from(self.emitted.len()).unwrap_or(u32::MAX);
                let hash_builder = &self.hash_builder;
                let emitted = &self.emitted;
                self.leaf_counts
                    .insert_unique(hash, (first, 1), |&(first, _)| {
                        hash_builder.hash_one(emitted[first as usize].field_name.as_str())
                    });
            }
        }
        self.emitted.push(MappedFieldValue {
            field_name: field_name.to_owned(),
            value,
        });
    }

    fn finalize_multi_valued(&mut self) {
        let paths = std::mem::take(&mut self.multi_valued_paths);
        for path in paths {
            if let Some(existing) = self.mapping.get_field_path(&path)
                && existing.multi_valued
            {
                continue;
            }
            let _ = self.mark_path_multi_valued(&path);
        }
    }

    /// Splits `dotted_path` into `(object_segments, leaf_name)` respecting `disable_objects`.
    fn split_path_for_disable_objects<'a>(&self, dotted_path: &'a str) -> (Vec<&'a str>, &'a str) {
        if self.mapping.disable_objects {
            return (Vec::new(), dotted_path);
        }
        let mut parents = Vec::new();
        let mut rest = dotted_path;
        let mut existing_map = &self.mapping.fields;
        let mut staged_map = Some(&self.staged);
        while let Some((head, tail)) = rest.split_once('.') {
            let field = staged_map
                .and_then(|m| m.get(head))
                .or_else(|| existing_map.get(head));
            if let Some(fm) = field
                && fm.disable_objects == Some(true)
            {
                parents.push(head);
                return (parents, tail);
            }
            parents.push(head);
            if let Some(fm) = existing_map.get(head) {
                existing_map = &fm.sub_fields;
            } else {
                // No further mapped ancestor can have `disable_objects`.
                let mut iter = tail.split('.');
                let mut parts: Vec<&'a str> = iter.by_ref().collect();
                if let Some(leaf) = parts.pop() {
                    parents.extend(parts);
                    return (parents, leaf);
                }
                return (parents, tail);
            }
            staged_map = staged_map
                .and_then(|m| m.get(head))
                .map(|fm| &fm.sub_fields);
            rest = tail;
        }
        (parents, rest)
    }

    fn mark_path_multi_valued(&mut self, dotted_path: &str) -> QuorixResult<()> {
        let (parents, leaf) = self.split_path_for_disable_objects(dotted_path);
        if parents.is_empty() {
            if let Some(field) = self.staged.get_mut(leaf) {
                if !matches!(
                    field.field_type,
                    FieldType::FlatObject | FieldType::SearchAsYouType
                ) {
                    field.multi_valued = true;
                }
                return Ok(());
            }
            if let Some(existing) = self.mapping.fields.get(leaf) {
                if matches!(
                    existing.field_type,
                    FieldType::FlatObject | FieldType::SearchAsYouType
                ) {
                    return Ok(());
                }
                let mut shell = field_shell_from_existing(existing);
                shell.multi_valued = true;
                self.staged.insert(leaf.to_owned(), shell);
            }
            return Ok(());
        }

        let first = parents[0];
        let mut was_staged = true;
        let mut node = if let Some(staged_root) = self.staged.remove(first) {
            staged_root
        } else if let Some(existing_root) = self.mapping.fields.get(first) {
            was_staged = false;
            if matches!(
                existing_root.field_type,
                FieldType::FlatObject | FieldType::SearchAsYouType
            ) {
                return Ok(());
            }
            field_shell_from_existing(existing_root)
        } else {
            return Ok(());
        };

        let mut tail_segs: Vec<&str> = parents[1..].to_vec();
        tail_segs.push(leaf);
        let cur_existing = self.mapping.fields.get(first);
        // A change without content would be found again in every try to write the document.
        if mark_sub_path_multi_valued(&mut node, cur_existing, &tail_segs) || was_staged {
            self.staged.insert(first.to_owned(), node);
        }
        Ok(())
    }

    fn lookup_staged(&self, dotted_path: &str) -> Option<&FieldMapping> {
        if self.mapping.disable_objects {
            if let Some(flat) = self.staged.get(dotted_path) {
                return Some(flat);
            }
            if let Some((flat_name, sub_name)) = dotted_path.rsplit_once('.')
                && let Some(flat) = self.staged.get(flat_name)
            {
                return flat.sub_fields.get(sub_name);
            }
            return None;
        }
        let mut segments = dotted_path.split('.');
        let first = segments.next()?;
        let mut cur = self.staged.get(first)?;
        let mut rest = dotted_path.get(first.len() + 1..).unwrap_or("");
        for seg in segments {
            if cur.disable_objects == Some(true) {
                if let Some(flat) = cur.sub_fields.get(rest) {
                    return Some(flat);
                }
                if let Some((flat_name, sub_name)) = rest.rsplit_once('.')
                    && let Some(flat) = cur.sub_fields.get(flat_name)
                {
                    return flat.sub_fields.get(sub_name);
                }
                return None;
            }
            cur = cur.sub_fields.get(seg)?;
            rest = rest.split_once('.').map_or("", |(_, tail)| tail);
        }
        Some(cur)
    }

    /// Looks `dotted_path` up in the fields staged by this document first, then in the mapping.
    /// A field of the mapping is borrowed; a staged one is cloned so the result does not borrow
    /// `self`.
    fn lookup_field_cow(&self, dotted_path: &str) -> Option<Cow<'m, FieldMapping>> {
        if !self.staged.is_empty()
            && let Some(staged) = self.lookup_staged(dotted_path)
        {
            return Some(Cow::Owned(staged.clone()));
        }
        let mapping: &'m IndexMapping = self.mapping;
        mapping.get_field_path(dotted_path).map(Cow::Borrowed)
    }

    fn lookup_field(&self, dotted_path: &str) -> Option<&FieldMapping> {
        if !self.staged.is_empty()
            && let Some(staged) = self.lookup_staged(dotted_path)
        {
            return Some(staged);
        }
        self.mapping.get_field_path(dotted_path)
    }

    fn stage_object_path(&mut self, dotted_path: &str) -> QuorixResult<()> {
        let segments: Vec<&str> = dotted_path.split('.').collect();
        let first = segments[0];
        let mut root = self.take_or_shell_root(first)?;
        {
            let mut cur = &mut root;
            let mut existing_cur = self.mapping.fields.get(first);
            for &seg in &segments[1..] {
                let next_existing = existing_cur.and_then(|e| e.sub_fields.get(seg));
                let added = if next_existing.is_none() { 1 } else { 0 };
                if added > 0
                    && self.current_field_count.saturating_add(added)
                        > self.settings.total_fields_limit
                {
                    return Err(mapper_err(
                        self.index_name,
                        format!(
                            "limit of total fields [{}] has been exceeded",
                            self.settings.total_fields_limit
                        ),
                    ));
                }
                if !cur.sub_fields.contains_key(seg) {
                    let child = match next_existing {
                        Some(ex) => {
                            if ex.field_type != FieldType::Object {
                                return Err(mapper_err(
                                    self.index_name,
                                    format!(
                                        "cannot stage object [{dotted_path}]: segment [{seg}] is [{}]",
                                        ex.field_type
                                    ),
                                ));
                            }
                            field_shell_from_existing(ex)
                        }
                        None => {
                            self.current_field_count = self.current_field_count.saturating_add(1);
                            FieldMapping::new(seg, FieldType::Object)
                        }
                    };
                    cur.sub_fields.insert(seg.to_owned(), child);
                }
                cur = cur.sub_fields.get_mut(seg).expect("just inserted");
                existing_cur = next_existing;
            }
        }
        self.staged.insert(first.to_owned(), root);
        Ok(())
    }

    /// Refuses a dynamic `nested` field that goes beyond `index.mapping.nested_fields.limit`.
    fn check_nested_limit(&self, dotted_path: &str, leaf: &FieldMapping) -> QuorixResult<()> {
        fn collect(fields: &BTreeMap<String, FieldMapping>, parent: &str, out: &mut Vec<String>) {
            for (name, field) in fields {
                let path = if parent.is_empty() {
                    name.clone()
                } else {
                    format!("{parent}.{name}")
                };
                if field.field_type == FieldType::Nested {
                    out.push(path.clone());
                }
                collect(&field.sub_fields, &path, out);
            }
        }
        let mut added = Vec::new();
        collect(
            &BTreeMap::from([(dotted_path.to_owned(), leaf.clone())]),
            "",
            &mut added,
        );
        if added.is_empty() {
            return Ok(());
        }
        let limit = self
            .settings
            .extra
            .get("index.mapping.nested_fields.limit")
            .or_else(|| self.settings.extra.get("mapping.nested_fields.limit"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(50);
        let mut paths = Vec::new();
        let stored: BTreeMap<String, FieldMapping> = self
            .mapping
            .fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        collect(&stored, "", &mut paths);
        collect(&self.staged, "", &mut paths);
        paths.extend(added);
        paths.sort();
        paths.dedup();
        if paths.len() > limit {
            return Err(mapper_err(
                self.index_name,
                format!("Limit of nested fields [{limit}] has been exceeded"),
            ));
        }
        Ok(())
    }

    fn stage_leaf_field(&mut self, dotted_path: &str, leaf: FieldMapping) -> QuorixResult<()> {
        if leaf.field_type == FieldType::Nested {
            self.check_nested_limit(dotted_path, &leaf)?;
        }
        let leaf_count = leaf.field_count();
        let (parents, leaf_name) = self.split_path_for_disable_objects(dotted_path);
        if parents.is_empty() {
            if self.current_field_count.saturating_add(leaf_count)
                > self.settings.total_fields_limit
            {
                return Err(mapper_err(
                    self.index_name,
                    format!(
                        "limit of total fields [{}] has been exceeded",
                        self.settings.total_fields_limit
                    ),
                ));
            }
            self.current_field_count = self.current_field_count.saturating_add(leaf_count);
            self.staged.insert(leaf_name.to_owned(), leaf);
            return Ok(());
        }

        let first = parents[0];
        let mut new_objects = 0usize;
        let mut root = self.take_or_shell_root(first)?;
        if !self.mapping.fields.contains_key(first) {
            new_objects = new_objects.saturating_add(1);
        }
        {
            let mut cur = &mut root;
            let mut existing_cur = self.mapping.fields.get(first);
            for &seg in &parents[1..] {
                let next_existing = existing_cur.and_then(|e| e.sub_fields.get(seg));
                if !cur.sub_fields.contains_key(seg) {
                    let child = match next_existing {
                        Some(ex) => field_shell_from_existing(ex),
                        None => {
                            new_objects = new_objects.saturating_add(1);
                            FieldMapping::new(seg, FieldType::Object)
                        }
                    };
                    cur.sub_fields.insert(seg.to_owned(), child);
                }
                cur = cur.sub_fields.get_mut(seg).expect("just inserted");
                existing_cur = next_existing;
            }
            let total_added = new_objects.saturating_add(leaf_count);
            if self.current_field_count.saturating_add(total_added)
                > self.settings.total_fields_limit
            {
                return Err(mapper_err(
                    self.index_name,
                    format!(
                        "limit of total fields [{}] has been exceeded",
                        self.settings.total_fields_limit
                    ),
                ));
            }
            self.current_field_count = self.current_field_count.saturating_add(total_added);
            cur.sub_fields.insert(leaf_name.to_owned(), leaf);
        }
        self.staged.insert(first.to_owned(), root);
        Ok(())
    }

    /// The staged object at `root_name`, or a shell of the mapped one: an object or a nested field.
    fn take_or_shell_root(&mut self, root_name: &str) -> QuorixResult<FieldMapping> {
        if let Some(staged_root) = self.staged.remove(root_name) {
            return Ok(staged_root);
        }
        if let Some(existing_root) = self.mapping.fields.get(root_name) {
            if !matches!(
                existing_root.field_type,
                FieldType::Object | FieldType::Nested
            ) {
                return Err(mapper_err(
                    self.index_name,
                    format!(
                        "mapper [{root_name}] cannot be changed from type [{}] to [object]",
                        existing_root.field_type
                    ),
                ));
            }
            return Ok(field_shell_from_existing(existing_root));
        }
        Ok(FieldMapping::new(root_name, FieldType::Object))
    }
}

/// Marks the field at `remaining` below `cur_staged`. `false` when there is nothing to mark: the
/// path is no field of the mapping, or it lies in a field that does not keep the mark.
fn mark_sub_path_multi_valued(
    cur_staged: &mut FieldMapping,
    cur_existing: Option<&FieldMapping>,
    remaining: &[&str],
) -> bool {
    let head = remaining[0];
    let next_existing = cur_existing.and_then(|e| e.sub_fields.get(head));
    let staged = cur_staged.sub_fields.remove(head);
    let was_staged = staged.is_some();
    let Some(mut child) = staged.or_else(|| next_existing.map(field_shell_from_existing)) else {
        return false;
    };
    let marked = if matches!(
        child.field_type,
        FieldType::FlatObject | FieldType::SearchAsYouType
    ) {
        false
    } else if remaining.len() == 1 {
        child.multi_valued = true;
        true
    } else {
        mark_sub_path_multi_valued(&mut child, next_existing, &remaining[1..])
    };
    if marked || was_staged {
        cur_staged.sub_fields.insert(head.to_owned(), child);
    }
    marked
}

/// Constructs a lightweight shell copying immutable structural flags from `existing` while
/// leaving optional parameters as `None` so `PutMappingDelta`'s `merge_field_mapping` preserves
/// all existing parameters unchanged.
fn field_shell_from_existing(existing: &FieldMapping) -> FieldMapping {
    FieldMapping {
        name: existing.name.clone(),
        field_type: existing.field_type,
        indexed: existing.indexed,
        doc_values: existing.doc_values,
        stored: existing.stored,
        multi_valued: existing.multi_valued,
        ignore_above: None,
        analyzer: None,
        dynamic: None,
        enabled: None,
        coerce: existing.coerce,
        ignore_malformed: existing.ignore_malformed,
        scaling_factor: None,
        constant_value: None,
        alias_path: None,
        store: None,
        meta: existing.meta.clone(),
        null_value: None,
        copy_to: Vec::new(),
        knn: existing.knn,
        join: None,
        include_in_parent: None,
        include_in_root: None,
        disable_objects: existing.disable_objects,
        sub_fields: BTreeMap::new(),
    }
}

fn dynamic_template_matches(
    tpl: &DynamicTemplate,
    leaf_key: &str,
    full_path: &str,
    dynamic_type: &str,
) -> bool {
    if let Some(mmt) = tpl.match_mapping_type.as_deref()
        && mmt != "*"
        && mmt != dynamic_type
        && !(mmt == "double" && dynamic_type == "float")
    {
        return false;
    }
    let is_regex = tpl.match_pattern.as_deref() == Some("regex");
    if let Some(pat) = tpl.match_rule.as_deref()
        && !pattern_matches(pat, leaf_key, is_regex)
    {
        return false;
    }
    if let Some(pat) = tpl.unmatch.as_deref()
        && pattern_matches(pat, leaf_key, is_regex)
    {
        return false;
    }
    if let Some(pat) = tpl.path_match.as_deref()
        && !pattern_matches(pat, full_path, is_regex)
    {
        return false;
    }
    if let Some(pat) = tpl.path_unmatch.as_deref()
        && pattern_matches(pat, full_path, is_regex)
    {
        return false;
    }
    true
}

fn pattern_matches(pattern: &str, candidate: &str, is_regex: bool) -> bool {
    if is_regex {
        Regex::new(pattern).is_ok_and(|re| re.is_match(candidate))
    } else {
        simple_wildcard_match(pattern, candidate)
    }
}

fn simple_wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_idx = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(s) = star_idx {
            pi = s + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn instantiate_template_mapping(
    tpl: &DynamicTemplate,
    leaf_key: &str,
    dynamic_type: &str,
    default_field_type: FieldType,
) -> FieldMapping {
    let mut field = instantiate_field_recursive(&tpl.mapping, leaf_key, leaf_key, dynamic_type);
    if tpl.mapping_type_template.as_deref() == Some("{dynamic_type}") {
        field.field_type = default_field_type;
    }
    field
}

fn instantiate_field_recursive(
    template: &FieldMapping,
    resolved_name: &str,
    root_leaf_name: &str,
    dynamic_type: &str,
) -> FieldMapping {
    let subst = |s: &str| -> String {
        s.replace("{name}", root_leaf_name)
            .replace("{dynamic_type}", dynamic_type)
    };
    let mut out = template.clone();
    out.name = resolved_name.to_owned();
    if out.analyzer.is_none()
        && let Some(raw_analyzer) = out
            .meta
            .as_ref()
            .and_then(|m| m.get(super::schema::FIELD_META_ANALYZER_TEMPLATE))
            .cloned()
    {
        out.analyzer = Some(subst(&raw_analyzer));
    }
    out.analyzer = out.analyzer.map(|a| subst(&a));
    out.null_value = out.null_value.map(|n| subst(&n));
    out.constant_value = out.constant_value.map(|v| subst(&v));
    out.alias_path = out.alias_path.map(|p| subst(&p));
    out.copy_to = out.copy_to.into_iter().map(|c| subst(&c)).collect();
    if !template.sub_fields.is_empty() {
        let mut new_subs = BTreeMap::new();
        for (k, v) in &template.sub_fields {
            let rk = subst(k);
            let rv = instantiate_field_recursive(v, &rk, root_leaf_name, dynamic_type);
            new_subs.insert(rk, rv);
        }
        out.sub_fields = new_subs;
    }
    out
}

fn is_null_or_empty_array(node_idx: u32, scratch: &MappingScratch) -> bool {
    let mut stack = vec![node_idx];
    while let Some(idx) = stack.pop() {
        match scratch.nodes[idx as usize] {
            SaxNode::Null => {}
            SaxNode::Array { head, .. } => {
                let mut cursor = head;
                while cursor != NONE_IDX {
                    let item = scratch.arr_items[cursor as usize];
                    stack.push(item.value);
                    cursor = item.next;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Streaming zero-DOM `sonic_rs::parser::Parser<Read<'a>>` root object parser with iterative
/// container stack and OpenSearch/Jackson last-key-wins deduplication.
fn parse_root_object_sax<'a>(
    raw_json: &'a [u8],
    raw_str: &'a str,
    scratch: &mut MappingScratch,
) -> QuorixResult<u32> {
    scratch.reset();
    // `raw_str` is already validated UTF-8; `Read::from(&str)` skips a second simdutf8 scan.
    let mut parser = Parser::new(Read::from(raw_str));

    match parser.skip_space() {
        Some(b'{') => {}
        None => {
            return Err(parsing_error(
                raw_json,
                parser.offset(),
                "unexpected EOF while expecting JSON object",
            ));
        }
        Some(_) => {
            return Err(parsing_error(
                raw_json,
                parser.offset().saturating_sub(1),
                "JSON document root must be an object",
            ));
        }
    }

    let mut step = ParseStep::StartObject;
    let root_idx = loop {
        match step {
            ParseStep::StartObject => {
                let depth = scratch.parse_stack.len() + 1;
                if depth > MAX_JSON_DEPTH {
                    return Err(parsing_error(
                        raw_json,
                        parser.offset().saturating_sub(1),
                        format!("JSON nesting depth exceeded maximum ({MAX_JSON_DEPTH})"),
                    ));
                }

                match parser.skip_space() {
                    Some(b'}') => {
                        let node_idx =
                            push_node(&mut scratch.nodes, SaxNode::Object { head: NONE_IDX });
                        step = ParseStep::CompleteValue(node_idx);
                    }
                    Some(b'"') => {
                        let key = parse_str_span(&mut parser, raw_json, raw_str, scratch)?;
                        let val_ch = read_object_val_ch(&mut parser, raw_json)?;
                        scratch.parse_stack.push(OpenContainer::Object {
                            depth,
                            head: NONE_IDX,
                            tail: NONE_IDX,
                            count: 0,
                            pending_key: key,
                        });
                        step = ParseStep::ParseValue(val_ch);
                    }
                    Some(_) => {
                        return Err(parsing_error(
                            raw_json,
                            parser.offset().saturating_sub(1),
                            "expected object key or `}`",
                        ));
                    }
                    None => {
                        return Err(parsing_error(
                            raw_json,
                            parser.offset(),
                            "unexpected EOF while expecting object key or `}`",
                        ));
                    }
                }
            }
            ParseStep::StartArray => {
                let depth = scratch.parse_stack.len() + 1;
                if depth > MAX_JSON_DEPTH {
                    return Err(parsing_error(
                        raw_json,
                        parser.offset().saturating_sub(1),
                        format!("JSON nesting depth exceeded maximum ({MAX_JSON_DEPTH})"),
                    ));
                }

                match parser.skip_space() {
                    Some(b']') => {
                        let node_idx =
                            push_node(&mut scratch.nodes, SaxNode::Array { head: NONE_IDX });
                        step = ParseStep::CompleteValue(node_idx);
                    }
                    val_ch => {
                        scratch.parse_stack.push(OpenContainer::Array {
                            head: NONE_IDX,
                            tail: NONE_IDX,
                            len: 0,
                        });
                        step = ParseStep::ParseValue(val_ch);
                    }
                }
            }
            ParseStep::ParseValue(ch) => {
                step = match ch {
                    Some(b'"') => {
                        let span = parse_str_span(&mut parser, raw_json, raw_str, scratch)?;
                        ParseStep::CompleteValue(push_node(&mut scratch.nodes, SaxNode::Str(span)))
                    }
                    Some(c @ b'-' | c @ b'0'..=b'9') => {
                        let start = parser.offset().saturating_sub(1);
                        let raw_num = parser
                            .skip_number(c)
                            .map_err(|err| sonic_parsing_error(raw_json, &err))?;
                        let span = ByteSpan {
                            start: start as u32,
                            len: raw_num.len() as u32,
                        };
                        debug_assert_eq!(
                            &raw_str[span.start as usize..(span.start + span.len) as usize],
                            raw_num
                        );
                        ParseStep::CompleteValue(push_node(
                            &mut scratch.nodes,
                            SaxNode::Number(span),
                        ))
                    }
                    Some(b't') => {
                        parser
                            .parse_literal("rue")
                            .map_err(|err| sonic_parsing_error(raw_json, &err))?;
                        ParseStep::CompleteValue(push_node(&mut scratch.nodes, SaxNode::Bool(true)))
                    }
                    Some(b'f') => {
                        parser
                            .parse_literal("alse")
                            .map_err(|err| sonic_parsing_error(raw_json, &err))?;
                        ParseStep::CompleteValue(push_node(
                            &mut scratch.nodes,
                            SaxNode::Bool(false),
                        ))
                    }
                    Some(b'n') => {
                        parser
                            .parse_literal("ull")
                            .map_err(|err| sonic_parsing_error(raw_json, &err))?;
                        ParseStep::CompleteValue(push_node(&mut scratch.nodes, SaxNode::Null))
                    }
                    Some(b'{') => ParseStep::StartObject,
                    Some(b'[') => ParseStep::StartArray,
                    Some(_) => {
                        return Err(parsing_error(
                            raw_json,
                            parser.offset().saturating_sub(1),
                            "invalid JSON value",
                        ));
                    }
                    None => {
                        return Err(parsing_error(
                            raw_json,
                            parser.offset(),
                            "unexpected EOF while parsing JSON value",
                        ));
                    }
                };
            }
            ParseStep::CompleteValue(mut val_idx) => {
                while let Some(top) = scratch.parse_stack.last_mut() {
                    enum Action {
                        CloseObject(usize, u32),
                        CloseArray(u32),
                        ParseNext(Option<u8>),
                    }

                    let action = match top {
                        OpenContainer::Object {
                            depth,
                            head,
                            tail,
                            count,
                            pending_key,
                        } => {
                            let d = *depth;
                            let key = *pending_key;
                            upsert_object_entry(
                                d,
                                head,
                                tail,
                                count,
                                key,
                                val_idx,
                                raw_str,
                                &mut scratch.obj_entries,
                                &scratch.escaped_buf,
                                &mut scratch.hash_tables,
                                &mut scratch.has_duplicate_keys,
                            );

                            match parser.skip_space() {
                                Some(b'}') => Action::CloseObject(d, *head),
                                Some(b',') => match parser.skip_space() {
                                    Some(b'"') => {
                                        let next_key = parse_str_span_fields(
                                            &mut parser,
                                            raw_json,
                                            raw_str,
                                            &mut scratch.str_scratch,
                                            &mut scratch.escaped_buf,
                                        )?;
                                        *pending_key = next_key;
                                        let val_ch = read_object_val_ch(&mut parser, raw_json)?;
                                        Action::ParseNext(val_ch)
                                    }
                                    Some(_) => {
                                        return Err(parsing_error(
                                            raw_json,
                                            parser.offset().saturating_sub(1),
                                            "expected object key after `,`",
                                        ));
                                    }
                                    None => {
                                        return Err(parsing_error(
                                            raw_json,
                                            parser.offset(),
                                            "unexpected EOF after `,` in JSON object",
                                        ));
                                    }
                                },
                                Some(_) => {
                                    return Err(parsing_error(
                                        raw_json,
                                        parser.offset().saturating_sub(1),
                                        "expected `,` or `}` in JSON object",
                                    ));
                                }
                                None => {
                                    return Err(parsing_error(
                                        raw_json,
                                        parser.offset(),
                                        "unexpected EOF while expecting `,` or `}` in JSON object",
                                    ));
                                }
                            }
                        }
                        OpenContainer::Array { head, tail, len } => {
                            let item_idx = scratch.arr_items.len() as u32;
                            scratch.arr_items.push(ArrItem {
                                value: val_idx,
                                next: NONE_IDX,
                            });
                            if *head == NONE_IDX {
                                *head = item_idx;
                            } else {
                                scratch.arr_items[*tail as usize].next = item_idx;
                            }
                            *tail = item_idx;
                            *len = len.saturating_add(1);

                            match parser.skip_space() {
                                Some(b']') => Action::CloseArray(*head),
                                Some(b',') => Action::ParseNext(parser.skip_space()),
                                Some(_) => {
                                    return Err(parsing_error(
                                        raw_json,
                                        parser.offset().saturating_sub(1),
                                        "expected `,` or `]` in JSON array",
                                    ));
                                }
                                None => {
                                    return Err(parsing_error(
                                        raw_json,
                                        parser.offset(),
                                        "unexpected EOF while expecting `,` or `]` in JSON array",
                                    ));
                                }
                            }
                        }
                    };

                    match action {
                        Action::ParseNext(next_ch) => {
                            step = ParseStep::ParseValue(next_ch);
                            break;
                        }
                        Action::CloseObject(d, head) => {
                            let slot = d.saturating_sub(1);
                            if let Some(table) = scratch.hash_tables.get_mut(slot)
                                && !table.is_empty()
                            {
                                table.clear();
                            }
                            scratch.parse_stack.pop();
                            val_idx = push_node(&mut scratch.nodes, SaxNode::Object { head });
                        }
                        Action::CloseArray(head) => {
                            scratch.parse_stack.pop();
                            val_idx = push_node(&mut scratch.nodes, SaxNode::Array { head });
                        }
                    }

                    if scratch.parse_stack.is_empty() {
                        step = ParseStep::CompleteValue(val_idx);
                        break;
                    }
                }
            }
        }

        if let ParseStep::CompleteValue(done_idx) = step
            && scratch.parse_stack.is_empty()
        {
            break done_idx;
        }
    };

    if parser.skip_space().is_some() {
        return Err(parsing_error(
            raw_json,
            parser.offset().saturating_sub(1),
            "trailing characters after JSON document",
        ));
    }

    Ok(root_idx)
}

#[allow(clippy::too_many_arguments)]
fn upsert_object_entry(
    depth: usize,
    head: &mut u32,
    tail: &mut u32,
    count: &mut u32,
    key: StrSpan,
    value: u32,
    raw_str: &str,
    entries: &mut Vec<ObjEntry>,
    escaped_buf: &str,
    hash_tables: &mut Vec<CoarseMap<u64, u32>>,
    has_duplicates: &mut bool,
) {
    let key_str = resolve_span(key, raw_str, escaped_buf);
    if (*count as usize) < SMALL_OBJECT_LINEAR_LIMIT {
        let mut cursor = *head;
        while cursor != NONE_IDX {
            let existing = &mut entries[cursor as usize];
            if resolve_span(existing.key, raw_str, escaped_buf) == key_str {
                existing.value = value;
                *has_duplicates = true;
                return;
            }
            cursor = existing.next;
        }
        let new_idx = entries.len() as u32;
        entries.push(ObjEntry {
            key,
            value,
            next: NONE_IDX,
            next_hash: NONE_IDX,
        });
        if *head == NONE_IDX {
            *head = new_idx;
        } else {
            entries[*tail as usize].next = new_idx;
        }
        *tail = new_idx;
        *count = count.saturating_add(1);
        return;
    }

    let slot = depth.saturating_sub(1);
    if hash_tables.len() <= slot {
        hash_tables.resize_with(slot + 1, CoarseMap::new);
    }
    let table = &mut hash_tables[slot];
    if table.is_empty() {
        let mut cursor = *head;
        while cursor != NONE_IDX {
            let entry_key = entries[cursor as usize].key;
            let h = xxh3_64(resolve_span(entry_key, raw_str, escaped_buf).as_bytes());
            let prev = table.insert(h, cursor).unwrap_or(NONE_IDX);
            entries[cursor as usize].next_hash = prev;
            cursor = entries[cursor as usize].next;
        }
    }

    let key_hash = xxh3_64(key_str.as_bytes());
    let mut bucket = table.get(&key_hash).copied().unwrap_or(NONE_IDX);
    while bucket != NONE_IDX {
        let entry = &mut entries[bucket as usize];
        if resolve_span(entry.key, raw_str, escaped_buf) == key_str {
            entry.value = value;
            *has_duplicates = true;
            return;
        }
        bucket = entry.next_hash;
    }

    let prev = table.get(&key_hash).copied().unwrap_or(NONE_IDX);
    let new_idx = entries.len() as u32;
    entries.push(ObjEntry {
        key,
        value,
        next: NONE_IDX,
        next_hash: prev,
    });
    table.insert(key_hash, new_idx);
    if *head == NONE_IDX {
        *head = new_idx;
    } else {
        entries[*tail as usize].next = new_idx;
    }
    *tail = new_idx;
    *count = count.saturating_add(1);
}

#[inline]
fn resolve_span<'a>(span: StrSpan, raw_str: &'a str, escaped_buf: &'a str) -> &'a str {
    match span {
        StrSpan::Input(s) => &raw_str[s.start as usize..(s.start + s.len) as usize],
        StrSpan::Escaped(s) => &escaped_buf[s.start as usize..(s.start + s.len) as usize],
    }
}

#[inline]
fn push_node(nodes: &mut Vec<SaxNode>, node: SaxNode) -> u32 {
    let idx = nodes.len() as u32;
    nodes.push(node);
    idx
}

#[inline]
fn parse_str_span(
    parser: &mut Parser<Read<'_>>,
    raw_json: &[u8],
    raw_str: &str,
    scratch: &mut MappingScratch,
) -> QuorixResult<StrSpan> {
    parse_str_span_fields(
        parser,
        raw_json,
        raw_str,
        &mut scratch.str_scratch,
        &mut scratch.escaped_buf,
    )
}

#[inline]
fn parse_str_span_fields(
    parser: &mut Parser<Read<'_>>,
    raw_json: &[u8],
    raw_str: &str,
    str_scratch: &mut Vec<u8>,
    escaped_buf: &mut String,
) -> QuorixResult<StrSpan> {
    let content_start = parser.offset();
    match parser
        .parse_str(str_scratch)
        .map_err(|err| sonic_parsing_error(raw_json, &err))?
    {
        Reference::Borrowed(s) => {
            debug_assert_eq!(&raw_str[content_start..content_start + s.len()], s);
            Ok(StrSpan::Input(ByteSpan {
                start: content_start as u32,
                len: s.len() as u32,
            }))
        }
        Reference::Copied(s) => {
            let start = u32::try_from(escaped_buf.len()).map_err(|_| {
                parsing_error(
                    raw_json,
                    parser.offset(),
                    "unescaped string arena exceeded u32::MAX bytes",
                )
            })?;
            let len = u32::try_from(s.len()).map_err(|_| {
                parsing_error(
                    raw_json,
                    parser.offset(),
                    "unescaped string exceeded u32::MAX bytes",
                )
            })?;
            escaped_buf.push_str(s);
            Ok(StrSpan::Escaped(ByteSpan { start, len }))
        }
    }
}

#[inline]
fn read_object_val_ch(parser: &mut Parser<Read<'_>>, raw_json: &[u8]) -> QuorixResult<Option<u8>> {
    match parser.skip_space() {
        Some(b':') => Ok(parser.skip_space()),
        Some(_) => Err(parsing_error(
            raw_json,
            parser.offset().saturating_sub(1),
            "expected `:` after object key",
        )),
        None => Err(parsing_error(
            raw_json,
            parser.offset(),
            "unexpected EOF while expecting `:`",
        )),
    }
}

#[inline]
fn line_col_at(input: &[u8], offset: usize) -> (u32, u32) {
    let end = offset.min(input.len());
    let mut line = 1u32;
    let mut col = 1u32;
    for &b in &input[..end] {
        if b == b'\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    (line, col)
}

#[cold]
#[inline(never)]
fn parsing_error(input: &[u8], offset: usize, reason: impl Into<String>) -> QuorixError {
    let (line, col) = line_col_at(input, offset);
    QuorixError::Parsing {
        reason: reason.into(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

#[cold]
#[inline(never)]
fn sonic_parsing_error(input: &[u8], err: &sonic_rs::Error) -> QuorixError {
    let (line, col) = line_col_at(input, err.offset());
    QuorixError::Parsing {
        reason: err.to_string(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

fn geo_point_failed(
    index_name: &str,
    full_path: &str,
    cause: Box<quorix_common::CausedBy>,
) -> QuorixError {
    QuorixError::MapperParsing {
        reason: format!("failed to parse field [{full_path}] of type [geo_point]"),
        index: Some(index_name.to_owned()),
        caused_by: Some(cause),
    }
}

fn mapper_err(index_name: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        reason: reason.into(),
        index: Some(index_name.to_owned()),
        caused_by: None,
    }
}

/// A completion field value the mapper rejects; the reason sits in the cause like in OpenSearch.
fn completion_failed(index_name: &str, cause_type: &str, cause: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        reason: "failed to parse".to_owned(),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(quorix_common::CausedBy::new(cause_type, cause))),
    }
}

/// The first `max` UTF-16 units of `input`; a surrogate pair is never split.
fn truncate_utf16(input: &str, max: usize) -> String {
    let mut units = 0;
    let mut end = input.len();
    for (at, c) in input.char_indices() {
        if units >= max {
            end = at;
            break;
        }
        units += c.len_utf16();
    }
    input[..end].to_owned()
}

fn completion_illegal(index_name: &str, cause: impl Into<String>) -> QuorixError {
    completion_failed(index_name, "illegal_argument_exception", cause)
}

fn sax_token_name(node: SaxNode) -> &'static str {
    match node {
        SaxNode::Null => "VALUE_NULL",
        SaxNode::Bool(_) => "VALUE_BOOLEAN",
        SaxNode::Number(_) => "VALUE_NUMBER",
        SaxNode::Str(_) => "VALUE_STRING",
        SaxNode::Array { .. } => "START_ARRAY",
        SaxNode::Object { .. } => "START_OBJECT",
    }
}

fn strict_err(
    index_name: &str,
    mode: DynamicMappingMode,
    leaf_key: &str,
    parent_ctx: &str,
) -> QuorixError {
    let mode = mode.as_str();
    QuorixError::StrictDynamicMapping {
        reason: format!(
            "mapping set to {mode}, dynamic introduction of [{leaf_key}] within [{parent_ctx}] is not allowed"
        ),
        index: Some(index_name.to_owned()),
    }
}

fn join_path(parent: &str, leaf: &str) -> String {
    if parent.is_empty() {
        leaf.to_owned()
    } else {
        let mut out = String::with_capacity(parent.len() + 1 + leaf.len());
        out.push_str(parent);
        out.push('.');
        out.push_str(leaf);
        out
    }
}

#[inline]
fn is_float_lexical(raw: &str) -> bool {
    raw.as_bytes()
        .iter()
        .any(|&b| matches!(b, b'.' | b'e' | b'E'))
}

fn is_strict_numeric_literal(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    if bytes[pos] == b'-' {
        pos += 1;
        if pos >= bytes.len() {
            return false;
        }
    }
    let int_start = pos;
    if bytes[pos] == b'0' {
        pos += 1;
        if pos < bytes.len() && bytes[pos].is_ascii_digit() {
            return false;
        }
    } else if bytes[pos].is_ascii_digit() {
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
    } else {
        return false;
    }
    if pos == int_start {
        return false;
    }

    if pos < bytes.len() && bytes[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == frac_start {
            return false;
        }
    }

    if pos < bytes.len() && matches!(bytes[pos], b'e' | b'E') {
        pos += 1;
        if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
            pos += 1;
        }
        let exp_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == exp_start {
            return false;
        }
    }

    pos == bytes.len() && s.parse::<f64>().is_ok_and(f64::is_finite)
}

fn parse_i64_from_number(raw: &str, coerce: bool) -> Option<i64> {
    if !is_float_lexical(raw) {
        return raw.parse::<i64>().ok();
    }
    if !coerce {
        return None;
    }
    let f = raw.parse::<f64>().ok()?.trunc();
    if !f.is_finite() || f < (i64::MIN as f64) || f >= 9_223_372_036_854_775_808.0 {
        return None;
    }
    Some(f as i64)
}

fn parse_i64_from_str(s: &str) -> Option<i64> {
    if !is_strict_numeric_literal(s) {
        return None;
    }
    parse_i64_from_number(s, true)
}

/// The unsigned 64 bit value of a decimal literal, read exactly like Java's `BigDecimal`. A
/// fraction is cut off with `coerce` and refused without it; values beyond the range of an
/// unsigned long give `None`.
fn parse_u64_from_number(raw: &str, coerce: bool) -> Option<u64> {
    let (value, fraction) = quorix_common::decimal::truncated_decimal(raw)?;
    if fraction && !coerce {
        return None;
    }
    u64::try_from(value).ok()
}

fn parse_u64_from_str(s: &str) -> Option<u64> {
    parse_u64_from_number(s, true)
}

fn parse_finite_f64_str(s: &str) -> Option<f64> {
    if !is_strict_numeric_literal(s) {
        return None;
    }
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Widens a parsed `half_float` / `rank_feature` value; `half_float` is first rounded to binary16
/// precision (and rejected when it overflows that range) so doc values, sort values, and cursors
/// all agree on the stored value.
fn finish_half_or_rank(field_type: FieldType, v: f32) -> Option<f64> {
    if field_type == FieldType::HalfFloat {
        let q = quantize_half_float(v);
        return q.is_finite().then(|| f64::from(q));
    }
    if field_type == FieldType::RankFeature && v < f32::MIN_POSITIVE {
        return None;
    }
    Some(f64::from(v))
}

/// Builds the emitted value of a `half_float` / `rank_feature` scalar. A `rank_feature` becomes
/// a one-entry sparse feature keyed by its own path, with the reciprocal stored when the field
/// has `positive_score_impact: false`.
fn rank_or_half_value<'a>(
    full_path: &str,
    field: &FieldMapping,
    v: f32,
    widened: f64,
) -> MappedValue<'a> {
    if field.field_type != FieldType::RankFeature {
        return MappedValue::Double(widened);
    }
    let stored = if field_positive_score_impact(field) {
        v
    } else {
        (1.0 / v).max(f32::MIN_POSITIVE)
    };
    MappedValue::Sparse(vec![(Cow::Owned(full_path.to_owned()), stored)])
}

fn parse_finite_f32_str(s: &str) -> Option<f32> {
    if !is_strict_numeric_literal(s) {
        return None;
    }
    s.parse::<f32>().ok().filter(|v| v.is_finite())
}

/// Epoch nanoseconds of a `date_nanos` value read with the mapped `format`. Numbers are epoch
/// milliseconds by default, and instants before 1970 cannot be stored.
/// The reason of a text that reads as a date but lies outside the nanosecond range.
fn nanos_out_of_range(text: &str, format: Option<&str>) -> Option<String> {
    let format = format.unwrap_or("strict_date_optional_time_nanos||epoch_millis");
    let (low, _) = parse_date_format_bounds(text, format)?;
    if (0..=i128::from(i64::MAX)).contains(&low) {
        return None;
    }
    let seconds = i64::try_from(low.div_euclid(1_000_000_000)).ok()?;
    let nanos = low.rem_euclid(1_000_000_000);
    let days = seconds.div_euclid(86_400);
    let day_seconds = seconds.rem_euclid(86_400);
    let (year, month, day) = crate::star_tree::format::civil_from_days(days);
    let sign = if year > 9999 { "+" } else { "" };
    let mut when = format!(
        "{sign}{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        day_seconds / 3600,
        day_seconds / 60 % 60,
        day_seconds % 60
    );
    if nanos != 0 {
        let fraction = format!("{nanos:09}");
        let digits = if nanos % 1_000_000 == 0 {
            3
        } else if nanos % 1_000 == 0 {
            6
        } else {
            9
        };
        when.push('.');
        when.push_str(&fraction[..digits]);
    }
    let side = if low < 0 {
        "before the epoch in 1970"
    } else {
        "after 2262-04-11T23:47:16.854775807"
    };
    Some(format!(
        "date[{when}Z] is {side} and cannot be stored in nanosecond resolution"
    ))
}

fn date_nanos_failed(index_name: &str, reason: String, cause: String) -> QuorixError {
    QuorixError::MapperParsing {
        reason,
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(quorix_common::CausedBy::new(
            "illegal_argument_exception",
            cause,
        ))),
    }
}

fn read_date_nanos(text: &str, format: Option<&str>) -> Option<i64> {
    read_date_nanos_checked(text, format).ok()
}

/// [`read_date_nanos`] that says why an instant outside of the range of nanoseconds is refused.
fn read_date_nanos_checked(text: &str, format: Option<&str>) -> Result<i64, Option<String>> {
    let format = format.unwrap_or("strict_date_optional_time_nanos||epoch_millis");
    let (ns, _) = parse_date_format_bounds(text, format).ok_or(None)?;
    if ns < 0 {
        return Err(Some(format!(
            "date[{}] is before the epoch in 1970 and cannot be stored in nanosecond resolution",
            instant_text(ns)
        )));
    }
    i64::try_from(ns).map_err(|_| {
        Some(format!(
            "date[{}] is after 2262-04-11T23:47:16.854775807 and cannot be stored in nanosecond resolution",
            instant_text(ns)
        ))
    })
}

/// An instant as `java.time.Instant` prints it: the fraction comes in groups of three digits.
fn instant_text(ns: i128) -> String {
    let seconds = ns.div_euclid(1_000_000_000);
    let nanos = ns.rem_euclid(1_000_000_000);
    let days = i64::try_from(seconds.div_euclid(86_400)).unwrap_or(0);
    let rest = seconds.rem_euclid(86_400);
    let (year, month, day) = crate::star_tree::format::civil_from_days(days);
    let mut text = format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    );
    if nanos != 0 {
        let fraction = if nanos % 1_000_000 == 0 {
            format!("{:03}", nanos / 1_000_000)
        } else if nanos % 1_000 == 0 {
            format!("{:06}", nanos / 1_000)
        } else {
            format!("{nanos:09}")
        };
        text.push('.');
        text.push_str(&fraction);
    }
    text.push('Z');
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_engine_handles_last_key_wins_large_objects_and_numeric_strings() {
        let mut doc = String::from("{");
        for i in 0..24 {
            if i > 0 {
                doc.push(',');
            }
            doc.push_str(&format!(r#""k{i}":{i}"#));
        }
        // Duplicate early key overrides earlier value (last-key-wins via hash table).
        doc.push_str(r#","k0":999,"note":"hello \"world\""}"#);

        let engine = MappingEngine::new();
        let mapping = IndexMapping::new();
        let prep = engine
            .prepare_document("logs", &mapping, 0, doc.as_bytes())
            .expect("prepare large object");

        let k0 = prep
            .fields
            .iter()
            .find(|f| f.field_name == "k0")
            .expect("k0 present");
        assert_eq!(k0.value, MappedValue::Long(999));

        let note = prep
            .fields
            .iter()
            .find(|f| f.field_name == "note")
            .expect("note present");
        assert_eq!(
            note.value,
            MappedValue::Text(Cow::Borrowed(r#"hello "world""#))
        );

        assert!(is_strict_numeric_literal("42"));
        assert!(is_strict_numeric_literal("-3.14e+2"));
        assert!(!is_strict_numeric_literal("NaN"));
        assert!(!is_strict_numeric_literal("Infinity"));
        assert!(!is_strict_numeric_literal("-inf"));
        assert!(!is_strict_numeric_literal("01"));
        assert!(!is_strict_numeric_literal(" 42"));
    }

    #[test]
    fn field_id_registry_assigns_deterministically_from_mapping() {
        let mapping = IndexMapping::new().with_fields(BTreeMap::from([
            (
                "title".to_owned(),
                FieldMapping::new("title", FieldType::Text).with_sub_field(
                    FieldMapping::new("keyword", FieldType::Keyword).with_ignore_above(256),
                ),
            ),
            (
                "count".to_owned(),
                FieldMapping::new("count", FieldType::Long),
            ),
        ]));
        let mut reg = FieldIdRegistry::from_mapping(&mapping);
        assert_eq!(reg.len(), 3);
        assert_eq!(reg.get("count"), Some(FieldId::new(0)));
        assert_eq!(reg.get("title"), Some(FieldId::new(1)));
        assert_eq!(reg.get("title.keyword"), Some(FieldId::new(2)));
        assert_eq!(reg.name_of(FieldId::new(2)), Some("title.keyword"));
        assert_eq!(reg.get_or_assign("extra"), FieldId::new(3));
        assert_eq!(reg.get_or_assign("title"), FieldId::new(1));
    }

    #[test]
    fn a_seeded_registry_keeps_the_ids_of_stored_segments() {
        let mapping = IndexMapping::new().with_fields(BTreeMap::from([
            ("pad".to_owned(), FieldMapping::new("pad", FieldType::Text)),
            ("w".to_owned(), FieldMapping::new("w", FieldType::Long)),
            ("z".to_owned(), FieldMapping::new("z", FieldType::Long)),
        ]));
        // The segments were written with `w` first; the mapping alone would say `pad`.
        let stored = vec![
            (1, "w".to_owned()),
            (2, "pad".to_owned()),
            // Clashes with the entries above and is left out.
            (1, "pad".to_owned()),
            (5, "w".to_owned()),
        ];
        let reg = FieldIdRegistry::seeded(&stored, &mapping);
        assert_eq!(reg.get("w"), Some(FieldId::new(1)));
        assert_eq!(reg.get("pad"), Some(FieldId::new(2)));
        // A field no segment knows gets an id above every stored one.
        assert_eq!(reg.get("z"), Some(FieldId::new(3)));
        assert_eq!(reg.name_of(FieldId::new(2)), Some("pad"));
    }

    #[test]
    fn repeated_path_values_keep_emission_order_and_mark_multi_valued() {
        let engine = MappingEngine::new();
        let mapping = IndexMapping::new();
        let prep = engine
            .prepare_document(
                "logs",
                &mapping,
                0,
                br#"{"tags":["a","b","c"],"n":1,"user.name":"x","user":{"age":3}}"#,
            )
            .expect("prepare");
        let names: Vec<&str> = prep.fields.iter().map(|f| f.field_name.as_str()).collect();
        assert_eq!(
            names,
            [
                "tags",
                "tags.keyword",
                "tags",
                "tags.keyword",
                "tags",
                "tags.keyword",
                "n",
                "user.name",
                "user.name.keyword",
                "user.age"
            ]
        );
        let delta = prep.discovered_delta.expect("staged fields");
        let tags = delta
            .fields
            .iter()
            .find(|f| f.name == "tags")
            .expect("tags staged");
        assert!(tags.multi_valued);
        let n = delta
            .fields
            .iter()
            .find(|f| f.name == "n")
            .expect("n staged");
        assert!(!n.multi_valued);
    }

    #[test]
    fn arrays_in_a_flat_object_below_an_object_change_no_mapping() {
        let mapping = crate::parse_create_index_mapping(
            "logs",
            br#"{"mappings":{"properties":{"issue":{"properties":{
                "labels":{"type":"flat_object"},"tag":{"type":"keyword"}}}}}}"#,
        )
        .expect("mapping");
        let prepare = |body: &[u8]| {
            MappingEngine::new()
                .prepare_document("logs", &mapping, 0, body)
                .expect("prepare")
                .discovered_delta
        };
        assert!(
            prepare(br#"{"issue":{"labels":{"a":["x","y"],"b":[["x","y"],["z"]]}}}"#).is_none()
        );
        assert!(prepare(br#"{"issue":{"labels":[{"a":"x"},{"a":"y"}]}}"#).is_none());
        let delta = prepare(br#"{"issue":{"tag":["x","y"],"labels":{"a":["x","y"]}}}"#)
            .expect("the keyword is marked");
        let issue = &delta.fields[0];
        assert!(issue.sub_fields["tag"].multi_valued);
        assert!(!issue.sub_fields.contains_key("labels"));
    }

    #[test]
    fn strict_dynamic_error_names_document_root_and_parent_path() {
        let engine = MappingEngine::new();
        let mut mapping = IndexMapping::new();
        mapping.dynamic = DynamicMappingMode::Strict;
        let err = engine
            .prepare_document("logs", &mapping, 0, br#"{"a.b":1}"#)
            .expect_err("strict root");
        assert!(err.to_string().contains("[a] within [_doc]"), "{err}");

        let mapping = IndexMapping::new().with_fields(BTreeMap::from([(
            "o".to_owned(),
            FieldMapping::new("o", FieldType::Object).with_dynamic(DynamicMappingMode::Strict),
        )]));
        let err = engine
            .prepare_document("logs", &mapping, 0, br#"{"o":{"x":1}}"#)
            .expect_err("strict object");
        assert!(err.to_string().contains("[x] within [o]"), "{err}");
    }
}
