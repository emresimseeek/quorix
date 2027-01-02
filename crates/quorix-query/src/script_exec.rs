//! Painless script execution bridge for queries, scoring, sorting, and aggregations.
//!
//! Provides:
//! - [`ScriptSpec`] & [`ScriptParam`]: zero-DOM script specification shared by `quorix-query`,
//!   `quorix-agg`, and `quorix-search`.
//! - [`SegmentDocValuesBridge`]: fail-closed [`DocValuesProvider`] backed by [`ScopedDocValues`]
//!   and [`EffectiveLiveDocs`]. Denied FLS fields are never opened and non-live/DLS-excluded
//!   documents always expose empty views.
//! - [`CompiledSearchScript`]: unified Tier-0 bytecode VM / Tier-1 Cranelift JIT runner with
//!   automatic promotion when `live_doc_count > DEFAULT_PROMOTION_DOC_THRESHOLD` (1,000 docs),
//!   transparent fallback to Tier-0 for unsupported JIT constructs, and a reusable [`ScriptArena`]
//!   reset per document for zero per-doc heap churn.
//! - Vector scoring helpers (`cosineSimilarity`, `dotProduct`, `l2norm`) usable inside
//!   `script_score` queries.

#![deny(unsafe_code)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    BitsetView, CancellationToken, EffectiveLiveDocs, QuorixError, QuorixResult, SecurityContext,
};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_painless::{
    CompiledBytecode, CompiledTier1, DEFAULT_PROMOTION_DOC_THRESHOLD, DefValue, DocValuesFieldKind,
    DocValuesProvider, DocValuesRef, GeoPoint as PainlessGeoPoint, InvocationTracker,
    SCRIPT_ARENA_MAX_CHUNKS, ScriptArena, ScriptContext, Tier0Inputs, Tier0Vm, Tier1JitEngine,
    ValueTag, compile_tier0,
};
use serde::{Deserialize, Serialize};

use crate::script_direct::DirectScript;
use crate::source_hydrate::{MaskValueFn, bind_params_source, script_references_source};
use crate::term_statistics;

/// Default script language when `lang` is omitted.
pub const DEFAULT_SCRIPT_LANG: &str = "painless";

/// Internal prefix for synthetic parameter bindings produced by vector helper rewriting.
const VEC_HELPER_PARAM_PREFIX: &str = "__qvec_";

/// Typed, non-DOM script parameter value carried across query, agg, and search APIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(untagged)]
pub enum ScriptParam {
    /// JSON `null`.
    #[default]
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 double.
    Float(f64),
    /// UTF-8 string.
    String(String),
    /// Dense float vector (e.g. `params.query_value` for `cosineSimilarity` / `dotProduct`).
    FloatArray(Vec<f32>),
    /// Arbitrary heterogeneous list.
    Array(Vec<ScriptParam>),
    /// Ordered string-keyed map.
    Object(BTreeMap<String, ScriptParam>),
}

impl ScriptParam {
    /// Returns this parameter as `f64` if numeric.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this parameter as a vector of `f64` values if it is a float array or numeric array.
    #[must_use]
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            Self::FloatArray(vals) => Some(vals.iter().map(|&v| f64::from(v)).collect()),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.as_f64()?);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Materializes this parameter into the given [`ScriptArena`] as a 16-byte [`DefValue`].
    pub fn to_def_value(&self, arena: &mut ScriptArena) -> QuorixResult<DefValue> {
        match self {
            Self::Null => Ok(DefValue::null()),
            Self::Bool(b) => Ok(DefValue::from_bool(*b)),
            Self::Int(i) => Ok(DefValue::from_i64(*i)),
            Self::Float(f) => Ok(DefValue::from_f64(*f)),
            Self::String(s) => arena.alloc_str(s).map_err(map_script_err),
            Self::FloatArray(vals) => {
                let list = arena.alloc_list().map_err(map_script_err)?;
                let handle = list.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "allocated script list missing chunk handle".to_owned(),
                    caused_by: None,
                })?;
                for &v in vals {
                    arena
                        .list_push(handle, DefValue::from_f64(f64::from(v)))
                        .map_err(map_script_err)?;
                }
                Ok(list)
            }
            Self::Array(items) => {
                let list = arena.alloc_list().map_err(map_script_err)?;
                let handle = list.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "allocated script list missing chunk handle".to_owned(),
                    caused_by: None,
                })?;
                for item in items {
                    let dv = item.to_def_value(arena)?;
                    arena.list_push(handle, dv).map_err(map_script_err)?;
                }
                Ok(list)
            }
            Self::Object(map) => {
                let m = arena.alloc_map().map_err(map_script_err)?;
                let handle = m.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "allocated script map missing chunk handle".to_owned(),
                    caused_by: None,
                })?;
                for (k, v) in map {
                    let key_dv = arena.alloc_str(k).map_err(map_script_err)?;
                    let val_dv = v.to_def_value(arena)?;
                    arena
                        .map_insert(handle, key_dv, val_dv)
                        .map_err(map_script_err)?;
                }
                Ok(m)
            }
        }
    }
}

/// Canonical OpenSearch script specification (`source`, `lang`, `params`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptSpec {
    /// Inline Painless source expression or statement block.
    pub source: String,
    /// Script language (only `"painless"` is supported).
    #[serde(default = "default_lang")]
    pub lang: String,
    /// Named parameters exposed via `params.<name>`.
    #[serde(default)]
    pub params: BTreeMap<String, ScriptParam>,
}

fn default_lang() -> String {
    DEFAULT_SCRIPT_LANG.to_owned()
}

impl Default for ScriptSpec {
    fn default() -> Self {
        Self {
            source: String::new(),
            lang: default_lang(),
            params: BTreeMap::new(),
        }
    }
}

impl ScriptSpec {
    /// Creates an inline Painless script with empty `params`.
    #[must_use]
    pub fn painless(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            lang: default_lang(),
            params: BTreeMap::new(),
        }
    }

    /// Inserts a named parameter and returns `self`.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: ScriptParam) -> Self {
        self.params.insert(name.into(), value);
        self
    }

    /// Validates that `lang` is `"painless"` (or `"knn"` with `"knn_score"`) and `source` is non-empty.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.lang.eq_ignore_ascii_case("knn") && self.source.trim() == "knn_score" {
            return Ok(());
        }
        if !self.lang.eq_ignore_ascii_case(DEFAULT_SCRIPT_LANG)
            && !self
                .lang
                .eq_ignore_ascii_case(crate::expression_lang::EXPRESSION_LANG)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "script_lang not supported [{}]; only [painless] is supported",
                    self.lang
                ),
            });
        }
        if self.source.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "script source must not be empty".to_owned(),
            });
        }
        Ok(())
    }
}

/// Materialized value returned from a Painless script execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(untagged)]
pub enum ScriptValue {
    /// `null` / void.
    #[default]
    Null,
    /// Boolean result.
    Bool(bool),
    /// Signed 64-bit integer result.
    Int(i64),
    /// Double-precision floating-point result.
    Float(f64),
    /// UTF-8 string result.
    String(String),
    /// List result.
    Array(Vec<ScriptValue>),
    /// Map result.
    Object(BTreeMap<String, ScriptValue>),
}

impl ScriptValue {
    /// Converts this value to `f64` when numeric (or `None` otherwise).
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Converts this value to `bool` when boolean.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Converts this value to a string representation suitable for `_script` string sorting.
    #[must_use]
    pub fn to_sort_string(&self) -> Option<String> {
        match self {
            Self::Null => None,
            Self::String(s) => Some(s.clone()),
            Self::Bool(b) => Some(b.to_string()),
            Self::Int(i) => Some(i.to_string()),
            Self::Float(f) => Some(f.to_string()),
            Self::Array(_) | Self::Object(_) => None,
        }
    }

    /// Decodes a [`DefValue`] backed by `arena` into an owned [`ScriptValue`]. A list or map
    /// that a script made has to pass [`ensure_walkable`] first.
    #[must_use]
    pub fn from_def_value(value: DefValue, arena: &ScriptArena) -> Self {
        match value.tag() {
            ValueTag::Null => Self::Null,
            ValueTag::Bool => Self::Bool(value.as_bool().unwrap_or(false)),
            ValueTag::I32 | ValueTag::I64 => Self::Int(value.as_i64().unwrap_or(0)),
            ValueTag::F64 => Self::Float(value.as_f64().unwrap_or(0.0)),
            ValueTag::Str => value
                .as_chunk_ref()
                .and_then(|h| arena.get_str(h))
                .map_or(Self::Null, |s| Self::String(s.to_owned())),
            ValueTag::List => {
                let Some(handle) = value.as_chunk_ref() else {
                    return Self::Array(Vec::new());
                };
                let len = arena.list_len(handle).unwrap_or(0);
                let mut out = Vec::with_capacity(len as usize);
                for idx in 0..len {
                    if let Some(item) = arena.list_get(handle, idx) {
                        out.push(Self::from_def_value(item, arena));
                    }
                }
                Self::Array(out)
            }
            ValueTag::Map => {
                let Some(handle) = value.as_chunk_ref() else {
                    return Self::Object(BTreeMap::new());
                };
                let mut out = BTreeMap::new();
                if let Some(entries) = arena.map_entries(handle) {
                    for (k, v) in entries {
                        let key = match Self::from_def_value(k, arena) {
                            Self::String(s) => s,
                            Self::Int(i) => i.to_string(),
                            Self::Float(f) => f.to_string(),
                            Self::Bool(b) => b.to_string(),
                            _ => continue,
                        };
                        out.insert(key, Self::from_def_value(v, arena));
                    }
                }
                Self::Object(out)
            }
            _ => Self::Null,
        }
    }

    /// Encodes this value into `arena` as a [`DefValue`].
    pub fn to_def_value(&self, arena: &mut ScriptArena) -> QuorixResult<DefValue> {
        match self {
            Self::Null => Ok(DefValue::null()),
            Self::Bool(b) => Ok(DefValue::from_bool(*b)),
            Self::Int(i) => Ok(DefValue::from_i64(*i)),
            Self::Float(f) => Ok(DefValue::from_f64(*f)),
            Self::String(s) => arena.alloc_str(s).map_err(map_script_err),
            Self::Array(items) => {
                let list = arena.alloc_list().map_err(map_script_err)?;
                let handle = list.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "allocated script list missing chunk handle".to_owned(),
                    caused_by: None,
                })?;
                for item in items {
                    let dv = item.to_def_value(arena)?;
                    arena.list_push(handle, dv).map_err(map_script_err)?;
                }
                Ok(list)
            }
            Self::Object(map) => {
                let m = arena.alloc_map().map_err(map_script_err)?;
                let handle = m.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "allocated script map missing chunk handle".to_owned(),
                    caused_by: None,
                })?;
                for (k, v) in map {
                    let key_dv = arena.alloc_str(k).map_err(map_script_err)?;
                    let val_dv = v.to_def_value(arena)?;
                    arena
                        .map_insert(handle, key_dv, val_dv)
                        .map_err(map_script_err)?;
                }
                Ok(m)
            }
        }
    }
}

/// Converts a `sonic_rs::Value` (parse-time only!) to a [`ScriptParam`].
#[must_use]
pub fn script_param_from_json(value: &sonic_rs::Value) -> ScriptParam {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    if value.is_null() {
        return ScriptParam::Null;
    }
    if let Some(b) = value.as_bool() {
        return ScriptParam::Bool(b);
    }
    if let Some(i) = value.as_i64() {
        return ScriptParam::Int(i);
    }
    if let Some(f) = value.as_f64() {
        return ScriptParam::Float(f);
    }
    if let Some(s) = value.as_str() {
        return ScriptParam::String(s.to_owned());
    }
    if let Some(arr) = value.as_array() {
        // Detect dense numeric arrays as FloatArray for fast k-NN vector params.
        let mut all_numeric = !arr.is_empty();
        let mut floats = Vec::with_capacity(arr.len());
        for item in arr.iter() {
            if let Some(f) = item.as_f64() {
                floats.push(f as f32);
            } else if let Some(i) = item.as_i64() {
                floats.push(i as f32);
            } else {
                all_numeric = false;
                break;
            }
        }
        if all_numeric {
            return ScriptParam::FloatArray(floats);
        }
        return ScriptParam::Array(arr.iter().map(script_param_from_json).collect());
    }
    if let Some(obj) = value.as_object() {
        let mut map = BTreeMap::new();
        for (k, v) in obj.iter() {
            map.insert(k.to_owned(), script_param_from_json(v));
        }
        return ScriptParam::Object(map);
    }
    ScriptParam::Null
}

/// Parses an OpenSearch `script` JSON string or object (`{"source": ..., "lang": ..., "params": ...}`).
pub fn parse_script_spec_json(value: &sonic_rs::Value) -> QuorixResult<ScriptSpec> {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    if let Some(src) = value.as_str() {
        let spec = ScriptSpec::painless(src);
        spec.validate()?;
        return Ok(spec);
    }
    let Some(obj) = value.as_object() else {
        return Err(QuorixError::IllegalArgument {
            reason: "script must be a string or an object".to_owned(),
        });
    };
    let mut spec = ScriptSpec::default();
    for (k, v) in obj.iter() {
        match k {
            "source" | "inline" => {
                let s = v.as_str().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("script [{k}] must be a string"),
                })?;
                spec.source = s.to_owned();
            }
            "lang" => {
                let s = v.as_str().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "script [lang] must be a string".to_owned(),
                })?;
                spec.lang = s.to_owned();
            }
            "params" => {
                let Some(params_obj) = v.as_object() else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "script [params] must be an object".to_owned(),
                    });
                };
                for (pk, pv) in params_obj.iter() {
                    spec.params
                        .insert(pk.to_owned(), script_param_from_json(pv));
                }
            }
            "id" => {
                return Err(QuorixError::IllegalArgument {
                    reason: "stored script [id] execution is not supported in this context"
                        .to_owned(),
                });
            }
            _ => {}
        }
    }
    spec.validate()?;
    Ok(spec)
}

/// Converts a `quorix_index::ColumnKind` to `quorix_painless::DocValuesFieldKind`.
#[must_use]
pub const fn column_kind_to_painless(kind: ColumnKind) -> DocValuesFieldKind {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::NumericU64 => DocValuesFieldKind::NumericLong,
        ColumnKind::NumericF64 => DocValuesFieldKind::NumericDouble,
        ColumnKind::DateMillis => DocValuesFieldKind::DateMillis,
        ColumnKind::Boolean => DocValuesFieldKind::Boolean,
        ColumnKind::SortedKeyword => DocValuesFieldKind::Keyword,
    }
}

/// Reusable decoded per-document value buffers for one field in [`SegmentDocValuesBridge`].
#[derive(Debug, Default)]
struct CachedFieldValues {
    longs: Vec<i64>,
    unsigned: Vec<u64>,
    doubles: Vec<f64>,
    bools: Vec<bool>,
    keywords: Vec<Arc<str>>,
    binaries: Vec<Vec<u8>>,
    geo_points: Vec<PainlessGeoPoint>,
    /// Ordinals of the loaded document.
    ordinals: Vec<u32>,
    /// Texts read last, at the place `ordinal % KEPT_TERMS`.
    terms: Vec<Option<(u32, Arc<str>)>>,
}

/// Terms of a keyword field that are kept while documents are read one after the other.
const KEPT_TERMS: usize = 64;

/// The values of one field of the loaded document.
#[derive(Clone, Copy)]
pub(crate) struct LoadedField<'b> {
    pub(crate) kind: DocValuesFieldKind,
    pub(crate) longs: &'b [i64],
    pub(crate) doubles: &'b [f64],
    pub(crate) bools: &'b [bool],
    /// Sorted and without duplicates.
    pub(crate) keywords: &'b [Arc<str>],
}

impl LoadedField<'_> {
    /// Number of values, or `None` for a kind whose values are not in reach here.
    pub(crate) const fn len(&self) -> Option<usize> {
        Some(match self.kind {
            DocValuesFieldKind::NumericLong
            | DocValuesFieldKind::DateMillis
            | DocValuesFieldKind::DateNanos => self.longs.len(),
            DocValuesFieldKind::NumericDouble => self.doubles.len(),
            DocValuesFieldKind::Boolean => self.bools.len(),
            DocValuesFieldKind::Keyword => self.keywords.len(),
            _ => return None,
        })
    }
}

impl CachedFieldValues {
    fn clear(&mut self) {
        self.longs.clear();
        self.unsigned.clear();
        self.doubles.clear();
        self.bools.clear();
        self.keywords.clear();
        self.binaries.clear();
        self.geo_points.clear();
    }
}

/// Entry for a single FLS-permitted doc-values field cached by [`SegmentDocValuesBridge`].
struct BridgeFieldEntry<'a> {
    name: String,
    kind: DocValuesFieldKind,
    /// `flat_object` doc values read as `<field>.<leaf value>` in scripts.
    keyword_prefix: Option<String>,
    reader: ScopedDocValues<'a>,
    cache: CachedFieldValues,
    /// Derived fields are known to scripts but read as having no value.
    no_values: bool,
}

impl BridgeFieldEntry<'_> {
    /// Reads the texts of `doc_id`. Documents often share their terms, so the last ones are kept.
    fn load_keywords(&mut self, doc_id: u32) {
        let cache = &mut self.cache;
        if self
            .reader
            .doc_ordinals(doc_id, &mut cache.ordinals)
            .is_err()
        {
            return;
        }
        if cache.terms.is_empty() && !cache.ordinals.is_empty() {
            cache.terms.resize(KEPT_TERMS, None);
        }
        for &ordinal in &cache.ordinals {
            let place = &mut cache.terms[ordinal as usize % KEPT_TERMS];
            if let Some((_, text)) = place.as_ref().filter(|(known, _)| *known == ordinal) {
                cache.keywords.push(Arc::clone(text));
                continue;
            }
            let Ok(Some(raw)) = self.reader.get_term_owned(ordinal) else {
                continue;
            };
            let Ok(text) = String::from_utf8(raw) else {
                continue;
            };
            let text: Arc<str> = match &self.keyword_prefix {
                Some(prefix) => format!("{prefix}{text}").into(),
                None => text.into(),
            };
            *place = Some((ordinal, Arc::clone(&text)));
            cache.keywords.push(text);
        }
        // Doc values hold the terms of a document sorted and once; a mask can change both.
        cache.keywords.sort_unstable();
        cache.keywords.dedup();
    }
}

/// Fail-closed `DocValuesProvider` bridge over a `SegmentReader` + `&SecurityContext`.
///
/// FLS is enforced at construction time (`segment.field_id_by_name(name, sec)` +
/// `segment.doc_values(field_id, sec)`) and DLS is enforced on every [`Self::load_doc`] call
/// via `effective_live_docs.is_live(doc_id)`. Reusable per-field buffers avoid heap allocations
/// on numeric/boolean/date/geo hot scoring loops.
pub struct SegmentDocValuesBridge<'a> {
    index_name: String,
    live_docs: EffectiveLiveDocs<'a>,
    fields: Vec<BridgeFieldEntry<'a>>,
    /// FLS-permitted `constant_keyword` fields that carry one value for every live document.
    constants: Vec<(String, String)>,
    current_doc_live: bool,
    current_doc_id: u32,
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
}

impl<'a> SegmentDocValuesBridge<'a> {
    /// Builds a bridge scoped strictly to `sec` and containing only the FLS-permitted fields
    /// among `field_names`.
    pub fn new(
        segment: &'a dyn SegmentReader,
        sec: &'a SecurityContext,
        field_names: &[String],
    ) -> Self {
        let live_docs = segment.effective_live_docs(sec);
        let constant_map = segment.constant_keywords(sec);
        let mut fields = Vec::with_capacity(field_names.len());
        let mut constants = Vec::new();
        for name in field_names {
            let Some(field_id) = segment.field_id_by_name(name, sec) else {
                // Constant keywords may exist in the mapping without a segment field id.
                if let Some((_, value)) = constant_map.iter().find(|(k, _)| k == name) {
                    constants.push((name.clone(), value.clone()));
                }
                continue;
            };
            let Some(reader) = segment.doc_values(field_id, sec) else {
                if let Some((_, value)) = constant_map.iter().find(|(k, _)| k == name) {
                    constants.push((name.clone(), value.clone()));
                }
                continue;
            };
            let field_type = segment
                .field_info(field_id, sec)
                .map(|fi| fi.field_type.to_string());
            let kind = match (field_type.as_deref(), reader.column_kind()) {
                (Some("geo_point"), _) => DocValuesFieldKind::GeoPoint,
                (Some("binary"), ColumnKind::SortedKeyword) => DocValuesFieldKind::Binary,
                (Some("date_nanos"), ColumnKind::NumericI64) => DocValuesFieldKind::DateNanos,
                (_, ColumnKind::NumericU64) => DocValuesFieldKind::UnsignedLong,
                (_, column) => column_kind_to_painless(column),
            };
            let keyword_prefix = (field_type.as_deref() == Some("flat_object")
                && kind == DocValuesFieldKind::Keyword)
                .then(|| format!("{name}."));
            fields.push(BridgeFieldEntry {
                name: name.clone(),
                kind,
                keyword_prefix,
                reader,
                cache: CachedFieldValues::default(),
                no_values: segment.is_derived_field(field_id),
            });
        }
        Self {
            index_name: "index".to_owned(),
            live_docs,
            fields,
            constants,
            current_doc_live: false,
            current_doc_id: 0,
            segment,
            sec,
        }
    }

    /// Builds a bridge exposing all FLS-permitted doc-values fields in `segment`.
    pub fn all_scoped_fields(segment: &'a dyn SegmentReader, sec: &'a SecurityContext) -> Self {
        let names = segment.scoped_field_names(sec);
        Self::new(segment, sec, &names)
    }

    /// Returns the number of live (and DLS-permitted) documents visible to this bridge.
    #[must_use]
    pub fn live_doc_count(&self) -> u64 {
        u64::from(self.live_docs.count_ones())
    }

    /// Returns `true` if `doc_id` is live and permitted under the active DLS policy.
    #[inline]
    #[must_use]
    pub fn is_live(&self, doc_id: u32) -> bool {
        self.live_docs.is_live(doc_id)
    }

    /// Loads `doc_id`'s values into reusable per-field buffers.
    ///
    /// Returns `false` if `doc_id` is deleted or excluded by DLS (in which case all cached
    /// fields are cleared so scripts observe empty values).
    pub fn load_doc(&mut self, doc_id: u32) -> bool {
        self.current_doc_id = doc_id;
        if !self.live_docs.is_live(doc_id) {
            self.current_doc_live = false;
            for f in &mut self.fields {
                f.cache.clear();
            }
            return false;
        }
        self.current_doc_live = true;
        for f in &mut self.fields {
            f.cache.clear();
            if f.no_values {
                continue;
            }
            if f.kind == DocValuesFieldKind::GeoPoint {
                let base_doc = doc_id & !(1024_u32 - 1);
                let rel = (doc_id - base_doc) as usize;
                let mut words = [0_u64; 16];
                words[rel >> 6] |= 1_u64 << (rel & 63);
                let _ = f
                    .reader
                    .for_each_batch_1024_geo_points(base_doc, &words, |_d, doc_pts| {
                        for &(lat, lon) in doc_pts {
                            f.cache.geo_points.push(PainlessGeoPoint::new(lat, lon));
                        }
                    });
                continue;
            }
            match f.reader.column_kind() {
                ColumnKind::NumericI64 => {
                    if let Ok(iter) = f.reader.iter_doc_values_i64(doc_id) {
                        f.cache.longs.extend(iter);
                    }
                }
                ColumnKind::NumericU64 => {
                    if let Ok(iter) = f.reader.iter_doc_values_u64(doc_id) {
                        f.cache.unsigned.extend(iter);
                    }
                }
                ColumnKind::DateMillis => {
                    if let Ok(iter) = f.reader.iter_doc_values_i64(doc_id) {
                        f.cache.longs.extend(iter);
                    }
                }
                ColumnKind::NumericF64 => {
                    if let Ok(iter) = f.reader.iter_doc_values_f64(doc_id) {
                        f.cache.doubles.extend(iter);
                    }
                }
                ColumnKind::Boolean => {
                    if let Ok(iter) = f.reader.iter_doc_values_bool(doc_id) {
                        f.cache.bools.extend(iter);
                    }
                }
                ColumnKind::SortedKeyword => {
                    f.load_keywords(doc_id);
                    if f.kind == DocValuesFieldKind::Binary {
                        for encoded in &f.cache.keywords {
                            if let Some(decoded) = crate::terms_lookup::base64_decode(encoded) {
                                f.cache.binaries.push(decoded);
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Reads a document's numeric vector (`Vec<f64>`) from an FLS-permitted doc-values field.
    /// Returns `None` if the document is not live/DLS-permitted or the field is absent/denied.
    pub fn read_vector_f64(&self, field: &str) -> Option<Vec<f64>> {
        if !self.current_doc_live {
            return None;
        }
        let entry = self.fields.iter().find(|f| f.name == field)?;
        if !entry.cache.doubles.is_empty() {
            return Some(entry.cache.doubles.clone());
        }
        if !entry.cache.longs.is_empty() {
            return Some(entry.cache.longs.iter().map(|&v| v as f64).collect());
        }
        if !entry.cache.unsigned.is_empty() {
            return Some(entry.cache.unsigned.iter().map(|&v| v as f64).collect());
        }
        None
    }

    /// The values of `name` in the loaded document, or `None` when the document is not visible or
    /// the field has no doc values here. `place` remembers where the field was found.
    #[inline]
    pub(crate) fn loaded_field(&self, name: &str, place: &Cell<usize>) -> Option<LoadedField<'_>> {
        if !self.current_doc_live {
            return None;
        }
        let entry = match self.fields.get(place.get()) {
            Some(entry) if entry.name == name => entry,
            _ => {
                let at = self.fields.iter().position(|entry| entry.name == name)?;
                place.set(at);
                &self.fields[at]
            }
        };
        Some(LoadedField {
            kind: entry.kind,
            longs: &entry.cache.longs,
            doubles: &entry.cache.doubles,
            bools: &entry.cache.bools,
            keywords: &entry.cache.keywords,
        })
    }

    /// Executes `f` with a zero-`unsafe` borrowed [`DocValuesProvider`] view of the currently
    /// loaded document.
    pub fn with_provider<R>(&self, f: impl FnOnce(&dyn DocValuesProvider) -> R) -> R {
        // Borrow keyword `&str` slices only when a keyword field is present and non-empty.
        let kw_slices: Vec<Vec<&str>> = self
            .fields
            .iter()
            .map(|entry| {
                if entry.cache.keywords.is_empty() {
                    Vec::new()
                } else {
                    entry.cache.keywords.iter().map(AsRef::as_ref).collect()
                }
            })
            .collect();
        let bin_slices: Vec<Vec<&[u8]>> = self
            .fields
            .iter()
            .map(|entry| {
                if entry.cache.binaries.is_empty() {
                    Vec::new()
                } else {
                    entry.cache.binaries.iter().map(Vec::as_slice).collect()
                }
            })
            .collect();
        let const_slices: Vec<&str> = self
            .constants
            .iter()
            .map(|(_, value)| value.as_str())
            .collect();
        let view = DocValuesView {
            index_name: &self.index_name,
            fields: &self.fields,
            kw_slices: &kw_slices,
            bin_slices: &bin_slices,
            constants: &self.constants,
            const_slices: &const_slices,
            is_live: self.current_doc_live,
            doc_id: self.current_doc_id,
            segment: self.segment,
            sec: self.sec,
        };
        f(&view)
    }
}

struct DocValuesView<'b, 'a> {
    index_name: &'b str,
    fields: &'b [BridgeFieldEntry<'a>],
    kw_slices: &'b [Vec<&'b str>],
    bin_slices: &'b [Vec<&'b [u8]>],
    constants: &'b [(String, String)],
    const_slices: &'b [&'b str],
    is_live: bool,
    doc_id: u32,
    segment: &'b dyn SegmentReader,
    sec: &'b SecurityContext,
}

impl DocValuesView<'_, '_> {
    /// Statistics of the segment behind the bridge; the term is looked up as written.
    fn statistic(&self, statistic: quorix_painless::TermStatistic, field: &str, term: &str) -> i64 {
        use quorix_painless::TermStatistic as S;
        let Some(field_id) = self.segment.field_id_by_name(field, self.sec) else {
            return 0;
        };
        let to_i64 = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
        match statistic {
            S::SumTotalTermFreq | S::SumDocFreq => {
                let totals = term_statistics::field_totals(self.segment, field_id, self.sec)
                    .unwrap_or_default();
                to_i64(if statistic == S::SumTotalTermFreq {
                    totals.sum_total_term_freq
                } else {
                    totals.sum_doc_freq
                })
            }
            S::DocFreq | S::TotalTermFreq | S::TermFreq => {
                let meta =
                    term_statistics::term_meta(self.segment, field_id, term.as_bytes(), self.sec)
                        .ok()
                        .flatten();
                let Some(meta) = meta else {
                    return 0;
                };
                match statistic {
                    S::DocFreq => i64::from(meta.doc_freq),
                    S::TotalTermFreq => to_i64(term_statistics::total_term_freq(
                        self.segment,
                        field_id,
                        &meta,
                        self.sec,
                    )),
                    _ => {
                        let Some(postings) = self.segment.postings(field_id, self.sec) else {
                            return 0;
                        };
                        let Ok(mut cursor) = postings.open_cursor_from_term_meta(&meta) else {
                            return 0;
                        };
                        if cursor.advance(self.doc_id) == self.doc_id {
                            i64::from(cursor.freq())
                        } else {
                            0
                        }
                    }
                }
            }
        }
    }
}

impl DocValuesProvider for DocValuesView<'_, '_> {
    fn term_statistic(
        &self,
        statistic: quorix_painless::TermStatistic,
        field: &str,
        term: &str,
    ) -> Option<i64> {
        Some(self.statistic(statistic, field, term))
    }

    fn index_name(&self) -> &str {
        self.index_name
    }

    fn current_doc_id(&self) -> i64 {
        i64::from(self.doc_id)
    }

    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        self.fields
            .iter()
            .find(|entry| entry.name == field)
            .map(|entry| entry.kind)
            .or_else(|| {
                self.constants
                    .iter()
                    .any(|(name, _)| name == field)
                    .then_some(DocValuesFieldKind::Keyword)
            })
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        if !self.is_live {
            return None;
        }
        let Some(idx) = self.fields.iter().position(|entry| entry.name == field) else {
            let cidx = self.constants.iter().position(|(name, _)| name == field)?;
            return Some(DocValuesRef::Keyword(&self.const_slices[cidx..=cidx]));
        };
        let entry = &self.fields[idx];
        match entry.kind {
            DocValuesFieldKind::NumericLong => {
                if entry.cache.longs.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::Long(&entry.cache.longs))
                }
            }
            DocValuesFieldKind::NumericDouble => {
                if entry.cache.doubles.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::Double(&entry.cache.doubles))
                }
            }
            DocValuesFieldKind::DateMillis => {
                if entry.cache.longs.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::DateMillis(&entry.cache.longs))
                }
            }
            DocValuesFieldKind::DateNanos => {
                if entry.cache.longs.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::DateNanos(&entry.cache.longs))
                }
            }
            DocValuesFieldKind::UnsignedLong => {
                if entry.cache.unsigned.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::UnsignedLong(&entry.cache.unsigned))
                }
            }
            DocValuesFieldKind::Boolean => {
                if entry.cache.bools.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::Boolean(&entry.cache.bools))
                }
            }
            DocValuesFieldKind::Keyword => {
                let slice = &self.kw_slices[idx];
                if slice.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::Keyword(slice))
                }
            }
            DocValuesFieldKind::Binary => {
                let slice = &self.bin_slices[idx];
                if slice.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::Binary(slice))
                }
            }
            DocValuesFieldKind::GeoPoint => {
                if entry.cache.geo_points.is_empty() {
                    None
                } else {
                    Some(DocValuesRef::GeoPoint(&entry.cache.geo_points))
                }
            }
            DocValuesFieldKind::NumericInt => None,
            DocValuesFieldKind::NumericFloat => None,
            DocValuesFieldKind::Text => None,
        }
    }
}

/// Supported vector similarity helper inside `script_score` expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorHelperKind {
    CosineSimilarity,
    DotProduct,
    L2Norm,
}

#[derive(Debug, Clone)]
struct VectorHelperCall {
    param_key: String,
    kind: VectorHelperKind,
    query_param_name: String,
    doc_field_name: String,
}

/// Fields that `doc[params.<name>]` reads, taken from the string parameters of the script.
fn param_doc_refs(source: &str, params: &BTreeMap<String, ScriptParam>) -> Vec<String> {
    const PREFIX: &str = "doc[params.";
    let mut out = Vec::new();
    let mut rest = source;
    while let Some(at) = rest.find(PREFIX) {
        rest = &rest[at + PREFIX.len()..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if rest[end..].starts_with(']')
            && let Some(ScriptParam::String(field)) = params.get(&rest[..end])
        {
            out.push(field.clone());
        }
    }
    out
}

/// Field names a script reads, including `doc[params.name]` where the param holds the field.
#[must_use]
pub fn script_field_refs(spec: &ScriptSpec) -> Vec<String> {
    let mut fields = extract_doc_field_refs(&spec.source);
    for name in param_doc_refs(&spec.source, &spec.params) {
        if !fields.contains(&name) {
            fields.push(name);
        }
    }
    fields
}

/// Extracts `doc['field']`, `doc["field"]` and `doc.field` field names referenced by a Painless source.
#[must_use]
pub fn extract_doc_field_refs(source: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0;
    while i + 4 < bytes.len() {
        // `doc.name` is shorthand for `doc['name']`.
        if &bytes[i..i + 4] == b"doc."
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
        {
            let start = i + 4;
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start
                && let Ok(name) = std::str::from_utf8(&bytes[start..j])
                && !name.starts_with(|c: char| c.is_ascii_digit())
                && !fields.iter().any(|f| f == name)
            {
                fields.push(name.to_owned());
            }
            i = j.max(i + 1);
            continue;
        }
        if source[i..].starts_with("randomScore(")
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            && let Some(close) = source[i..].find(')')
            && let Some((_, second)) = source[i + 12..i + close].split_once(',')
        {
            let name = second.trim().trim_matches(|c| c == '\'' || c == '"');
            if !name.is_empty() && !fields.iter().any(|f| f == name) {
                fields.push(name.to_owned());
            }
        }
        if &bytes[i..i + 4] == b"doc["
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
        {
            let mut j = i + 4;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'\'' || bytes[j] == b'"') {
                let quote = bytes[j];
                j += 1;
                let start = j;
                while j < bytes.len() && bytes[j] != quote {
                    j += 1;
                }
                if j < bytes.len() {
                    if let Ok(name) = std::str::from_utf8(&bytes[start..j])
                        && !name.is_empty()
                        && !fields.iter().any(|f| f == name)
                    {
                        fields.push(name.to_owned());
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    fields
}

/// Rewrites `cosineSimilarity(params.q, doc['v'])` / `dotProduct(...)` / `l2norm(...)` calls
/// into synthetic `params.__qvec_N` references so the surrounding Painless expression executes
/// through the real VM / Tier-1 JIT.
fn rewrite_vector_helpers(source: &str) -> (String, Vec<VectorHelperCall>) {
    let mut out = String::with_capacity(source.len());
    let mut helpers = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0;
    let patterns: &[(&str, VectorHelperKind)] = &[
        ("cosineSimilarity(", VectorHelperKind::CosineSimilarity),
        ("dotProduct(", VectorHelperKind::DotProduct),
        ("l2norm(", VectorHelperKind::L2Norm),
    ];

    'outer: while i < bytes.len() {
        for &(pat, kind) in patterns {
            if source[i..].starts_with(pat)
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            {
                let args_start = i + pat.len();
                let mut depth = 1usize;
                let mut j = args_start;
                while j < bytes.len() && depth > 0 {
                    match bytes[j] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                if depth == 0 {
                    let args_str = &source[args_start..j - 1];
                    if let Some((arg1, arg2)) = args_str.split_once(',')
                        && let (Some(q_param), Some(field)) = (
                            parse_param_ref(arg1.trim()),
                            parse_doc_or_str_field(arg2.trim()),
                        )
                    {
                        let param_key = format!("{VEC_HELPER_PARAM_PREFIX}{}", helpers.len());
                        out.push_str("params.");
                        out.push_str(&param_key);
                        helpers.push(VectorHelperCall {
                            param_key,
                            kind,
                            query_param_name: q_param,
                            doc_field_name: field,
                        });
                        i = j;
                        continue 'outer;
                    }
                }
            }
        }
        let ch = source[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, helpers)
}

fn parse_param_ref(arg: &str) -> Option<String> {
    if let Some(rest) = arg.strip_prefix("params.") {
        let name = rest.trim();
        if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Some(name.to_owned());
        }
    }
    None
}

fn parse_doc_or_str_field(arg: &str) -> Option<String> {
    let trimmed = arg.trim();
    if let Some(inner) = trimmed
        .strip_prefix("doc[")
        .and_then(|s| s.strip_suffix(']'))
    {
        return strip_quotes(inner.trim());
    }
    strip_quotes(trimmed)
}

fn strip_quotes(s: &str) -> Option<String> {
    let inner = s
        .strip_prefix('\'')
        .and_then(|r| r.strip_suffix('\''))
        .or_else(|| s.strip_prefix('"').and_then(|r| r.strip_suffix('"')))?;
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_owned())
    }
}

/// Computes cosine similarity between two equal-length vectors. Returns `0.0` for zero-norm or
/// mismatched inputs.
#[must_use]
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        dot / denom
    }
}

/// Computes dot product between two equal-length vectors. Returns `0.0` on mismatched inputs.
#[must_use]
pub fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Computes Euclidean (`L2`) distance between two equal-length vectors.
#[must_use]
pub fn l2_norm_diff(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum();
    sq.sqrt()
}

/// A score that OpenSearch accepts: finite, and not negative unless `allow_negative`.
fn checked_score(score: f64, allow_negative: bool) -> QuorixResult<f64> {
    if !score.is_finite() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("script_score returned non-finite value: {score}"),
        });
    }
    if !allow_negative && score < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "script score function must not produce negative scores, but got: [{score:?}]"
            ),
        });
    }
    Ok(score)
}

/// Unified Painless runner supporting Tier-0 VM execution, automatic Tier-1 Cranelift JIT
/// promotion over `> 1_000` live docs, and reusable per-doc [`ScriptArena`] memory.
pub struct CompiledSearchScript {
    context: ScriptContext,
    /// Source and language as the request wrote them, for error reports.
    original_source: String,
    lang: String,
    rewritten_source: String,
    params: BTreeMap<String, ScriptParam>,
    referenced_fields: Vec<String>,
    references_source: bool,
    vector_helpers: Vec<VectorHelperCall>,
    /// The script as a plain calculation, when it is one.
    direct: Option<DirectScript>,
    tier0: CompiledBytecode,
    /// Native code is worth its compilation once the script has to run.
    promote: bool,
    tier1: Option<CompiledTier1>,
    tier1_attempted: bool,
    /// Instructions the interpreter has run so far.
    tier0_steps: u64,
    /// `Some(true)` when a referenced field is a date or unsigned type: those values are
    /// objects (`ZonedDateTime`, `BigInteger`) that only Tier-0 models, so Tier-1 is skipped.
    /// `None` until every referenced field has been seen in some segment.
    tier1_blocked: Option<bool>,
    /// Per referenced field: its kind was seen and is safe for Tier-1.
    tier1_field_resolved: Vec<bool>,
    vm: Tier0Vm,
    jit: Tier1JitEngine,
    tracker: InvocationTracker,
    arena: ScriptArena,
    /// The arena with nothing but `params`, and the map in it.
    params_image: Option<(quorix_painless::ArenaImage, DefValue)>,
    used_tier1: bool,
    cancel: Option<CancellationToken>,
}

/// Largest `params` that is kept as an image; a larger one is built for every document.
const PARAMS_IMAGE_MAX: usize = 4096;

/// Interpreted instructions after which a script is compiled to native code, whatever the number
/// of documents.
const PROMOTION_STEPS: u64 = 20_000;

impl CompiledSearchScript {
    /// Compiles `spec` to Tier-0 bytecode immediately.
    pub fn compile(spec: &ScriptSpec, context: ScriptContext) -> QuorixResult<Self> {
        spec.validate()?;
        let source = if spec
            .lang
            .eq_ignore_ascii_case(crate::expression_lang::EXPRESSION_LANG)
        {
            crate::expression_lang::to_painless(&spec.source).map_err(|err| {
                quorix_painless::script_failure(
                    "compile error",
                    &spec.source,
                    &spec.lang,
                    Some(0),
                    Some(quorix_common::CausedBy::new(
                        "parse_exception",
                        match &err {
                            QuorixError::IllegalArgument { reason } => reason.clone(),
                            other => other.to_string(),
                        },
                    )),
                )
            })?
        } else {
            spec.source.clone()
        };
        let (rewritten_source, vector_helpers) = if context == ScriptContext::Score {
            rewrite_vector_helpers(&source)
        } else {
            (source, Vec::new())
        };

        let mut referenced_fields = extract_doc_field_refs(&rewritten_source);
        for name in param_doc_refs(&rewritten_source, &spec.params) {
            if !referenced_fields.contains(&name) {
                referenced_fields.push(name);
            }
        }
        for helper in &vector_helpers {
            if !referenced_fields
                .iter()
                .any(|f| f == &helper.doc_field_name)
            {
                referenced_fields.push(helper.doc_field_name.clone());
            }
        }

        let references_source = script_references_source(&rewritten_source);

        let is_expression = spec
            .lang
            .eq_ignore_ascii_case(crate::expression_lang::EXPRESSION_LANG);
        let tier0 = compile_tier0(rewritten_source.as_str(), context).map_err(|err| {
            if is_expression {
                quorix_painless::script_failure(
                    "compile error",
                    &spec.source,
                    &spec.lang,
                    None,
                    Some(quorix_common::CausedBy::new("parse_exception", &err.reason)),
                )
            } else {
                err.to_script_failure(&spec.source, &spec.lang)
            }
        })?;
        let arena = ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).map_err(map_script_err)?;
        let direct = if vector_helpers.is_empty() && !references_source {
            DirectScript::compile(rewritten_source.as_str(), context, &spec.params)
        } else {
            None
        };

        Ok(Self {
            direct,
            promote: false,
            context,
            original_source: spec.source.clone(),
            lang: spec.lang.to_ascii_lowercase(),
            rewritten_source,
            params: spec.params.clone(),
            referenced_fields,
            references_source,
            vector_helpers,
            tier0,
            tier1: None,
            tier1_attempted: false,
            tier0_steps: 0,
            tier1_blocked: None,
            tier1_field_resolved: Vec::new(),
            vm: Tier0Vm::new(),
            jit: Tier1JitEngine::new(),
            tracker: InvocationTracker::new(),
            arena,
            params_image: None,
            used_tier1: false,
            cancel: None,
        })
    }

    /// Compiles `spec` and immediately promotes to Tier-1 Cranelift JIT when
    /// `live_doc_count > DEFAULT_PROMOTION_DOC_THRESHOLD` (1,000 docs).
    pub fn compile_for_segment(
        spec: &ScriptSpec,
        context: ScriptContext,
        live_doc_count: u64,
    ) -> QuorixResult<Self> {
        let mut compiled = Self::compile(spec, context)?;
        compiled.maybe_promote_tier1(live_doc_count);
        Ok(compiled)
    }

    /// Asks for Tier-1 Cranelift JIT compilation at the next run when `live_doc_count` exceeds
    /// [`DEFAULT_PROMOTION_DOC_THRESHOLD`]. Falls back transparently to Tier-0 if the script
    /// uses a construct unsupported by the JIT backend.
    pub fn maybe_promote_tier1(&mut self, live_doc_count: u64) {
        if live_doc_count > DEFAULT_PROMOTION_DOC_THRESHOLD {
            self.promote = true;
        }
    }

    fn promote_tier1(&mut self) {
        if self.tier1_attempted {
            return;
        }
        self.tier1_attempted = true;
        if let Ok(compiled_t1) = self
            .jit
            .compile(self.rewritten_source.as_str(), self.context)
        {
            self.tier1 = Some(compiled_t1);
            self.tracker.mark_tier1_ready();
        }
    }

    /// Decides once per script (not per document) whether Tier-1 may run against `provider`.
    fn tier1_allowed(&mut self, provider: Option<&dyn DocValuesProvider>) -> bool {
        if self.tier1.is_none() {
            return false;
        }
        match self.tier1_blocked {
            Some(blocked) => !blocked,
            None => {
                let Some(provider) = provider else {
                    return true;
                };
                // Fields already seen in an earlier call are skipped; a field that is absent from
                // the current segment does not block Tier-1 and is looked up again only until
                // some segment has it.
                let mut resolved = std::mem::take(&mut self.tier1_field_resolved);
                resolved.resize(self.referenced_fields.len(), false);
                let mut all_seen = true;
                for (field, seen) in self.referenced_fields.iter().zip(resolved.iter_mut()) {
                    if *seen {
                        continue;
                    }
                    match provider.field_kind(field) {
                        Some(
                            DocValuesFieldKind::DateMillis
                            | DocValuesFieldKind::DateNanos
                            | DocValuesFieldKind::UnsignedLong,
                        ) => {
                            self.tier1_blocked = Some(true);
                            self.tier1_field_resolved = resolved;
                            return false;
                        }
                        Some(_) => *seen = true,
                        None => all_seen = false,
                    }
                }
                self.tier1_field_resolved = resolved;
                if all_seen {
                    self.tier1_blocked = Some(false);
                }
                true
            }
        }
    }

    /// Binds a cooperative cancellation token checked at script entry and every 4,096 loop
    /// iterations in both Tier-0 and Tier-1 JIT.
    pub fn set_cancel(&mut self, cancel: Option<&CancellationToken>) {
        self.cancel = cancel.cloned();
    }

    /// Returns `true` if any invocation executed on the Tier-1 Cranelift JIT backend.
    #[must_use]
    pub const fn used_tier1(&self) -> bool {
        self.used_tier1
    }

    /// Returns the script context (`Score`, `Filter`, `Field`, `Aggs`, etc.).
    #[must_use]
    pub const fn context(&self) -> ScriptContext {
        self.context
    }

    /// Returns the rewritten source passed to the Painless compiler.
    #[must_use]
    pub fn rewritten_source(&self) -> &str {
        &self.rewritten_source
    }

    /// Returns all `doc['field']` names referenced by this script (including vector helpers).
    #[must_use]
    pub fn referenced_fields(&self) -> &[String] {
        &self.referenced_fields
    }

    /// Returns `true` when the script references `params._source` (or `_source`).
    ///
    /// Callers use this to avoid decoding stored `_source` bytes lazily for scripts that only
    /// touch `doc[...]` or static `params`.
    #[must_use]
    pub const fn references_source(&self) -> bool {
        self.references_source
    }

    /// Returns a reference to the script's static `params` map.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, ScriptParam> {
        &self.params
    }

    /// Executes the script once on Tier-0 or Tier-1 with the reusable [`ScriptArena`].
    ///
    /// Resets `self.arena` before allocating `params` and `state`, ensuring zero per-doc heap
    /// growth on repeated calls.
    pub fn eval_on_provider(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: Option<&SecurityContext>,
        score: f32,
        extra_params: &[(String, ScriptParam)],
        state: Option<&ScriptValue>,
    ) -> QuorixResult<ScriptValue> {
        self.eval_on_provider_with_source(
            provider,
            security,
            score,
            extra_params,
            state,
            None,
            None,
        )
    }

    /// Executes the script once on Tier-0 or Tier-1, lazily hydrating `params._source` into the
    /// reusable [`ScriptArena`] **only** when `self.references_source()` is `true` and
    /// `source_bytes` is `Some`. Fail-closed `SecurityContext` FLS and masking are enforced during
    /// hydration.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_on_provider_with_source(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: Option<&SecurityContext>,
        score: f32,
        extra_params: &[(String, ScriptParam)],
        state: Option<&ScriptValue>,
        source_bytes: Option<&[u8]>,
        mask_fn: Option<&MaskValueFn<'_>>,
    ) -> QuorixResult<ScriptValue> {
        let output = self.exec_raw_with_source(
            provider,
            security,
            score,
            extra_params,
            state,
            source_bytes,
            mask_fn,
        )?;
        ensure_walkable(output.value, &self.arena)?;
        Ok(ScriptValue::from_def_value(output.value, &self.arena))
    }

    /// Executes a `derived` field script (calling `emit(...)`) and returns all emitted values.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_derived_with_source(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: Option<&SecurityContext>,
        source_bytes: Option<&[u8]>,
        mask_fn: Option<&MaskValueFn<'_>>,
    ) -> QuorixResult<Vec<ScriptValue>> {
        let output =
            self.exec_raw_with_source(provider, security, 0.0, &[], None, source_bytes, mask_fn)?;
        let mut emitted = Vec::with_capacity(output.emitted.len());
        for dv in output.emitted {
            ensure_walkable(dv, &self.arena)?;
            emitted.push(ScriptValue::from_def_value(dv, &self.arena));
        }
        Ok(emitted)
    }

    /// Resets the arena and puts `params` into it. Without values of the document the map is the
    /// same every time, so it is copied from the first run.
    fn load_params(&mut self, extra: &[(String, ScriptParam)]) -> QuorixResult<DefValue> {
        if !extra.is_empty() {
            self.arena.reset();
            return build_params_map(&mut self.arena, &self.params, extra);
        }
        if let Some((image, params)) = &self.params_image {
            self.arena.restore(image).map_err(map_script_err)?;
            return Ok(*params);
        }
        self.arena.reset();
        let params = build_params_map(&mut self.arena, &self.params, extra)?;
        self.params_image = self
            .arena
            .image(PARAMS_IMAGE_MAX)
            .map(|image| (image, params));
        Ok(params)
    }

    /// Runs the script on native code when it has some, else in the interpreter.
    fn run(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        inputs: &Tier0Inputs<'_>,
    ) -> QuorixResult<quorix_painless::ExecutionOutput> {
        // A script with long loops pays for its compilation on a few documents.
        if self.promote || self.tier0_steps > PROMOTION_STEPS {
            self.promote_tier1();
        }
        let run_tier1 = self.tier1_allowed(provider);
        let mut inputs = inputs.clone();
        if let Some(tok) = &self.cancel {
            inputs.cancel = Some(tok.cancel_flag());
        }
        let native = match &self.tier1 {
            Some(compiled) if run_tier1 => {
                Some(self.jit.execute(compiled, &mut self.arena, &inputs))
            }
            _ => None,
        };
        // The script met a value whose method only the interpreter has. A run that may have
        // changed its state or `ctx` before cannot start again.
        let native = match native {
            Some(Err(quorix_painless::ScriptError::NotInTier1(_)))
                if inputs.state.is_none() && inputs.ctx.is_none() =>
            {
                self.tier1 = None;
                None
            }
            native => native,
        };
        let output = if let Some(result) = native {
            self.used_tier1 = true;
            result.map_err(|err| {
                // Recover the exact bytecode position on the error path when the call has no
                // side effects (no state or ctx map).
                if self.arena.error_offset().is_none()
                    && inputs.state.is_none()
                    && inputs.ctx.is_none()
                    && !matches!(err, quorix_painless::ScriptError::Cancelled)
                {
                    let _ = self.vm.execute(&self.tier0, &mut self.arena, &inputs);
                }
                runtime_failure(
                    &err,
                    &self.original_source,
                    &self.lang,
                    self.arena.error_offset(),
                )
            })?
        } else {
            let output = self
                .vm
                .execute(&self.tier0, &mut self.arena, &inputs)
                .map_err(|err| {
                    runtime_failure(
                        &err,
                        &self.original_source,
                        &self.lang,
                        self.arena.error_offset(),
                    )
                })?;
            self.tier0_steps = self.tier0_steps.saturating_add(output.steps);
            output
        };
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_raw_with_source(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: Option<&SecurityContext>,
        score: f32,
        extra_params: &[(String, ScriptParam)],
        state: Option<&ScriptValue>,
        source_bytes: Option<&[u8]>,
        mask_fn: Option<&MaskValueFn<'_>>,
    ) -> QuorixResult<quorix_painless::ExecutionOutput> {
        let params_dv = self.load_params(extra_params)?;
        if self.references_source
            && let Some(raw_source) = source_bytes
        {
            bind_params_source(&mut self.arena, params_dv, raw_source, security, mask_fn)?;
        }
        let state_dv = match state {
            Some(s) => Some(s.to_def_value(&mut self.arena)?),
            None => None,
        };

        let mut inputs = Tier0Inputs::new().with_score(score).with_params(params_dv);
        if let Some(p) = provider {
            inputs = inputs.with_doc_values(p);
        }
        if let Some(sec) = security {
            inputs = inputs.with_security(sec);
        }
        if let Some(st) = state_dv {
            inputs = inputs.with_state(st);
        }

        self.tracker.record_call();
        self.tracker.record_docs(1);

        let output = self.run(provider, &inputs)?;

        Ok(output)
    }

    /// Evaluates a `script_score` expression on the currently loaded document in `bridge`.
    ///
    /// Rejects negative scores unless `allow_negative` is `true` (matching OpenSearch 3.10).
    pub fn eval_score_on_bridge(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        sec: &SecurityContext,
        base_score: f32,
        allow_negative: bool,
    ) -> QuorixResult<f64> {
        if self
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(QuorixError::TaskCancelled {
                reason: "search task cancelled".to_owned(),
            });
        }
        if let Some(score) = self
            .direct
            .as_mut()
            .filter(|direct| direct.is_worth_trying())
            .and_then(|direct| direct.number(bridge, base_score))
        {
            return checked_score(score, allow_negative);
        }
        let mut extra_params = Vec::with_capacity(self.vector_helpers.len());
        for helper in &self.vector_helpers {
            let Some(query_vec) = self
                .params
                .get(&helper.query_param_name)
                .and_then(ScriptParam::to_f64_vec)
            else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "missing numeric array parameter [{}] for vector helper",
                        helper.query_param_name
                    ),
                });
            };
            let sim = match bridge.read_vector_f64(&helper.doc_field_name) {
                Some(doc_vec) => match helper.kind {
                    VectorHelperKind::CosineSimilarity => cosine_similarity(&query_vec, &doc_vec),
                    VectorHelperKind::DotProduct => dot_product(&query_vec, &doc_vec),
                    VectorHelperKind::L2Norm => l2_norm_diff(&query_vec, &doc_vec),
                },
                None => 0.0,
            };
            extra_params.push((helper.param_key.clone(), ScriptParam::Float(sim)));
        }

        let val = bridge.with_provider(|provider| {
            self.eval_on_provider(Some(provider), Some(sec), base_score, &extra_params, None)
        })?;

        let score = val.as_f64().ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("script_score must return a numeric value, got {val:?}"),
        })?;
        checked_score(score, allow_negative)
    }

    /// Evaluates a boolean `script` filter on the currently loaded document in `bridge`.
    pub fn eval_filter_on_bridge(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        sec: &SecurityContext,
    ) -> QuorixResult<bool> {
        if self
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(QuorixError::TaskCancelled {
                reason: "search task cancelled".to_owned(),
            });
        }
        if let Some(found) = self
            .direct
            .as_mut()
            .filter(|direct| direct.is_worth_trying())
            .and_then(|direct| direct.decision(bridge))
        {
            return Ok(found);
        }
        let val = bridge.with_provider(|provider| {
            self.eval_on_provider(Some(provider), Some(sec), 0.0, &[], None)
        })?;
        val.as_bool().ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("script filter must return a boolean value, got {val:?}"),
        })
    }

    /// Evaluates a `script_fields` / `_script` sort / value-source script on the currently loaded
    /// document in `bridge`.
    pub fn eval_value_on_bridge(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        sec: &SecurityContext,
        base_score: f32,
        state: Option<&ScriptValue>,
    ) -> QuorixResult<ScriptValue> {
        self.eval_value_on_bridge_with_source(bridge, sec, base_score, state, None)
    }

    /// Evaluates a `script_fields` script on the currently loaded document in `bridge`, lazily
    /// hydrating `params._source` when `self.references_source()` is `true` and `source_bytes` is
    /// `Some`.
    pub fn eval_value_on_bridge_with_source(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        sec: &SecurityContext,
        base_score: f32,
        state: Option<&ScriptValue>,
        source_bytes: Option<&[u8]>,
    ) -> QuorixResult<ScriptValue> {
        if self
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(QuorixError::TaskCancelled {
                reason: "search task cancelled".to_owned(),
            });
        }
        if state.is_none()
            && let Some(value) = self
                .direct
                .as_mut()
                .filter(|direct| direct.is_worth_trying())
                .and_then(|direct| direct.value(bridge, base_score))
        {
            return Ok(value);
        }
        bridge.with_provider(|provider| {
            self.eval_on_provider_with_source(
                Some(provider),
                Some(sec),
                base_score,
                &[],
                state,
                source_bytes,
                None,
            )
        })
    }

    /// Evaluates a Painless script without a doc-values provider (e.g. `init_script`,
    /// `combine_script`, `reduce_script`, `bucket_script`, `bucket_selector`).
    pub fn eval_with_params(
        &mut self,
        extra_params: &[(String, ScriptParam)],
        state: Option<&ScriptValue>,
    ) -> QuorixResult<ScriptValue> {
        self.eval_on_provider(None, None, 0.0, extra_params, state)
    }

    /// Executes an aggregation `state`-mutating script (such as `scripted_metric` `init_script`
    /// or `map_script`) and returns the updated `state` [`ScriptValue`].
    pub fn eval_state_mutating(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: Option<&SecurityContext>,
        state: &ScriptValue,
        score: f32,
    ) -> QuorixResult<ScriptValue> {
        self.arena.reset();
        let params_dv = build_params_map(&mut self.arena, &self.params, &[])?;
        let state_dv = state.to_def_value(&mut self.arena)?;

        let mut inputs = Tier0Inputs::new()
            .with_score(score)
            .with_params(params_dv)
            .with_state(state_dv);
        if let Some(p) = provider {
            inputs = inputs.with_doc_values(p);
        }
        if let Some(sec) = security {
            inputs = inputs.with_security(sec);
        }

        self.tracker.record_call();
        self.tracker.record_docs(1);

        self.run(provider, &inputs)?;

        ensure_walkable(state_dv, &self.arena)?;
        Ok(ScriptValue::from_def_value(state_dv, &self.arena))
    }
}

fn build_params_map(
    arena: &mut ScriptArena,
    base: &BTreeMap<String, ScriptParam>,
    extra: &[(String, ScriptParam)],
) -> QuorixResult<DefValue> {
    let m = arena.alloc_map().map_err(map_script_err)?;
    let handle = m.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
        reason: "allocated params map missing chunk handle".to_owned(),
        caused_by: None,
    })?;
    for (k, v) in base {
        let key_dv = arena.alloc_str(k).map_err(map_script_err)?;
        let val_dv = v.to_def_value(arena)?;
        arena
            .map_insert(handle, key_dv, val_dv)
            .map_err(map_script_err)?;
    }
    for (k, v) in extra {
        let key_dv = arena.alloc_str(k).map_err(map_script_err)?;
        let val_dv = v.to_def_value(arena)?;
        arena
            .map_insert(handle, key_dv, val_dv)
            .map_err(map_script_err)?;
    }
    Ok(m)
}

/// Refuses a value that contains itself or that cannot be written out in bounded time.
pub(crate) fn ensure_walkable(value: DefValue, arena: &ScriptArena) -> QuorixResult<()> {
    arena
        .check_walkable(value)
        .map_err(|err| QuorixError::IllegalArgument {
            reason: err.to_string(),
        })
}

/// The `script_exception` of a script that failed while it ran.
pub(crate) fn runtime_failure(
    err: &quorix_painless::ScriptError,
    source: &str,
    lang: &str,
    byte_offset: Option<u32>,
) -> QuorixError {
    if matches!(err, quorix_painless::ScriptError::Cancelled) {
        return QuorixError::TaskCancelled {
            reason: "search task cancelled".to_owned(),
        };
    }
    let offset = byte_offset.and_then(|at| {
        let at = at as usize;
        source.get(..at).map(|head| head.chars().count())
    });
    quorix_painless::script_failure(
        "runtime error",
        source,
        lang,
        offset,
        Some({
            let (kind, reason) = err.java_cause();
            quorix_common::CausedBy::new(kind, reason)
        }),
    )
}

fn map_script_err(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("painless runtime error: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_member_names_are_references() {
        let fields = extract_doc_field_refs(
            "doc.price.value + doc['qty'].value + doc.tags[0] + randomScore(7, '_seq_no')",
        );
        assert_eq!(fields, ["price", "qty", "tags", "_seq_no"]);
    }

    #[test]
    fn vector_math_helpers_compute_expected_values() {
        let a = [1.0, 2.0, 3.0];
        let b = [1.0, 2.0, 3.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-12);
        assert!((dot_product(&a, &b) - 14.0).abs() < 1e-12);
        assert!((l2_norm_diff(&a, &b)).abs() < 1e-12);
        assert!((l2_norm_diff(&[0.0, 0.0], &[3.0, 4.0]) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn rewrite_vector_helpers_replaces_calls() {
        let (rewritten, helpers) =
            rewrite_vector_helpers("cosineSimilarity(params.query_value, doc['vec']) + 1.0");
        assert_eq!(rewritten, "params.__qvec_0 + 1.0");
        assert_eq!(helpers.len(), 1);
        assert_eq!(helpers[0].query_param_name, "query_value");
        assert_eq!(helpers[0].doc_field_name, "vec");
    }

    #[test]
    fn extract_doc_field_refs_deduplicates_fields() {
        let fields = extract_doc_field_refs(
            "doc['weight'].value + doc[\"price\"].value + doc['weight'].value",
        );
        assert_eq!(fields, vec!["weight".to_owned(), "price".to_owned()]);
    }
}
