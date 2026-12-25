//! Text-search mapping parameters (`norms`, `similarity`, `index_options`, `boost`, `fielddata`,
//! `position_increment_gap`, `index_phrases`, `index_prefixes`, ...): parsing, validation, merge
//! rules and the effective values used by indexing and querying.
//!
//! The non-default values of a field are kept as one JSON object under a reserved `meta` key, so
//! the shared `FieldMapping` layout and the segment format stay unchanged.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::error::CausedBy;
use quorix_common::similarity_model::{
    AfterEffect, BasicModel, Distribution, Independence, Lambda, Norm, SimModel, SimStats,
};

use crate::dwpt::{FielddataFilter, TextFieldOptions};
use quorix_common::{FieldMapping, FieldType, QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

/// Reserved `FieldMapping.meta` key holding the serialized [`FieldParams`].
pub const FIELD_META_PARAMS: &str = "__quorix_field_params";

const DEFAULT_PREFIX_MIN: i32 = 2;
const DEFAULT_PREFIX_MAX: i32 = 5;
const FREQ_FILTER_DEFAULT_MAX: f64 = i32::MAX as f64;

/// Names of the parameters handled here.
pub const PARAM_NAMES: [&str; 11] = [
    "norms",
    "similarity",
    "index_options",
    "boost",
    "eager_global_ordinals",
    "fielddata",
    "fielddata_frequency_filter",
    "position_increment_gap",
    "index_phrases",
    "index_prefixes",
    "split_queries_on_whitespace",
];

/// Untyped JSON value of a mapping parameter.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(super) enum RawParam {
    Null(()),
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    Arr(Vec<RawParam>),
    Obj(BTreeMap<String, RawParam>),
}

impl RawParam {
    /// Text of the value the way a Java `toString()` shows it.
    pub(super) fn java_string(&self) -> String {
        match self {
            Self::Null(()) => "null".to_owned(),
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::UInt(u) => u.to_string(),
            Self::Float(f) => format!("{f:?}"),
            Self::Str(s) => s.clone(),
            Self::Arr(items) => format!(
                "[{}]",
                items
                    .iter()
                    .map(Self::java_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Obj(map) => format!(
                "{{{}}}",
                map.iter()
                    .map(|(k, v)| format!("{k}={}", v.java_string()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// Deserializes a present parameter (including an explicit JSON `null`) as `Some`.
pub(super) fn deserialize_some_param<'de, D>(deserializer: D) -> Result<Option<RawParam>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    RawParam::deserialize(deserializer).map(Some)
}

/// Index-time similarity resolved from `index.similarity.*` settings or a built-in name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimilarityKind {
    /// Lucene 10 `BM25Similarity`.
    Bm25,
    /// `BM25Similarity` whose weight carries the `(k1 + 1)` factor.
    LegacyBm25,
    /// `BooleanSimilarity`: the score is the boost.
    Boolean,
    /// One of the models of [`SimModel`].
    Model,
}

/// Resolved similarity of a field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilaritySpec {
    /// Scoring model.
    pub kind: SimilarityKind,
    /// Term-frequency saturation.
    pub k1: f32,
    /// Length normalization strength.
    pub b: f32,
    /// Whether tokens with a zero position increment stay out of the field length.
    pub discount_overlaps: bool,
    /// The model of a `DFR`, `DFI`, `IB` or language model similarity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<SimModel>,
}

impl SimilaritySpec {
    /// Built-in `BM25` with the Lucene defaults.
    pub const BM25: Self = Self {
        kind: SimilarityKind::Bm25,
        k1: 1.2,
        b: 0.75,
        discount_overlaps: true,
        model: None,
    };

    /// Compact text kept in a segment (`BM25:k1=1.2,b=0.75,d=1`, `boolean`, `LegacyBM25:...`).
    #[must_use]
    pub fn to_segment_string(&self) -> String {
        if let Some(model) = &self.model {
            return model.to_segment_string();
        }
        match self.kind {
            SimilarityKind::Boolean | SimilarityKind::Model => "boolean".to_owned(),
            SimilarityKind::Bm25 => format!(
                "BM25:k1={:?},b={:?},d={}",
                self.k1,
                self.b,
                u8::from(self.discount_overlaps)
            ),
            SimilarityKind::LegacyBm25 => format!(
                "LegacyBM25:k1={:?},b={:?},d={}",
                self.k1,
                self.b,
                u8::from(self.discount_overlaps)
            ),
        }
    }

    /// Parses [`Self::to_segment_string`] output; plain `BM25` and unknown text give the default.
    #[must_use]
    pub fn from_segment_string(text: &str) -> Self {
        if let Some(model) = SimModel::from_segment_string(text) {
            return Self {
                kind: SimilarityKind::Model,
                model: Some(model),
                ..Self::BM25
            };
        }
        let (name, rest) = text.split_once(':').unwrap_or((text, ""));
        let kind = match name {
            "boolean" => {
                return Self {
                    kind: SimilarityKind::Boolean,
                    ..Self::BM25
                };
            }
            "LegacyBM25" => SimilarityKind::LegacyBm25,
            _ => SimilarityKind::Bm25,
        };
        let mut spec = Self { kind, ..Self::BM25 };
        for part in rest.split(',') {
            match part.split_once('=') {
                Some(("k1", v)) => spec.k1 = v.parse().unwrap_or(spec.k1),
                Some(("b", v)) => spec.b = v.parse().unwrap_or(spec.b),
                Some(("d", v)) => spec.discount_overlaps = v != "0",
                _ => {}
            }
        }
        spec
    }
}

/// `fielddata_frequency_filter` of a text field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FreqFilter {
    /// Minimum document frequency (fraction below `1`, count otherwise).
    pub min: f64,
    /// Maximum document frequency (fraction below `1`, count otherwise).
    pub max: f64,
    /// Segments with fewer documents are not filtered.
    pub min_segment_size: i32,
}

impl Default for FreqFilter {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: FREQ_FILTER_DEFAULT_MAX,
            min_segment_size: 0,
        }
    }
}

/// `index_prefixes` of a text field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixConfig {
    /// Shortest indexed prefix.
    pub min_chars: i32,
    /// Longest indexed prefix.
    pub max_chars: i32,
}

/// Non-default text-search parameters of one field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FieldParams {
    /// `norms` when it differs from the type default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norms: Option<bool>,
    /// Name of the configured `similarity`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity: Option<String>,
    /// The resolved `similarity`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_spec: Option<SimilaritySpec>,
    /// `index_options` when it differs from the type default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_options: Option<String>,
    /// Query-time `boost`.
    #[serde(skip_serializing_if = "is_one")]
    pub boost: f32,
    /// `eager_global_ordinals`.
    #[serde(skip_serializing_if = "is_false")]
    pub eager_global_ordinals: bool,
    /// `fielddata`.
    #[serde(skip_serializing_if = "is_false")]
    pub fielddata: bool,
    /// `fielddata_frequency_filter` when it differs from the default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fielddata_frequency_filter: Option<FreqFilter>,
    /// `position_increment_gap`; `-1` uses the analyzer.
    #[serde(skip_serializing_if = "is_unset_gap")]
    pub position_increment_gap: i32,
    /// `index_phrases`.
    #[serde(skip_serializing_if = "is_false")]
    pub index_phrases: bool,
    /// `index_prefixes`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_prefixes: Option<PrefixConfig>,
    /// `split_queries_on_whitespace`.
    #[serde(skip_serializing_if = "is_false")]
    pub split_queries_on_whitespace: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_one(v: &f32) -> bool {
    v.to_bits() == 1.0_f32.to_bits()
}
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(v: &bool) -> bool {
    !*v
}
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_unset_gap(v: &i32) -> bool {
    *v == -1
}

impl Default for FieldParams {
    fn default() -> Self {
        Self {
            norms: None,
            similarity: None,
            similarity_spec: None,
            index_options: None,
            boost: 1.0,
            eager_global_ordinals: false,
            fielddata: false,
            fielddata_frequency_filter: None,
            position_increment_gap: -1,
            index_phrases: false,
            index_prefixes: None,
            split_queries_on_whitespace: false,
        }
    }
}

/// How much of a field the inverted index keeps (`index_options`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndexOptionsLevel {
    /// Documents only.
    Docs,
    /// Documents and term frequencies.
    Freqs,
    /// Documents, frequencies and positions.
    Positions,
    /// Documents, frequencies, positions and offsets.
    Offsets,
}

impl IndexOptionsLevel {
    fn parse(text: &str) -> Self {
        match text {
            "docs" => Self::Docs,
            "freqs" => Self::Freqs,
            "offsets" => Self::Offsets,
            _ => Self::Positions,
        }
    }
}

impl FieldParams {
    /// Whether length norms are kept for a field of `field_type`.
    #[must_use]
    pub fn norms_enabled(&self, field_type: FieldType) -> bool {
        self.norms.unwrap_or_else(|| default_norms(field_type))
    }

    /// Effective `index_options` of a field of `field_type`.
    #[must_use]
    pub fn index_options_level(&self, field_type: FieldType) -> IndexOptionsLevel {
        IndexOptionsLevel::parse(
            self.index_options
                .as_deref()
                .unwrap_or_else(|| default_index_options(field_type)),
        )
    }

    /// Whether this field has no non-default parameter.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Returns the text-search parameters stored on `field` (all defaults when none).
#[must_use]
pub fn field_params(field: &FieldMapping) -> FieldParams {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_PARAMS))
        .and_then(|json| serde_json::from_str(json).ok())
        .unwrap_or_default()
}

/// Stores `params` on `field`; an existing entry is overwritten even when `params` is the
/// default so that a merge carries the reset.
pub(super) fn store_params(field: &mut FieldMapping, params: &FieldParams) {
    let had = field
        .meta
        .as_ref()
        .is_some_and(|m| m.contains_key(FIELD_META_PARAMS));
    if params.is_default() && !had {
        return;
    }
    if let Ok(json) = serde_json::to_string(params) {
        field
            .meta
            .get_or_insert_with(BTreeMap::new)
            .insert(FIELD_META_PARAMS.to_owned(), json);
    }
}

fn default_norms(field_type: FieldType) -> bool {
    matches!(field_type, FieldType::Text | FieldType::SearchAsYouType)
}

fn default_index_options(field_type: FieldType) -> &'static str {
    match field_type {
        FieldType::Text | FieldType::SearchAsYouType => "positions",
        _ => "docs",
    }
}

fn allowed_index_options(field_type: FieldType) -> &'static [&'static str] {
    match field_type {
        FieldType::Keyword => &["docs", "freqs"],
        FieldType::MatchOnlyText => &["docs"],
        _ => &["positions", "docs", "freqs", "offsets"],
    }
}

/// Whether the mapper of `field_type` declares the parameter `name`.
fn declares(field_type: FieldType, name: &str) -> bool {
    match field_type {
        FieldType::Text | FieldType::MatchOnlyText => name != "split_queries_on_whitespace",
        FieldType::SearchAsYouType => matches!(name, "norms" | "similarity" | "index_options"),
        FieldType::Keyword => matches!(
            name,
            "norms"
                | "similarity"
                | "index_options"
                | "boost"
                | "eager_global_ordinals"
                | "split_queries_on_whitespace"
        ),
        FieldType::Boolean
        | FieldType::Date
        | FieldType::DateNanos
        | FieldType::IntegerRange
        | FieldType::FloatRange
        | FieldType::LongRange
        | FieldType::DoubleRange
        | FieldType::DateRange
        | FieldType::IpRange => name == "boost",
        _ => false,
    }
}

/// Types whose mapper rejects every parameter it does not declare with the "Mapping definition"
/// message.
fn legacy_unsupported(field_type: FieldType) -> bool {
    matches!(
        field_type,
        FieldType::ConstantKeyword
            | FieldType::FlatObject
            | FieldType::Percolator
            | FieldType::GeoPoint
            | FieldType::GeoShape
            | FieldType::XyPoint
    )
}

/// Types whose mapper reads `boost`, `similarity` and `index_options` as common parameters and
/// checks their values.
fn common_field_params(field_type: FieldType) -> bool {
    matches!(
        field_type,
        FieldType::GeoPoint | FieldType::GeoShape | FieldType::XyPoint
    )
}

fn check_common_param(name: &str, value: &RawParam) -> Result<(), Failure> {
    if matches!(value, RawParam::Null(())) {
        return Err(Failure::mapper(format!(
            "[{name}] must not have a [null] value"
        )));
    }
    match name {
        "boost" => {
            parse_f32(value)?;
        }
        "index_options" => {
            let text = value.java_string();
            if !["docs", "freqs", "positions", "offsets"].contains(&text.as_str()) {
                return Err(Failure::new(
                    "parse_exception",
                    format!("failed to parse index option [{text}]"),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Parameters the mapper parser drops with only a deprecation warning when a type lacks them.
fn silently_dropped(name: &str) -> bool {
    matches!(name, "boost" | "similarity" | "index_options")
}

struct Failure {
    cause_type: &'static str,
    reason: String,
}

impl Failure {
    fn new(cause_type: &'static str, reason: impl Into<String>) -> Self {
        Self {
            cause_type,
            reason: reason.into(),
        }
    }
    fn mapper(reason: impl Into<String>) -> Self {
        Self::new("mapper_parsing_exception", reason)
    }
    fn illegal(reason: impl Into<String>) -> Self {
        Self::new("illegal_argument_exception", reason)
    }
    fn into_error(self, index_name: &str) -> QuorixError {
        QuorixError::MapperParsing {
            reason: format!("Failed to parse mapping [_doc]: {}", self.reason),
            index: Some(index_name.to_owned()),
            caused_by: Some(Box::new(CausedBy::new(self.cause_type, self.reason))),
        }
    }
}

fn parse_bool(value: &RawParam) -> Result<bool, Failure> {
    let text = match value {
        RawParam::Bool(b) => return Ok(*b),
        RawParam::Str(s) if s == "true" => return Ok(true),
        RawParam::Str(s) if s == "false" => return Ok(false),
        other => other.java_string(),
    };
    Err(Failure::illegal(format!(
        "Failed to parse value [{text}] as only [true] or [false] are allowed."
    )))
}

fn number_format(text: &str) -> Failure {
    if text.is_empty() {
        Failure::new("number_format_exception", "empty String")
    } else {
        Failure::new(
            "number_format_exception",
            format!("For input string: \"{text}\""),
        )
    }
}

fn parse_int(value: &RawParam) -> Result<i32, Failure> {
    match value {
        RawParam::Int(i) => {
            i32::try_from(*i).map_err(|_| Failure::new("arithmetic_exception", "integer overflow"))
        }
        RawParam::UInt(_) => Err(Failure::new("arithmetic_exception", "integer overflow")),
        RawParam::Float(f) => {
            if f.fract() != 0.0 {
                return Err(Failure::illegal(format!("{f:?} is not an integer value")));
            }
            if *f > f64::from(i32::MAX) || *f < f64::from(i32::MIN) {
                return Err(Failure::new("arithmetic_exception", "integer overflow"));
            }
            Ok(*f as i32)
        }
        RawParam::Str(s) => s.parse::<i32>().map_err(|_| {
            Failure::new(
                "number_format_exception",
                format!("For input string: \"{s}\""),
            )
        }),
        other => Err(Failure::new(
            "number_format_exception",
            format!("For input string: \"{}\"", other.java_string()),
        )),
    }
}

fn parse_f64(value: &RawParam) -> Result<f64, Failure> {
    match value {
        RawParam::Int(i) => Ok(*i as f64),
        RawParam::UInt(u) => Ok(*u as f64),
        RawParam::Float(f) => Ok(*f),
        RawParam::Str(s) => s.trim().parse::<f64>().map_err(|_| number_format(s)),
        other => Err(number_format(&other.java_string())),
    }
}

fn parse_f32(value: &RawParam) -> Result<f32, Failure> {
    match value {
        RawParam::Int(i) => Ok(*i as f32),
        RawParam::UInt(u) => Ok(*u as f32),
        RawParam::Float(f) => Ok(*f as f32),
        RawParam::Str(s) => s.trim().parse::<f32>().map_err(|_| number_format(s)),
        other => Err(number_format(&other.java_string())),
    }
}

fn parse_object<'a>(
    value: &'a RawParam,
    _name: &str,
) -> Result<&'a BTreeMap<String, RawParam>, Failure> {
    match value {
        RawParam::Obj(map) => Ok(map),
        other => {
            let class = java_class(other);
            Err(Failure::new(
                "class_cast_exception",
                format!(
                    "class {class} cannot be cast to class java.util.Map ({class} and java.util.Map are in module java.base of loader 'bootstrap')"
                ),
            ))
        }
    }
}

fn java_class(value: &RawParam) -> &'static str {
    match value {
        RawParam::Bool(_) => "java.lang.Boolean",
        RawParam::Int(_) => "java.lang.Integer",
        RawParam::UInt(_) => "java.lang.Long",
        RawParam::Float(_) => "java.lang.Double",
        RawParam::Str(_) => "java.lang.String",
        RawParam::Arr(_) => "java.util.ArrayList",
        RawParam::Obj(_) | RawParam::Null(()) => "java.util.LinkedHashMap",
    }
}

fn check_remaining(
    leaf: &str,
    map: &BTreeMap<String, RawParam>,
    allowed: &[&str],
) -> Result<(), Failure> {
    let rest: String = map
        .iter()
        .filter(|(k, _)| !allowed.contains(&k.as_str()))
        .map(|(k, v)| format!(" [{k} : {}]", v.java_string()))
        .collect();
    if rest.is_empty() {
        Ok(())
    } else {
        Err(Failure::mapper(format!(
            "Mapping definition for [{leaf}] has unsupported parameters: {rest}"
        )))
    }
}

/// Where the parameter parser reports a field.
pub(super) struct FieldSite<'a> {
    pub index_name: &'a str,
    pub leaf: &'a str,
    pub field_type: FieldType,
    /// `index` of the mapping (default `true`).
    pub indexed: bool,
}

/// Parses the text-search parameters present in `present` into the incoming [`FieldParams`].
pub(super) fn parse_incoming(
    site: &FieldSite<'_>,
    present: &[(&str, &RawParam)],
) -> QuorixResult<FieldParams> {
    parse_incoming_inner(site, present).map_err(|f| f.into_error(site.index_name))
}

fn parse_incoming_inner(
    site: &FieldSite<'_>,
    present: &[(&str, &RawParam)],
) -> Result<FieldParams, Failure> {
    let ft = site.field_type;
    let mut params = FieldParams::default();
    let mut index_options: Option<String> = None;
    let mut norms: Option<bool> = None;

    for &(name, value) in present {
        if !declares(ft, name) {
            let unsupported = || {
                Failure::mapper(format!(
                    "Mapping definition for [{}] has unsupported parameters:  [{name} : {}]",
                    site.leaf,
                    value.java_string()
                ))
            };
            if matches!(ft, FieldType::Object | FieldType::Nested | FieldType::Alias) {
                return Err(unsupported());
            }
            if legacy_unsupported(ft) && !(common_field_params(ft) && silently_dropped(name)) {
                return Err(unsupported());
            }
            if silently_dropped(name) {
                if common_field_params(ft) {
                    check_common_param(name, value)?;
                }
                continue;
            }
            return Err(Failure::mapper(format!(
                "unknown parameter [{name}] on mapper [{}] of type [{ft}]",
                site.leaf
            )));
        }
        let null = matches!(value, RawParam::Null(()));
        let accepts_null = matches!(name, "similarity" | "index_prefixes");
        if null && !accepts_null {
            return Err(Failure::mapper(format!(
                "[{name}] on mapper [{}] of type [{ft}] must not have a [null] value",
                site.leaf
            )));
        }
        match name {
            "norms" => norms = Some(parse_bool(value)?),
            "similarity" => {
                if !null {
                    params.similarity = Some(value.java_string());
                }
            }
            "index_options" => {
                let text = match value {
                    RawParam::Str(s) => s.clone(),
                    other => other.java_string(),
                };
                index_options = Some(text);
            }
            "boost" => params.boost = parse_f32(value)?,
            "eager_global_ordinals" => params.eager_global_ordinals = parse_bool(value)?,
            "fielddata" => params.fielddata = parse_bool(value)?,
            "fielddata_frequency_filter" => {
                let map = parse_object(value, name)?;
                let min = map.get("min").map_or(Ok(0.0), parse_f64)?;
                let max = map
                    .get("max")
                    .map_or(Ok(FREQ_FILTER_DEFAULT_MAX), parse_f64)?;
                let seg = map.get("min_segment_size").map_or(Ok(0), parse_int)?;
                check_remaining(site.leaf, map, &["min", "max", "min_segment_size"])?;
                let filter = FreqFilter {
                    min,
                    max,
                    min_segment_size: seg,
                };
                params.fielddata_frequency_filter =
                    (filter != FreqFilter::default()).then_some(filter);
            }
            "position_increment_gap" => params.position_increment_gap = parse_int(value)?,
            "index_phrases" => params.index_phrases = parse_bool(value)?,
            "index_prefixes" => {
                if !null {
                    let map = parse_object(value, name)?;
                    let min = map
                        .get("min_chars")
                        .map_or(Ok(DEFAULT_PREFIX_MIN), parse_int)?;
                    let max = map
                        .get("max_chars")
                        .map_or(Ok(DEFAULT_PREFIX_MAX), parse_int)?;
                    check_remaining(site.leaf, map, &["min_chars", "max_chars"])?;
                    if min > max {
                        return Err(Failure::illegal(format!(
                            "min_chars [{min}] must be less than max_chars [{max}]"
                        )));
                    }
                    if min < 1 {
                        return Err(Failure::illegal(format!(
                            "min_chars [{min}] must be greater than zero"
                        )));
                    }
                    if max >= 20 {
                        return Err(Failure::illegal(format!(
                            "max_chars [{max}] must be less than 20"
                        )));
                    }
                    params.index_prefixes = Some(PrefixConfig {
                        min_chars: min,
                        max_chars: max,
                    });
                }
            }
            "split_queries_on_whitespace" => {
                params.split_queries_on_whitespace = parse_bool(value)?;
            }
            _ => {}
        }
    }

    if let Some(text) = index_options.as_deref() {
        let allowed = allowed_index_options(ft);
        if !allowed.contains(&text) {
            return Err(Failure::mapper(format!(
                "Unknown value [{text}] for field [index_options] - accepted values are [{}]",
                allowed.join(", ")
            )));
        }
        if text != default_index_options(ft) {
            params.index_options = Some(text.to_owned());
        }
    }
    if let Some(enabled) = norms {
        if ft == FieldType::MatchOnlyText && enabled {
            return Err(Failure::mapper(
                "Norms cannot be enabled on for match_only_text field",
            ));
        }
        if enabled != default_norms(ft) {
            params.norms = Some(enabled);
        }
    }
    if ft == FieldType::MatchOnlyText {
        if params.index_phrases {
            return Err(Failure::mapper(
                "Index phrases cannot be enabled on for match_only_text field. Use text field instead",
            ));
        }
        if params.index_prefixes.is_some() {
            return Err(Failure::mapper(
                "Index prefixes cannot be enabled on for match_only_text field. Use text field instead",
            ));
        }
    }

    if matches!(ft, FieldType::Text | FieldType::MatchOnlyText) {
        validate_text_build(site, &params)?;
    }
    Ok(params)
}

fn validate_text_build(site: &FieldSite<'_>, params: &FieldParams) -> Result<(), Failure> {
    let ft = site.field_type;
    let level = if site.indexed {
        Some(params.index_options_level(ft))
    } else {
        None
    };
    if params.position_increment_gap != -1 {
        if ft == FieldType::MatchOnlyText {
            if level.is_none() {
                return Err(Failure::illegal(format!(
                    "Cannot set position_increment_gap on field [{}] without indexing enabled",
                    site.leaf
                )));
            }
        } else if level.is_none_or(|l| l < IndexOptionsLevel::Positions) {
            return Err(Failure::illegal(format!(
                "Cannot set position_increment_gap on field [{}] without positions enabled",
                site.leaf
            )));
        }
    }
    if params.index_prefixes.is_some() && !site.indexed {
        return Err(Failure::illegal(format!(
            "Cannot set index_prefixes on unindexed field [{}]",
            site.leaf
        )));
    }
    if params.index_phrases {
        if !site.indexed {
            return Err(Failure::illegal(format!(
                "Cannot set index_phrases on unindexed field [{}]",
                site.leaf
            )));
        }
        if level.is_none_or(|l| l < IndexOptionsLevel::Positions) {
            return Err(Failure::illegal(format!(
                "Cannot set index_phrases on field [{}] if positions are not enabled",
                site.leaf
            )));
        }
    }
    Ok(())
}

fn conflict_text(value: Option<&str>) -> String {
    value.unwrap_or("null").to_owned()
}

/// Applies the merge rules of a mapping update: `incoming` is what the request describes (with
/// defaults for what it omits), `existing` the current state. Returns the merged parameters.
pub(super) fn merge_params(
    full_path: &str,
    field_type: FieldType,
    existing: &FieldParams,
    incoming: FieldParams,
) -> QuorixResult<FieldParams> {
    let mut conflicts: Vec<String> = Vec::new();
    let mut note = |name: &str, from: String, to: String| {
        conflicts.push(format!(
            "Cannot update parameter [{name}] from [{from}] to [{to}]"
        ));
    };
    if existing.index_options_level(field_type) != incoming.index_options_level(field_type) {
        let show = |p: &FieldParams| {
            p.index_options
                .clone()
                .unwrap_or_else(|| default_index_options(field_type).to_owned())
        };
        note("index_options", show(existing), show(&incoming));
    }
    let ex_norms = existing.norms_enabled(field_type);
    let in_norms = incoming.norms_enabled(field_type);
    if ex_norms != in_norms && !(ex_norms && !in_norms) {
        note("norms", ex_norms.to_string(), in_norms.to_string());
    }
    if existing.similarity != incoming.similarity {
        note(
            "similarity",
            conflict_text(existing.similarity.as_deref()),
            conflict_text(incoming.similarity.as_deref()),
        );
    }
    if declares(field_type, "position_increment_gap")
        && existing.position_increment_gap != incoming.position_increment_gap
    {
        note(
            "position_increment_gap",
            existing.position_increment_gap.to_string(),
            incoming.position_increment_gap.to_string(),
        );
    }
    if existing.index_phrases != incoming.index_phrases {
        note(
            "index_phrases",
            existing.index_phrases.to_string(),
            incoming.index_phrases.to_string(),
        );
    }
    if existing.index_prefixes != incoming.index_prefixes {
        let show = |p: Option<PrefixConfig>| {
            p.map_or_else(
                || "null".to_owned(),
                |c| format!("{{ min_chars={}, max_chars={} }}", c.min_chars, c.max_chars),
            )
        };
        note(
            "index_prefixes",
            show(existing.index_prefixes),
            show(incoming.index_prefixes),
        );
    }
    if !conflicts.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\t{}",
                conflicts.join("\n\t")
            ),
        });
    }
    Ok(incoming)
}

/// Suffix of the hidden shingle field created for `index_phrases: true`.
pub const FAST_PHRASE_SUFFIX: &str = "._index_phrase";

/// Suffix of the hidden edge n-gram field created for `index_prefixes`.
pub const INDEX_PREFIX_SUFFIX: &str = "._index_prefix";

/// Whether `name` is an internal hidden text subfield (`._index_phrase` or `._index_prefix`).
#[must_use]
pub fn is_hidden_text_subfield(name: &str) -> bool {
    name.ends_with(FAST_PHRASE_SUFFIX) || name.ends_with(INDEX_PREFIX_SUFFIX)
}

/// Indexing options of `field` for the DWPT; the default when nothing differs from OpenSearch's
/// defaults.
#[must_use]
pub fn text_field_options(field: &FieldMapping) -> TextFieldOptions {
    let params = field_params(field);
    let is_text = matches!(
        field.field_type,
        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
    );
    let similarity = params.similarity_spec;
    let similarity_text = similarity.map(|spec| spec.to_segment_string());
    if !is_text {
        // Keyword fields only carry the similarity; every other type has no text options.
        return TextFieldOptions {
            similarity: (field.field_type == FieldType::Keyword)
                .then_some(similarity_text)
                .flatten(),
            ..TextFieldOptions::default()
        };
    }
    let level = params.index_options_level(field.field_type);
    // `match_only_text` keeps its frequencies, positions and norms: phrases are answered from
    // them instead of from `_source`.
    let full = field.field_type == FieldType::MatchOnlyText;
    TextFieldOptions {
        norms: full || params.norms_enabled(field.field_type),
        freqs: full || level >= IndexOptionsLevel::Freqs,
        positions: full || level >= IndexOptionsLevel::Positions,
        position_increment_gap: u32::try_from(params.position_increment_gap).ok(),
        similarity: similarity_text,
        discount_overlaps: similarity.is_none_or(|spec| spec.discount_overlaps),
        fielddata: params.fielddata.then(|| {
            let f = params.fielddata_frequency_filter.unwrap_or_default();
            FielddataFilter {
                min: f.min,
                max: f.max,
                min_segment_size: f.min_segment_size,
            }
        }),
        phrase_field: None,
        prefix_field: None,
    }
}

/// Whether the inverted index of `field` keeps positions, which phrase queries need.
#[must_use]
pub fn has_positions(field: &FieldMapping) -> bool {
    field.indexed
        && (field.field_type == FieldType::MatchOnlyText
            || field_params(field).index_options_level(field.field_type)
                >= IndexOptionsLevel::Positions)
}

// ---------------------------------------------------------------------------
// Similarity resolution against `index.similarity.*` settings
// ---------------------------------------------------------------------------

const BUILT_IN_SIMILARITIES: [&str; 10] = [
    "classic",
    "BM25",
    "LegacyBM25",
    "boolean",
    "DFR",
    "IB",
    "LMDirichlet",
    "LMJelinekMercer",
    "DFI",
    "scripted",
];

const CLASSIC_REJECTED: &str = "The [classic] similarity may not be used anymore. Please use the [BM25] similarity or build a custom [scripted] similarity instead.";

fn setting_f32(group: &BTreeMap<&str, &str>, key: &str, default: f32) -> Result<f32, String> {
    match group.get(key) {
        None => Ok(default),
        Some(raw) => raw
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("Failed to parse float setting [{key}] with value [{raw}]")),
    }
}

/// A float the way Java prints it.
fn java_float(v: f32) -> String {
    if v.is_nan() {
        "NaN".to_owned()
    } else if v.is_infinite() {
        if v > 0.0 { "Infinity" } else { "-Infinity" }.to_owned()
    } else if v != 0.0 && !(1e-3..1e7).contains(&v.abs()) {
        let text = format!("{v:e}");
        let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa.to_owned()
        } else {
            format!("{mantissa}.0")
        };
        format!("{mantissa}E{exp}")
    } else {
        format!("{v:?}")
    }
}

const NORM_KEYS: [&str; 5] = [
    "normalization",
    "normalization.h1.c",
    "normalization.h2.c",
    "normalization.h3.c",
    "normalization.z.z",
];

fn parse_norm(group: &BTreeMap<&str, &str>) -> Result<Norm, String> {
    let non_negative = |what: &str, v: f32| {
        if v.is_finite() && v >= 0.0 {
            Ok(v.to_bits())
        } else {
            Err(format!(
                "illegal {what} value: {}, must be a non-negative finite value",
                java_float(v)
            ))
        }
    };
    match group.get("normalization").copied() {
        Some("no") => Ok(Norm::No),
        Some("h1") => Ok(Norm::H1(non_negative(
            "c",
            setting_f32(group, "normalization.h1.c", 1.0)?,
        )?)),
        Some("h2") => Ok(Norm::H2(non_negative(
            "c",
            setting_f32(group, "normalization.h2.c", 1.0)?,
        )?)),
        Some("h3") => Ok(Norm::H3(non_negative(
            "mu",
            setting_f32(group, "normalization.h3.c", 800.0)?,
        )?)),
        Some("z") => {
            let z = setting_f32(group, "normalization.z.z", 0.30)?;
            if z.is_nan() || z <= 0.0 || z >= 0.5 {
                return Err(format!(
                    "illegal z value: {}, must be in the range (0 .. 0.5)",
                    java_float(z)
                ));
            }
            Ok(Norm::Z(z.to_bits()))
        }
        other => Err(format!(
            "Unsupported Normalization [{}]",
            other.unwrap_or("null")
        )),
    }
}

fn parse_model(kind_name: &str, group: &BTreeMap<&str, &str>) -> Result<Option<SimModel>, String> {
    let get = |key: &str| group.get(key).copied();
    Ok(Some(match kind_name {
        "DFR" => {
            let basic = match get("basic_model") {
                Some("g") => BasicModel::G,
                Some("if") => BasicModel::If,
                Some("in") => BasicModel::In,
                Some("ine") => BasicModel::Ine,
                Some(m @ ("be" | "d" | "p")) => {
                    return Err(format!(
                        "Basic model [{m}] isn't supported anymore, please use another model."
                    ));
                }
                other => {
                    return Err(format!(
                        "Unsupported BasicModel [{}], expected one of [ine, in, g, if]",
                        other.unwrap_or("null")
                    ));
                }
            };
            let after = match get("after_effect") {
                Some("b") => AfterEffect::B,
                Some("l") => AfterEffect::L,
                Some("no") => {
                    return Err(
                        "After effect [no] isn't supported anymore, please use another effect."
                            .to_owned(),
                    );
                }
                other => {
                    return Err(format!(
                        "Unsupported AfterEffect [{}], expected one of [b, l]",
                        other.unwrap_or("null")
                    ));
                }
            };
            SimModel::Dfr {
                basic,
                after,
                norm: parse_norm(group)?,
            }
        }
        "DFI" => SimModel::Dfi(match get("independence_measure") {
            Some("standardized") => Independence::Standardized,
            Some("saturated") => Independence::Saturated,
            Some("chisquared") => Independence::ChiSquared,
            other => {
                return Err(format!(
                    "Unsupported IndependenceMeasure [{}], expected one of [standardized, saturated, chisquared]",
                    other.unwrap_or("null")
                ));
            }
        }),
        "IB" => {
            let dist = match get("distribution") {
                Some("ll") => Distribution::Ll,
                Some("spl") => Distribution::Spl,
                other => {
                    return Err(format!(
                        "Unsupported Distribution [{}]",
                        other.unwrap_or("null")
                    ));
                }
            };
            let lambda = match get("lambda") {
                Some("df") => Lambda::Df,
                Some("ttf") => Lambda::Ttf,
                other => {
                    return Err(format!("Unsupported Lambda [{}]", other.unwrap_or("null")));
                }
            };
            SimModel::Ib {
                dist,
                lambda,
                norm: parse_norm(group)?,
            }
        }
        "LMDirichlet" => {
            let mu = setting_f32(group, "mu", 2000.0)?;
            if !(mu.is_finite() && mu >= 0.0) {
                return Err(format!(
                    "illegal mu value: {}, must be a non-negative finite value",
                    java_float(mu)
                ));
            }
            SimModel::LmDirichlet(mu.to_bits())
        }
        "LMJelinekMercer" => {
            let lambda = setting_f32(group, "lambda", 0.1)?;
            if lambda.is_nan() || lambda <= 0.0 || lambda > 1.0 {
                return Err("lambda must be in the range (0 .. 1]".to_owned());
            }
            SimModel::LmJelinekMercer(lambda.to_bits())
        }
        _ => return Ok(None),
    }))
}

/// Rejects a model whose scores a custom similarity could not be trusted with: negative scores,
/// scores that fall with the frequency or rise with the field length.
fn validate_model(model: &SimModel) -> Result<(), String> {
    let stats = SimStats::new(2.0, 1100, 3000, 100, 130);
    let mut previous = 0.0_f32;
    for freq in 1..=10_u8 {
        let score = model.score(&stats, f32::from(freq), 20.0);
        if score < 0.0 {
            return Err(format!(
                "Similarities should not return negative scores:\n{score} = score(freq={freq}.0)"
            ));
        }
        if score < previous {
            return Err(format!(
                "Similarity scores should not decrease when term frequency increases:\nfreq={freq}.0 scores {score}, below {previous}"
            ));
        }
        previous = score;
    }
    let mut previous = f32::MAX;
    for length in 1..=10_u8 {
        let score = model.score(&stats, 1.0, f32::from(length));
        if score > previous {
            return Err(format!(
                "Similarity scores should not increase when norm increases:\nlength={length} scores {score}, above {previous}"
            ));
        }
        previous = score;
    }
    Ok(())
}

fn build_similarity(
    kind_name: &str,
    group: &BTreeMap<&str, &str>,
) -> Result<SimilaritySpec, String> {
    let allowed: &[&str] = match kind_name {
        "BM25" | "LegacyBM25" => &["k1", "b", "discount_overlaps"],
        "DFR" => &["basic_model", "after_effect", "normalization"],
        "DFI" => &["independence_measure"],
        "IB" => &["distribution", "lambda", "normalization"],
        "LMDirichlet" => &["mu"],
        "LMJelinekMercer" => &["lambda"],
        _ => &[],
    };
    let takes_norm = matches!(kind_name, "DFR" | "IB");
    let unknown: Vec<&str> = group
        .keys()
        .copied()
        .filter(|k| *k != "type" && !allowed.contains(k) && !(takes_norm && NORM_KEYS.contains(k)))
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "Unknown settings for similarity of type [{kind_name}]: [{}]",
            unknown.join(", ")
        ));
    }
    if let Some(model) = parse_model(kind_name, group)? {
        validate_model(&model)?;
        return Ok(SimilaritySpec {
            kind: SimilarityKind::Model,
            model: Some(model),
            ..SimilaritySpec::BM25
        });
    }
    match kind_name {
        "BM25" | "LegacyBM25" => {
            let k1 = setting_f32(group, "k1", 1.2)?;
            let b = setting_f32(group, "b", 0.75)?;
            let discount_overlaps = match group.get("discount_overlaps") {
                None => true,
                Some(raw) if *raw == "true" => true,
                Some(raw) if *raw == "false" => false,
                Some(raw) => {
                    return Err(format!(
                        "Failed to parse value [{raw}] as only [true] or [false] are allowed."
                    ));
                }
            };
            if !(k1.is_finite() && k1 >= 0.0) {
                return Err(format!(
                    "illegal k1 value: {}, must be a non-negative finite value",
                    java_float(k1)
                ));
            }
            if !(b.is_finite() && (0.0..=1.0).contains(&b)) {
                return Err(format!(
                    "illegal b value: {}, must be between 0 and 1",
                    java_float(b)
                ));
            }
            Ok(SimilaritySpec {
                kind: if kind_name == "BM25" {
                    SimilarityKind::Bm25
                } else {
                    SimilarityKind::LegacyBm25
                },
                k1,
                b,
                discount_overlaps,
                model: None,
            })
        }
        "boolean" => Ok(SimilaritySpec {
            kind: SimilarityKind::Boolean,
            ..SimilaritySpec::BM25
        }),
        "classic" => Err(CLASSIC_REJECTED.to_owned()),
        other => Err(format!(
            "Similarity type [{other}] is not supported by this server; supported types are [BM25, LegacyBM25, boolean, DFR, DFI, IB, LMDirichlet, LMJelinekMercer]"
        )),
    }
}

/// Groups the `index.similarity.<name>.<key>` entries of `settings` by similarity name.
fn similarity_groups(settings: &BTreeMap<String, String>) -> BTreeMap<&str, BTreeMap<&str, &str>> {
    let mut groups: BTreeMap<&str, BTreeMap<&str, &str>> = BTreeMap::new();
    for (key, value) in settings {
        if let Some(rest) = key.strip_prefix("index.similarity.")
            && let Some((name, prop)) = rest.split_once('.')
        {
            groups.entry(name).or_default().insert(prop, value.as_str());
        }
    }
    groups
}

/// Validates every `index.similarity.*` definition of `settings`.
pub fn validate_similarity_settings(settings: &BTreeMap<String, String>) -> QuorixResult<()> {
    for (name, group) in similarity_groups(settings) {
        let illegal = |reason: String| QuorixError::IllegalArgument { reason };
        if BUILT_IN_SIMILARITIES.contains(&name) {
            return Err(illegal(format!(
                "Cannot redefine built-in Similarity [{name}]"
            )));
        }
        let Some(kind) = group.get("type") else {
            return Err(illegal(format!(
                "Similarity [{name}] must have an associated type"
            )));
        };
        if !BUILT_IN_SIMILARITIES.contains(kind) {
            return Err(illegal(format!(
                "Unknown Similarity type [{kind}] for [{name}]"
            )));
        }
        build_similarity(kind, &group).map_err(|reason| {
            if let Some(rest) = reason.strip_prefix("Failed to parse float setting [")
                && let Some((_, val_part)) = rest.split_once("] with value [")
                && let Some(val) = val_part.strip_suffix(']')
            {
                let cause = format!("For input string: \"{val}\"");
                return QuorixError::Typed {
                    status: 400,
                    error_type: "settings_exception".to_owned(),
                    reason,
                    caused_by: Some(Box::new(quorix_common::CausedBy::new(
                        "number_format_exception",
                        cause,
                    ))),
                };
            }
            illegal(reason)
        })?;
    }
    Ok(())
}

/// Resolves the named `similarity` of every field in `fields` (and their sub-fields) against
/// `settings`, storing the resolved definition next to the name.
pub fn resolve_field_similarities<'a>(
    index_name: &str,
    fields: impl IntoIterator<Item = &'a mut FieldMapping>,
    settings: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    let groups = similarity_groups(settings);
    for field in fields {
        resolve_field(index_name, field, &groups)?;
    }
    Ok(())
}

fn resolve_field(
    index_name: &str,
    field: &mut FieldMapping,
    groups: &BTreeMap<&str, BTreeMap<&str, &str>>,
) -> QuorixResult<()> {
    let mut params = field_params(field);
    if params.similarity.is_none()
        && matches!(
            field.field_type,
            FieldType::Text
                | FieldType::MatchOnlyText
                | FieldType::SearchAsYouType
                | FieldType::Keyword
        )
        && let Some(group) = groups.get("default")
        && let Some(kind) = group.get("type")
        && let Ok(spec) = build_similarity(kind, group)
    {
        params.similarity_spec = Some(spec);
        store_params(field, &params);
    }
    if let Some(name) = params.similarity.clone() {
        let built_in = matches!(name.as_str(), "BM25" | "boolean" | "classic");
        let spec = if built_in {
            build_similarity(&name, &BTreeMap::new())
        } else if let Some(group) = groups.get(name.as_str()) {
            group
                .get("type")
                .copied()
                .ok_or_else(|| format!("Similarity [{name}] must have an associated type"))
                .and_then(|kind| build_similarity(kind, group))
        } else {
            return Err(Failure::mapper(format!(
                "Unknown Similarity type [{name}] for field [{}]",
                field.name
            ))
            .into_error(index_name));
        };
        match spec {
            Ok(spec) => {
                params.similarity_spec = Some(spec);
                store_params(field, &params);
            }
            Err(reason) => return Err(Failure::illegal(reason).into_error(index_name)),
        }
    }
    for sub in field.sub_fields.values_mut() {
        resolve_field(index_name, sub, groups)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GET _mapping output
// ---------------------------------------------------------------------------

/// The text-search parameters of a field as `GET _mapping` shows them.
#[derive(Debug, Serialize)]
pub(super) struct RenderedParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    norms: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    similarity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index_options: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    boost: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eager_global_ordinals: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fielddata: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fielddata_frequency_filter: Option<RenderedFilter>,
    #[serde(skip_serializing_if = "Option::is_none")]
    position_increment_gap: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index_phrases: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index_prefixes: Option<PrefixConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    split_queries_on_whitespace: Option<bool>,
}

#[derive(Debug, Serialize)]
struct RenderedFilter {
    min: f64,
    max: f64,
    min_segment_size: i32,
}

/// Builds the rendered parameters of `field`, `None` when all are default.
pub(super) fn render_params(field: &FieldMapping) -> Option<RenderedParams> {
    if !PARAM_TYPES.contains(&field.field_type) {
        return None;
    }
    let p = field_params(field);
    if p.is_default() {
        return None;
    }
    Some(RenderedParams {
        norms: p.norms,
        similarity: p.similarity,
        index_options: p.index_options,
        boost: (!is_one(&p.boost)).then_some(p.boost),
        eager_global_ordinals: p.eager_global_ordinals.then_some(true),
        fielddata: p.fielddata.then_some(true),
        fielddata_frequency_filter: p.fielddata_frequency_filter.map(|f| RenderedFilter {
            min: f.min,
            max: f.max,
            min_segment_size: f.min_segment_size,
        }),
        position_increment_gap: (p.position_increment_gap != -1)
            .then_some(p.position_increment_gap),
        index_phrases: p.index_phrases.then_some(true),
        index_prefixes: p.index_prefixes,
        split_queries_on_whitespace: p.split_queries_on_whitespace.then_some(true),
    })
}

const PARAM_TYPES: [FieldType; 13] = [
    FieldType::Text,
    FieldType::MatchOnlyText,
    FieldType::SearchAsYouType,
    FieldType::Keyword,
    FieldType::Boolean,
    FieldType::Date,
    FieldType::DateNanos,
    FieldType::IntegerRange,
    FieldType::FloatRange,
    FieldType::LongRange,
    FieldType::DoubleRange,
    FieldType::DateRange,
    FieldType::IpRange,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::schema::{
        parse_mapping_body, parse_put_mapping_delta, render_mapping_json,
    };
    use quorix_common::IndexUuid;

    fn rendered(body: &str) -> serde_json::Value {
        let mapping = parse_mapping_body("idx", body.as_bytes()).expect("parse");
        serde_json::from_str(&render_mapping_json(&mapping).expect("render")).expect("json")
    }

    fn reason(body: &str) -> String {
        match parse_mapping_body("idx", body.as_bytes()) {
            Ok(_) => panic!("expected an error for {body}"),
            Err(
                QuorixError::MapperParsing { reason, .. } | QuorixError::IllegalArgument { reason },
            ) => reason,
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }

    fn conflict_reason(err: QuorixError) -> String {
        match err {
            QuorixError::IllegalArgument { reason } => reason,
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn java_float_prints_like_java() {
        assert_eq!(java_float(1.0), "1.0");
        assert_eq!(java_float(2.5), "2.5");
        assert_eq!(java_float(f32::INFINITY), "Infinity");
        assert_eq!(java_float(f32::NAN), "NaN");
        assert_eq!(java_float(1.0e7), "1.0E7");
    }

    #[test]
    fn model_segment_strings_round_trip() {
        for model in [
            SimModel::Dfi(Independence::Saturated),
            SimModel::LmDirichlet(2000.0_f32.to_bits()),
            SimModel::LmJelinekMercer(0.1_f32.to_bits()),
        ] {
            let spec = SimilaritySpec {
                kind: SimilarityKind::Model,
                model: Some(model),
                ..SimilaritySpec::BM25
            };
            assert_eq!(
                SimilaritySpec::from_segment_string(&spec.to_segment_string()),
                spec
            );
        }
    }

    #[test]
    fn segment_string_round_trips() {
        for spec in [
            SimilaritySpec::BM25,
            SimilaritySpec {
                kind: SimilarityKind::LegacyBm25,
                k1: 0.5,
                b: 0.25,
                discount_overlaps: false,
                model: None,
            },
            SimilaritySpec {
                kind: SimilarityKind::Boolean,
                ..SimilaritySpec::BM25
            },
            SimilaritySpec {
                kind: SimilarityKind::Model,
                model: Some(SimModel::LmDirichlet(2000.0_f32.to_bits())),
                ..SimilaritySpec::BM25
            },
        ] {
            assert_eq!(
                SimilaritySpec::from_segment_string(&spec.to_segment_string()),
                spec
            );
        }
        assert_eq!(
            SimilaritySpec::from_segment_string("BM25"),
            SimilaritySpec::BM25
        );
    }

    #[test]
    fn non_default_values_are_shown_and_defaults_left_out() {
        let out = rendered(
            r#"{"properties":{
                "t":{"type":"text","norms":false,"similarity":"BM25","boost":2,"fielddata":true,
                     "fielddata_frequency_filter":{"min":0.001,"max":0.1,"min_segment_size":500},
                     "eager_global_ordinals":true,"index_phrases":true,"index_prefixes":{},
                     "position_increment_gap":10,"index_options":"offsets"},
                "d":{"type":"text","norms":true,"index_options":"positions","fielddata":false,
                     "position_increment_gap":-1,"boost":1.0,"index_phrases":false},
                "k":{"type":"keyword","norms":true,"index_options":"freqs",
                     "split_queries_on_whitespace":true,"eager_global_ordinals":true}
            }}"#,
        );
        let t = &out["properties"]["t"];
        assert_eq!(t["norms"], false);
        assert_eq!(t["similarity"], "BM25");
        assert_eq!(t["boost"], 2.0);
        assert_eq!(t["fielddata"], true);
        assert_eq!(t["fielddata_frequency_filter"]["min"], 0.001);
        assert_eq!(t["fielddata_frequency_filter"]["min_segment_size"], 500);
        assert_eq!(t["index_prefixes"]["min_chars"], 2);
        assert_eq!(t["index_prefixes"]["max_chars"], 5);
        assert_eq!(t["position_increment_gap"], 10);
        assert_eq!(t["index_options"], "offsets");
        assert_eq!(out["properties"]["d"], serde_json::json!({"type": "text"}));
        let k = &out["properties"]["k"];
        assert_eq!(k["norms"], true);
        assert_eq!(k["index_options"], "freqs");
        assert_eq!(k["split_queries_on_whitespace"], true);
    }

    #[test]
    fn wrong_types_and_values_give_the_errors_of_the_mapper() {
        assert_eq!(
            reason(r#"{"properties":{"n":{"type":"long","norms":false}}}"#),
            "Failed to parse mapping [_doc]: unknown parameter [norms] on mapper [n] of type [long]"
        );
        // Parameters every mapper used to accept are dropped when the type has none.
        let out = rendered(r#"{"properties":{"n":{"type":"long","boost":2,"similarity":"BM25"}}}"#);
        assert_eq!(out["properties"]["n"], serde_json::json!({"type": "long"}));
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","norms":"abc"}}}"#)
                .ends_with("Failed to parse value [abc] as only [true] or [false] are allowed.")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","norms":null}}}"#)
                .ends_with("[norms] on mapper [t] of type [text] must not have a [null] value")
        );
        assert!(
            reason(r#"{"properties":{"k":{"type":"keyword","index_options":"positions"}}}"#)
                .ends_with("Unknown value [positions] for field [index_options] - accepted values are [docs, freqs]")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","index_options":"docs","position_increment_gap":3}}}"#)
                .ends_with("Cannot set position_increment_gap on field [t] without positions enabled")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","index":false,"index_phrases":true}}}"#)
                .ends_with("Cannot set index_phrases on unindexed field [t]")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","index_prefixes":{"min_chars":5,"max_chars":3}}}}"#)
                .ends_with("min_chars [5] must be less than max_chars [3]")
        );
        assert!(
            reason(r#"{"properties":{"m":{"type":"match_only_text","norms":true}}}"#)
                .ends_with("Norms cannot be enabled on for match_only_text field")
        );
        assert!(
            reason(r#"{"properties":{"o":{"type":"object","norms":false}}}"#).ends_with(
                "Mapping definition for [o] has unsupported parameters:  [norms : false]"
            )
        );
    }

    #[test]
    fn mapping_updates_follow_the_merge_rules() {
        let uuid = IndexUuid::from_bytes([1u8; 16]);
        let existing = parse_mapping_body(
            "idx",
            br#"{"properties":{"t":{"type":"text","index_options":"docs","norms":false,"boost":2}}}"#,
        )
        .expect("parse");
        // An omitted index_options is the default `positions`: not updatable.
        let err = parse_put_mapping_delta(
            "idx",
            uuid,
            &existing,
            br#"{"properties":{"t":{"type":"text","norms":false}}}"#,
        )
        .expect_err("conflict");
        assert_eq!(
            conflict_reason(err),
            "Mapper for [t] conflicts with existing mapper:\n\tCannot update parameter [index_options] from [docs] to [positions]"
        );
        // Norms cannot come back, boost can change.
        let err = parse_put_mapping_delta(
            "idx",
            uuid,
            &existing,
            br#"{"properties":{"t":{"type":"text","index_options":"docs"}}}"#,
        )
        .expect_err("conflict");
        assert!(
            err.to_string()
                .contains("Cannot update parameter [norms] from [false] to [true]")
        );
        let delta = parse_put_mapping_delta(
            "idx",
            uuid,
            &existing,
            br#"{"properties":{"t":{"type":"text","index_options":"docs","norms":false,"boost":3}}}"#,
        )
        .expect("updatable");
        assert_eq!(field_params(&delta.groups[0].fields[0]).boost, 3.0);
    }

    #[test]
    fn number_and_object_errors_use_the_java_texts() {
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","position_increment_gap":2.5}}}"#)
                .ends_with("2.5 is not an integer value")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","position_increment_gap":""}}}"#)
                .ends_with("For input string: \"\"")
        );
        assert!(
            reason(r#"{"properties":{"t":{"type":"text","fielddata_frequency_filter":"x"}}}"#)
                .ends_with("class java.lang.String cannot be cast to class java.util.Map (java.lang.String and java.util.Map are in module java.base of loader 'bootstrap')")
        );
    }

    #[test]
    fn conflicts_list_index_options_before_norms() {
        let uuid = IndexUuid::from_bytes([2u8; 16]);
        let existing = parse_mapping_body(
            "idx",
            br#"{"properties":{"t":{"type":"text","index_options":"docs","norms":false}}}"#,
        )
        .expect("parse");
        let err = parse_put_mapping_delta(
            "idx",
            uuid,
            &existing,
            br#"{"properties":{"t":{"type":"text"}}}"#,
        )
        .expect_err("conflict");
        assert_eq!(
            conflict_reason(err),
            "Mapper for [t] conflicts with existing mapper:\n\tCannot update parameter [index_options] from [docs] to [positions]\n\tCannot update parameter [norms] from [false] to [true]"
        );
    }

    #[test]
    fn only_text_and_keyword_carry_indexing_options() {
        let mapping = parse_mapping_body(
            "idx",
            br#"{"properties":{"n":{"type":"long"},"k":{"type":"keyword"},
                "t":{"type":"text","similarity":"boolean"}}}"#,
        )
        .expect("parse");
        assert_eq!(
            text_field_options(&mapping.fields["n"]),
            TextFieldOptions::default()
        );
        assert_eq!(
            text_field_options(&mapping.fields["k"]),
            TextFieldOptions::default()
        );
        // The similarity is resolved at index creation, not while parsing.
        assert_eq!(
            text_field_options(&mapping.fields["t"]),
            TextFieldOptions::default()
        );
    }
}
