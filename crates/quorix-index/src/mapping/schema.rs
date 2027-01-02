//! Explicit OpenSearch 3.10.1 mapping schema parser, validator, delta builder, and JSON renderer
//!.
//!
//! Uses strictly typed `serde` structs (`#[serde(deny_unknown_fields)]`) for the cold DDL path
//! (`PUT /{index}` / `PUT /{index}/_mapping` / `GET /{index}/_mapping`). Zero `sonic_rs::Value`
//! or `serde_json::Value` allocations.

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::completion::{
    CompletionContextDef, CompletionContextKind, DEFAULT_GEO_CONTEXT_PRECISION,
    FIELD_META_COMPLETION_CONTEXTS, FIELD_META_MAX_INPUT_LENGTH,
    FIELD_META_PRESERVE_POSITION_INCREMENTS, FIELD_META_PRESERVE_SEPARATORS, completion_contexts,
    geohash_levels_for_meters, parse_distance_meters,
};
use super::derived::DerivedFieldSpec;
use super::text_params::{
    FieldSite, RawParam, RenderedParams, deserialize_some_param, field_params,
    merge_params_collecting, parse_incoming, render_params, store_params,
};
use quorix_common::metadata::DynamicTemplate;
use quorix_common::{
    CausedBy, DocMappingGroup, DynamicMappingMode, FieldMapping, FieldType, IndexMapping,
    IndexUuid, JoinConfig, KnnCompressionLevel, KnnDataType, KnnEngine, KnnMethodName,
    KnnMethodParameters, KnnMethodSpec, KnnSpaceType, KnnVectorConfig, KnnVectorMode,
    MappingRootUpdate, PutMappingDelta, QuorixError, QuorixResult,
};
use quorix_vector::ScoreTransform;
use regex::Regex;
use serde::de::IgnoredAny;
use serde::{Deserialize, Deserializer, Serialize};

/// Reserved `FieldMapping.meta` keys used to persist mapping parameters not present in the
/// shared `quorix-common` `FieldMapping` struct without changing its on-disk codec.
pub const FIELD_META_NORMALIZER: &str = "__quorix_normalizer";

/// Reserved meta key holding the `max_shingle_size` of a `search_as_you_type` field.
pub const FIELD_META_MAX_SHINGLE_SIZE: &str = "__quorix_max_shingle_size";

/// Default `max_shingle_size` of a `search_as_you_type` field.
pub const DEFAULT_MAX_SHINGLE_SIZE: usize = 3;

/// Returns the `max_shingle_size` of a `search_as_you_type` field.
#[must_use]
pub fn field_max_shingle_size(field: &FieldMapping) -> usize {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_MAX_SHINGLE_SIZE))
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_SHINGLE_SIZE)
}
/// Reserved meta key for explicit `date`/`date_nanos` `format`.
pub const FIELD_META_DATE_FORMAT: &str = "__quorix_date_format";
/// Reserved meta key for the text `term_vector` parameter (only non-default values are stored).
pub const FIELD_META_TERM_VECTOR: &str = "__quorix_term_vector";
/// Reserved meta key for the `rank_feature` `positive_score_impact` parameter.
pub const FIELD_META_POSITIVE_SCORE_IMPACT: &str = "__quorix_positive_score_impact";
/// Reserved meta key for explicit `locale` on date/range fields.
pub const FIELD_META_LOCALE: &str = "__quorix_locale";
/// Reserved meta key for explicit `print_format` on date/date_nanos/date_range fields.
pub const FIELD_META_PRINT_FORMAT: &str = "__quorix_print_format";
/// Reserved meta key for explicit `skip_list` on numeric/date/token_count fields.
pub const FIELD_META_SKIP_LIST: &str = "__quorix_skip_list";
/// Reserved meta key for explicit `enable_position_increments` on `token_count` fields.
pub const FIELD_META_ENABLE_POSITION_INCREMENTS: &str = "__quorix_enable_position_increments";
/// Reserved meta key for negative `ignore_above` values (e.g. `-1`) on keyword/wildcard fields.
pub(crate) const FIELD_META_IGNORE_ABOVE_NEG: &str = "__quorix_ignore_above_neg";
/// Reserved meta key for placeholder analyzer names (e.g. `"{name}"`) inside dynamic templates.
pub(crate) const FIELD_META_ANALYZER_TEMPLATE: &str = "__quorix_analyzer_template";
/// Reserved meta key marking an explicitly provided top-level `space_type` on `knn_vector`.
pub(crate) const FIELD_META_KNN_SPACE_EXPLICIT: &str = "__quorix_knn_space_explicit";
/// Reserved meta key storing canonical JSON for `sparse_vector`'s `method` object.
pub(crate) const FIELD_META_SPARSE_METHOD: &str = "__quorix_sparse_method";
/// Valid `term_vector` values of a text field.
pub const TERM_VECTOR_VALUES: [&str; 7] = [
    "no",
    "yes",
    "with_positions",
    "with_offsets",
    "with_positions_offsets",
    "with_positions_payloads",
    "with_positions_offsets_payloads",
];
/// Reserved meta key for the `orientation` of a shape field (`LEFT` or `RIGHT`).
pub const FIELD_META_ORIENTATION: &str = "__quorix_orientation";
/// Reserved meta key for `ignore_z_value` of a shape or point field.
pub const FIELD_META_DOC_VALUES_OFF: &str = "__quorix_doc_values_off";
/// Reserved meta key for `ignore_z_value` of a shape or point field.
pub const FIELD_META_IGNORE_Z: &str = "__quorix_ignore_z_value";
/// Reserved meta key for the legacy `strategy` of a `geo_shape`.
pub const FIELD_META_SHAPE_STRATEGY: &str = "__quorix_shape_strategy";
/// Reserved meta key for the legacy `precision` of a `geo_shape`.
pub const FIELD_META_SHAPE_PRECISION: &str = "__quorix_shape_precision";
/// Reserved meta key for the legacy `points_only` of a `geo_shape`.
pub const FIELD_META_SHAPE_POINTS_ONLY: &str = "__quorix_shape_points_only";

fn meta_str<'a>(field: &'a FieldMapping, key: &str) -> Option<&'a str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(key))
        .map(String::as_str)
}

/// Whether the shapes of `field` are right-handed (the default) rather than left-handed.
#[must_use]
pub fn field_right_handed(field: &FieldMapping) -> bool {
    meta_str(field, FIELD_META_ORIENTATION) != Some("LEFT")
}

/// Whether `field` ignores a third coordinate (the default) rather than refusing it.
#[must_use]
pub fn field_ignore_z(field: &FieldMapping) -> bool {
    meta_str(field, FIELD_META_IGNORE_Z) != Some("false")
}

/// Reserved meta key for `search_analyzer`.
pub const FIELD_META_SEARCH_ANALYZER: &str = "__quorix_search_analyzer";
/// Reserved meta key for `search_quote_analyzer`.
pub const FIELD_META_SEARCH_QUOTE_ANALYZER: &str = "__quorix_search_quote_analyzer";
/// Reserved meta key for `derived` field type name.
pub const FIELD_META_DERIVED_TYPE: &str = "__quorix_derived_type";
/// Reserved meta key for `derived` script language.
pub const FIELD_META_DERIVED_SCRIPT_LANG: &str = "__quorix_derived_script_lang";
/// Reserved meta key for `derived` script source.
pub const FIELD_META_DERIVED_SCRIPT_SOURCE: &str = "__quorix_derived_script_source";
/// Reserved meta key for `derived` optional `prefilter_field`.
pub const FIELD_META_DERIVED_PREFILTER_FIELD: &str = "__quorix_derived_prefilter_field";
/// Reserved meta key for `derived` optional `format`.
pub const FIELD_META_DERIVED_FORMAT: &str = "__quorix_derived_format";
/// Reserved meta key for `derived` `ignore_malformed` flag.
pub const FIELD_META_DERIVED_IGNORE_MALFORMED: &str = "__quorix_derived_ignore_malformed";
/// Reserved meta key for the `properties` of an `object` derived field (JSON `{name: type}`).
pub const FIELD_META_DERIVED_PROPERTIES: &str = "__quorix_derived_properties";

/// Reserved meta key recording the JSON type (`number`, `float` or `boolean`) a `null_value` was sent as;
/// absent when it was sent as a string, so the mapping is returned with the type that was sent.
pub const FIELD_META_NULL_VALUE_TYPE: &str = "__quorix_null_value_type";

/// Returns the configured keyword `normalizer` name for `field`, if any.
#[must_use]
pub fn field_normalizer(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_NORMALIZER))
        .map(String::as_str)
}

/// Reserved meta key holding the comma-separated filter list of the field's `normalizer`, copied
/// from the index analysis settings into the query-side mapping snapshot.
pub const FIELD_META_NORMALIZER_FILTERS: &str = "__quorix_normalizer_filters";

/// Returns the resolved normalizer filter list of `field` (query-side snapshot only).
#[must_use]
pub fn field_normalizer_filters(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_NORMALIZER_FILTERS))
        .map(String::as_str)
}

/// Default filter list of a normalizer whose definition is not among the index analysis settings.
#[must_use]
pub fn default_normalizer_filters(name: &str) -> &'static str {
    if name.to_ascii_lowercase().contains("lower") || name.eq_ignore_ascii_case("lc") {
        "lowercase"
    } else {
        ""
    }
}

/// Applies a comma-separated normalizer filter list (`lowercase`, `uppercase`, `asciifolding`,
/// `trim`; other filters leave the value unchanged) to a keyword value.
#[must_use]
pub fn apply_normalizer_filters<'a>(filters: &str, value: Cow<'a, str>) -> Cow<'a, str> {
    let mut cur = value;
    for filter in filters.split(',').map(str::trim) {
        if filter.eq_ignore_ascii_case("lowercase") {
            if cur.chars().any(|c| c.is_uppercase()) {
                cur = Cow::Owned(
                    cur.chars()
                        .map(|c| c.to_lowercase().next().unwrap_or(c))
                        .collect(),
                );
            }
        } else if filter.eq_ignore_ascii_case("uppercase") {
            if cur.chars().any(|c| c.is_lowercase()) {
                cur = Cow::Owned(
                    cur.chars()
                        .map(|c| c.to_uppercase().next().unwrap_or(c))
                        .collect(),
                );
            }
        } else if filter.eq_ignore_ascii_case("asciifolding") {
            if !cur.is_ascii() {
                let mut out = String::with_capacity(cur.len());
                quorix_analysis::fold_str_into(&cur, &mut out);
                cur = Cow::Owned(out);
            }
        } else if filter.eq_ignore_ascii_case("trim") {
            let trimmed = cur.trim();
            if trimmed.len() != cur.len() {
                cur = Cow::Owned(trimmed.to_owned());
            }
        }
    }
    cur
}

/// Normalizes a query literal against a keyword `field` mapped with a `normalizer`, using the
/// filter list recorded in the query-side mapping snapshot; other fields return `value` as is.
#[must_use]
pub fn normalize_keyword_query_value<'a>(field: &FieldMapping, value: &'a str) -> Cow<'a, str> {
    let Some(name) = field_normalizer(field) else {
        return Cow::Borrowed(value);
    };
    let filters =
        field_normalizer_filters(field).unwrap_or_else(|| default_normalizer_filters(name));
    apply_normalizer_filters(filters, Cow::Borrowed(value))
}

/// Returns a copy of `mapping` whose normalized keyword fields carry the filter list of their
/// normalizer, read from the index `settings` (`__quorix_normalizer.<name>` entries).
#[must_use]
pub fn mapping_with_normalizer_filters(
    mapping: &quorix_common::IndexMapping,
    extra: &BTreeMap<String, String>,
) -> quorix_common::IndexMapping {
    fn walk(fields: &mut BTreeMap<String, FieldMapping>, extra: &BTreeMap<String, String>) {
        for field in fields.values_mut() {
            if let Some(name) = field_normalizer(field) {
                let filters = extra
                    .get(&format!("__quorix_normalizer.{name}"))
                    .cloned()
                    .unwrap_or_else(|| default_normalizer_filters(name).to_owned());
                set_meta_value(field, FIELD_META_NORMALIZER_FILTERS, Some(&filters));
            }
            walk(&mut field.sub_fields, extra);
        }
    }
    let mut out = mapping.clone();
    walk(&mut out.fields, extra);
    out
}

/// Returns the configured explicit `date`/`date_nanos` format string for `field`, if any.
#[must_use]
pub fn field_date_format(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_DATE_FORMAT))
        .map(String::as_str)
}

/// Returns the configured `term_vector` mode of `field`; absent means `no`.
#[must_use]
pub fn field_term_vector(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_TERM_VECTOR))
        .map(String::as_str)
}

/// Returns `false` when a `rank_feature` field was mapped with `positive_score_impact: false`.
#[must_use]
pub fn field_positive_score_impact(field: &FieldMapping) -> bool {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_POSITIVE_SCORE_IMPACT))
        .is_none_or(|v| v != "false")
}

/// Returns the configured `search_analyzer` name for `field`, if any.
#[must_use]
pub fn field_search_analyzer(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_SEARCH_ANALYZER))
        .map(String::as_str)
}

/// Returns the configured `search_quote_analyzer` name for `field`, if any.
#[must_use]
pub fn field_search_quote_analyzer(field: &FieldMapping) -> Option<&str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_SEARCH_QUOTE_ANALYZER))
        .map(String::as_str)
}

fn completion_flag(field: &FieldMapping, key: &str) -> bool {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(key))
        .is_none_or(|v| v != "false")
}

fn render_completion_contexts(field: &FieldMapping) -> Vec<RenderedContextDef> {
    completion_contexts(field)
        .into_iter()
        .map(|def| RenderedContextDef {
            name: def.name,
            kind: match def.kind {
                CompletionContextKind::Category => "CATEGORY",
                CompletionContextKind::Geo => "GEO",
            },
            precision: (def.kind == CompletionContextKind::Geo).then_some(def.precision),
            path: def.path,
        })
        .collect()
}

/// Validates the raw `contexts` of a completion field and converts them to definitions.
fn build_completion_contexts(
    index_name: &str,
    full_path: &str,
    raw: &[RawContextDef],
) -> QuorixResult<Vec<CompletionContextDef>> {
    if raw.is_empty() {
        return Err(mapper_err(
            index_name,
            "Failed to parse mapping [_doc]: expected at least one context mapping",
        ));
    }
    let mut out: Vec<CompletionContextDef> = Vec::with_capacity(raw.len());
    for def in raw {
        let name = def.name.clone().ok_or_else(|| QuorixError::MapperParsing {
            reason: "Failed to parse mapping [_doc]: missing [name] in context mapping".to_owned(),
            index: Some(index_name.to_owned()),
            caused_by: Some(Box::new(CausedBy::new(
                "parse_exception",
                "missing [name] in context mapping",
            ))),
        })?;
        let kind_text = def
            .kind
            .as_deref()
            .ok_or_else(|| QuorixError::MapperParsing {
                reason: "Failed to parse mapping [_doc]: missing [type] in context mapping"
                    .to_owned(),
                index: Some(index_name.to_owned()),
                caused_by: Some(Box::new(CausedBy::new(
                    "parse_exception",
                    "missing [type] in context mapping",
                ))),
            })?;
        let kind = match kind_text.to_ascii_lowercase().as_str() {
            "category" => CompletionContextKind::Category,
            "geo" => CompletionContextKind::Geo,
            _ => {
                return Err(QuorixError::MapperParsing {
                    reason: format!(
                        "Failed to parse mapping [_doc]: No context type for [{kind_text}]"
                    ),
                    index: Some(index_name.to_owned()),
                    caused_by: Some(Box::new(CausedBy::new(
                        "illegal_argument_exception",
                        format!("No context type for [{kind_text}]"),
                    ))),
                });
            }
        };
        if out.iter().any(|d| d.name == name) {
            return Err(mapper_err(
                index_name,
                format!("mapping for [{full_path}] has several contexts named [{name}]"),
            ));
        }
        let precision = match (&def.precision, kind) {
            (Some(_), CompletionContextKind::Category) => {
                return Err(mapper_err(
                    index_name,
                    format!("unused attribute [precision] in context [{name}]"),
                ));
            }
            (None, _) => DEFAULT_GEO_CONTEXT_PRECISION,
            (Some(RawContextPrecision::Level(level)), _) => u8::try_from(*level)
                .ok()
                .filter(|l| (1..=12).contains(l))
                .ok_or_else(|| mapper_err(index_name, "precision must be between 1 and 12"))?,
            (Some(RawContextPrecision::Meters(m)), _) => geohash_levels_for_meters(*m),
            (Some(RawContextPrecision::Text(t)), _) => {
                geohash_levels_for_meters(parse_distance_meters(t).ok_or_else(|| {
                    mapper_err(
                        index_name,
                        format!("invalid precision [{t}] in context [{name}]"),
                    )
                })?)
            }
        };
        out.push(CompletionContextDef {
            name,
            kind,
            path: def.path.clone(),
            precision: if kind == CompletionContextKind::Geo {
                precision
            } else {
                0
            },
        });
    }
    Ok(out)
}

fn is_reserved_meta_key(key: &str) -> bool {
    key.starts_with("__quorix_")
}

fn filtered_meta(field: &FieldMapping) -> Option<BTreeMap<&str, &str>> {
    let meta = field.meta.as_ref()?;
    let filtered: BTreeMap<&str, &str> = meta
        .iter()
        .filter(|(k, _)| !is_reserved_meta_key(k))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    (!filtered.is_empty()).then_some(filtered)
}

fn set_meta_value(field: &mut FieldMapping, key: &str, value: Option<&str>) {
    match value {
        Some(value) => {
            field
                .meta
                .get_or_insert_with(BTreeMap::new)
                .insert(key.to_owned(), value.to_owned());
        }
        None => {
            if let Some(meta) = field.meta.as_mut() {
                meta.remove(key);
                if meta.is_empty() {
                    field.meta = None;
                }
            }
        }
    }
}

fn deserialize_opt_string_or_vec<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptStringOrVecVisitor;

    impl<'de> serde::de::Visitor<'de> for OptStringOrVecVisitor {
        type Value = Option<Vec<String>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a string, array of strings, or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
            Ok(Some(vec![value.to_owned()]))
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
            Ok(Some(vec![value]))
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
            Ok(Some(vec![value.to_string()]))
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
            Ok(Some(vec![value.to_string()]))
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
            Ok(Some(vec![value.to_string()]))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut values = Vec::new();
            while let Some(elem) = seq.next_element::<serde_json::Value>()? {
                match elem {
                    serde_json::Value::String(s) => values.push(s),
                    other => values.push(other.to_string()),
                }
            }
            Ok(Some(values))
        }
    }

    deserializer.deserialize_any(OptStringOrVecVisitor)
}

fn deserialize_opt_string_lenient<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s)),
        Some(other) => Ok(Some(other.to_string())),
    }
}

/// Preserves an explicit JSON `null` as `Some(None)` so mappers that refuse null can report it.
fn deserialize_opt_nullable_string<'de, D>(
    deserializer: D,
) -> Result<Option<Option<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None => Ok(Some(None)),
        Some(serde_json::Value::String(s)) => Ok(Some(Some(s))),
        Some(other) => Err(serde::de::Error::custom(format!(
            "invalid type: {other}, expected a string"
        ))),
    }
}

fn deserialize_opt_bool_lenient<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(b)) => Ok(Some(b)),
        Some(serde_json::Value::String(s)) => match s.as_str() {
            "true" => Ok(Some(true)),
            "false" => Ok(Some(false)),
            other => Err(serde::de::Error::custom(format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed."
            ))),
        },
        Some(other) => Err(serde::de::Error::custom(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed."
        ))),
    }
}

fn deserialize_opt_i64_lenient<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid integer value [{n}]"))),
        Some(serde_json::Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| serde::de::Error::custom(format!("For input string: \"{s}\""))),
        Some(other) => Err(serde::de::Error::custom(format!(
            "invalid integer value [{other}]"
        ))),
    }
}

fn deserialize_opt_f64_lenient<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid float value [{n}]"))),
        Some(serde_json::Value::String(s)) => s
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| serde::de::Error::custom(format!("For input string: \"{s}\""))),
        Some(other) => Err(serde::de::Error::custom(format!(
            "invalid float value [{other}]"
        ))),
    }
}

fn deserialize_opt_fields<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, RawFieldDef>>, D::Error>
where
    D: Deserializer<'de>,
{
    match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Null => Ok(None),
        // OpenSearch accepts `"fields": []` as empty multi-fields.
        serde_json::Value::Array(items) if items.is_empty() => Ok(Some(BTreeMap::new())),
        serde_json::Value::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                let def: RawFieldDef =
                    serde_json::from_value(v).map_err(serde::de::Error::custom)?;
                out.insert(k, def);
            }
            Ok(Some(out))
        }
        other => Err(serde::de::Error::custom(format!(
            "invalid type: {other}, expected a map"
        ))),
    }
}

/// JSON type a `null_value` parameter was sent as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NullValueKind {
    String,
    Number,
    /// A JSON number with a fraction part (`1.0`), rendered back as a float.
    Float,
    Boolean,
    /// A JSON object (e.g. `{"lat": 1, "lon": 2}` for `geo_point`).
    Object,
}

/// `null_value` as sent: OpenSearch accepts strings, numbers and booleans depending on the field
/// type. The textual form is what the engine substitutes; the kind is kept for rendering.
#[derive(Debug)]
struct RawNullValue {
    text: String,
    kind: NullValueKind,
}

fn deserialize_opt_null_value<'de, D>(deserializer: D) -> Result<Option<RawNullValue>, D::Error>
where
    D: Deserializer<'de>,
{
    struct NullValueVisitor;

    impl<'de> serde::de::Visitor<'de> for NullValueVisitor {
        type Value = Option<RawNullValue>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a string, number, boolean, or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value.to_owned(),
                kind: NullValueKind::String,
            }))
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value,
                kind: NullValueKind::String,
            }))
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value.to_string(),
                kind: NullValueKind::Boolean,
            }))
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value.to_string(),
                kind: NullValueKind::Number,
            }))
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value.to_string(),
                kind: NullValueKind::Number,
            }))
        }

        fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E> {
            Ok(Some(RawNullValue {
                text: value.to_string(),
                kind: NullValueKind::Float,
            }))
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut obj = serde_json::Map::new();
            while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                obj.insert(k, v);
            }
            Ok(Some(RawNullValue {
                text: serde_json::Value::Object(obj).to_string(),
                kind: NullValueKind::Object,
            }))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut items = Vec::new();
            while let Some(v) = seq.next_element::<serde_json::Value>()? {
                items.push(v);
            }
            let text = if items.len() == 2
                && let (Some(x), Some(y)) = (items[0].as_f64(), items[1].as_f64())
            {
                format!("{x},{y}")
            } else {
                serde_json::Value::Array(items).to_string()
            };
            Ok(Some(RawNullValue {
                text,
                kind: NullValueKind::Object,
            }))
        }
    }

    deserializer.deserialize_any(NullValueVisitor)
}

/// `null_value` as rendered back: coerced to the JSON type OpenSearch emits for the field.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum RenderedNullValue<'a> {
    Str(&'a str),
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Point { x: f64, y: f64 },
    GeoPoint { lat: f64, lon: f64 },
}

fn parse_geo_point_null_value(text: &str) -> Option<(f64, f64)> {
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && let Ok(serde_json::Value::Object(obj)) = serde_json::from_str(trimmed)
        && let (Some(lat), Some(lon)) = (
            obj.get("lat").and_then(serde_json::Value::as_f64),
            obj.get("lon").and_then(serde_json::Value::as_f64),
        )
    {
        return Some((lat, lon));
    }
    super::geo_point::parse_point_text(trimmed, true).ok()
}

fn null_value_type_determined_by_field(field_type: FieldType, text: &str) -> bool {
    match field_type {
        FieldType::Boolean => matches!(text, "true" | "false"),
        FieldType::Byte
        | FieldType::Short
        | FieldType::Integer
        | FieldType::Long
        | FieldType::TokenCount => text.trim().parse::<i64>().is_ok(),
        FieldType::UnsignedLong => text.trim().parse::<u64>().is_ok(),
        FieldType::HalfFloat | FieldType::Float | FieldType::Double | FieldType::ScaledFloat => {
            text.trim().parse::<f64>().is_ok_and(f64::is_finite)
        }
        FieldType::Keyword
        | FieldType::Wildcard
        | FieldType::Date
        | FieldType::DateNanos
        | FieldType::Ip
        | FieldType::GeoPoint => true,
        FieldType::XyPoint => super::shape_field::xy_point_text(text, true).is_some_and(|pair| {
            pair.split_once(',')
                .is_some_and(|(x, y)| x.parse::<f64>().is_ok() && y.parse::<f64>().is_ok())
        }),
        _ => false,
    }
}

fn render_null_value(field: &FieldMapping) -> Option<RenderedNullValue<'_>> {
    let text = field.null_value.as_deref()?;
    if field.field_type == FieldType::XyPoint
        && let Some(pair) = super::shape_field::xy_point_text(text, true)
        && let Some((x, y)) = pair.split_once(',')
        && let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>())
    {
        return Some(RenderedNullValue::Point { x, y });
    }
    if field.field_type == FieldType::GeoPoint {
        return parse_geo_point_null_value(text)
            .map(|(lat, lon)| RenderedNullValue::GeoPoint { lat, lon })
            .or(Some(RenderedNullValue::Str(text)));
    }
    match field.field_type {
        FieldType::Boolean => match text {
            "true" => return Some(RenderedNullValue::Bool(true)),
            "false" => return Some(RenderedNullValue::Bool(false)),
            _ => {}
        },
        FieldType::Byte
        | FieldType::Short
        | FieldType::Integer
        | FieldType::Long
        | FieldType::TokenCount => {
            if let Ok(v) = text.trim().parse::<i64>() {
                return Some(RenderedNullValue::Int(v));
            }
        }
        FieldType::UnsignedLong => {
            if let Ok(v) = text.trim().parse::<u64>() {
                return Some(RenderedNullValue::UInt(v));
            }
        }
        FieldType::HalfFloat | FieldType::Float | FieldType::Double | FieldType::ScaledFloat => {
            if let Ok(v) = text.trim().parse::<f64>()
                && v.is_finite()
            {
                return Some(RenderedNullValue::Float(v));
            }
        }
        FieldType::Keyword
        | FieldType::Wildcard
        | FieldType::Date
        | FieldType::DateNanos
        | FieldType::Ip => {
            return Some(RenderedNullValue::Str(text));
        }
        _ => {}
    }
    let sent_as = field
        .meta
        .as_ref()
        .and_then(|m| m.get(FIELD_META_NULL_VALUE_TYPE))
        .map(String::as_str);
    Some(match sent_as {
        Some("number") => text
            .parse::<i64>()
            .map(RenderedNullValue::Int)
            .or_else(|_| text.parse::<u64>().map(RenderedNullValue::UInt))
            .ok()
            .or_else(|| {
                text.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .map(RenderedNullValue::Float)
            })
            .unwrap_or(RenderedNullValue::Str(text)),
        Some("float") => text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map_or(RenderedNullValue::Str(text), RenderedNullValue::Float),
        Some("boolean") => match text {
            "true" => RenderedNullValue::Bool(true),
            "false" => RenderedNullValue::Bool(false),
            _ => RenderedNullValue::Str(text),
        },
        _ => RenderedNullValue::Str(text),
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDynamicTemplateDef {
    #[serde(default)]
    match_mapping_type: Option<String>,
    #[serde(default)]
    match_pattern: Option<String>,
    #[serde(default, rename = "match")]
    match_rule: Option<String>,
    #[serde(default)]
    unmatch: Option<String>,
    #[serde(default)]
    path_match: Option<String>,
    #[serde(default)]
    path_unmatch: Option<String>,
    mapping: serde_json::Value,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMappingBody {
    #[serde(default)]
    dynamic: Option<DynamicMappingMode>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    date_detection: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_vec")]
    dynamic_date_formats: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    numeric_detection: Option<bool>,
    #[serde(default)]
    dynamic_templates: Option<Vec<BTreeMap<String, RawDynamicTemplateDef>>>,
    #[serde(default)]
    properties: Option<BTreeMap<String, RawFieldDef>>,
    #[serde(default)]
    derived: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default, rename = "_source")]
    source: Option<RawSourceMapping>,
    #[serde(default, rename = "_routing")]
    routing: Option<serde_json::Value>,
    #[serde(default, rename = "_meta")]
    _meta: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default, rename = "_field_names")]
    field_names: Option<RawFieldNamesMapping>,
    #[serde(default, rename = "_doc_count")]
    _doc_count: Option<IgnoredAny>,
    #[serde(default, rename = "include_in_all")]
    _include_in_all: Option<IgnoredAny>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    disable_objects: Option<RawParam>,
}

/// The `required` parameter of a `_routing` mapping; any other parameter is refused the way
/// OpenSearch does.
fn parse_routing_mapping(raw: Option<&serde_json::Value>) -> QuorixResult<Option<bool>> {
    let refuse_mapper = |cause_type: &str, reason: String| QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {reason}"),
        index: None,
        caused_by: Some(Box::new(CausedBy::new(cause_type, reason))),
    };
    let Some(raw) = raw else {
        return Ok(None);
    };
    let Some(object) = raw.as_object() else {
        return Err(refuse_mapper(
            "illegal_argument_exception",
            "[_parent] must be an object containing [type]".to_owned(),
        ));
    };
    let mut required = None;
    for (key, value) in object {
        if key != "required" {
            return Err(refuse_mapper(
                "mapper_parsing_exception",
                format!("unknown parameter [{key}] on mapper [_routing] of type [null]"),
            ));
        }
        required = Some(match value {
            serde_json::Value::Bool(flag) => *flag,
            serde_json::Value::String(text) if text == "true" => true,
            serde_json::Value::String(text) if text == "false" => false,
            other => {
                let shown = other
                    .as_str()
                    .map_or_else(|| other.to_string(), str::to_owned);
                return Err(refuse_mapper(
                    "illegal_argument_exception",
                    format!(
                        "Failed to parse value [{shown}] as only [true] or [false] are allowed."
                    ),
                ));
            }
        });
    }
    Ok(required)
}

/// The `_field_names` object of a mapping.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFieldNamesMapping {
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    enabled: Option<bool>,
}

/// The `_source` object of a mapping.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSourceMapping {
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    enabled: Option<bool>,
    #[serde(default)]
    includes: Option<Vec<String>>,
    #[serde(default)]
    excludes: Option<Vec<String>>,
}

#[derive(Debug, Default, Deserialize)]
struct RawCreateIndexBody {
    #[serde(default)]
    mappings: Option<RawMappingBody>,
    #[serde(default)]
    settings: Option<IgnoredAny>,
    #[serde(default)]
    aliases: Option<IgnoredAny>,
}

const MAX_KNN_DIMENSION: u32 = 16_000;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawKnnMethodParamsDef {
    #[serde(default)]
    m: Option<u32>,
    #[serde(default)]
    ef_construction: Option<u32>,
    #[serde(default)]
    ef_search: Option<u32>,
    #[serde(default)]
    nlist: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawKnnMethodDef {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    space_type: Option<String>,
    #[serde(default)]
    parameters: Option<RawKnnMethodParamsDef>,
}

#[derive(Debug, Serialize)]
struct RenderedKnnMethodParamsDef {
    #[serde(skip_serializing_if = "Option::is_none")]
    m: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ef_construction: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ef_search: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nlist: Option<u32>,
}

#[derive(Debug, Serialize)]
struct RenderedKnnMethodDef {
    name: &'static str,
    engine: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    space_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<RenderedKnnMethodParamsDef>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum RenderedMethod<'a> {
    Knn(RenderedKnnMethodDef),
    Raw(&'a serde_json::value::RawValue),
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFieldDef {
    #[serde(rename = "type", default)]
    field_type: Option<String>,
    #[serde(default)]
    properties: Option<BTreeMap<String, RawFieldDef>>,
    #[serde(default, deserialize_with = "deserialize_opt_fields")]
    fields: Option<BTreeMap<String, RawFieldDef>>,
    #[serde(default)]
    dynamic: Option<DynamicMappingMode>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    enabled: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    index: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    doc_values: Option<bool>,
    #[serde(default)]
    max_shingle_size: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    store: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_i64_lenient")]
    ignore_above: Option<i64>,
    #[serde(default, deserialize_with = "deserialize_opt_nullable_string")]
    analyzer: Option<Option<String>>,
    #[serde(default)]
    normalizer: Option<String>,
    #[serde(default)]
    term_vector: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_lenient")]
    format: Option<String>,
    #[serde(default)]
    locale: Option<String>,
    #[serde(default)]
    print_format: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    skip_list: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    enable_position_increments: Option<bool>,
    #[serde(default)]
    search_analyzer: Option<String>,
    #[serde(default)]
    search_quote_analyzer: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    coerce: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    ignore_malformed: Option<bool>,
    #[serde(default)]
    orientation: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    ignore_z_value: Option<bool>,
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    tree: Option<String>,
    #[serde(default)]
    precision: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    points_only: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_f64_lenient")]
    scaling_factor: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    positive_score_impact: Option<bool>,
    #[serde(default)]
    value: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    meta: Option<BTreeMap<String, String>>,
    #[serde(default, deserialize_with = "deserialize_opt_null_value")]
    null_value: Option<RawNullValue>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_vec")]
    copy_to: Option<Vec<String>>,
    #[serde(default)]
    dimension: Option<u32>,
    #[serde(default)]
    data_type: Option<String>,
    #[serde(default)]
    space_type: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    compression_level: Option<String>,
    #[serde(default)]
    method: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "deserialize_opt_contexts")]
    contexts: Option<Vec<RawContextDef>>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    preserve_separators: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_bool_lenient")]
    preserve_position_increments: Option<bool>,
    #[serde(default, alias = "max_input_len")]
    max_input_length: Option<i64>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    norms: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    similarity: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    index_options: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    boost: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    eager_global_ordinals: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    fielddata: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    fielddata_frequency_filter: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    position_increment_gap: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    index_phrases: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    index_prefixes: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    split_queries_on_whitespace: Option<RawParam>,
    #[serde(default)]
    relations: Option<super::join::RawRelations>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    include_in_parent: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    include_in_root: Option<RawParam>,
    #[serde(default, deserialize_with = "deserialize_some_param")]
    disable_objects: Option<RawParam>,
    #[serde(default)]
    model_id: Option<serde_json::Value>,
    #[serde(default)]
    search_model_id: Option<serde_json::Value>,
    #[serde(default)]
    raw_field_type: Option<serde_json::Value>,
    #[serde(default)]
    semantic_info_field_name: Option<serde_json::Value>,
    #[serde(default)]
    chunking: Option<serde_json::Value>,
    #[serde(default)]
    semantic_field_search_analyzer: Option<serde_json::Value>,
    #[serde(default)]
    dense_embedding_config: Option<serde_json::Value>,
    #[serde(default)]
    sparse_encoding_config: Option<serde_json::Value>,
    #[serde(default)]
    skip_existing_embedding: Option<serde_json::Value>,
    #[serde(default)]
    model_selection: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContextDef {
    #[serde(default)]
    name: Option<String>,
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    precision: Option<RawContextPrecision>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawContextPrecision {
    Level(i64),
    Meters(f64),
    Text(String),
}

fn deserialize_opt_contexts<'de, D>(deserializer: D) -> Result<Option<Vec<RawContextDef>>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(RawContextDef),
        Many(Vec<RawContextDef>),
    }
    Ok(match Option::<OneOrMany>::deserialize(deserializer)? {
        None => None,
        Some(OneOrMany::One(one)) => Some(vec![one]),
        Some(OneOrMany::Many(many)) => Some(many),
    })
}

#[derive(Debug, Serialize)]
struct RenderedContextDef {
    name: String,
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    precision: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum RenderedTemplateMapping<'a> {
    Raw(&'a serde_json::value::RawValue),
    Parsed(Box<RenderedFieldDef<'a>>),
}

#[derive(Debug, Serialize)]
struct RenderedDynamicTemplateDef<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    match_mapping_type: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    match_pattern: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "match")]
    match_rule: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unmatch: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path_match: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path_unmatch: Option<&'a str>,
    mapping: RenderedTemplateMapping<'a>,
}

#[derive(Debug, Serialize)]
struct RenderedDerivedScriptDef<'a> {
    lang: &'a str,
    source: &'a str,
}

#[derive(Debug, Serialize)]
struct RenderedDerivedFieldDef<'a> {
    #[serde(rename = "type")]
    field_type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    script: Option<RenderedDerivedScriptDef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefilter_field: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ignore_malformed: Option<bool>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    properties: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
struct RenderedSource<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    enabled: Option<bool>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    includes: &'a [String],
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    excludes: &'a [String],
}

#[derive(Debug, Serialize)]
struct RenderedFieldNames {
    enabled: bool,
}

#[derive(Debug, Serialize)]
struct RenderedRouting {
    required: bool,
}

#[derive(Debug, Serialize)]
struct RenderedMappingBody<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    dynamic: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    date_detection: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dynamic_date_formats: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    numeric_detection: Option<bool>,
    #[serde(rename = "_source", skip_serializing_if = "Option::is_none")]
    source: Option<RenderedSource<'a>>,
    #[serde(rename = "_field_names", skip_serializing_if = "Option::is_none")]
    field_names: Option<RenderedFieldNames>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    meta: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(rename = "_routing", skip_serializing_if = "Option::is_none")]
    routing: Option<RenderedRouting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disable_objects: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dynamic_templates: Option<Vec<BTreeMap<&'a str, RenderedDynamicTemplateDef<'a>>>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derived: BTreeMap<&'a str, RenderedDerivedFieldDef<'a>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    properties: BTreeMap<std::borrow::Cow<'a, str>, RenderedFieldDef<'a>>,
}

#[derive(Debug, Serialize)]
struct RenderedFieldDef<'a> {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    field_type: Option<&'a str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    include_in_parent: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    include_in_root: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    dynamic: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disable_objects: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    doc_values: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_shingle_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ignore_above: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    analyzer: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    normalizer: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    term_vector: Option<&'a str>,
    #[serde(rename = "format", skip_serializing_if = "Option::is_none")]
    date_format: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locale: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    print_format: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skip_list: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_position_increments: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_analyzer: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_quote_analyzer: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    coerce: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ignore_malformed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    orientation: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ignore_z_value: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    precision: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strategy: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    points_only: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scaling_factor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    positive_score_impact: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<BTreeMap<&'a str, &'a str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    null_value: Option<RenderedNullValue<'a>>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    copy_to: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    preserve_separators: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preserve_position_increments: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_input_length: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    contexts: Vec<RenderedContextDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimension: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    space_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compression_level: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    method: Option<RenderedMethod<'a>>,
    #[serde(flatten)]
    params: Option<RenderedParams>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eager_global_ordinals: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    relations: Option<RenderedRelations<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_model_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_field_type: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    semantic_info_field_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chunking: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    semantic_field_search_analyzer: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense_embedding_config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse_encoding_config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skip_existing_embedding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_selection: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    properties: BTreeMap<std::borrow::Cow<'a, str>, RenderedFieldDef<'a>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    fields: BTreeMap<&'a str, RenderedFieldDef<'a>>,
}

/// `relations` of a join field in request order; a single child is shown as a string.
#[derive(Debug)]
struct RenderedRelations<'a>(&'a [(String, Vec<String>)]);

impl Serialize for RenderedRelations<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (parent, children) in self.0 {
            match children.as_slice() {
                [only] => map.serialize_entry(parent, only)?,
                many => map.serialize_entry(parent, many)?,
            }
        }
        map.end()
    }
}

#[derive(Debug, Serialize)]
struct RenderedIndexEntry<'a> {
    mappings: RenderedMappingBody<'a>,
}

/// Maximum JSON container nesting depth accepted by mapping parsers before `serde_json` runs.
/// Individual mapping object depth is still enforced by `index.mapping.depth.limit` (default 20).
pub const MAX_MAPPING_JSON_DEPTH: usize = 1_000;

/// Deserializes mapping JSON after [`check_json_depth`] has verified it stays within the outer
/// limit, allowing deep `index.mapping.depth.limit` configurations beyond `serde_json`'s default
/// 128-level recursion cap.
pub fn deserialize_mapping_json<T: serde::de::DeserializeOwned>(
    json: &[u8],
) -> Result<T, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_slice(json);
    de.disable_recursion_limit();
    let value = T::deserialize(&mut de)?;
    de.end()?;
    Ok(value)
}

/// Rejects JSON payloads nested deeper than `max_depth` without recursing.
pub fn check_json_depth(
    index_name: Option<&str>,
    json: &[u8],
    max_depth: usize,
) -> QuorixResult<()> {
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    for &b in json {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return Err(QuorixError::MapperParsing {
                        reason: format!("JSON nesting depth exceeded maximum ({max_depth})"),
                        index: index_name.map(str::to_owned),
                        caused_by: None,
                    });
                }
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(())
}

/// Returns `true` when the raw create-index JSON enables `index.knn`.
fn settings_knn_enabled(json: &[u8]) -> bool {
    if check_json_depth(None, json, MAX_MAPPING_JSON_DEPTH).is_err() {
        return false;
    }
    let Ok(root) = deserialize_mapping_json::<serde_json::Value>(json) else {
        return false;
    };
    let Some(settings) = root.get("settings").and_then(serde_json::Value::as_object) else {
        return false;
    };
    let as_flag = |v: &serde_json::Value| match v {
        serde_json::Value::Bool(b) => Some(*b),
        serde_json::Value::String(s) if s.eq_ignore_ascii_case("true") => Some(true),
        serde_json::Value::String(s) if s.eq_ignore_ascii_case("false") => Some(false),
        _ => None,
    };
    settings
        .get("index.knn")
        .or_else(|| settings.get("knn"))
        .or_else(|| settings.get("index").and_then(|i| i.get("knn")))
        .and_then(as_flag)
        .unwrap_or(false)
}

fn classify_mapping_parse_error(
    index_name: &str,
    json: &[u8],
    err: &serde_json::Error,
    is_update: bool,
) -> QuorixError {
    if let Some(unknown) = find_semantic_missing_model(json) {
        return QuorixError::IllegalArgument {
            reason: format!("model_id is required for the semantic field at {unknown}"),
        };
    }
    if let Some(unknown) = unknown_parameter_error(index_name, json, err) {
        return unknown;
    }
    if check_json_depth(None, json, MAX_MAPPING_JSON_DEPTH).is_ok()
        && let Ok(root) = deserialize_mapping_json::<serde_json::Value>(json)
    {
        let mappings = if is_update {
            Some(&root)
        } else {
            root.get("mappings")
        };
        if let Some(obj) = mappings.and_then(serde_json::Value::as_object) {
            if is_update
                && let Some(props) = obj.get("properties")
                && !props.is_object()
                && !props.is_null()
            {
                return QuorixError::ParseException {
                    reason: "properties must be a map type".to_owned(),
                    caused_by: None,
                };
            }
            if is_update
                && let Some(dynamic_val) = obj.get("dynamic")
                && (err.to_string().contains("DynamicMappingMode")
                    || err.to_string().contains("unknown variant")
                    || err.to_string().contains("invalid value"))
            {
                let caused_by = (!dynamic_val.is_null()).then(|| {
                    let shown = dynamic_val
                        .as_str()
                        .map_or_else(|| dynamic_val.to_string(), str::to_owned);
                    Box::new(CausedBy::new(
                        "illegal_argument_exception",
                        format!(
                            "Failed to parse value [{shown}] as only [true] or [false] are allowed."
                        ),
                    ))
                });
                return QuorixError::Typed {
                    status: 400,
                    error_type: "illegal_argument_exception".to_owned(),
                    reason: "Could not convert [dynamic.dynamic] to boolean".to_owned(),
                    caused_by,
                };
            }
            if let Some(src) = obj.get("_source")
                && !src.is_object()
                && !src.is_null()
            {
                return mapper_illegal_arg(
                    index_name,
                    "[_parent] must be an object containing [type]",
                );
            }
            if let Some(path) = first_non_object_property_path(obj.get("properties"), "") {
                return QuorixError::IllegalArgument {
                    reason: format!("Expect the field config at the path {path} should be a map."),
                };
            }
        }
    }
    mapper_err(
        index_name,
        format!(
            "{}: {err}",
            if is_update {
                "failed to parse mapping JSON"
            } else {
                "failed to parse create-index JSON"
            }
        ),
    )
}

fn first_non_object_property_path(
    props: Option<&serde_json::Value>,
    prefix: &str,
) -> Option<String> {
    let map = props.and_then(serde_json::Value::as_object)?;
    for (key, value) in map {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        if !value.is_object() && !value.is_null() {
            return Some(path);
        }
        if let Some(nested) = first_non_object_property_path(value.get("properties"), &path) {
            return Some(nested);
        }
    }
    None
}

/// Parses and validates an OpenSearch 3.10.1 mapping body (`PUT /{index}/_mapping` or the
/// `"mappings"` object inside `PUT /{index}`) into a canonical [`IndexMapping`].
pub fn parse_mapping_body(index_name: &str, json: &[u8]) -> QuorixResult<IndexMapping> {
    if json.iter().all(u8::is_ascii_whitespace) {
        return Err(mapper_err(index_name, "mapping body must not be empty"));
    }
    check_json_depth(Some(index_name), json, MAX_MAPPING_JSON_DEPTH)?;
    let raw: RawMappingBody = deserialize_mapping_json(json)
        .map_err(|err| classify_mapping_parse_error(index_name, json, &err, false))?;

    let mut mapping = IndexMapping::new();
    if let Some(dynamic) = raw.dynamic {
        mapping.dynamic = dynamic;
        mapping.dynamic_explicit = true;
    }
    if let Some(date_detection) = raw.date_detection {
        mapping.date_detection = date_detection;
    }
    if let Some(dynamic_date_formats) = raw.dynamic_date_formats {
        for format in &dynamic_date_formats {
            super::date_format_check::validate_date_format(format)
                .map_err(|reason| bad_date_format(index_name, "", &reason))?;
        }
        mapping.dynamic_date_formats = Some(dynamic_date_formats);
    }
    if let Some(numeric_detection) = raw.numeric_detection {
        mapping.numeric_detection = numeric_detection;
    }
    if let Some(source) = raw.source {
        if let Some(enabled) = source.enabled {
            mapping.source_enabled = enabled;
        }
        if let Some(includes) = source.includes {
            mapping.source_includes = includes;
        }
        if let Some(excludes) = source.excludes {
            mapping.source_excludes = excludes;
        }
    }
    if let Some(enabled) = raw.field_names.and_then(|f| f.enabled) {
        mapping.field_names_enabled = enabled;
    }
    if let Some(meta) = raw._meta {
        mapping.meta_json = serde_json::to_string(&meta).ok();
    }
    if let Some(required) = parse_routing_mapping(raw.routing.as_ref())? {
        mapping.routing_required = required;
    }
    if let Some(flag) = disable_objects_flag(index_name, raw.disable_objects.as_ref())? {
        mapping.disable_objects = flag;
    }
    if let Some(raw_templates) = raw.dynamic_templates {
        mapping.dynamic_templates = parse_dynamic_templates(index_name, raw_templates)?;
        mapping.dynamic_templates_explicit = true;
    }

    if let Some(properties) = raw.properties {
        insert_raw_properties(
            index_name,
            &mut mapping.fields,
            properties,
            "",
            None,
            mapping.disable_objects,
            ParseMode::Strict,
            true,
            false,
        )?;
    }
    if let Some(derived) = raw.derived {
        insert_derived_fields(index_name, &mut mapping.fields, derived)?;
    }
    validate_aliases(index_name, &mapping.fields, &mapping.fields)?;
    super::join::validate_join_fields(index_name, &mapping.fields, &BTreeMap::new())?;

    Ok(mapping)
}

/// Parses the optional `"mappings"` object from a `PUT /{index}` request body without allocating
/// a JSON DOM for sibling sections (`"settings"`, `"aliases"`).
///
/// An empty or whitespace-only request body returns [`IndexMapping::default`].
pub fn parse_create_index_mapping(index_name: &str, json: &[u8]) -> QuorixResult<IndexMapping> {
    parse_create_index_mapping_mode(index_name, json, ParseMode::Strict)
}

/// Lenient variant of [`parse_create_index_mapping`] for opening stored 1.0.x indices and
/// snapshot restores, preserving legacy restricted field types and trailing-dot field names.
pub fn parse_create_index_mapping_lenient(
    index_name: &str,
    json: &[u8],
) -> QuorixResult<IndexMapping> {
    parse_create_index_mapping_mode(index_name, json, ParseMode::LegacyLenient)
}

/// Lenient variant of [`parse_create_index_mapping`] for creating indices from or simulating
/// templates: keeps 1.0.x restricted field types loadable while stripping trailing dots like
/// OpenSearch 3.10.1.
pub fn parse_create_index_mapping_from_template(
    index_name: &str,
    json: &[u8],
) -> QuorixResult<IndexMapping> {
    parse_create_index_mapping_mode(index_name, json, ParseMode::TemplateLenient)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Strict,
    TemplateLenient,
    LegacyLenient,
}

impl ParseMode {
    const fn is_strict(self) -> bool {
        matches!(self, Self::Strict)
    }

    const fn keeps_trailing_dots(self) -> bool {
        matches!(self, Self::LegacyLenient)
    }
}

fn parse_create_index_mapping_mode(
    index_name: &str,
    json: &[u8],
    mode: ParseMode,
) -> QuorixResult<IndexMapping> {
    if json.iter().all(u8::is_ascii_whitespace) {
        return Ok(IndexMapping::default());
    }
    check_json_depth(Some(index_name), json, MAX_MAPPING_JSON_DEPTH)?;
    let index_knn = settings_knn_enabled(json);
    let raw: RawCreateIndexBody = deserialize_mapping_json(json)
        .map_err(|err| classify_mapping_parse_error(index_name, json, &err, false))?;
    let _ = (&raw.settings, &raw.aliases);

    let Some(body) = raw.mappings else {
        return Ok(IndexMapping::default());
    };

    let mut mapping = IndexMapping::new();
    if let Some(dynamic) = body.dynamic {
        mapping.dynamic = dynamic;
        mapping.dynamic_explicit = true;
    }
    if let Some(date_detection) = body.date_detection {
        mapping.date_detection = date_detection;
    }
    if let Some(dynamic_date_formats) = body.dynamic_date_formats {
        for format in &dynamic_date_formats {
            super::date_format_check::validate_date_format(format)
                .map_err(|reason| bad_date_format(index_name, "", &reason))?;
        }
        mapping.dynamic_date_formats = Some(dynamic_date_formats);
    }
    if let Some(numeric_detection) = body.numeric_detection {
        mapping.numeric_detection = numeric_detection;
    }
    if let Some(source) = body.source {
        if let Some(enabled) = source.enabled {
            mapping.source_enabled = enabled;
        }
        if let Some(includes) = source.includes {
            mapping.source_includes = includes;
        }
        if let Some(excludes) = source.excludes {
            mapping.source_excludes = excludes;
        }
    }
    if let Some(enabled) = body.field_names.and_then(|f| f.enabled) {
        mapping.field_names_enabled = enabled;
    }
    if let Some(meta) = body._meta {
        mapping.meta_json = serde_json::to_string(&meta).ok();
    }
    if let Some(required) = parse_routing_mapping(body.routing.as_ref())? {
        mapping.routing_required = required;
    }
    if let Some(flag) = disable_objects_flag(index_name, body.disable_objects.as_ref())? {
        mapping.disable_objects = flag;
    }
    if let Some(raw_templates) = body.dynamic_templates {
        mapping.dynamic_templates = parse_dynamic_templates(index_name, raw_templates)?;
        mapping.dynamic_templates_explicit = true;
    }

    if let Some(properties) = body.properties {
        insert_raw_properties(
            index_name,
            &mut mapping.fields,
            properties,
            "",
            None,
            mapping.disable_objects,
            mode,
            index_knn,
            false,
        )?;
    }
    if let Some(derived) = body.derived {
        insert_derived_fields(index_name, &mut mapping.fields, derived)?;
    }
    validate_aliases(index_name, &mapping.fields, &mapping.fields)?;
    super::join::validate_join_fields(index_name, &mapping.fields, &BTreeMap::new())?;

    Ok(mapping)
}

/// Parses and validates an explicit `PUT /{index}/_mapping` body against an existing
/// [`IndexMapping`], returning a canonical [`PutMappingDelta`].
///
/// Omitted immutable parameters (`index`, `doc_values`, `store`, `analyzer`, `enabled`) inherit
/// their values from `existing` so additive multi-field or nested property updates succeed,
/// while any explicitly supplied incompatible type or immutable parameter change fails immediately
/// with [`QuorixError::MapperParsing`] (`400 mapper_parsing_exception`) or
/// [`QuorixError::IllegalArgument`] (`400 illegal_argument_exception`).
pub fn parse_put_mapping_delta(
    index_name: &str,
    index_uuid: IndexUuid,
    existing: &IndexMapping,
    json: &[u8],
) -> QuorixResult<PutMappingDelta> {
    parse_put_mapping_delta_with_knn(index_name, index_uuid, existing, json, false)
}

/// Variant of [`parse_put_mapping_delta`] that knows whether the target index has `index.knn`.
pub fn parse_put_mapping_delta_with_knn(
    index_name: &str,
    index_uuid: IndexUuid,
    existing: &IndexMapping,
    json: &[u8],
    index_knn: bool,
) -> QuorixResult<PutMappingDelta> {
    if json.iter().all(u8::is_ascii_whitespace) {
        return Err(QuorixError::ParseException {
            reason: "request body is required".to_owned(),
            caused_by: None,
        });
    }
    check_json_depth(Some(index_name), json, MAX_MAPPING_JSON_DEPTH)?;
    if let Ok(serde_json::Value::Object(root)) = deserialize_mapping_json::<serde_json::Value>(json)
        && root.len() == 1
        && root.contains_key("_doc")
    {
        return Err(QuorixError::IllegalArgument {
            reason: "Types cannot be provided in put mapping requests".to_owned(),
        });
    }
    let raw: RawMappingBody = deserialize_mapping_json(json)
        .map_err(|err| classify_mapping_parse_error(index_name, json, &err, true))?;

    if let Some(source) = raw.source.as_ref() {
        if let Some(enabled) = source.enabled
            && enabled != existing.source_enabled
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [_source] conflicts with existing mapper:\n\tCannot update parameter [enabled] from [{}] to [{enabled}]",
                    existing.source_enabled
                ),
            });
        }
        if let Some(includes) = source.includes.as_ref()
            && !includes.is_empty()
            && *includes != existing.source_includes
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [_source] conflicts with existing mapper:\n\tCannot update parameter [includes] from [[{}]] to [[{}]]",
                    existing.source_includes.join(", "),
                    includes.join(", ")
                ),
            });
        }
        if let Some(excludes) = source.excludes.as_ref()
            && !excludes.is_empty()
            && *excludes != existing.source_excludes
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [_source] conflicts with existing mapper:\n\tCannot update parameter [excludes] from [[{}]] to [[{}]]",
                    existing.source_excludes.join(", "),
                    excludes.join(", ")
                ),
            });
        }
    }

    let routing_required = parse_routing_mapping(raw.routing.as_ref())?;
    if let Some(required) = routing_required
        && required != existing.routing_required
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Mapper for [_routing] conflicts with existing mapper:\n\tCannot update parameter [required] from [{}] to [{required}]",
                existing.routing_required
            ),
        });
    }
    // OpenSearch replaces dynamic_templates wholesale on PUT /_mapping (including with []).
    let (dynamic_templates, dynamic_templates_explicit) = match raw.dynamic_templates {
        Some(raw_templates) => (
            Some(parse_dynamic_templates(index_name, raw_templates)?),
            Some(true),
        ),
        None => (None, None),
    };
    let field_names_enabled = raw.field_names.and_then(|f| f.enabled);
    let meta_json = raw._meta.and_then(|m| serde_json::to_string(&m).ok());
    if let Some(flag) = disable_objects_flag(index_name, raw.disable_objects.as_ref())?
        && flag != existing.disable_objects
    {
        return Err(mapper_err(
            index_name,
            format!(
                "Cannot update parameter [disable_objects] from [{}] to [{flag}]",
                existing.disable_objects
            ),
        ));
    }
    let root = MappingRootUpdate {
        dynamic: raw.dynamic,
        date_detection: raw.date_detection,
        numeric_detection: raw.numeric_detection,
        dynamic_date_formats: raw.dynamic_date_formats,
        dynamic_templates,
        dynamic_templates_explicit,
        dynamic_explicit: raw.dynamic.map(|_| true),
        source_includes: None,
        source_excludes: None,
        field_names_enabled,
        meta_json,
        routing_required,
    };
    let root = root.changes(existing).then_some(root);
    let with_root = |delta: PutMappingDelta| match root.clone() {
        Some(root) => delta.with_root(root),
        None => delta,
    };

    let properties = raw.properties.unwrap_or_default();
    let derived = raw.derived.unwrap_or_default();
    if properties.is_empty() && derived.is_empty() {
        return Ok(with_root(PutMappingDelta::new(index_uuid, Vec::new())));
    }

    let mut staged: BTreeMap<String, FieldMapping> = BTreeMap::new();
    if !properties.is_empty() {
        insert_raw_properties(
            index_name,
            &mut staged,
            properties,
            "",
            Some(&existing.fields),
            existing.disable_objects,
            ParseMode::Strict,
            index_knn,
            true,
        )
        .map_err(put_mapping_date_format_error)
        .map_err(|err| match err {
            QuorixError::MapperParsing {
                caused_by: Some(cause),
                ..
            } if cause.reason == EMPTY_FIELD_NAME => QuorixError::IllegalArgument {
                reason: EMPTY_FIELD_NAME.to_owned(),
            },
            other => other,
        })?;
    }
    if !derived.is_empty() {
        insert_derived_fields(index_name, &mut staged, derived)?;
    }
    validate_aliases(index_name, &staged, &existing.fields)?;
    super::join::validate_join_fields(index_name, &staged, &existing.fields)?;

    let group = DocMappingGroup::new(0, staged.into_values().collect());
    Ok(with_root(PutMappingDelta::new(index_uuid, vec![group])))
}

/// Renders an [`IndexMapping`] into OpenSearch 3.10.1 `GET /{index}/_mapping` inner JSON format.
pub fn render_mapping_json(mapping: &IndexMapping) -> QuorixResult<String> {
    render_mapping_json_with_analyzers(mapping, false, false)
}

/// Renders an [`IndexMapping`] knowing whether `default_search` and `default_search_quote`
/// analyzers exist in the index settings, matching OpenSearch `TextParams.Analyzers`.
pub fn render_mapping_json_with_analyzers(
    mapping: &IndexMapping,
    has_default_search: bool,
    has_default_search_quote: bool,
) -> QuorixResult<String> {
    let body = build_rendered_mapping_body(mapping, has_default_search, has_default_search_quote);
    serde_json::to_string(&body).map_err(|err| QuorixError::Internal {
        reason: format!("failed to render mapping JSON: {err}"),
        caused_by: None,
    })
}

/// Renders the full OpenSearch 3.10.1 `GET /{index}/_mapping` response envelope JSON:
/// `{"<index_name>":{"mappings":{...}}}`.
pub fn render_index_mapping_response(
    index_name: &str,
    mapping: &IndexMapping,
) -> QuorixResult<String> {
    let mut top = BTreeMap::new();
    top.insert(
        index_name,
        RenderedIndexEntry {
            mappings: build_rendered_mapping_body(mapping, false, false),
        },
    );
    serde_json::to_string(&top).map_err(|err| QuorixError::Internal {
        reason: format!("failed to render index mapping response JSON: {err}"),
        caused_by: None,
    })
}

fn insert_derived_fields(
    index_name: &str,
    target: &mut BTreeMap<String, FieldMapping>,
    derived: BTreeMap<String, serde_json::Value>,
) -> QuorixResult<()> {
    for (name, raw_spec) in derived {
        if raw_spec.get("script").is_none() {
            // OpenSearch accepts a scriptless derived field definition and keeps it in `_mapping`.
            let kind = raw_spec
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if !kind.is_empty() {
                super::derived::DerivedFieldType::parse(kind).map_err(|err| match err {
                    QuorixError::MapperParsing { reason, .. } => mapper_err(index_name, reason),
                    other => other,
                })?;
            }
            let mut field = FieldMapping::new(&name, FieldType::Derived);
            field.indexed = false;
            field.doc_values = false;
            field.stored = false;
            if !kind.is_empty() {
                set_meta_value(&mut field, FIELD_META_DERIVED_TYPE, Some(kind));
            }
            target.insert(name, field);
            continue;
        }
        let spec: DerivedFieldSpec = serde_json::from_value(raw_spec).map_err(|err| {
            mapper_err(index_name, format!("failed to parse mapping JSON: {err}"))
        })?;
        spec.validate(&name).map_err(|err| match err {
            QuorixError::MapperParsing { reason, .. } => mapper_err(index_name, reason),
            other => other,
        })?;
        let mut field = FieldMapping::new(&name, FieldType::Derived);
        field.indexed = false;
        field.doc_values = false;
        field.stored = false;
        set_meta_value(
            &mut field,
            FIELD_META_DERIVED_TYPE,
            Some(spec.field_type.as_str()),
        );
        set_meta_value(
            &mut field,
            FIELD_META_DERIVED_SCRIPT_LANG,
            Some(spec.script.lang.as_str()),
        );
        set_meta_value(
            &mut field,
            FIELD_META_DERIVED_SCRIPT_SOURCE,
            Some(spec.script.source.as_str()),
        );
        set_meta_value(
            &mut field,
            FIELD_META_DERIVED_PREFILTER_FIELD,
            spec.prefilter_field.as_deref(),
        );
        set_meta_value(
            &mut field,
            FIELD_META_DERIVED_FORMAT,
            spec.format.as_deref(),
        );
        if spec.ignore_malformed {
            set_meta_value(
                &mut field,
                FIELD_META_DERIVED_IGNORE_MALFORMED,
                Some("true"),
            );
        }
        if !spec.properties.is_empty() {
            let raw = serde_json::to_string(&spec.properties).unwrap_or_default();
            set_meta_value(
                &mut field,
                FIELD_META_DERIVED_PROPERTIES,
                Some(raw.as_str()),
            );
        }
        target.insert(name, field);
    }
    Ok(())
}

fn build_rendered_mapping_body(
    mapping: &IndexMapping,
    has_default_search: bool,
    has_default_search_quote: bool,
) -> RenderedMappingBody<'_> {
    let mut properties = BTreeMap::new();
    let mut derived = BTreeMap::new();
    for (name, field) in &mapping.fields {
        if field.field_type == FieldType::Derived {
            if let Some(meta) = field.meta.as_ref()
                && let Some(dtype) = meta.get(FIELD_META_DERIVED_TYPE).map(String::as_str)
            {
                let script = meta
                    .get(FIELD_META_DERIVED_SCRIPT_SOURCE)
                    .map(String::as_str)
                    .map(|source| RenderedDerivedScriptDef {
                        lang: meta
                            .get(FIELD_META_DERIVED_SCRIPT_LANG)
                            .map_or("painless", String::as_str),
                        source,
                    });
                derived.insert(
                    name.as_str(),
                    RenderedDerivedFieldDef {
                        field_type: dtype,
                        script,
                        prefilter_field: meta
                            .get(FIELD_META_DERIVED_PREFILTER_FIELD)
                            .map(String::as_str),
                        format: meta.get(FIELD_META_DERIVED_FORMAT).map(String::as_str),
                        ignore_malformed: meta
                            .get(FIELD_META_DERIVED_IGNORE_MALFORMED)
                            .is_some_and(|v| v == "true")
                            .then_some(true),
                        properties: meta
                            .get(FIELD_META_DERIVED_PROPERTIES)
                            .and_then(|raw| serde_json::from_str(raw).ok())
                            .unwrap_or_default(),
                    },
                );
            }
            continue;
        }
        properties.insert(
            std::borrow::Cow::Borrowed(name.as_str()),
            render_field_def(field, has_default_search, has_default_search_quote),
        );
    }
    let dynamic_templates_vec: Vec<_> = mapping
        .dynamic_templates
        .iter()
        .map(|tpl| {
            let mut inner = BTreeMap::new();
            let rendered_mapping = match tpl
                .raw_mapping_json
                .as_deref()
                .and_then(|raw| serde_json::from_str::<&serde_json::value::RawValue>(raw).ok())
            {
                Some(raw) => RenderedTemplateMapping::Raw(raw),
                None => {
                    let mut rendered_field = render_field_def(&tpl.mapping, false, false);
                    if let Some(raw_type) = tpl.mapping_type_template.as_deref() {
                        rendered_field.field_type = Some(raw_type);
                    }
                    if rendered_field.analyzer.is_none()
                        && let Some(raw_analyzer) = tpl
                            .mapping
                            .meta
                            .as_ref()
                            .and_then(|m| m.get(FIELD_META_ANALYZER_TEMPLATE))
                            .map(String::as_str)
                    {
                        rendered_field.analyzer = Some(raw_analyzer);
                    }
                    RenderedTemplateMapping::Parsed(Box::new(rendered_field))
                }
            };
            inner.insert(
                tpl.name.as_str(),
                RenderedDynamicTemplateDef {
                    match_mapping_type: tpl.match_mapping_type.as_deref(),
                    match_pattern: tpl.match_pattern.as_deref(),
                    match_rule: tpl.match_rule.as_deref(),
                    unmatch: tpl.unmatch.as_deref(),
                    path_match: tpl.path_match.as_deref(),
                    path_unmatch: tpl.path_unmatch.as_deref(),
                    mapping: rendered_mapping,
                },
            );
            inner
        })
        .collect();
    let dynamic_templates = (!dynamic_templates_vec.is_empty()
        || mapping.dynamic_templates_explicit)
        .then_some(dynamic_templates_vec);
    let source = (!mapping.source_enabled
        || !mapping.source_includes.is_empty()
        || !mapping.source_excludes.is_empty())
    .then_some(RenderedSource {
        enabled: (!mapping.source_enabled).then_some(false),
        includes: mapping.source_includes.as_slice(),
        excludes: mapping.source_excludes.as_slice(),
    });
    let field_names =
        (!mapping.field_names_enabled).then_some(RenderedFieldNames { enabled: false });
    let meta = mapping
        .meta_json
        .as_deref()
        .and_then(|raw| serde_json::from_str::<BTreeMap<String, serde_json::Value>>(raw).ok());
    RenderedMappingBody {
        dynamic: (mapping.dynamic != DynamicMappingMode::True || mapping.dynamic_explicit)
            .then_some(mapping.dynamic.as_str()),
        date_detection: (!mapping.date_detection).then_some(false),
        dynamic_date_formats: mapping.dynamic_date_formats.as_deref(),
        numeric_detection: mapping.numeric_detection.then_some(true),
        source,
        field_names,
        meta,
        routing: mapping
            .routing_required
            .then_some(RenderedRouting { required: true }),
        disable_objects: mapping.disable_objects.then_some(true),
        dynamic_templates,
        derived,
        properties,
    }
}

fn render_field_def(
    field: &FieldMapping,
    has_default_search: bool,
    has_default_search_quote: bool,
) -> RenderedFieldDef<'_> {
    let mut properties = BTreeMap::new();
    let mut fields = BTreeMap::new();

    if matches!(field.field_type, FieldType::Object | FieldType::Nested) {
        for (name, sub) in &field.sub_fields {
            properties.insert(
                std::borrow::Cow::Borrowed(name.as_str()),
                render_field_def(sub, has_default_search, has_default_search_quote),
            );
        }
        let emit_type = field.field_type == FieldType::Nested
            || field.enabled == Some(false)
            || field.sub_fields.is_empty();
        return RenderedFieldDef {
            field_type: emit_type.then_some(field.field_type.as_str()),
            include_in_parent: field.include_in_parent == Some(true),
            include_in_root: field.include_in_root == Some(true),
            dynamic: field.dynamic.map(|d| d.as_str()),
            enabled: field.enabled,
            disable_objects: field.disable_objects,
            index: None,
            doc_values: None,
            max_shingle_size: None,
            store: None,
            ignore_above: None,
            analyzer: None,
            normalizer: None,
            term_vector: None,
            date_format: None,
            locale: None,
            print_format: None,
            skip_list: None,
            enable_position_increments: None,
            search_analyzer: None,
            search_quote_analyzer: None,
            coerce: None,
            ignore_malformed: None,
            orientation: None,
            ignore_z_value: None,
            strategy: None,
            precision: None,
            points_only: None,
            scaling_factor: None,
            positive_score_impact: None,
            value: None,
            path: None,
            meta: (field.field_type != FieldType::SparseVector)
                .then(|| filtered_meta(field))
                .flatten(),
            null_value: None,
            copy_to: &[],
            preserve_separators: None,
            preserve_position_increments: None,
            max_input_length: None,
            contexts: Vec::new(),
            dimension: None,
            data_type: None,
            space_type: None,
            mode: None,
            compression_level: None,
            method: None,
            params: None,
            eager_global_ordinals: None,
            relations: None,
            model_id: None,
            search_model_id: None,
            raw_field_type: None,
            semantic_info_field_name: None,
            chunking: None,
            semantic_field_search_analyzer: None,
            dense_embedding_config: None,
            sparse_encoding_config: None,
            skip_existing_embedding: None,
            model_selection: None,
            properties,
            fields,
        };
    }

    for (name, sub) in &field.sub_fields {
        fields.insert(
            name.as_str(),
            render_field_def(sub, has_default_search, has_default_search_quote),
        );
    }
    let eff_type = super::semantic::semantic_raw_field_type(field);
    let default_indexed = !matches!(
        eff_type,
        FieldType::Binary | FieldType::Alias | FieldType::Derived
    );
    let default_dv = !matches!(
        eff_type,
        FieldType::Text
            | FieldType::MatchOnlyText
            | FieldType::SearchAsYouType
            | FieldType::Object
            | FieldType::Nested
            | FieldType::Binary
            | FieldType::KnnVector
            | FieldType::Percolator
            | FieldType::Alias
            | FieldType::Derived
            | FieldType::ConstantKeyword
            | FieldType::GeoShape
            | FieldType::XyShape
            | FieldType::RankFeature
            | FieldType::RankFeatures
    );
    let join_config = (field.field_type == FieldType::Join).then(|| {
        field
            .join
            .as_ref()
            .map_or_else(JoinConfig::default, Clone::clone)
    });
    let join_eager = join_config.as_ref().map(|c| c.eager_global_ordinals);
    let join_relations = field
        .join
        .as_ref()
        .map(|c| RenderedRelations(&c.relations))
        .or_else(|| (field.field_type == FieldType::Join).then_some(RenderedRelations(&[])));
    let space_explicit = meta_str(field, FIELD_META_KNN_SPACE_EXPLICIT) == Some("true");
    let (dimension, data_type, space_type, mode, compression_level, method) = match field.knn {
        Some(knn) => {
            let rendered_method = knn.method.map(|m| RenderedKnnMethodDef {
                name: m.name.as_str(),
                engine: m.engine.as_str(),
                space_type: m.space_type.map(KnnSpaceType::as_str),
                parameters: (!m.parameters.is_empty()).then_some(RenderedKnnMethodParamsDef {
                    m: m.parameters.m,
                    ef_construction: m.parameters.ef_construction,
                    ef_search: m.parameters.ef_search,
                    nlist: m.parameters.nlist,
                }),
            });
            let rendered_data_type = match knn.data_type {
                KnnDataType::Float => None,
                KnnDataType::Byte => Some("BYTE"),
                KnnDataType::Binary => Some("BINARY"),
            };
            (
                Some(knn.dimension),
                rendered_data_type,
                (space_explicit
                    && rendered_method
                        .as_ref()
                        .and_then(|m| m.space_type)
                        .is_none())
                .then_some(knn.space_type.as_str()),
                (knn.mode != KnnVectorMode::InMemory).then_some(knn.mode.as_str()),
                knn.compression_level.map(KnnCompressionLevel::as_str),
                rendered_method,
            )
        }
        None => (None, None, None, None, None, None),
    };
    let is_completion = field.field_type == FieldType::Completion;
    let search_analyzer = field_search_analyzer(field);
    let search_quote_analyzer = field_search_quote_analyzer(field);
    let (rendered_analyzer, rendered_search_analyzer, rendered_search_quote_analyzer) =
        if is_completion {
            (
                Some(field.analyzer.as_deref().unwrap_or("simple")),
                search_analyzer,
                search_quote_analyzer,
            )
        } else if matches!(
            eff_type,
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
        ) {
            // Mirrors OpenSearch TextParams.Analyzers serializer checks.
            let eff_a = field.analyzer.as_deref().unwrap_or("default");
            let default_sa = if has_default_search {
                "default_search"
            } else {
                eff_a
            };
            let eff_sa = search_analyzer.unwrap_or(default_sa);
            let default_sq = if has_default_search_quote {
                "default_search_quote"
            } else {
                eff_sa
            };
            let eff_sq = search_quote_analyzer.unwrap_or(default_sq);
            let emit_a = eff_a != "default" || eff_a != eff_sa || eff_a != eff_sq;
            let emit_sa = eff_sa != default_sa || eff_sa != eff_sq;
            let emit_sq = eff_sq != default_sq;
            (
                emit_a.then_some(eff_a),
                emit_sa.then_some(eff_sa),
                emit_sq.then_some(eff_sq),
            )
        } else {
            (
                field.analyzer.as_deref(),
                search_analyzer,
                search_quote_analyzer,
            )
        };
    let rendered_ignore_above = meta_str(field, FIELD_META_IGNORE_ABOVE_NEG)
        .and_then(|s| s.parse::<i64>().ok())
        .or_else(|| field.ignore_above.map(i64::from));
    let rendered_method = if field.field_type == FieldType::SparseVector {
        meta_str(field, FIELD_META_SPARSE_METHOD)
            .and_then(|raw| serde_json::from_str::<&serde_json::value::RawValue>(raw).ok())
            .map(RenderedMethod::Raw)
    } else {
        method.map(RenderedMethod::Knn)
    };
    RenderedFieldDef {
        field_type: Some(field.field_type.as_str()),
        include_in_parent: false,
        include_in_root: false,
        dynamic: None,
        enabled: None,
        disable_objects: None,
        index: match eff_type {
            FieldType::Version => Some(field.indexed),
            FieldType::Completion
            | FieldType::GeoPoint
            | FieldType::GeoShape
            | FieldType::XyShape
            | FieldType::XyPoint
            | FieldType::RankFeature
            | FieldType::RankFeatures
            | FieldType::Wildcard
            | FieldType::KnnVector
            | FieldType::SparseVector => None,
            _ => (default_indexed && !field.indexed).then_some(false),
        },
        doc_values: match eff_type {
            FieldType::Completion | FieldType::SparseVector => None,
            // OpenSearch 3.10.1 returns `doc_values: true` for flat `knn_vector` even if false was passed.
            FieldType::KnnVector => field
                .knn
                .is_some_and(|k| k.method.is_none())
                .then_some(true),
            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint => {
                meta_str(field, FIELD_META_DOC_VALUES_OFF).map(|_| false)
            }
            FieldType::SearchAsYouType => Some(false),
            FieldType::Wildcard => Some(field.doc_values),
            _ => (default_dv && !field.doc_values).then_some(false),
        },
        max_shingle_size: (eff_type == FieldType::SearchAsYouType)
            .then(|| u32::try_from(field_max_shingle_size(field)).unwrap_or(3)),
        store: if matches!(
            eff_type,
            FieldType::Completion
                | FieldType::RankFeature
                | FieldType::RankFeatures
                | FieldType::Wildcard
                | FieldType::SparseVector
        ) {
            None
        } else {
            (field.stored || field.store == Some(true)).then_some(true)
        },
        ignore_above: rendered_ignore_above,
        analyzer: rendered_analyzer,
        normalizer: field_normalizer(field),
        term_vector: field_term_vector(field),
        date_format: field_date_format(field).filter(|fmt| {
            !(eff_type == FieldType::Date && *fmt == "strict_date_optional_time||epoch_millis")
        }),
        locale: matches!(
            eff_type,
            FieldType::Date | FieldType::DateNanos | FieldType::DateRange
        )
        .then(|| meta_str(field, FIELD_META_LOCALE))
        .flatten(),
        print_format: meta_str(field, FIELD_META_PRINT_FORMAT),
        skip_list: meta_str(field, FIELD_META_SKIP_LIST).map(|v| v == "true"),
        enable_position_increments: meta_str(field, FIELD_META_ENABLE_POSITION_INCREMENTS)
            .map(|v| v == "true"),
        search_analyzer: rendered_search_analyzer,
        search_quote_analyzer: rendered_search_quote_analyzer,
        coerce: field.coerce,
        ignore_malformed: field.ignore_malformed,
        orientation: meta_str(field, FIELD_META_ORIENTATION),
        ignore_z_value: meta_str(field, FIELD_META_IGNORE_Z).map(|v| v == "true"),
        strategy: meta_str(field, FIELD_META_SHAPE_STRATEGY),
        precision: meta_str(field, FIELD_META_SHAPE_PRECISION),
        points_only: meta_str(field, FIELD_META_SHAPE_POINTS_ONLY).map(|v| v == "true"),
        scaling_factor: field.scaling_factor,
        positive_score_impact: (field.field_type == FieldType::RankFeature
            && !field_positive_score_impact(field))
        .then_some(false),
        value: field.constant_value.as_deref(),
        path: field.alias_path.as_deref(),
        meta: (field.field_type != FieldType::SparseVector)
            .then(|| filtered_meta(field))
            .flatten(),
        null_value: render_null_value(field),
        copy_to: field.copy_to.as_slice(),
        preserve_separators: is_completion
            .then(|| completion_flag(field, FIELD_META_PRESERVE_SEPARATORS)),
        preserve_position_increments: is_completion
            .then(|| completion_flag(field, FIELD_META_PRESERVE_POSITION_INCREMENTS)),
        max_input_length: is_completion
            .then(|| super::completion::completion_max_input_length(field)),
        contexts: if is_completion {
            render_completion_contexts(field)
        } else {
            Vec::new()
        },
        dimension,
        data_type,
        space_type,
        mode,
        compression_level,
        method: rendered_method,
        params: render_params(field),
        eager_global_ordinals: join_eager,
        relations: join_relations,
        model_id: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_model_id(field))
            .flatten(),
        search_model_id: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_search_model_id(field))
            .flatten(),
        raw_field_type: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_raw_field_type_str(field)),
        semantic_info_field_name: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_info_field_name(field))
            .flatten(),
        chunking: (field.field_type == FieldType::Semantic)
            .then(|| {
                super::semantic::semantic_chunking_json(field)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            })
            .flatten(),
        semantic_field_search_analyzer: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_search_analyzer(field))
            .flatten(),
        dense_embedding_config: (field.field_type == FieldType::Semantic)
            .then(|| {
                super::semantic::semantic_dense_config_json(field)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            })
            .flatten(),
        sparse_encoding_config: (field.field_type == FieldType::Semantic)
            .then(|| {
                super::semantic::semantic_sparse_config_json(field)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            })
            .flatten(),
        skip_existing_embedding: (field.field_type == FieldType::Semantic)
            .then(|| super::semantic::semantic_skip_existing(field))
            .flatten(),
        model_selection: (field.field_type == FieldType::Semantic)
            .then(|| {
                super::semantic::semantic_model_selection_json(field)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            })
            .flatten(),
        properties,
        fields,
    }
}

fn parse_dynamic_templates(
    index_name: &str,
    raw_templates: Vec<BTreeMap<String, RawDynamicTemplateDef>>,
) -> QuorixResult<Vec<DynamicTemplate>> {
    let mut templates = Vec::with_capacity(raw_templates.len());
    for entry in raw_templates {
        if entry.len() != 1 {
            return Err(mapper_err(
                index_name,
                "each entry in [dynamic_templates] must contain exactly one template definition",
            ));
        }
        let (tpl_name, def) = entry.into_iter().next().expect("checked len == 1");
        if tpl_name.is_empty() {
            return Err(mapper_err(
                index_name,
                "dynamic template name must not be empty",
            ));
        }
        if let Some(mmt) = def.match_mapping_type.as_deref()
            && !matches!(
                mmt,
                "string" | "long" | "double" | "boolean" | "date" | "object" | "*"
            )
        {
            return Err(mapper_err(
                index_name,
                format!("unknown [match_mapping_type] [{mmt}] in dynamic template [{tpl_name}]"),
            ));
        }
        let is_regex = match def.match_pattern.as_deref() {
            None | Some("simple") => false,
            Some("regex") => true,
            Some(other) => {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "unsupported [match_pattern] [{other}] in dynamic template [{tpl_name}]"
                    ),
                ));
            }
        };
        if is_regex {
            for (label, pat) in [
                ("match", def.match_rule.as_deref()),
                ("unmatch", def.unmatch.as_deref()),
                ("path_match", def.path_match.as_deref()),
                ("path_unmatch", def.path_unmatch.as_deref()),
            ] {
                if let Some(p) = pat
                    && let Err(err) = Regex::new(p)
                {
                    return Err(mapper_err(
                        index_name,
                        format!(
                            "invalid regex [{p}] for [{label}] in dynamic template [{tpl_name}]: {err}"
                        ),
                    ));
                }
            }
        }

        if def.match_rule.is_none() && def.path_match.is_none() && def.match_mapping_type.is_none()
        {
            return Err(mapper_err(
                index_name,
                "Failed to parse mapping [_doc]: template must have match, path_match or match_mapping_type set {mapping={}}",
            ));
        }

        if !def.mapping.is_object() {
            return Err(mapper_err(
                index_name,
                format!("dynamic template [{tpl_name}] mapping must be an object"),
            ));
        }
        // serde_json::Map uses BTreeMap (no preserve_order), so this matches OpenSearch's TreeMap.
        let raw_mapping_json = serde_json::to_string(&def.mapping).ok();
        let mut raw_field: RawFieldDef = serde_json::from_value(def.mapping).map_err(|err| {
            mapper_err(
                index_name,
                format!("failed to parse mapping for dynamic template [{tpl_name}]: {err}"),
            )
        })?;

        let mut mapping_type_template = None;
        let mut analyzer_template = None;
        let lazy_template = raw_field.field_type.as_deref() == Some("{dynamic_type}")
            || raw_field
                .analyzer
                .as_ref()
                .and_then(|o| o.as_deref())
                .is_some_and(|s| s.contains('{'));
        if raw_field.field_type.as_deref() == Some("{dynamic_type}") {
            mapping_type_template = Some("{dynamic_type}".to_owned());
            raw_field.field_type = Some("keyword".to_owned());
            if lazy_template {
                analyzer_template = raw_field.analyzer.take().flatten();
            }
        } else if raw_field.field_type.is_none()
            && raw_field.properties.is_none()
            && raw_field.dynamic.is_none()
            && raw_field.enabled.is_none()
        {
            // OpenSearch allows omitting `type` in a dynamic template to inherit `{dynamic_type}`.
            mapping_type_template = Some("{dynamic_type}".to_owned());
            raw_field.field_type = Some("keyword".to_owned());
        } else if let Some(kind) = raw_field.field_type.as_deref()
            && resolve_field_type(index_name, &tpl_name, &raw_field, false, false, false).is_err()
        {
            // OpenSearch validates dynamic template target types lazily when a field matches.
            mapping_type_template = Some(kind.to_owned());
            raw_field.field_type = Some("keyword".to_owned());
        }

        let mut mapping = build_field_mapping(
            index_name,
            &tpl_name,
            &format!("dynamic_templates.{tpl_name}"),
            raw_field,
            None,
            false,
            ParseMode::Strict,
            true,
            false,
        )?;
        if let Some(raw_analyzer) = analyzer_template {
            set_meta_value(
                &mut mapping,
                FIELD_META_ANALYZER_TEMPLATE,
                Some(&raw_analyzer),
            );
        }

        templates.push(DynamicTemplate {
            name: tpl_name,
            match_mapping_type: def.match_mapping_type,
            match_pattern: def.match_pattern,
            match_rule: def.match_rule,
            unmatch: def.unmatch,
            path_match: def.path_match,
            path_unmatch: def.path_unmatch,
            mapping,
            mapping_type_template,
            raw_mapping_json,
        });
    }
    Ok(templates)
}

/// What OpenSearch answers for a field without a name.
const EMPTY_FIELD_NAME: &str = "name cannot be empty string";

#[allow(clippy::too_many_arguments)]
fn insert_raw_properties(
    index_name: &str,
    target: &mut BTreeMap<String, FieldMapping>,
    raw_props: BTreeMap<String, RawFieldDef>,
    parent_path: &str,
    existing_scope: Option<&BTreeMap<String, FieldMapping>>,
    disable_objects: bool,
    mode: ParseMode,
    index_knn: bool,
    is_update: bool,
) -> QuorixResult<()> {
    for (raw_key, raw_def) in raw_props {
        if raw_key.is_empty() {
            return Err(QuorixError::MapperParsing {
                reason: "Failed to parse mapping [_doc]: name cannot be empty string".to_owned(),
                index: Some(index_name.to_owned()),
                caused_by: Some(Box::new(CausedBy::new(
                    "illegal_argument_exception",
                    EMPTY_FIELD_NAME,
                ))),
            });
        }
        if mode.is_strict()
            && parent_path.is_empty()
            && matches!(raw_key.as_str(), "_id" | "_source")
        {
            return Err(mapper_err(
                index_name,
                format!(
                    "Failed to parse mapping [_doc]: Field [{raw_key}] is a metadata field and cannot be added inside a document. Use the index API request parameters."
                ),
            ));
        }
        if !disable_objects && raw_key.contains('.') {
            if mode.keeps_trailing_dots() && raw_key.ends_with('.') {
                let segments: Vec<&str> = raw_key.split('.').collect();
                let invalid = (segments.len() > 1
                    && segments[..segments.len() - 1].iter().any(|s| s.is_empty()))
                    || segments.first().is_some_and(|s| s.is_empty());
                if invalid {
                    return Err(mapper_err(
                        index_name,
                        format!("invalid dotted field name [{raw_key}]"),
                    ));
                }
                let full_path = join_path(parent_path, &raw_key);
                let existing_field = existing_scope.and_then(|m| m.get(&raw_key));
                let already_staged = target.get(&raw_key).cloned();
                let baseline = already_staged.as_ref().or(existing_field);
                let parsed = build_field_mapping(
                    index_name, &raw_key, &full_path, raw_def, baseline, false, mode, index_knn,
                    is_update,
                )?;
                target.insert(raw_key, parsed);
                continue;
            }
            // Match Java `String.split("\\.")`, which drops trailing empty segments.
            let trimmed = raw_key.trim_end_matches('.');
            if trimmed.is_empty() {
                return Err(mapper_err(
                    index_name,
                    format!("Invalid field name {raw_key}"),
                ));
            }
            let segments: Vec<&str> = trimmed.split('.').collect();
            if segments.iter().any(|s| s.is_empty()) {
                return Err(QuorixError::MapperParsing {
                    reason: "Failed to parse mapping [_doc]: name cannot be empty string"
                        .to_owned(),
                    index: Some(index_name.to_owned()),
                    caused_by: Some(Box::new(CausedBy::new(
                        "illegal_argument_exception",
                        EMPTY_FIELD_NAME,
                    ))),
                });
            }
            insert_dotted_raw_field(
                index_name,
                target,
                &segments,
                raw_def,
                parent_path,
                existing_scope,
                mode,
                index_knn,
                is_update,
            )?;
        } else {
            let full_path = join_path(parent_path, &raw_key);
            let existing_field = existing_scope.and_then(|m| m.get(&raw_key));
            let already_staged = target.get(&raw_key).cloned();
            let baseline = already_staged.as_ref().or(existing_field);
            let parsed = build_field_mapping(
                index_name, &raw_key, &full_path, raw_def, baseline, false, mode, index_knn,
                is_update,
            )?;
            if disable_objects && matches!(parsed.field_type, FieldType::Object | FieldType::Nested)
            {
                let parent_name = if parent_path.is_empty() {
                    "_doc"
                } else {
                    parent_path.rsplit('.').next().unwrap_or(parent_path)
                };
                return Err(mapper_err(
                    index_name,
                    format!(
                        "Field mapping conflict: Cannot add nested object field [{raw_key}] when disable_objects is enabled for [{parent_name}]. With disable_objects=true, all fields must use flat field notation (e.g., 'field.name' as a single field) rather than nested object structures."
                    ),
                ));
            }
            target.insert(raw_key, parsed);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn insert_dotted_raw_field(
    index_name: &str,
    target: &mut BTreeMap<String, FieldMapping>,
    segments: &[&str],
    raw_def: RawFieldDef,
    parent_path: &str,
    existing_scope: Option<&BTreeMap<String, FieldMapping>>,
    mode: ParseMode,
    index_knn: bool,
    is_update: bool,
) -> QuorixResult<()> {
    let head = segments[0];
    let full_path = join_path(parent_path, head);
    if segments.len() == 1 {
        let existing_field = existing_scope.and_then(|m| m.get(head));
        let already_staged = target.get(head).cloned();
        let baseline = already_staged.as_ref().or(existing_field);
        let parsed = build_field_mapping(
            index_name, head, &full_path, raw_def, baseline, false, mode, index_knn, is_update,
        )?;
        target.insert(head.to_owned(), parsed);
        return Ok(());
    }

    let conflict = |existing_type: FieldType| {
        let target_label = if is_update { "object" } else { "ObjectMapper" };
        let msg = format!(
            "mapper [{full_path}] cannot be changed from type [{existing_type}] to [{target_label}]"
        );
        if is_update {
            QuorixError::IllegalArgument { reason: msg }
        } else {
            mapper_illegal_arg(index_name, msg)
        }
    };

    let existing_obj = existing_scope.and_then(|m| m.get(head));
    let mut obj = if let Some(staged_obj) = target.remove(head) {
        staged_obj
    } else if let Some(existing) = existing_obj {
        if existing.field_type != FieldType::Object {
            return Err(conflict(existing.field_type));
        }
        existing.clone()
    } else {
        FieldMapping::new(head, FieldType::Object)
    };

    if obj.field_type != FieldType::Object {
        return Err(conflict(obj.field_type));
    }

    insert_dotted_raw_field(
        index_name,
        &mut obj.sub_fields,
        &segments[1..],
        raw_def,
        &full_path,
        existing_obj.map(|e| &e.sub_fields),
        mode,
        index_knn,
        is_update,
    )?;
    target.insert(head.to_owned(), obj);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_field_mapping(
    index_name: &str,
    leaf_name: &str,
    full_path: &str,
    mut raw: RawFieldDef,
    existing: Option<&FieldMapping>,
    is_multi_field: bool,
    mode: ParseMode,
    index_knn: bool,
    is_update: bool,
) -> QuorixResult<FieldMapping> {
    let strict = mode.is_strict();
    let field_type = resolve_field_type(
        index_name,
        full_path,
        &raw,
        is_multi_field,
        existing.is_some(),
        strict,
    )?;

    if let Some(ex) = existing
        && ex.field_type != field_type
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "mapper [{full_path}] cannot be changed from type [{}] to [{field_type}]",
                ex.field_type
            ),
        });
    }

    if strict && field_type == FieldType::Derived {
        // OpenSearch parses `ParametrizedFieldMapper` and `DerivedFieldMapper` parameters before
        // `DerivedFieldSupportedTypes.getFieldMapperFromType("derived", ...)` fails in `build()`.
        for (present, param) in [
            (raw.analyzer.is_some(), "analyzer"),
            (raw.coerce.is_some(), "coerce"),
            (raw.dimension.is_some(), "dimension"),
            (raw.data_type.is_some(), "data_type"),
            (raw.space_type.is_some(), "space_type"),
            (raw.mode.is_some(), "mode"),
            (raw.compression_level.is_some(), "compression_level"),
            (raw.dynamic.is_some(), "dynamic"),
            (raw.eager_global_ordinals.is_some(), "eager_global_ordinals"),
            (raw.enabled.is_some(), "enabled"),
            (raw.fielddata.is_some(), "fielddata"),
            (
                raw.fielddata_frequency_filter.is_some(),
                "fielddata_frequency_filter",
            ),
            (raw.ignore_above.is_some(), "ignore_above"),
            (raw.ignore_z_value.is_some(), "ignore_z_value"),
            (raw.index_phrases.is_some(), "index_phrases"),
            (raw.index_prefixes.is_some(), "index_prefixes"),
            (raw.locale.is_some(), "locale"),
            (raw.max_input_length.is_some(), "max_input_length"),
            (raw.max_shingle_size.is_some(), "max_shingle_size"),
            (raw.normalizer.is_some(), "normalizer"),
            (raw.norms.is_some(), "norms"),
            (raw.null_value.is_some(), "null_value"),
            (raw.orientation.is_some(), "orientation"),
            (raw.path.is_some(), "path"),
            (
                raw.position_increment_gap.is_some(),
                "position_increment_gap",
            ),
            (raw.relations.is_some(), "relations"),
            (raw.scaling_factor.is_some(), "scaling_factor"),
            (raw.search_analyzer.is_some(), "search_analyzer"),
            (raw.search_quote_analyzer.is_some(), "search_quote_analyzer"),
            (raw.skip_list.is_some(), "skip_list"),
            (
                raw.split_queries_on_whitespace.is_some(),
                "split_queries_on_whitespace",
            ),
            (raw.term_vector.is_some(), "term_vector"),
            (raw.value.is_some(), "value"),
        ] {
            if present {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "Failed to parse mapping [_doc]: unknown parameter [{param}] on mapper [{leaf_name}] of type [derived]"
                    ),
                ));
            }
        }
        return Err(mapper_illegal_arg(
            index_name,
            "Type [derived] isn't supported in Derived field context.",
        ));
    }

    let raw_semantic = super::semantic::RawSemanticParams {
        model_id: raw.model_id.as_ref(),
        search_model_id: raw.search_model_id.as_ref(),
        raw_field_type: raw.raw_field_type.as_ref(),
        semantic_info_field_name: raw.semantic_info_field_name.as_ref(),
        chunking: raw.chunking.as_ref(),
        semantic_field_search_analyzer: raw.semantic_field_search_analyzer.as_ref(),
        dense_embedding_config: raw.dense_embedding_config.as_ref(),
        sparse_encoding_config: raw.sparse_encoding_config.as_ref(),
        skip_existing_embedding: raw.skip_existing_embedding.as_ref(),
        model_selection: raw.model_selection.as_ref(),
    };
    let (parsed_semantic, eff_field_type) = if field_type == FieldType::Semantic {
        let parsed = super::semantic::parse_semantic_params(
            index_name,
            full_path,
            leaf_name,
            &raw_semantic,
        )?;
        let eff = super::semantic::raw_field_type_from_str(&parsed.raw_field_type);
        (Some(parsed), eff)
    } else if let Some(param) = raw_semantic.first_present() {
        return Err(mapper_err(
            index_name,
            format!("Mapping definition for [{full_path}] has unsupported parameters:  [{param}]"),
        ));
    } else {
        (None, field_type)
    };

    if field_type == FieldType::FlatObject {
        reject_flat_object_parameters(index_name, leaf_name, &raw, &[])?;
    }
    if field_type == FieldType::Join {
        reject_flat_object_parameters(index_name, leaf_name, &raw, &["eager_global_ordinals"])?;
    }

    let mut text_params = present_text_params(&raw);
    if field_type == FieldType::Join {
        text_params.retain(|(name, _)| *name != "eager_global_ordinals");
    }
    let incoming_params = parse_incoming(
        &FieldSite {
            index_name,
            leaf: leaf_name,
            field_type: eff_field_type,
            indexed: raw.index.unwrap_or(true),
        },
        &text_params,
    )?;

    validate_field_parameters(
        index_name,
        full_path,
        eff_field_type,
        &raw,
        is_multi_field,
        strict,
    )?;

    let space_explicit = raw.space_type.is_some();
    let parsed_knn = if field_type == FieldType::KnnVector {
        Some(parse_knn_vector_config(
            index_name, full_path, &raw, index_knn, strict,
        )?)
    } else {
        None
    };
    let parsed_sparse_method = if field_type == FieldType::SparseVector {
        parse_sparse_vector_method(index_name, raw.method.as_ref(), strict)?
    } else {
        None
    };

    let mut field = match existing {
        Some(ex) => ex.clone(),
        None => {
            let mut f = FieldMapping::new(leaf_name, field_type);
            if field_type == FieldType::Semantic {
                let defaults = FieldMapping::new(leaf_name, eff_field_type);
                f.indexed = defaults.indexed;
                f.doc_values = defaults.doc_values;
            }
            f
        }
    };
    if let Some(parsed_sem) = parsed_semantic {
        super::semantic::apply_semantic_params(&mut field, existing, full_path, parsed_sem)?;
    }
    if field_type == FieldType::KnnVector && space_explicit {
        set_meta_value(&mut field, FIELD_META_KNN_SPACE_EXPLICIT, Some("true"));
    }

    if field_type == FieldType::Join {
        field.join = Some(super::join::build_join_config(
            index_name,
            full_path,
            raw.relations.take(),
            raw.eager_global_ordinals.as_ref(),
            existing.and_then(|e| e.join.as_ref()),
        )?);
    }

    if matches!(field_type, FieldType::Object | FieldType::Nested) {
        if let Some(enabled) = raw.enabled {
            if let Some(ex) = existing {
                let effective = ex.enabled.unwrap_or(true);
                if effective != enabled {
                    return Err(mapper_err(
                        index_name,
                        format!(
                            "incompatible mapping parameters for [{full_path}]: enabled cannot change from {effective} to {enabled}"
                        ),
                    ));
                }
            }
            field.enabled = Some(enabled);
        }
        if let Some(dynamic) = raw.dynamic {
            field.dynamic = Some(dynamic);
        }
        if let Some(meta) = raw.meta {
            field.meta = Some(meta);
        }
        if let Some(flag) = disable_objects_flag(index_name, raw.disable_objects.as_ref())? {
            field.disable_objects = Some(flag);
        }
        // An `object` reads both flags and ignores them, like OpenSearch.
        let include_in_parent = nested_include_flag(
            index_name,
            full_path,
            "include_in_parent",
            raw.include_in_parent.as_ref(),
        )?;
        let include_in_root = nested_include_flag(
            index_name,
            full_path,
            "include_in_root",
            raw.include_in_root.as_ref(),
        )?;
        if field_type == FieldType::Nested {
            if include_in_parent.is_some() {
                field.include_in_parent = include_in_parent;
            }
            if include_in_root.is_some() {
                field.include_in_root = include_in_root;
            }
        }
        if let Some(properties) = raw.properties {
            insert_raw_properties(
                index_name,
                &mut field.sub_fields,
                properties,
                full_path,
                existing.map(|e| &e.sub_fields),
                field.disable_objects == Some(true),
                mode,
                index_knn,
                is_update,
            )?;
        }
        return Ok(field);
    }

    let mut param_conflicts: Vec<String> = Vec::new();
    if let Some(indexed) = raw.index {
        if let Some(ex) = existing
            && ex.indexed != indexed
        {
            param_conflicts.push(format!(
                "Cannot update parameter [index] from [{}] to [{indexed}]",
                ex.indexed
            ));
        }
        field.indexed = indexed;
    }

    if let Some(doc_values) = raw.doc_values {
        if let Some(ex) = existing
            && ex.doc_values != doc_values
        {
            param_conflicts.push(format!(
                "Cannot update parameter [doc_values] from [{}] to [{doc_values}]",
                ex.doc_values
            ));
        }
        field.doc_values = doc_values;
        if matches!(
            field.field_type,
            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
        ) {
            set_meta_value(
                &mut field,
                FIELD_META_DOC_VALUES_OFF,
                (!doc_values).then_some("true"),
            );
        }
    }

    if let Some(stored) = raw.store {
        if let Some(ex) = existing
            && ex.stored != stored
        {
            param_conflicts.push(format!(
                "Cannot update parameter [store] from [{}] to [{stored}]",
                ex.stored
            ));
        }
        field.stored = stored;
        field.store = Some(stored);
    }

    let mut analyzer_conflict: Option<String> = None;
    if let Some(analyzer_opt) = raw.analyzer {
        let Some(analyzer) = analyzer_opt else {
            return Err(mapper_err(
                index_name,
                format!(
                    "Failed to parse mapping [_doc]: [analyzer] on mapper [{leaf_name}] of type [{field_type}] must not have a [null] value"
                ),
            ));
        };
        if let Some(ex) = existing {
            let default_analyzer = if field_type == FieldType::Completion {
                "simple"
            } else {
                "default"
            };
            let effective = ex.analyzer.as_deref().unwrap_or(default_analyzer);
            if effective != analyzer {
                analyzer_conflict = Some(format!(
                    "Cannot update parameter [analyzer] from [{effective}] to [{analyzer}]"
                ));
            }
        }
        field.analyzer = Some(analyzer);
    }

    if field_type == FieldType::Completion {
        let contexts_json = match raw.contexts.as_deref() {
            Some(raw_contexts) => Some(
                serde_json::to_string(&build_completion_contexts(
                    index_name,
                    full_path,
                    raw_contexts,
                )?)
                .map_err(|e| mapper_err(index_name, e.to_string()))?,
            ),
            None => None,
        };
        let separators = raw
            .preserve_separators
            .filter(|v| !v)
            .map(|_| "false".to_owned());
        let increments = raw
            .preserve_position_increments
            .filter(|v| !v)
            .map(|_| "false".to_owned());
        let max_len = match raw.max_input_length {
            Some(v) if v <= 0 => {
                return Err(QuorixError::MapperParsing {
                    reason: format!(
                        "Failed to parse mapping [_doc]: [max_input_length] must be > 0 but was [{v}]"
                    ),
                    index: Some(index_name.to_owned()),
                    caused_by: Some(Box::new(CausedBy::new(
                        "illegal_argument_exception",
                        format!("[max_input_length] must be > 0 but was [{v}]"),
                    ))),
                });
            }
            Some(v) if v as usize != super::completion::DEFAULT_MAX_INPUT_LENGTH => {
                Some(v.to_string())
            }
            _ => None,
        };
        for (key, value) in [
            (FIELD_META_COMPLETION_CONTEXTS, contexts_json),
            (FIELD_META_PRESERVE_SEPARATORS, separators),
            (FIELD_META_PRESERVE_POSITION_INCREMENTS, increments),
            (FIELD_META_MAX_INPUT_LENGTH, max_len),
        ] {
            if let Some(value) = value {
                if key == FIELD_META_COMPLETION_CONTEXTS
                    && existing.is_some()
                    && field.meta.as_ref().and_then(|m| m.get(key)) != Some(&value)
                {
                    let old = field
                        .meta
                        .as_ref()
                        .and_then(|m| m.get(key))
                        .map_or("null", String::as_str);
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [contexts] from [{old}] to [{value}]"
                        ),
                    });
                }
                set_meta_value(&mut field, key, Some(&value));
            }
        }
    }

    // Persist normalizer / date format / search_analyzer in reserved meta keys.
    // Reject incompatible changes against an existing mapping.
    let max_shingle_text = raw
        .max_shingle_size
        .filter(|_| field_type == FieldType::SearchAsYouType)
        .map(|n| n.to_string());
    for (param, raw_value, meta_key) in [
        (
            "max_shingle_size",
            max_shingle_text.as_deref(),
            FIELD_META_MAX_SHINGLE_SIZE,
        ),
        (
            "normalizer",
            raw.normalizer.as_deref(),
            FIELD_META_NORMALIZER,
        ),
        ("format", raw.format.as_deref(), FIELD_META_DATE_FORMAT),
        (
            "term_vector",
            raw.term_vector.as_deref().filter(|v| *v != "no"),
            FIELD_META_TERM_VECTOR,
        ),
        (
            "search_analyzer",
            raw.search_analyzer.as_deref(),
            FIELD_META_SEARCH_ANALYZER,
        ),
        (
            "search_quote_analyzer",
            raw.search_quote_analyzer.as_deref(),
            FIELD_META_SEARCH_QUOTE_ANALYZER,
        ),
        (
            "positive_score_impact",
            raw.positive_score_impact
                .map(|v| if v { "true" } else { "false" }),
            FIELD_META_POSITIVE_SCORE_IMPACT,
        ),
        ("locale", raw.locale.as_deref(), FIELD_META_LOCALE),
        (
            "print_format",
            raw.print_format.as_deref(),
            FIELD_META_PRINT_FORMAT,
        ),
        (
            "skip_list",
            raw.skip_list.map(|v| if v { "true" } else { "false" }),
            FIELD_META_SKIP_LIST,
        ),
        (
            "enable_position_increments",
            raw.enable_position_increments
                .map(|v| if v { "true" } else { "false" }),
            FIELD_META_ENABLE_POSITION_INCREMENTS,
        ),
    ] {
        if let Some(value) = raw_value {
            if let Some(ex) = existing {
                let existing_value = ex
                    .meta
                    .as_ref()
                    .and_then(|m| m.get(meta_key))
                    .map(String::as_str);
                let effective = match (param, existing_value) {
                    (_, Some(v)) => Some(v),
                    ("normalizer", None) => Some("default"),
                    ("format", None)
                        if matches!(
                            field_type,
                            FieldType::Date | FieldType::DateNanos | FieldType::DateRange
                        ) =>
                    {
                        Some("strict_date_optional_time")
                    }
                    _ => None,
                };
                if let Some(old) = effective
                    && old != value
                {
                    if matches!(param, "format" | "normalizer") {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Mapper for [{leaf_name}] conflicts with existing mapper:\n\tCannot update parameter [{param}] from [{old}] to [{value}]"
                            ),
                        });
                    }
                    return Err(mapper_err(
                        index_name,
                        format!(
                            "incompatible mapping parameters for [{full_path}]: {param} cannot change from [{old}] to [{value}]"
                        ),
                    ));
                }
            }
            set_meta_value(&mut field, meta_key, Some(value));
        }
    }

    let merged_params = match existing {
        Some(ex) => {
            let (merged, merge_conflicts) =
                merge_params_collecting(eff_field_type, &field_params(ex), incoming_params);
            param_conflicts.extend(merge_conflicts);
            merged
        }
        None => incoming_params,
    };
    if let Some(conflict) = analyzer_conflict {
        param_conflicts.push(conflict);
    }
    if !param_conflicts.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Mapper for [{leaf_name}] conflicts with existing mapper:\n\t{}",
                param_conflicts.join("\n\t")
            ),
        });
    }
    store_params(&mut field, &merged_params);

    if let Some(ignore_above) = raw.ignore_above {
        if ignore_above < 0 {
            field.ignore_above = Some(0);
            set_meta_value(
                &mut field,
                FIELD_META_IGNORE_ABOVE_NEG,
                Some(&ignore_above.to_string()),
            );
        } else {
            field.ignore_above = Some(ignore_above as u32);
            set_meta_value(&mut field, FIELD_META_IGNORE_ABOVE_NEG, None);
        }
    }
    if is_update && existing.is_some() {
        if matches!(
            field_type,
            FieldType::Byte
                | FieldType::Short
                | FieldType::Integer
                | FieldType::Long
                | FieldType::UnsignedLong
                | FieldType::HalfFloat
                | FieldType::Float
                | FieldType::Double
                | FieldType::ScaledFloat
        ) {
            field.coerce = raw.coerce;
            field.ignore_malformed = raw.ignore_malformed;
        } else if matches!(field_type, FieldType::Date | FieldType::DateNanos) {
            field.ignore_malformed = raw.ignore_malformed;
        }
    } else {
        if let Some(coerce) = raw.coerce {
            field.coerce = Some(coerce);
        }
        if let Some(ignore_malformed) = raw.ignore_malformed {
            field.ignore_malformed = Some(ignore_malformed);
        }
    }
    if is_update
        && existing.is_some()
        && matches!(
            field_type,
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
        )
    {
        if raw.search_analyzer.is_none() {
            set_meta_value(&mut field, FIELD_META_SEARCH_ANALYZER, None);
        }
        if raw.search_quote_analyzer.is_none() {
            set_meta_value(&mut field, FIELD_META_SEARCH_QUOTE_ANALYZER, None);
        }
    }
    if matches!(
        field_type,
        FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint | FieldType::GeoPoint
    ) {
        let orientation = raw.orientation.as_deref().map(|o| {
            if matches!(o.to_ascii_lowercase().as_str(), "left" | "cw" | "clockwise") {
                "LEFT"
            } else {
                "RIGHT"
            }
        });
        set_meta_value(&mut field, FIELD_META_ORIENTATION, orientation);
        set_meta_value(
            &mut field,
            FIELD_META_IGNORE_Z,
            raw.ignore_z_value.map(|b| if b { "true" } else { "false" }),
        );
        let legacy = raw.strategy.is_some()
            || raw.tree.is_some()
            || raw.precision.is_some()
            || raw.points_only.is_some();
        set_meta_value(
            &mut field,
            FIELD_META_SHAPE_STRATEGY,
            legacy.then_some("recursive"),
        );
        let precision = raw.precision.as_deref().map(legacy_precision);
        set_meta_value(&mut field, FIELD_META_SHAPE_PRECISION, precision.as_deref());
        set_meta_value(
            &mut field,
            FIELD_META_SHAPE_POINTS_ONLY,
            raw.points_only.map(|b| if b { "true" } else { "false" }),
        );
    }
    if let Some(scaling_factor) = raw.scaling_factor {
        if let Some(ex) = existing
            && let Some(ex_sf) = ex.scaling_factor
            && ex_sf.to_bits() != scaling_factor.to_bits()
        {
            return Err(mapper_err(
                index_name,
                format!(
                    "incompatible mapping parameters for [{full_path}]: scaling_factor cannot change from {ex_sf} to {scaling_factor}"
                ),
            ));
        }
        field.scaling_factor = Some(scaling_factor);
    }
    if let Some(val) = raw.value {
        if let Some(ex) = existing
            && let Some(ex_val) = ex.constant_value.as_deref()
            && ex_val != val
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [{leaf_name}] conflicts with existing mapper:\n\tCannot update parameter [value] from [{ex_val}] to [{val}]"
                ),
            });
        }
        field.constant_value = Some(val);
    }
    if let Some(path) = raw.path {
        field.alias_path = Some(path);
    }
    if let Some(knn_cfg) = parsed_knn {
        if let Some(ex) = existing
            && let Some(ex_knn) = ex.knn
            && ex_knn != knn_cfg
        {
            let mut conflicts = Vec::new();
            if ex_knn.dimension != knn_cfg.dimension {
                conflicts.push(format!(
                    "Cannot update parameter [dimension] from [{}] to [{}]",
                    ex_knn.dimension, knn_cfg.dimension
                ));
            }
            if ex_knn.data_type != knn_cfg.data_type {
                conflicts.push(format!(
                    "Cannot update parameter [data_type] from [{}] to [{}]",
                    ex_knn.data_type.as_str(),
                    knn_cfg.data_type.as_str()
                ));
            }
            if ex_knn.space_type != knn_cfg.space_type {
                conflicts.push(format!(
                    "Cannot update parameter [space_type] from [{}] to [{}]",
                    ex_knn.space_type.as_str(),
                    knn_cfg.space_type.as_str()
                ));
            }
            if ex_knn.mode != knn_cfg.mode {
                conflicts.push(format!(
                    "Cannot update parameter [mode] from [{}] to [{}]",
                    ex_knn.mode.as_str(),
                    knn_cfg.mode.as_str()
                ));
            }
            if ex_knn.method != knn_cfg.method {
                let old_m = ex_knn.method.map_or("null", |m| m.name.as_str());
                let new_m = knn_cfg.method.map_or("null", |m| m.name.as_str());
                conflicts.push(format!(
                    "Cannot update parameter [method] from [{old_m}] to [{new_m}]"
                ));
            }
            if ex_knn.compression_level != knn_cfg.compression_level {
                let old_c = ex_knn
                    .compression_level
                    .map_or("", KnnCompressionLevel::as_str);
                let new_c = knn_cfg
                    .compression_level
                    .map_or("", KnnCompressionLevel::as_str);
                conflicts.push(format!(
                    "Cannot update parameter [compression_level] from [{old_c}] to [{new_c}]"
                ));
            }
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [{leaf_name}] conflicts with existing mapper:\n\t{}",
                    conflicts.join("\n\t")
                ),
            });
        }
        field.knn = Some(knn_cfg);
        if existing.is_none() && raw.doc_values.is_none() {
            field.doc_values = true;
        }
    }
    if let Some(new_method_json) = parsed_sparse_method {
        if let Some(ex) = existing
            && let Some(old_method_json) = meta_str(ex, FIELD_META_SPARSE_METHOD)
        {
            let old_val: Option<serde_json::Value> = serde_json::from_str(old_method_json).ok();
            let new_val: Option<serde_json::Value> = serde_json::from_str(&new_method_json).ok();
            if old_val != new_val {
                let old_name = old_val
                    .as_ref()
                    .and_then(|v| v.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let new_name = new_val
                    .as_ref()
                    .and_then(|v| v.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Mapper for [{leaf_name}] conflicts with existing mapper:\n\tCannot update parameter [method] from [{old_name}] to [{new_name}]"
                    ),
                });
            }
        }
        set_meta_value(&mut field, FIELD_META_SPARSE_METHOD, Some(&new_method_json));
    }
    if let Some(meta) = raw.meta {
        // The meta of a field is replaced as a whole; only internal keys stay.
        let target = field.meta.get_or_insert_with(BTreeMap::new);
        target.retain(|k, _| is_reserved_meta_key(k));
        for (k, v) in meta {
            target.insert(k, v);
        }
    }
    if let Some(null_value) = raw.null_value {
        if let Some(ex) = existing
            && ex.null_value.as_deref() != Some(null_value.text.as_str())
        {
            let old = ex.null_value.as_deref().unwrap_or("null");
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Mapper for [{leaf_name}] conflicts with existing mapper:\n\tCannot update parameter [null_value] from [{old}] to [{}]",
                    null_value.text
                ),
            });
        }
        // Skip the type hint when render_null_value coerces from the field type so round-trips match.
        let sent_as = if null_value_type_determined_by_field(field.field_type, &null_value.text) {
            None
        } else {
            match null_value.kind {
                NullValueKind::String | NullValueKind::Object => None,
                NullValueKind::Number => Some("number"),
                NullValueKind::Float => Some("float"),
                NullValueKind::Boolean => Some("boolean"),
            }
        };
        set_meta_value(&mut field, FIELD_META_NULL_VALUE_TYPE, sent_as);
        field.null_value = Some(null_value.text);
    } else if is_update
        && let Some(ex) = existing
        && let Some(old) = ex.null_value.as_deref()
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Mapper for [{leaf_name}] conflicts with existing mapper:\n\tCannot update parameter [null_value] from [{old}] to [null]"
            ),
        });
    }
    if let Some(copy_to) = raw.copy_to {
        field.copy_to = copy_to;
    }

    if let Some(multi_fields) = raw.fields {
        for (mf_name, mf_def) in multi_fields {
            if mf_name.contains('.') {
                return Err(mapper_err(
                    index_name,
                    format!("invalid multi-field name [{mf_name}] on field [{full_path}]"),
                ));
            }
            let mf_path = join_path(full_path, &mf_name);
            let existing_mf = existing.and_then(|e| e.sub_fields.get(&mf_name));
            let parsed_mf = build_field_mapping(
                index_name,
                &mf_name,
                &mf_path,
                mf_def,
                existing_mf,
                true,
                mode,
                index_knn,
                is_update,
            )?;
            field.sub_fields.insert(mf_name, parsed_mf);
        }
    }

    Ok(field)
}

/// Lists the text-search parameters present in `raw`.
fn present_text_params(raw: &RawFieldDef) -> Vec<(&'static str, &RawParam)> {
    [
        ("norms", raw.norms.as_ref()),
        ("similarity", raw.similarity.as_ref()),
        ("index_options", raw.index_options.as_ref()),
        ("boost", raw.boost.as_ref()),
        ("eager_global_ordinals", raw.eager_global_ordinals.as_ref()),
        ("fielddata", raw.fielddata.as_ref()),
        (
            "fielddata_frequency_filter",
            raw.fielddata_frequency_filter.as_ref(),
        ),
        (
            "position_increment_gap",
            raw.position_increment_gap.as_ref(),
        ),
        ("index_phrases", raw.index_phrases.as_ref()),
        ("index_prefixes", raw.index_prefixes.as_ref()),
        (
            "split_queries_on_whitespace",
            raw.split_queries_on_whitespace.as_ref(),
        ),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.map(|v| (name, v)))
    .collect()
}

fn find_semantic_missing_model(json: &[u8]) -> Option<String> {
    fn walk(node: &serde_json::Value, path: &str) -> Option<String> {
        let obj = node.as_object()?;
        if !path.is_empty()
            && obj.get("type").and_then(serde_json::Value::as_str) == Some("semantic")
            && obj.get("model_id").is_none()
            && obj
                .get("model_selection")
                .is_none_or(serde_json::Value::is_null)
        {
            return Some(path.to_owned());
        }
        if let Some(inner) = obj.get("mappings") {
            return walk(inner, "");
        }
        for group in ["properties", "fields"] {
            let Some(children) = obj.get(group).and_then(serde_json::Value::as_object) else {
                continue;
            };
            for (name, child) in children {
                let child_path = if path.is_empty() {
                    name.clone()
                } else {
                    format!("{path}.{name}")
                };
                if let Some(found) = walk(child, &child_path) {
                    return Some(found);
                }
            }
        }
        None
    }
    if check_json_depth(None, json, MAX_MAPPING_JSON_DEPTH).is_err() {
        return None;
    }
    let root: serde_json::Value = deserialize_mapping_json(json).ok()?;
    walk(&root, "")
}

/// The OpenSearch error for a parameter that no mapper knows, found again in the request after
/// the typed parse refused it. `None` when the refusal is of another kind.
fn unknown_parameter_error(
    index_name: &str,
    json: &[u8],
    err: &serde_json::Error,
) -> Option<QuorixError> {
    fn find(node: &serde_json::Value, key: &str, name: &str) -> Option<(String, String, String)> {
        let object = node.as_object()?;
        if !name.is_empty()
            && let Some(value) = object.get(key)
        {
            let kind = object
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("object");
            return Some((name.to_owned(), kind.to_owned(), value.to_string()));
        }
        if let Some(inner) = object.get("mappings") {
            return find(inner, key, "");
        }
        for group in ["properties", "fields"] {
            let Some(children) = object.get(group).and_then(serde_json::Value::as_object) else {
                continue;
            };
            for (child_name, child) in children {
                if let Some(found) = find(child, key, child_name) {
                    return Some(found);
                }
            }
        }
        None
    }
    if check_json_depth(None, json, MAX_MAPPING_JSON_DEPTH).is_err() {
        return None;
    }
    let text = err.to_string();
    let key = text.strip_prefix("unknown field `")?.split('`').next()?;
    let root: serde_json::Value = deserialize_mapping_json(json).ok()?;
    if let Some(value) = root.get("mappings").and_then(|mappings| mappings.get(key)) {
        let shown = match value {
            serde_json::Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        return Some(mapper_err(
            index_name,
            format!("Root mapping definition has unsupported parameters:  [{key} : {shown}]"),
        ));
    }
    if root
        .get("mappings")
        .and_then(|m| m.get("_source"))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|src| src.contains_key(key))
    {
        return Some(mapper_err(
            index_name,
            format!(
                "Failed to parse mapping [_doc]: unknown parameter [{key}] on mapper [_source] of type [null]"
            ),
        ));
    }
    let (name, kind, value) = find(&root, key, "")?;
    let reason = if matches!(kind.as_str(), "geo_shape" | "xy_shape" | "xy_point") {
        let shown = value.trim_matches('"');
        format!(
            "Failed to parse mapping [_doc]: Mapping definition for [{name}] has unsupported parameters:  [{key} : {shown}]"
        )
    } else if kind == "flat_object" || kind == "join" {
        let shown = value.trim_matches('"');
        format!("Mapping definition for [{name}] has unsupported parameters:  [{key} : {shown}]")
    } else {
        format!("unknown parameter [{key}] on mapper [{name}] of type [{kind}]")
    };
    Some(mapper_err(index_name, reason))
}

/// A boolean `include_in_parent` or `include_in_root`: `true` and `false`, also as strings.
fn nested_include_flag(
    index_name: &str,
    full_path: &str,
    name: &str,
    value: Option<&RawParam>,
) -> QuorixResult<Option<bool>> {
    match value {
        None => Ok(None),
        Some(RawParam::Bool(b)) => Ok(Some(*b)),
        Some(RawParam::Str(s)) if s == "true" => Ok(Some(true)),
        Some(RawParam::Str(s)) if s == "false" => Ok(Some(false)),
        Some(_) => Err(mapper_err(
            index_name,
            format!(
                "Failed to parse mapping [_doc]: Could not convert [{full_path}.{name}] to boolean"
            ),
        )),
    }
}

/// A boolean `disable_objects`: `true` and `false`, also as strings.
fn disable_objects_flag(index_name: &str, value: Option<&RawParam>) -> QuorixResult<Option<bool>> {
    match value {
        None => Ok(None),
        Some(RawParam::Bool(b)) => Ok(Some(*b)),
        Some(RawParam::Str(s)) if s == "true" => Ok(Some(true)),
        Some(RawParam::Str(s)) if s == "false" => Ok(Some(false)),
        Some(other) => Err(mapper_err(
            index_name,
            format!(
                "Failed to parse mapping [_doc]: Configuration error: Parameter [disable_objects] must be a boolean value (true or false), but got [{}]",
                other.java_string()
            ),
        )),
    }
}

/// A `flat_object` reads the `index` parameter only; anything else is named like OpenSearch does.
fn reject_flat_object_parameters(
    index_name: &str,
    leaf_name: &str,
    raw: &RawFieldDef,
    allowed: &[&str],
) -> QuorixResult<()> {
    fn text<T: std::fmt::Display>(v: &Option<T>) -> Option<String> {
        v.as_ref().map(ToString::to_string)
    }
    fn param(v: &Option<RawParam>) -> Option<String> {
        v.as_ref().map(RawParam::java_string)
    }
    let found: Vec<(&str, Option<String>)> = vec![
        ("index", text(&raw.index).filter(|_| !allowed.is_empty())),
        (
            "analyzer",
            raw.analyzer
                .as_ref()
                .map(|o| o.as_deref().unwrap_or("null").to_owned()),
        ),
        ("normalizer", text(&raw.normalizer)),
        ("search_analyzer", text(&raw.search_analyzer)),
        ("search_quote_analyzer", text(&raw.search_quote_analyzer)),
        ("doc_values", text(&raw.doc_values)),
        ("store", text(&raw.store)),
        ("ignore_above", text(&raw.ignore_above)),
        ("term_vector", text(&raw.term_vector)),
        ("format", text(&raw.format)),
        ("coerce", text(&raw.coerce)),
        ("ignore_malformed", text(&raw.ignore_malformed)),
        ("max_shingle_size", text(&raw.max_shingle_size)),
        ("scaling_factor", text(&raw.scaling_factor)),
        ("positive_score_impact", text(&raw.positive_score_impact)),
        ("value", text(&raw.value)),
        ("path", text(&raw.path)),
        ("dimension", text(&raw.dimension)),
        ("data_type", text(&raw.data_type)),
        ("space_type", text(&raw.space_type)),
        ("mode", text(&raw.mode)),
        ("compression_level", text(&raw.compression_level)),
        ("preserve_separators", text(&raw.preserve_separators)),
        (
            "preserve_position_increments",
            text(&raw.preserve_position_increments),
        ),
        ("max_input_length", text(&raw.max_input_length)),
        (
            "dynamic",
            raw.dynamic
                .as_ref()
                .map(|d| format!("{d:?}").to_ascii_lowercase()),
        ),
        ("enabled", text(&raw.enabled)),
        ("norms", param(&raw.norms)),
        ("similarity", param(&raw.similarity)),
        ("index_options", param(&raw.index_options)),
        ("boost", param(&raw.boost)),
        ("eager_global_ordinals", param(&raw.eager_global_ordinals)),
        ("fielddata", param(&raw.fielddata)),
        (
            "fielddata_frequency_filter",
            param(&raw.fielddata_frequency_filter),
        ),
        ("position_increment_gap", param(&raw.position_increment_gap)),
        ("index_phrases", param(&raw.index_phrases)),
        ("index_prefixes", param(&raw.index_prefixes)),
        (
            "split_queries_on_whitespace",
            param(&raw.split_queries_on_whitespace),
        ),
        (
            "null_value",
            raw.null_value.as_ref().map(|n| n.text.clone()),
        ),
        (
            "meta",
            raw.meta.as_ref().map(|m| {
                let pairs: Vec<String> = m.iter().map(|(k, v)| format!("{k}={v}")).collect();
                format!("{{{}}}", pairs.join(", "))
            }),
        ),
        (
            "copy_to",
            raw.copy_to.as_ref().map(|c| match c.as_slice() {
                [only] => only.clone(),
                many => format!("[{}]", many.join(", ")),
            }),
        ),
        (
            "fields",
            raw.fields.as_ref().map(|f| {
                let pairs: Vec<String> = f
                    .iter()
                    .map(|(name, def)| {
                        format!(
                            "{name}={{type={}}}",
                            def.field_type.as_deref().unwrap_or("")
                        )
                    })
                    .collect();
                format!("{{{}}}", pairs.join(", "))
            }),
        ),
        (
            "properties",
            raw.properties.as_ref().map(|_| "{}".to_owned()),
        ),
    ];
    let rest: String = found
        .iter()
        .filter(|(name, _)| !allowed.contains(name))
        .filter_map(|(name, v)| v.as_ref().map(|v| format!(" [{name} : {v}]")))
        .collect();
    if rest.is_empty() {
        return Ok(());
    }
    Err(mapper_err(
        index_name,
        format!("Mapping definition for [{leaf_name}] has unsupported parameters: {rest}"),
    ))
}

fn resolve_field_type(
    index_name: &str,
    full_path: &str,
    raw: &RawFieldDef,
    is_multi_field: bool,
    has_existing: bool,
    _strict: bool,
) -> QuorixResult<FieldType> {
    let Some(type_name) = raw.field_type.as_deref() else {
        if !is_multi_field
            && (raw.properties.is_some()
                || (!has_existing
                    && (raw.dynamic.is_some()
                        || raw.enabled.is_some()
                        || raw.disable_objects.is_some())))
        {
            return Ok(FieldType::Object);
        }
        return Err(mapper_err(
            index_name,
            format!("No type specified for field [{full_path}]"),
        ));
    };

    match type_name {
        "text" => Ok(FieldType::Text),
        "keyword" => Ok(FieldType::Keyword),
        "constant_keyword" => Ok(FieldType::ConstantKeyword),
        "wildcard" => Ok(FieldType::Wildcard),
        "match_only_text" => Ok(FieldType::MatchOnlyText),
        "completion" => Ok(FieldType::Completion),
        "search_as_you_type" => Ok(FieldType::SearchAsYouType),
        "token_count" => Ok(FieldType::TokenCount),
        "byte" => Ok(FieldType::Byte),
        "short" => Ok(FieldType::Short),
        "integer" => Ok(FieldType::Integer),
        "long" => Ok(FieldType::Long),
        "unsigned_long" => Ok(FieldType::UnsignedLong),
        "half_float" => Ok(FieldType::HalfFloat),
        "float" => Ok(FieldType::Float),
        "double" => Ok(FieldType::Double),
        "scaled_float" => Ok(FieldType::ScaledFloat),
        "boolean" => Ok(FieldType::Boolean),
        "date" => Ok(FieldType::Date),
        "date_nanos" => Ok(FieldType::DateNanos),
        "integer_range" => Ok(FieldType::IntegerRange),
        "float_range" => Ok(FieldType::FloatRange),
        "long_range" => Ok(FieldType::LongRange),
        "double_range" => Ok(FieldType::DoubleRange),
        "date_range" => Ok(FieldType::DateRange),
        "ip_range" => Ok(FieldType::IpRange),
        "flat_object" => Ok(FieldType::FlatObject),
        "nested" => {
            if is_multi_field {
                return Err(mapper_err(
                    index_name,
                    "Failed to parse mapping [_doc]: Type [nested] cannot be used in multi field",
                ));
            }
            Ok(FieldType::Nested)
        }
        "join" => Ok(FieldType::Join),
        "alias" => Ok(FieldType::Alias),
        "ip" => Ok(FieldType::Ip),
        "geo_point" => Ok(FieldType::GeoPoint),
        "geo_shape" => Ok(FieldType::GeoShape),
        "xy_point" => Ok(FieldType::XyPoint),
        "xy_shape" => Ok(FieldType::XyShape),
        "knn_vector" => Ok(FieldType::KnnVector),
        "sparse_vector" => Ok(FieldType::SparseVector),
        "rank_feature" => Ok(FieldType::RankFeature),
        "rank_features" => Ok(FieldType::RankFeatures),
        "derived" => Ok(FieldType::Derived),
        "semantic" => {
            if is_multi_field {
                return Err(mapper_err(
                    index_name,
                    format!("multi-field [{full_path}] cannot have type [semantic]"),
                ));
            }
            Ok(FieldType::Semantic)
        }
        "percolator" => Ok(FieldType::Percolator),
        "binary" => Ok(FieldType::Binary),
        "version" => Ok(FieldType::Version),
        "object" => {
            if is_multi_field {
                return Err(mapper_err(
                    index_name,
                    format!("multi-field [{full_path}] cannot have type [object]"),
                ));
            }
            Ok(FieldType::Object)
        }
        other => Err(mapper_err(
            index_name,
            if is_multi_field {
                format!(
                    "no handler for type [{other}] declared on field [{}]",
                    full_path.rsplit('.').next().unwrap_or(full_path)
                )
            } else {
                format!("No handler for type [{other}] declared on field [{full_path}]")
            },
        )),
    }
}

fn validate_null_value(
    index_name: &str,
    field_type: FieldType,
    nv: &RawNullValue,
) -> QuorixResult<()> {
    let bad = |reason: String, cause_type: &str, cause_reason: String| QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {reason}"),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(CausedBy::new(cause_type, cause_reason))),
    };
    let check_int = |min: i128, max: i128, label: &str| -> QuorixResult<()> {
        let text = nv.text.trim();
        if let Ok(v) = text.parse::<i128>() {
            if v < min || v > max {
                return Err(bad(
                    format!("Value [{text}] is out of range for {label}"),
                    "illegal_argument_exception",
                    format!("Value [{text}] is out of range for {label}"),
                ));
            }
            return Ok(());
        }
        if let Ok(f) = text.parse::<f64>()
            && f.is_finite()
            && f.fract() != 0.0
        {
            return Err(bad(
                format!("Value [{text}] has a decimal part"),
                "illegal_argument_exception",
                format!("Value [{text}] has a decimal part"),
            ));
        }
        Err(bad(
            format!("For input string: \"{text}\""),
            "number_format_exception",
            format!("For input string: \"{text}\""),
        ))
    };
    match field_type {
        FieldType::Byte => check_int(i128::from(i8::MIN), i128::from(i8::MAX), "a byte"),
        FieldType::Short => check_int(i128::from(i16::MIN), i128::from(i16::MAX), "a short"),
        FieldType::Integer => check_int(i128::from(i32::MIN), i128::from(i32::MAX), "an integer"),
        FieldType::Long => check_int(i128::from(i64::MIN), i128::from(i64::MAX), "a long"),
        FieldType::UnsignedLong => check_int(0, i128::from(u64::MAX), "an unsigned long"),
        FieldType::TokenCount => check_int(i128::from(i64::MIN), i128::from(i64::MAX), "a long"),
        FieldType::Float | FieldType::Double | FieldType::HalfFloat | FieldType::ScaledFloat => {
            let text = nv.text.trim();
            if text.parse::<f64>().ok().filter(|v| v.is_finite()).is_none() {
                return Err(bad(
                    format!("For input string: \"{text}\""),
                    "number_format_exception",
                    format!("For input string: \"{text}\""),
                ));
            }
            Ok(())
        }
        FieldType::Boolean => {
            if nv.kind == NullValueKind::Boolean
                || (nv.kind == NullValueKind::String
                    && matches!(nv.text.as_str(), "true" | "false"))
            {
                Ok(())
            } else {
                Err(bad(
                    format!(
                        "Failed to parse value [{}] as only [true] or [false] are allowed.",
                        nv.text
                    ),
                    "illegal_argument_exception",
                    format!(
                        "Failed to parse value [{}] as only [true] or [false] are allowed.",
                        nv.text
                    ),
                ))
            }
        }
        FieldType::XyPoint => {
            let trimmed = nv.text.trim_start();
            let parsed = if nv.kind == NullValueKind::Object && trimmed.starts_with('{') {
                serde_json::from_str::<serde_json::Value>(&nv.text)
                    .ok()
                    .and_then(|obj| {
                        let x = obj.get("x").and_then(serde_json::Value::as_f64)?;
                        let y = obj.get("y").and_then(serde_json::Value::as_f64)?;
                        (x.is_finite() && y.is_finite()).then_some((x, y))
                    })
            } else if trimmed.starts_with('[') {
                serde_json::from_str::<serde_json::Value>(&nv.text)
                    .ok()
                    .and_then(|arr| {
                        let items = arr.as_array()?;
                        if items.len() != 2 {
                            return None;
                        }
                        let x = items[0].as_f64()?;
                        let y = items[1].as_f64()?;
                        (x.is_finite() && y.is_finite()).then_some((x, y))
                    })
            } else {
                nv.text.split_once(',').and_then(|(x, y)| {
                    let x = x.trim().parse::<f64>().ok()?;
                    let y = y.trim().parse::<f64>().ok()?;
                    (x.is_finite() && y.is_finite()).then_some((x, y))
                })
            };
            if parsed.is_none() {
                return Err(bad(
                    format!("illegal xy_point value [{}]", nv.text),
                    "illegal_argument_exception",
                    format!("illegal xy_point value [{}]", nv.text),
                ));
            }
            Ok(())
        }
        FieldType::GeoPoint if nv.kind == NullValueKind::Object => {
            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(&nv.text) {
                if let Some(lat) = obj.get("lat").and_then(serde_json::Value::as_f64)
                    && !(-90.0..=90.0).contains(&lat)
                {
                    return Err(bad(
                        format!("illegal latitude value [{lat}]"),
                        "illegal_argument_exception",
                        format!("illegal latitude value [{lat}]"),
                    ));
                }
                if let Some(lon) = obj.get("lon").and_then(serde_json::Value::as_f64)
                    && !(-180.0..=180.0).contains(&lon)
                {
                    return Err(bad(
                        format!("illegal longitude value [{lon}]"),
                        "illegal_argument_exception",
                        format!("illegal longitude value [{lon}]"),
                    ));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_field_parameters(
    index_name: &str,
    full_path: &str,
    field_type: FieldType,
    raw: &RawFieldDef,
    is_multi_field: bool,
    strict: bool,
) -> QuorixResult<()> {
    let leaf = full_path.rsplit('.').next().unwrap_or(full_path);
    let unknown_param = |param: &str| {
        mapper_err(
            index_name,
            format!("unknown parameter [{param}] on mapper [{leaf}] of type [{field_type}]"),
        )
    };

    if strict && is_multi_field && raw.copy_to.is_some() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("[copy_to] may not be used to copy from a multi-field: [{full_path}]"),
        });
    }

    if strict && raw.relations.is_some() && field_type != FieldType::Join {
        return Err(mapper_err(
            index_name,
            format!(
                "Failed to parse mapping [_doc]: unknown parameter [relations] on mapper [{leaf}] of type [{field_type}]"
            ),
        ));
    }

    if !matches!(field_type, FieldType::Object | FieldType::Nested) && raw.disable_objects.is_some()
    {
        return Err(mapper_err(
            index_name,
            format!(
                "unknown parameter [disable_objects] on mapper [{}] of type [{field_type}]",
                full_path.rsplit('.').next().unwrap_or(full_path),
            ),
        ));
    }
    if !matches!(field_type, FieldType::Object | FieldType::Nested) {
        for (param, value) in [
            ("include_in_parent", raw.include_in_parent.as_ref()),
            ("include_in_root", raw.include_in_root.as_ref()),
        ] {
            if let Some(value) = value {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "Mapping definition for [{}] has unsupported parameters:  [{param} : {}]",
                        full_path.rsplit('.').next().unwrap_or(full_path),
                        value.java_string()
                    ),
                ));
            }
        }
    }

    if matches!(field_type, FieldType::Object | FieldType::Nested) {
        for (present, param) in [
            (raw.index.is_some(), "index"),
            (raw.doc_values.is_some(), "doc_values"),
            (raw.max_shingle_size.is_some(), "max_shingle_size"),
            (raw.store.is_some(), "store"),
            (raw.ignore_above.is_some(), "ignore_above"),
            (raw.analyzer.is_some(), "analyzer"),
            (raw.normalizer.is_some(), "normalizer"),
            (raw.term_vector.is_some(), "term_vector"),
            (raw.format.is_some(), "format"),
            (raw.search_analyzer.is_some(), "search_analyzer"),
            (raw.search_quote_analyzer.is_some(), "search_quote_analyzer"),
            (raw.coerce.is_some(), "coerce"),
            (raw.ignore_malformed.is_some(), "ignore_malformed"),
            (raw.fields.is_some(), "fields"),
            (raw.copy_to.is_some(), "copy_to"),
            (raw.dimension.is_some(), "dimension"),
            (raw.data_type.is_some(), "data_type"),
            (raw.space_type.is_some(), "space_type"),
            (raw.mode.is_some(), "mode"),
            (raw.compression_level.is_some(), "compression_level"),
            (raw.method.is_some(), "method"),
            (raw.ignore_z_value.is_some(), "ignore_z_value"),
            (raw.max_input_length.is_some(), "max_input_length"),
            (raw.meta.is_some(), "meta"),
            (raw.orientation.is_some(), "orientation"),
            (raw.path.is_some(), "path"),
            (raw.scaling_factor.is_some(), "scaling_factor"),
            (raw.value.is_some(), "value"),
            (raw.null_value.is_some(), "null_value"),
            (raw.locale.is_some(), "locale"),
            (raw.skip_list.is_some(), "skip_list"),
        ] {
            if present {
                return Err(unknown_param(param));
            }
        }
        return Ok(());
    }

    if field_type != FieldType::KnnVector {
        for (present, param) in [
            (raw.dimension.is_some(), "dimension"),
            (raw.data_type.is_some(), "data_type"),
            (raw.space_type.is_some(), "space_type"),
            (raw.mode.is_some(), "mode"),
            (raw.compression_level.is_some(), "compression_level"),
        ] {
            if present {
                return Err(unknown_param(param));
            }
        }
    }
    if !matches!(field_type, FieldType::KnnVector | FieldType::SparseVector) && raw.method.is_some()
    {
        return Err(unknown_param("method"));
    }

    if raw.properties.is_some() {
        return Err(unknown_param("properties"));
    }
    if raw.dynamic.is_some() {
        return Err(unknown_param("dynamic"));
    }
    if raw.enabled.is_some() {
        return Err(unknown_param("enabled"));
    }

    if strict
        && matches!(
            field_type,
            FieldType::ConstantKeyword | FieldType::Alias | FieldType::Percolator
        )
    {
        for (present, param) in [
            (raw.copy_to.is_some(), "copy_to"),
            (raw.doc_values.is_some(), "doc_values"),
            (raw.index.is_some(), "index"),
            (raw.store.is_some(), "store"),
            (raw.meta.is_some(), "meta"),
            (raw.fields.is_some(), "fields"),
            (raw.null_value.is_some(), "null_value"),
        ] {
            if present {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "Failed to parse mapping [_doc]: Mapping definition for [{leaf}] has unsupported parameters:  [{param}]"
                    ),
                ));
            }
        }
    }

    if strict && field_type == FieldType::TokenCount && raw.analyzer.is_none() {
        return Err(mapper_err(
            index_name,
            format!(
                "Failed to parse mapping [_doc]: Analyzer must be set for field [{leaf}] of type [token_count]"
            ),
        ));
    }

    if raw.skip_list.is_some()
        && !matches!(
            field_type,
            FieldType::Byte
                | FieldType::Short
                | FieldType::Integer
                | FieldType::Long
                | FieldType::UnsignedLong
                | FieldType::HalfFloat
                | FieldType::Float
                | FieldType::Double
                | FieldType::ScaledFloat
                | FieldType::Date
                | FieldType::DateNanos
                | FieldType::TokenCount
        )
    {
        return Err(mapper_err(
            index_name,
            format!("unknown parameter [skip_list] on mapper [{leaf}] of type [{field_type}]"),
        ));
    }

    if let Some(locale) = raw.locale.as_deref() {
        if !matches!(
            field_type,
            FieldType::Date
                | FieldType::DateNanos
                | FieldType::IntegerRange
                | FieldType::LongRange
                | FieldType::FloatRange
                | FieldType::DoubleRange
                | FieldType::DateRange
                | FieldType::IpRange
        ) {
            return Err(mapper_err(
                index_name,
                format!("unknown parameter [locale] on mapper [{leaf}] of type [{field_type}]"),
            ));
        }
        if strict {
            validate_locale(index_name, locale)?;
        }
    }

    if raw.print_format.is_some()
        && !matches!(
            field_type,
            FieldType::Date | FieldType::DateNanos | FieldType::DateRange
        )
    {
        return Err(mapper_err(
            index_name,
            format!("unknown parameter [print_format] on mapper [{leaf}] of type [{field_type}]"),
        ));
    }

    if raw.enable_position_increments.is_some() && field_type != FieldType::TokenCount {
        return Err(mapper_err(
            index_name,
            format!(
                "unknown parameter [enable_position_increments] on mapper [{leaf}] of type [{field_type}]"
            ),
        ));
    }

    if let Some(ignore_above) = raw.ignore_above {
        if !matches!(
            field_type,
            FieldType::Keyword | FieldType::Wildcard | FieldType::FlatObject
        ) {
            return Err(unknown_param("ignore_above"));
        }
        if !(i32::MIN as i64..=i32::MAX as i64).contains(&ignore_above) {
            return Err(mapper_err(
                index_name,
                format!("ignore_above ({ignore_above}) on field [{full_path}] is out of i32 range"),
            ));
        }
    }

    if field_type != FieldType::Completion {
        for (present, param) in [
            (raw.contexts.is_some(), "contexts"),
            (raw.preserve_separators.is_some(), "preserve_separators"),
            (
                raw.preserve_position_increments.is_some(),
                "preserve_position_increments",
            ),
            (raw.max_input_length.is_some(), "max_input_length"),
        ] {
            if present {
                return Err(unknown_param(param));
            }
        }
    }

    if let Some(analyzer) = raw.analyzer.as_ref().and_then(|o| o.as_deref()) {
        if !matches!(
            field_type,
            FieldType::Completion
                | FieldType::Text
                | FieldType::MatchOnlyText
                | FieldType::SearchAsYouType
                | FieldType::TokenCount
        ) {
            return Err(unknown_param("analyzer"));
        }
        if analyzer.is_empty() {
            return Err(mapper_err(
                index_name,
                format!("analyzer name on field [{full_path}] must not be empty"),
            ));
        }
    }

    if let Some(normalizer) = raw.normalizer.as_deref() {
        if !matches!(field_type, FieldType::Keyword | FieldType::Wildcard) {
            return Err(unknown_param("normalizer"));
        }
        if normalizer.is_empty() {
            return Err(mapper_err(
                index_name,
                format!("normalizer name on field [{full_path}] must not be empty"),
            ));
        }
    }

    if raw.positive_score_impact.is_some()
        && !matches!(field_type, FieldType::RankFeature | FieldType::RankFeatures)
    {
        return Err(unknown_param("positive_score_impact"));
    }

    if let Some(term_vector) = raw.term_vector.as_deref() {
        if !matches!(
            field_type,
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
        ) {
            return Err(unknown_param("term_vector"));
        }
        if !TERM_VECTOR_VALUES.contains(&term_vector) {
            return Err(mapper_err(
                index_name,
                format!(
                    "field [{full_path}] has unsupported term_vector value [{term_vector}], expected one of [no, yes, with_positions, with_offsets, with_positions_offsets, with_positions_payloads, with_positions_offsets_payloads]"
                ),
            ));
        }
    }

    if let Some(format) = raw.format.as_deref() {
        if !matches!(
            field_type,
            FieldType::Date | FieldType::DateNanos | FieldType::DateRange
        ) {
            return Err(unknown_param("format"));
        }
        // OpenSearch names the leaf of the field, and builds dynamic templates lazily.
        let leaf = full_path.rsplit('.').next().unwrap_or(full_path);
        if !full_path.starts_with("dynamic_templates.")
            && let Err(reason) = super::date_format_check::validate_date_format(format)
        {
            return Err(bad_date_format(
                index_name,
                &format!("Error parsing [format] on field [{leaf}]: "),
                &reason,
            ));
        }
    }

    if let Some(search_analyzer) = raw.search_analyzer.as_deref() {
        if !matches!(
            field_type,
            FieldType::Text
                | FieldType::MatchOnlyText
                | FieldType::SearchAsYouType
                | FieldType::Completion
        ) {
            return Err(unknown_param("search_analyzer"));
        }
        if search_analyzer.is_empty() {
            return Err(mapper_err(
                index_name,
                format!("search_analyzer name on field [{full_path}] must not be empty"),
            ));
        }
    }

    if raw.search_quote_analyzer.is_some()
        && !matches!(
            field_type,
            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
        )
    {
        return Err(unknown_param("search_quote_analyzer"));
    }

    if field_type == FieldType::ScaledFloat {
        let Some(sf) = raw.scaling_factor else {
            return Err(mapper_err(
                index_name,
                format!(
                    "scaled_float field [{full_path}] requires a positive finite [scaling_factor]"
                ),
            ));
        };
        if !sf.is_finite() || sf <= 0.0 {
            return Err(mapper_err(
                index_name,
                format!(
                    "scaled_float field [{full_path}] requires a positive finite [scaling_factor], got [{sf}]"
                ),
            ));
        }
    } else if raw.scaling_factor.is_some() {
        return Err(unknown_param("scaling_factor"));
    }

    if field_type == FieldType::ConstantKeyword {
        match raw.value.as_deref() {
            Some(v) if !v.is_empty() => {}
            _ => {
                return Err(mapper_err(
                    index_name,
                    format!("constant_keyword field [{full_path}] requires a non-empty [value]"),
                ));
            }
        }
    } else if raw.value.is_some() {
        return Err(unknown_param("value"));
    }

    if field_type == FieldType::Alias {
        match raw.path.as_deref() {
            Some(p) if !p.is_empty() => {}
            _ => {
                return Err(mapper_err(
                    index_name,
                    format!("alias field [{full_path}] requires a non-empty [path]"),
                ));
            }
        }
    } else if raw.path.is_some() {
        return Err(unknown_param("path"));
    }

    if field_type == FieldType::Binary && raw.index == Some(true) {
        return Err(mapper_err(
            index_name,
            format!("binary field [{full_path}] does not support [index: true]"),
        ));
    }

    if field_type == FieldType::SearchAsYouType && raw.doc_values == Some(true) {
        return Err(mapper_err(
            index_name,
            format!("Cannot set [doc_values] on field of type [search_as_you_type] [{full_path}]"),
        ));
    }

    if let Some(max_shingle_size) = raw.max_shingle_size {
        if field_type != FieldType::SearchAsYouType {
            return Err(unknown_param("max_shingle_size"));
        }
        if !(2..=4).contains(&max_shingle_size) {
            return Err(mapper_err(
                index_name,
                format!(
                    "[max_shingle_size] must be at least [2] and at most [4], got [{max_shingle_size}]"
                ),
            ));
        }
    }

    let shape_family = matches!(
        field_type,
        FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
    );
    if strict && let Some(nv) = raw.null_value.as_ref() {
        let allows_null_value = matches!(
            field_type,
            FieldType::Keyword
                | FieldType::Wildcard
                | FieldType::Byte
                | FieldType::Short
                | FieldType::Integer
                | FieldType::Long
                | FieldType::UnsignedLong
                | FieldType::HalfFloat
                | FieldType::Float
                | FieldType::Double
                | FieldType::ScaledFloat
                | FieldType::Boolean
                | FieldType::Date
                | FieldType::DateNanos
                | FieldType::Ip
                | FieldType::GeoPoint
                | FieldType::TokenCount
                | FieldType::XyPoint
        );
        if !allows_null_value {
            return Err(mapper_err(
                index_name,
                format!(
                    "Failed to parse mapping [_doc]: unknown parameter [null_value] on mapper [{leaf}] of type [{field_type}]"
                ),
            ));
        }
        validate_null_value(index_name, field_type, nv)?;
    }

    for (given, name, allowed) in [
        (
            raw.coerce.is_some(),
            "coerce",
            field_type != FieldType::XyPoint,
        ),
        (
            raw.orientation.is_some(),
            "orientation",
            matches!(field_type, FieldType::GeoShape | FieldType::XyShape),
        ),
        (
            raw.strategy.is_some()
                || raw.tree.is_some()
                || raw.precision.is_some()
                || raw.points_only.is_some(),
            "strategy",
            field_type == FieldType::GeoShape,
        ),
        (
            raw.ignore_z_value.is_some(),
            "ignore_z_value",
            matches!(
                field_type,
                FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint | FieldType::GeoPoint
            ),
        ),
    ] {
        if given && !allowed {
            let leaf = full_path.rsplit('.').next().unwrap_or(full_path);
            if shape_family {
                let shown = match name {
                    "orientation" => raw.orientation.clone().unwrap_or_default(),
                    "null_value" => raw
                        .null_value
                        .as_ref()
                        .map(|n| n.text.clone())
                        .unwrap_or_default(),
                    "coerce" => raw.coerce.map(|b| b.to_string()).unwrap_or_default(),
                    "ignore_z_value" => raw
                        .ignore_z_value
                        .map(|b| b.to_string())
                        .unwrap_or_default(),
                    _ => raw.strategy.clone().unwrap_or_default(),
                };
                return Err(mapper_err(
                    index_name,
                    format!(
                        "Failed to parse mapping [_doc]: Mapping definition for [{leaf}] has unsupported parameters:  [{name} : {shown}]"
                    ),
                ));
            }
            return Err(mapper_err(
                index_name,
                format!("unknown parameter [{name}] on mapper [{leaf}] of type [{field_type}]"),
            ));
        }
    }
    if let Some(o) = raw.orientation.as_deref()
        && !matches!(
            o.to_ascii_lowercase().as_str(),
            "right" | "counterclockwise" | "ccw" | "left" | "clockwise" | "cw"
        )
    {
        return Err(QuorixError::MapperParsing {
            reason: format!("Failed to parse mapping [_doc]: Unknown orientation [{o}]"),
            index: Some(index_name.to_owned()),
            caused_by: Some(Box::new(CausedBy::new(
                "illegal_argument_exception",
                format!("Unknown orientation [{o}]"),
            ))),
        });
    }

    if raw.coerce.is_some()
        && !matches!(
            field_type,
            FieldType::Byte
                | FieldType::Short
                | FieldType::Integer
                | FieldType::Long
                | FieldType::UnsignedLong
                | FieldType::HalfFloat
                | FieldType::Float
                | FieldType::Double
                | FieldType::ScaledFloat
                | FieldType::IntegerRange
                | FieldType::LongRange
                | FieldType::FloatRange
                | FieldType::DoubleRange
                | FieldType::DateRange
                | FieldType::IpRange
                | FieldType::GeoShape
                | FieldType::XyShape
        )
    {
        return Err(unknown_param("coerce"));
    }

    if let Some(copy_to) = raw.copy_to.as_ref() {
        for target in copy_to {
            if target.is_empty() {
                return Err(mapper_err(
                    index_name,
                    format!("copy_to target on field [{full_path}] must not be empty"),
                ));
            }
        }
    }

    if raw.ignore_malformed.is_some()
        && !matches!(
            field_type,
            FieldType::Byte
                | FieldType::Short
                | FieldType::Integer
                | FieldType::Long
                | FieldType::UnsignedLong
                | FieldType::HalfFloat
                | FieldType::Float
                | FieldType::Double
                | FieldType::ScaledFloat
                | FieldType::IntegerRange
                | FieldType::LongRange
                | FieldType::FloatRange
                | FieldType::DoubleRange
                | FieldType::DateRange
                | FieldType::IpRange
                | FieldType::Date
                | FieldType::DateNanos
                | FieldType::Ip
                | FieldType::GeoPoint
                | FieldType::XyPoint
                | FieldType::GeoShape
                | FieldType::XyShape
        )
    {
        return Err(unknown_param("ignore_malformed"));
    }

    Ok(())
}

/// A legacy `precision` like `1m`, shown with a decimal part like OpenSearch (`1.0m`).
fn legacy_precision(raw: &str) -> String {
    let split = raw
        .find(|c: char| c.is_ascii_alphabetic())
        .unwrap_or(raw.len());
    let (num, unit) = raw.split_at(split);
    match num.trim().parse::<f64>() {
        Ok(v) => format!("{v:?}{unit}"),
        Err(_) => raw.to_owned(),
    }
}

/// Validates a locale tag using OpenSearch `LocaleUtils.parse` rules (consistent `-` or `_`
/// separator, up to 3 parts, ISO 639-1 language and ISO 3166-1 alpha-2 country).
fn validate_locale(index_name: &str, raw: &str) -> QuorixResult<()> {
    const ISO_LANGS: &[&str] = &[
        "aa", "ab", "ae", "af", "ak", "am", "an", "ar", "as", "av", "ay", "az", "ba", "be", "bg",
        "bh", "bi", "bm", "bn", "bo", "br", "bs", "ca", "ce", "ch", "co", "cr", "cs", "cu", "cv",
        "cy", "da", "de", "dv", "dz", "ee", "el", "en", "eo", "es", "et", "eu", "fa", "ff", "fi",
        "fj", "fo", "fr", "fy", "ga", "gd", "gl", "gn", "gu", "gv", "ha", "he", "hi", "ho", "hr",
        "ht", "hu", "hy", "hz", "ia", "id", "ie", "ig", "ii", "ik", "in", "io", "is", "it", "iu",
        "iw", "ja", "ji", "jv", "ka", "kg", "ki", "kj", "kk", "kl", "km", "kn", "ko", "kr", "ks",
        "ku", "kv", "kw", "ky", "la", "lb", "lg", "li", "ln", "lo", "lt", "lu", "lv", "mg", "mh",
        "mi", "mk", "ml", "mn", "mo", "mr", "ms", "mt", "my", "na", "nb", "nd", "ne", "ng", "nl",
        "nn", "no", "nr", "nv", "ny", "oc", "oj", "om", "or", "os", "pa", "pi", "pl", "ps", "pt",
        "qu", "rm", "rn", "ro", "ru", "rw", "sa", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm",
        "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw", "ta", "te", "tg", "th", "ti", "tk",
        "tl", "tn", "to", "tr", "ts", "tt", "tw", "ty", "ug", "uk", "ur", "uz", "ve", "vi", "vo",
        "wa", "wo", "xh", "yi", "yo", "za", "zh", "zu",
    ];
    const ISO_COUNTRIES: &[&str] = &[
        "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX",
        "AZ", "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ",
        "BR", "BS", "BT", "BV", "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK",
        "CL", "CM", "CN", "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM",
        "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK", "FM", "FO", "FR",
        "GA", "GB", "GD", "GE", "GF", "GG", "GH", "GI", "GL", "GM", "GN", "GP", "GQ", "GR", "GS",
        "GT", "GU", "GW", "GY", "HK", "HM", "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN",
        "IO", "IQ", "IR", "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN",
        "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC", "LI", "LK", "LR", "LS", "LT", "LU", "LV",
        "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK", "ML", "MM", "MN", "MO", "MP", "MQ",
        "MR", "MS", "MT", "MU", "MV", "MW", "MX", "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI",
        "NL", "NO", "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG", "PH", "PK", "PL", "PM",
        "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW", "SA", "SB", "SC",
        "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR", "SS", "ST", "SV",
        "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO", "TR",
        "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI",
        "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
    ];
    let bad = |msg: String| QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {msg}"),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(CausedBy::new("illegal_argument_exception", msg))),
    };
    let sep = raw
        .bytes()
        .find(|b| *b == b'-' || *b == b'_')
        .map_or('-', char::from);
    let parts: Vec<&str> = raw.split(sep).collect();
    if parts.len() > 3 {
        return Err(bad(format!(
            "Locales can have at most 3 parts but got {}: [{raw}]",
            parts.len()
        )));
    }
    if parts.len() == 1 && parts[0].eq_ignore_ascii_case("ROOT") {
        return Ok(());
    }
    let lang = parts[0].to_ascii_lowercase();
    // OpenJDK `Locale.getISO3Language` accepts `"und"` and 3-letter ASCII language codes.
    let valid_lang = lang == "und"
        || (lang.len() == 3 && lang.bytes().all(|b| b.is_ascii_lowercase()))
        || ISO_LANGS.binary_search(&lang.as_str()).is_ok();
    if !valid_lang {
        let msg = format!("Unknown language: {}", parts[0]);
        let mut cause = CausedBy::new("illegal_argument_exception", msg.clone());
        cause.caused_by = Some(Box::new(CausedBy::new(
            "missing_resource_exception",
            format!("Couldn't find 3-letter language code for {}", parts[0]),
        )));
        return Err(QuorixError::MapperParsing {
            reason: format!("Failed to parse mapping [_doc]: {msg}"),
            index: Some(index_name.to_owned()),
            caused_by: Some(Box::new(cause)),
        });
    }
    if parts.len() >= 2 && !parts[1].is_empty() {
        let country = parts[1].to_ascii_uppercase();
        if ISO_COUNTRIES.binary_search(&country.as_str()).is_err() {
            return Err(bad(format!("Unknown country: {}", parts[1])));
        }
    }
    if parts.len() == 3 {
        let var = parts[2];
        let valid_var = ((5..=8).contains(&var.len())
            && var.bytes().all(|b| b.is_ascii_alphanumeric()))
            || (var.len() == 4
                && var.as_bytes()[0].is_ascii_digit()
                && var.bytes().all(|b| b.is_ascii_alphanumeric()));
        if !valid_var {
            return Err(bad(format!("Ill-formed variant: {var}")));
        }
    }
    Ok(())
}

fn sparse_mapper_err(index_name: &str, cause_type: &str, reason: impl Into<String>) -> QuorixError {
    let reason = reason.into();
    QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {reason}"),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(CausedBy::new(cause_type, reason))),
    }
}

/// Parses and validates `sparse_vector`'s `method` object following OpenSearch 3.10.1
/// `SparseVectorFieldMapper`, `SparseMethodContext`, and `Seismic` rules.
fn parse_sparse_vector_method(
    index_name: &str,
    raw_method: Option<&serde_json::Value>,
    strict: bool,
) -> QuorixResult<Option<String>> {
    let Some(method_val) = raw_method else {
        if strict {
            return Err(sparse_mapper_err(
                index_name,
                "mapper_parsing_exception",
                "[sparse_vector] requires [method] parameter",
            ));
        }
        return Ok(None);
    };
    let Some(map) = method_val.as_object() else {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            "Unable to parse mapping into SparseMethodContext. Object not of type \"Map\"",
        ));
    };

    let mut name = "";
    let mut engine = "lucene";
    let mut params_out = serde_json::Value::Object(serde_json::Map::new());
    for (k, v) in map {
        match k.as_str() {
            "name" => {
                let Some(s) = v.as_str() else {
                    return Err(sparse_mapper_err(
                        index_name,
                        "mapper_parsing_exception",
                        "name needs to be set",
                    ));
                };
                name = s;
            }
            "engine" => {
                let Some(s) = v.as_str() else {
                    return Err(sparse_mapper_err(
                        index_name,
                        "mapper_parsing_exception",
                        "engine needs to be valid engine",
                    ));
                };
                engine = s;
            }
            "parameters" => {
                if v.is_null() || v.is_object() {
                    params_out = v.clone();
                } else {
                    return Err(sparse_mapper_err(
                        index_name,
                        "mapper_parsing_exception",
                        "Unable to parse mapping into SparseMethodContext. parameters not of type \"Map\"",
                    ));
                }
            }
            other => {
                return Err(sparse_mapper_err(
                    index_name,
                    "mapper_parsing_exception",
                    format!("Invalid parameter: {other}"),
                ));
            }
        }
    }

    if name.is_empty() {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            "name needs to be set",
        ));
    }
    let is_native = if engine.eq_ignore_ascii_case("lucene") {
        false
    } else if engine.eq_ignore_ascii_case("native") {
        true
    } else {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            "engine needs to be valid engine",
        ));
    };
    if name != "seismic" {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            format!("[method.name]: {name} is not supported"),
        ));
    }

    let mut errors: Vec<String> = Vec::new();
    let mut forward_index_val: Option<String> = None;
    let mut clustering_batch_size_val: Option<i64> = None;
    if let Some(params) = params_out.as_object() {
        let check_float = |errors: &mut Vec<String>,
                           key: &str,
                           v: &serde_json::Value,
                           accept: fn(f64) -> bool,
                           range_msg: &str|
         -> QuorixResult<()> {
            if v.is_null() {
                return Err(sparse_mapper_err(
                    index_name,
                    "null_pointer_exception",
                    "null",
                ));
            }
            let Some(num) = v.as_f64() else {
                errors.push(format!("Parameter [{key}] must be of java.lang.Float type"));
                return Ok(());
            };
            if !num.is_finite() || !accept(num) {
                errors.push(range_msg.to_owned());
            }
            Ok(())
        };
        let check_int = |errors: &mut Vec<String>,
                         key: &str,
                         v: &serde_json::Value,
                         accept: fn(i64) -> bool,
                         range_msg: &str|
         -> QuorixResult<Option<i64>> {
            if v.is_null() {
                return Err(sparse_mapper_err(
                    index_name,
                    "null_pointer_exception",
                    "null",
                ));
            }
            if v.is_string() {
                return Err(sparse_mapper_err(
                    index_name,
                    "class_cast_exception",
                    "class java.lang.String cannot be cast to class java.lang.Integer",
                ));
            }
            let Some(n) = v.as_i64().filter(|n| i32::try_from(*n).is_ok()) else {
                errors.push(format!(
                    "Parameter [{key}] must be of java.lang.Integer type"
                ));
                return Ok(None);
            };
            if !accept(n) {
                errors.push(range_msg.to_owned());
            }
            Ok(Some(n))
        };

        for (k, v) in params {
            match k.as_str() {
                "summary_prune_ratio" => check_float(
                    &mut errors,
                    k,
                    v,
                    |f| f > 0.0 && f <= 1.0,
                    "Parameter [summary_prune_ratio] must be in (0, 1]",
                )?,
                "cluster_ratio" => check_float(
                    &mut errors,
                    k,
                    v,
                    |f| f > 0.0 && f < 1.0,
                    "Parameter [cluster_ratio] must be in (0, 1)",
                )?,
                "quantization_ceiling_ingest" => check_float(
                    &mut errors,
                    k,
                    v,
                    |f| f > 0.0,
                    "Parameter [quantization_ceiling_ingest] must be a positive float number",
                )?,
                "quantization_ceiling_search" => check_float(
                    &mut errors,
                    k,
                    v,
                    |f| f > 0.0,
                    "Parameter [quantization_ceiling_search] must be a positive float number",
                )?,
                "n_postings" => {
                    check_int(
                        &mut errors,
                        k,
                        v,
                        |n| n > 0,
                        "Parameter [n_postings] must be a positive integer",
                    )?;
                }
                "approximate_threshold" => {
                    check_int(
                        &mut errors,
                        k,
                        v,
                        |n| n >= 0,
                        "Parameter [approximate_threshold] must be a non-negative integer",
                    )?;
                }
                "clustering_batch_size" => {
                    clustering_batch_size_val = check_int(
                        &mut errors,
                        k,
                        v,
                        |n| (1..=10_000).contains(&n),
                        "Parameter [clustering_batch_size] must be in [1, 10000]",
                    )?;
                }
                "forward_index" => {
                    if v.is_null() {
                        return Err(sparse_mapper_err(
                            index_name,
                            "null_pointer_exception",
                            "null",
                        ));
                    }
                    let s = v
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string());
                    if s.eq_ignore_ascii_case("shared") || s.eq_ignore_ascii_case("per_block") {
                        forward_index_val = Some(s);
                    } else {
                        errors.push(
                            "Parameter [forward_index] must be one of [shared, per_block]"
                                .to_owned(),
                        );
                    }
                }
                other => errors.push(format!("Unknown parameter '{other}' found")),
            }
        }
    }
    if !errors.is_empty() {
        let mut msg = String::from("Validation Failed: ");
        for (i, e) in errors.iter().enumerate() {
            msg.push_str(&format!("{}: {e};", i + 1));
        }
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            msg,
        ));
    }
    if is_native {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            "[engine]: the native sparse engine is disabled: both [plugins.neural_search.sparse.native_engine_feature_enabled] and native library must be enabled",
        ));
    }
    if let Some(fi) = forward_index_val
        && !fi.eq_ignore_ascii_case("shared")
    {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            format!("[forward_index]: {fi} is only supported with the native engine"),
        ));
    }
    if let Some(bs) = clustering_batch_size_val
        && bs != 1
    {
        return Err(sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            format!("[clustering_batch_size]: {bs} is only supported with the native engine"),
        ));
    }

    // Omit default `engine: "lucene"` to match OpenSearch `SparseMethodContext.toXContent`.
    let mut rendered = serde_json::Map::new();
    rendered.insert(
        "name".to_owned(),
        serde_json::Value::String(name.to_owned()),
    );
    rendered.insert("parameters".to_owned(), params_out);
    let json = serde_json::to_string(&serde_json::Value::Object(rendered)).map_err(|err| {
        sparse_mapper_err(
            index_name,
            "mapper_parsing_exception",
            format!("failed to serialize sparse_vector method: {err}"),
        )
    })?;
    Ok(Some(json))
}

fn parse_knn_vector_config(
    index_name: &str,
    full_path: &str,
    raw: &RawFieldDef,
    index_knn: bool,
    strict: bool,
) -> QuorixResult<KnnVectorConfig> {
    let leaf = full_path.rsplit('.').next().unwrap_or(full_path);
    if strict && !index_knn {
        if raw.method.is_some() {
            return Err(knn_arg_err(
                index_name,
                "Cannot set modelId or method parameters when index.knn setting is false",
            ));
        }
        if raw.mode.is_some() || raw.compression_level.is_some() {
            return Err(mapper_err(
                index_name,
                format!(
                    "Compression and mode can not be specified in a flat mapping configuration for field: {leaf}"
                ),
            ));
        }
    }
    let dimension = raw.dimension.ok_or_else(|| {
        mapper_err(
            index_name,
            format!("knn_vector field [{full_path}] requires [dimension]"),
        )
    })?;
    if dimension == 0 || (index_knn && dimension > MAX_KNN_DIMENSION) {
        let msg = if index_knn {
            format!(
                "knn_vector field [{full_path}] dimension must be in 1..={MAX_KNN_DIMENSION}, got {dimension}"
            )
        } else {
            format!("Dimension value must be greater than 0 for vector: {leaf}")
        };
        return Err(knn_arg_err(index_name, msg));
    }

    let data_type = match raw.data_type.as_deref() {
        None => KnnDataType::Float,
        Some(s) => KnnDataType::from_str_name(s).ok_or_else(|| {
            mapper_err(
                index_name,
                format!(
                    "unsupported [data_type] [{s}] for knn_vector field [{full_path}]; expected float, byte, or binary"
                ),
            )
        })?,
    };
    if data_type == KnnDataType::Binary && !dimension.is_multiple_of(8) {
        return Err(mapper_err(
            index_name,
            format!(
                "Dimension should be multiple of 8 for binary vector data type on field [{full_path}], got {dimension}"
            ),
        ));
    }

    let mode = match raw.mode.as_deref() {
        None => KnnVectorMode::InMemory,
        Some(s) => KnnVectorMode::from_str_name(s).ok_or_else(|| {
            mapper_err(
                index_name,
                format!(
                    "unsupported [mode] [{s}] for knn_vector field [{full_path}]; expected in_memory or on_disk"
                ),
            )
        })?,
    };

    let compression_level = match raw.compression_level.as_deref() {
        None => None,
        Some(s) => {
            let level = KnnCompressionLevel::from_str_name(s).ok_or_else(|| {
                mapper_err(
                    index_name,
                    format!(
                        "unsupported [compression_level] [{s}] for knn_vector field [{full_path}]; expected 1x, 2x, 4x, 8x, 16x, or 32x"
                    ),
                )
            })?;
            if data_type != KnnDataType::Float {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "[compression_level] [{s}] is only supported with [data_type: float] on knn_vector field [{full_path}], got [{data_type}]"
                    ),
                ));
            }
            Some(level)
        }
    };

    let top_space = match raw.space_type.as_deref() {
        None => None,
        Some(s) => Some(KnnSpaceType::from_str_name(s).ok_or_else(|| {
            mapper_err(
                index_name,
                format!(
                    "Unable to find space: {s} on field [{full_path}]. Valid values are: [l2, cosinesimil, innerproduct, hamming]"
                ),
            )
        })?),
    };

    let raw_knn_method: Option<RawKnnMethodDef> = match raw.method.as_ref() {
        None => None,
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|err| {
            mapper_err(index_name, format!("failed to parse mapping JSON: {err}"))
        })?),
    };
    let method = match raw_knn_method.as_ref() {
        None => None,
        Some(m) => {
            let name = match m.name.as_deref() {
                None => KnnMethodName::Hnsw,
                Some(s) => KnnMethodName::from_str_name(s).ok_or_else(|| {
                    knn_arg_err(
                        index_name,
                        format!(
                            "Invalid method name: {s} on field [{full_path}]; expected hnsw, ivf, or flat"
                        ),
                    )
                })?,
            };
            let engine = match m.engine.as_deref() {
                None => KnnEngine::Faiss,
                Some(s) => KnnEngine::from_str_name(s).ok_or_else(|| {
                    mapper_err(
                        index_name,
                        format!(
                            "Invalid engine type: {s} on field [{full_path}]; expected lucene, faiss, or nmslib"
                        ),
                    )
                })?,
            };
            let method_space = match m.space_type.as_deref() {
                None => None,
                Some(s) => Some(KnnSpaceType::from_str_name(s).ok_or_else(|| {
                    mapper_err(
                        index_name,
                        format!(
                            "Unable to find space: {s} on field [{full_path}]. Valid values are: [l2, cosinesimil, innerproduct, hamming]"
                        ),
                    )
                })?),
            };
            let parameters = match m.parameters.as_ref() {
                None => KnnMethodParameters::default(),
                Some(p) => {
                    if p.m == Some(0) {
                        return Err(mapper_err(
                            index_name,
                            format!("method.parameters.m must be > 0 on field [{full_path}]"),
                        ));
                    }
                    if p.ef_construction == Some(0) {
                        return Err(mapper_err(
                            index_name,
                            format!(
                                "method.parameters.ef_construction must be > 0 on field [{full_path}]"
                            ),
                        ));
                    }
                    if p.ef_search == Some(0) {
                        return Err(mapper_err(
                            index_name,
                            format!(
                                "method.parameters.ef_search must be > 0 on field [{full_path}]"
                            ),
                        ));
                    }
                    if p.nlist == Some(0) {
                        return Err(mapper_err(
                            index_name,
                            format!("method.parameters.nlist must be > 0 on field [{full_path}]"),
                        ));
                    }
                    KnnMethodParameters {
                        m: p.m,
                        ef_construction: p.ef_construction,
                        ef_search: p.ef_search,
                        nlist: p.nlist,
                    }
                }
            };
            Some(KnnMethodSpec {
                name,
                engine,
                space_type: method_space,
                parameters,
            })
        }
    };

    let method_space = method.and_then(|m| m.space_type);
    // OpenSearch 3.10.1 SpaceTypeResolver conflict check.
    let space_type = match (top_space, method_space) {
        (Some(a), Some(b)) if a != b => {
            return Err(mapper_err(
                index_name,
                format!(
                    "Cannot specify conflicting space types: \"[{}]\" \"[{}]\" on field [{full_path}]",
                    a.as_str(),
                    b.as_str()
                ),
            ));
        }
        (Some(a), _) => a,
        (None, Some(b)) => b,
        (None, None) => KnnSpaceType::default_for_data_type(data_type),
    };

    let effective_engine = method.map_or(KnnEngine::Faiss, |m| m.engine);
    if let Err(err) = ScoreTransform::new(effective_engine, space_type, data_type) {
        return Err(mapper_err(
            index_name,
            format!("{err} on field [{full_path}]"),
        ));
    }

    Ok(KnnVectorConfig {
        dimension,
        data_type,
        space_type,
        mode,
        compression_level,
        method,
    })
}

fn validate_aliases(
    index_name: &str,
    staged: &BTreeMap<String, FieldMapping>,
    existing: &BTreeMap<String, FieldMapping>,
) -> QuorixResult<()> {
    fn lookup_path<'a>(
        staged: &'a BTreeMap<String, FieldMapping>,
        existing: &'a BTreeMap<String, FieldMapping>,
        dotted: &str,
    ) -> Option<&'a FieldMapping> {
        if let Some(flat) = staged.get(dotted).or_else(|| existing.get(dotted)) {
            return Some(flat);
        }
        let mut segs = dotted.split('.');
        let first = segs.next()?;
        let mut cur = staged.get(first).or_else(|| existing.get(first))?;
        let mut rest = dotted.get(first.len() + 1..).unwrap_or("");
        for seg in segs {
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

    let mut stack: Vec<(String, &FieldMapping)> =
        staged.iter().map(|(k, v)| (k.clone(), v)).collect();
    while let Some((full_path, field)) = stack.pop() {
        if field.field_type == FieldType::Alias {
            let Some(target) = field.alias_path.as_deref() else {
                return Err(mapper_err(
                    index_name,
                    format!("alias field [{full_path}] requires a non-empty [path]"),
                ));
            };
            let Some(target_field) = lookup_path(staged, existing, target) else {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "invalid alias field [{full_path}]: target field [{target}] does not exist"
                    ),
                ));
            };
            if target_field.field_type == FieldType::Alias {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "invalid alias field [{full_path}]: target field [{target}] cannot be another alias"
                    ),
                ));
            }
            if target_field.field_type == FieldType::Object {
                return Err(mapper_err(
                    index_name,
                    format!(
                        "invalid alias field [{full_path}]: target field [{target}] cannot be an object"
                    ),
                ));
            }
        }
        if field.field_type == FieldType::Completion
            && let Some(raw_contexts) = field
                .meta
                .as_ref()
                .and_then(|m| m.get(FIELD_META_COMPLETION_CONTEXTS))
            && let Ok(contexts) = serde_json::from_str::<Vec<serde_json::Value>>(raw_contexts)
        {
            for ctx in contexts {
                if ctx.get("type").and_then(serde_json::Value::as_str) == Some("geo")
                    && let Some(path) = ctx.get("path").and_then(serde_json::Value::as_str)
                    && let Some(target_field) = lookup_path(staged, existing, path)
                    && target_field.field_type != FieldType::GeoPoint
                {
                    let ctx_name = ctx
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    return Err(QuorixError::ParseException {
                        reason: format!(
                            "field [{path}] referenced in context [{ctx_name}] must be mapped to geo_point, found [{}]",
                            target_field.field_type
                        ),
                        caused_by: None,
                    });
                }
            }
        }
        for (sub_k, sub_v) in &field.sub_fields {
            stack.push((join_path(&full_path, sub_k), sub_v));
        }
    }
    Ok(())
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

/// A refused date format of a mapping update is an `illegal_argument_exception` without the
/// prefix of a create request.
fn put_mapping_date_format_error(err: QuorixError) -> QuorixError {
    const PREFIX: &str = "Failed to parse mapping [_doc]: ";
    match err {
        QuorixError::MapperParsing { reason, .. }
            if reason
                .starts_with("Failed to parse mapping [_doc]: Error parsing [format] on field") =>
        {
            QuorixError::IllegalArgument {
                reason: reason[PREFIX.len()..].to_owned(),
            }
        }
        other => other,
    }
}

/// Checks the date formats of the mapping of a template, which is not parsed when it is stored.
///
/// # Errors
/// The mapper error OpenSearch gives for the first refused format.
pub fn validate_template_mapping_dates(mapping: &serde_json::Value) -> QuorixResult<()> {
    fn walk(props: &serde_json::Value) -> QuorixResult<()> {
        let Some(props) = props.as_object() else {
            return Ok(());
        };
        for (name, def) in props {
            let leaf = name.rsplit('.').next().unwrap_or(name);
            if matches!(def["type"].as_str(), Some("date" | "date_nanos"))
                && let Some(format) = def["format"].as_str()
                && let Err(reason) = super::date_format_check::validate_date_format(format)
            {
                return Err(bad_date_format(
                    "",
                    &format!("Error parsing [format] on field [{leaf}]: "),
                    &reason,
                ));
            }
            walk(&def["properties"])?;
            walk(&def["fields"])?;
        }
        Ok(())
    }
    if let Some(formats) = mapping["dynamic_date_formats"].as_array() {
        for format in formats.iter().filter_map(serde_json::Value::as_str) {
            super::date_format_check::validate_date_format(format)
                .map_err(|reason| bad_date_format("", "", &reason))?;
        }
    }
    walk(&mapping["properties"])
}

/// A refused date format, with the chain of causes of OpenSearch.
fn bad_date_format(index_name: &str, context: &str, reason: &str) -> QuorixError {
    let illegal = "illegal_argument_exception";
    let mut chain = CausedBy::new(illegal, reason);
    if let Some(inner) = super::date_format_check::inner_cause(reason) {
        chain = chain.with_cause(CausedBy::new(illegal, inner));
    }
    if !context.is_empty() {
        chain = CausedBy::new(illegal, format!("{context}{reason}")).with_cause(chain);
    }
    QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {context}{reason}"),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(chain)),
    }
}

fn mapper_illegal_arg(index_name: &str, reason: impl Into<String>) -> QuorixError {
    let reason = reason.into();
    QuorixError::MapperParsing {
        reason: format!("Failed to parse mapping [_doc]: {reason}"),
        index: Some(index_name.to_owned()),
        caused_by: Some(Box::new(CausedBy::new(
            "illegal_argument_exception",
            reason,
        ))),
    }
}

fn knn_arg_err(index_name: &str, reason: impl Into<String>) -> QuorixError {
    mapper_illegal_arg(index_name, reason)
}

fn mapper_err(index_name: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        reason: reason.into(),
        index: Some(index_name.to_owned()),
        caused_by: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_deeply_nested_mapping_json() {
        let stack_test = std::thread::Builder::new()
            .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
            .spawn(|| {
                let depth = MAX_MAPPING_JSON_DEPTH + 10;
                let deep = format!(
                    r#"{{"mappings":{}{}{}}}"#,
                    r#"{"properties":{"a":"#.repeat(depth),
                    r#"{"type":"text"}"#,
                    "}}".repeat(depth)
                );
                let err = parse_create_index_mapping("idx", deep.as_bytes()).unwrap_err();
                assert_eq!(err.status_code(), 400);
                let err_update = parse_mapping_body("idx", deep.as_bytes()).unwrap_err();
                assert_eq!(err_update.status_code(), 400);
                let err_delta = parse_put_mapping_delta(
                    "idx",
                    IndexUuid::from_bytes([1; 16]),
                    &IndexMapping::new(),
                    deep.as_bytes(),
                )
                .unwrap_err();
                assert_eq!(err_delta.status_code(), 400);

                let ok_300 = format!(
                    r#"{{"mappings":{}{}{},"settings":{{"index.mapping.depth.limit":1000}}}}"#,
                    r#"{"properties":{"a":"#.repeat(300),
                    r#"{"type":"text"}"#,
                    "}}".repeat(300)
                );
                assert!(parse_create_index_mapping("idx", ok_300.as_bytes()).is_ok());
            })
            .expect("spawn");
        stack_test.join().expect("thread must not overflow");
    }

    #[test]
    fn an_unknown_mapping_parameter_is_named_by_its_field_and_type() {
        let keyword =
            br#"{"mappings":{"properties":{"o":{"properties":{"k":{"type":"keyword","foo":1}}}}}}"#;
        let err = parse_create_index_mapping("idx", keyword)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown parameter [foo] on mapper [k] of type [keyword]"),
            "{err}"
        );
        let flat = br#"{"mappings":{"properties":{"f":{"type":"flat_object","depth_limit":3}}}}"#;
        let err = parse_create_index_mapping("idx", flat)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(
                "Mapping definition for [f] has unsupported parameters:  [depth_limit : 3]"
            ),
            "{err}"
        );
    }

    #[test]
    fn parses_create_index_and_renders_canonical_mapping_json() {
        let body = br#"{
            "settings": {"number_of_shards": 2},
            "aliases": {"logs-read": {}},
            "mappings": {
                "dynamic": "strict",
                "date_detection": false,
                "numeric_detection": true,
                "properties": {
                    "title": {
                        "type": "text",
                        "analyzer": "english",
                        "fields": {
                            "keyword": {
                                "type": "keyword",
                                "ignore_above": 256
                            }
                        }
                    },
                    "user.name": {
                        "type": "keyword"
                    },
                    "meta": {
                        "type": "object",
                        "enabled": false
                    },
                    "count": {
                        "type": "long",
                        "coerce": false,
                        "ignore_malformed": true
                    }
                }
            }
        }"#;

        let mapping = parse_create_index_mapping("articles", body).expect("parse create index");
        assert_eq!(mapping.dynamic, DynamicMappingMode::Strict);
        assert!(!mapping.date_detection);
        assert!(mapping.numeric_detection);
        assert_eq!(
            mapping
                .get_field("title")
                .and_then(|f| f.analyzer.as_deref()),
            Some("english")
        );
        assert_eq!(
            mapping
                .get_field_path("title.keyword")
                .and_then(|f| f.ignore_above),
            Some(256)
        );
        assert_eq!(
            mapping.get_field_path("user.name").map(|f| f.field_type),
            Some(FieldType::Keyword)
        );
        assert_eq!(
            mapping.get_field("meta").and_then(|f| f.enabled),
            Some(false)
        );

        let rendered = render_mapping_json(&mapping).expect("render mapping");
        let reparsed = parse_mapping_body("articles", rendered.as_bytes()).expect("reparse");
        assert_eq!(reparsed, mapping);

        let full_resp = render_index_mapping_response("articles", &mapping).expect("render resp");
        assert!(full_resp.starts_with(r#"{"articles":{"mappings":"#));
    }

    #[test]
    fn term_vector_parameter_round_trips_and_is_validated() {
        for mode in [
            "yes",
            "with_positions",
            "with_offsets",
            "with_positions_offsets",
            "with_positions_payloads",
            "with_positions_offsets_payloads",
        ] {
            let body =
                format!(r#"{{"properties":{{"tv":{{"type":"text","term_vector":"{mode}"}}}}}}"#);
            let mapping = parse_mapping_body("idx", body.as_bytes()).expect("parse");
            assert_eq!(
                field_term_vector(mapping.get_field("tv").expect("tv")),
                Some(mode)
            );
            let rendered = render_mapping_json(&mapping).expect("render");
            assert!(
                rendered.contains(&format!(r#""term_vector":"{mode}""#)),
                "{rendered}"
            );
        }
        let default = parse_mapping_body(
            "idx",
            br#"{"properties":{"tv":{"type":"text","term_vector":"no"}}}"#,
        )
        .expect("parse");
        assert!(
            !render_mapping_json(&default)
                .expect("render")
                .contains("term_vector")
        );
        for bad in [
            r#"{"properties":{"tv":{"type":"text","term_vector":"sometimes"}}}"#,
            r#"{"properties":{"k":{"type":"keyword","term_vector":"yes"}}}"#,
        ] {
            assert!(parse_mapping_body("idx", bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn normalizer_filters_fold_and_case_map_values() {
        let folded =
            apply_normalizer_filters("lowercase,asciifolding", Cow::Borrowed("\u{c9}lan Foo"));
        assert_eq!(folded, "elan foo");
        assert_eq!(
            apply_normalizer_filters("uppercase", Cow::Borrowed("a\u{e9}")),
            "A\u{c9}"
        );
        assert_eq!(apply_normalizer_filters("trim", Cow::Borrowed("  x ")), "x");
        assert_eq!(apply_normalizer_filters("", Cow::Borrowed("Keep")), "Keep");
    }

    #[test]
    fn put_mapping_delta_allows_additive_updates_and_rejects_conflicts() {
        let existing = parse_mapping_body(
            "orders",
            br#"{
                "properties": {
                    "title": {"type": "text", "analyzer": "english", "store": true},
                    "amount": {"type": "long"},
                    "meta": {"properties": {"env": {"type": "keyword"}}}
                }
            }"#,
        )
        .expect("existing");
        let uuid = IndexUuid::from_bytes([0x42; 16]);

        let additive = parse_put_mapping_delta(
            "orders",
            uuid,
            &existing,
            br#"{
                "properties": {
                    "title": {
                        "type": "text",
                        "fields": {"raw": {"type": "keyword", "ignore_above": 128}}
                    },
                    "meta": {
                        "properties": {"region": {"type": "keyword"}}
                    },
                    "active": {"type": "boolean"}
                }
            }"#,
        )
        .expect("additive delta");
        assert_eq!(additive.groups.len(), 1);
        let title = additive.groups[0]
            .fields
            .iter()
            .find(|f| f.name == "title")
            .expect("title");
        assert_eq!(title.analyzer.as_deref(), Some("english"));
        assert!(title.stored);
        assert!(title.sub_fields.contains_key("raw"));

        let illegal_json = r#"{"properties":{"amount":{"type":"text"}}}"#;
        let err = parse_put_mapping_delta("orders", uuid, &existing, illegal_json.as_bytes())
            .expect_err(&format!("expected conflict failure for {illegal_json}"));
        assert!(
            matches!(err, QuorixError::IllegalArgument { .. }),
            "unexpected error for {illegal_json}: {err:?}"
        );

        for illegal_json in [
            r#"{"properties":{"title":{"type":"text","analyzer":"whitespace"}}}"#,
            r#"{"properties":{"amount":{"type":"long","doc_values":false}}}"#,
            r#"{"properties":{"amount":{"type":"long","index":false}}}"#,
            r#"{"properties":{"amount":{"type":"long","store":true}}}"#,
            r#"{"properties":{"a..b":{"type":"keyword"}}}"#,
        ] {
            let err = parse_put_mapping_delta("orders", uuid, &existing, illegal_json.as_bytes())
                .expect_err(&format!("expected failure for {illegal_json}"));
            assert!(
                matches!(err, QuorixError::IllegalArgument { .. }),
                "unexpected error for {illegal_json}: {err:?}"
            );
        }

        for bad_json in [
            r#"{"properties":{"meta":{"type":"object","enabled":false}}}"#,
            r#"{"properties":{"x":{"type":"bogus_type"}}}"#,
            r#"{"properties":{"x":{"type":"text","ignore_above":256}}}"#,
            r#"{"properties":{"x":{"type":"keyword","analyzer":"standard"}}}"#,
            r#"{"properties":{"x":{"type":"keyword","coerce":false}}}"#,
            r#"{"properties":{"x":{"type":"keyword","ignore_malformed":true}}}"#,
            r#"{"properties":{"x":{"type":"text","unknown_param":true}}}"#,
        ] {
            let err = parse_put_mapping_delta("orders", uuid, &existing, bad_json.as_bytes())
                .expect_err(&format!("expected failure for {bad_json}"));
            assert!(
                matches!(err, QuorixError::MapperParsing { index: Some(ref idx), .. } if idx == "orders"),
                "unexpected error for {bad_json}: {err:?}"
            );
        }
    }

    #[test]
    fn mapping_parameter_parity_rules() {
        for ok in [
            r#"{"properties":{"n":{"type":"integer","skip_list":true}}}"#,
            r#"{"properties":{"d":{"type":"date","locale":"de_DE","print_format":"yyyy"}}}"#,
            r#"{"properties":{"r":{"type":"integer_range","coerce":false,"ignore_malformed":true,"locale":"tr"}}}"#,
            r#"{"properties":{"k":{"type":"keyword","ignore_above":"7","copy_to":5}}}"#,
            r#"{"properties":{"t":{"type":"text","index":"true","doc_values":false}}}"#,
            r#"{"properties":{"g":{"type":"geo_point","null_value":{"lat":1,"lon":2}}}}"#,
            r#"{"properties":{"m":{"type":"scaled_float","scaling_factor":"10"}}}"#,
            r#"{"properties":{"w":{"type":"wildcard","ignore_above":5}}}"#,
            r#"{"_meta":{"a":[1,{"b":null}]}}"#,
        ] {
            parse_mapping_body("idx", ok.as_bytes()).unwrap_or_else(|e| panic!("{ok}: {e:?}"));
        }
        for bad in [
            r#"{"properties":{"n":{"type":"integer","null_value":"x"}}}"#,
            r#"{"properties":{"b":{"type":"byte","null_value":300}}}"#,
            r#"{"properties":{"u":{"type":"unsigned_long","null_value":-1}}}"#,
            r#"{"properties":{"f":{"type":"boolean","null_value":1}}}"#,
            r#"{"properties":{"t":{"type":"text","relations":{"a":"b"}}}}"#,
            r#"{"properties":{"c":{"type":"constant_keyword","value":"v","doc_values":false}}}"#,
            r#"{"properties":{"o":{"type":"object","locale":"tr"}}}"#,
            r#"{"properties":{"o":{"type":"object","skip_list":true}}}"#,
            r#"{"properties":{"_id":{"type":"keyword"}}}"#,
            r#"{"properties":{"_source":{"type":"keyword"}}}"#,
            r#"{"properties":{"g":{"type":"geo_point","null_value":{"lat":91,"lon":2}}}}"#,
            r#"{"properties":{"t":{"type":"text","analyzer":null}}}"#,
            r#"{"properties":{"t":{"type":"text","fields":{"b":{"type":"keyword","copy_to":"k"}}}}}"#,
            r#"{"properties":{"t":{"type":"text","fields":{"b":{"type":"nested"}}}}}"#,
            r#"{"properties":{"c":{"type":"token_count"}}}"#,
            r#"{"_source":{"foo":1}}"#,
        ] {
            assert!(
                parse_mapping_body("idx", bad.as_bytes()).is_err(),
                "expected failure for {bad}"
            );
        }
        let existing = parse_mapping_body(
            "idx",
            br#"{"properties":{"k":{"type":"keyword"},"d":{"type":"date"},"o":{"properties":{"x":{"type":"keyword"}}},"al":{"type":"alias","path":"k"}}}"#,
        )
        .expect("existing");
        let uuid = IndexUuid::from_bytes([1; 16]);
        assert!(
            parse_put_mapping_delta(
                "idx",
                uuid,
                &existing,
                br#"{"properties":{"al":{"type":"alias","path":"d"}}}"#,
            )
            .is_ok()
        );
        assert!(
            parse_put_mapping_delta(
                "idx",
                uuid,
                &existing,
                br#"{"properties":{"o":{"properties":{"y":{"type":"long"}}}}}"#,
            )
            .is_ok()
        );
        assert!(parse_put_mapping_delta("idx", uuid, &existing, br#"{"_meta":{"a":1}}"#).is_ok());
        for bad_update in [
            r#"{"properties":{"k":{"type":"keyword","null_value":"x"}}}"#,
            r#"{"properties":{"k":{"type":"keyword","normalizer":"lowercase"}}}"#,
            r#"{"properties":{"d":{"type":"date","format":"yyyy"}}}"#,
            r#"{"properties":{"o":{"dynamic":"strict"}}}"#,
            r#"{"_source":{"excludes":["a"]}}"#,
            r#"{"_routing":{"required":true}}"#,
        ] {
            assert!(
                parse_put_mapping_delta("idx", uuid, &existing, bad_update.as_bytes()).is_err(),
                "expected update failure for {bad_update}"
            );
        }
    }

    #[test]
    fn lenient_mapping_accepts_legacy_102_fields() {
        let legacy = br#"{
            "mappings": {
                "properties": {
                    "n": {"type": "integer", "null_value": "x"},
                    "b": {"type": "byte", "null_value": 300},
                    "k": {"type": "keyword", "normalizer": "nope"},
                    "m": {"type": "text", "fields": {"r": {"type": "keyword", "copy_to": "k"}}},
                    "_id": {"type": "keyword"}
                }
            }
        }"#;
        let mapping = parse_create_index_mapping_lenient("legacy", legacy).expect("lenient load");
        assert!(mapping.fields.contains_key("n"));
        assert!(mapping.fields.contains_key("b"));
        assert!(mapping.fields.contains_key("_id"));
        assert!(parse_create_index_mapping("legacy", legacy).is_err());
    }

    #[test]
    fn issue_114_mapping_and_error_parity() {
        // Range fields default to doc_values: true (omitted), version keeps explicit index: false,
        // flat knn_vector returns doc_values: true, and scriptless derived stays in mappings.
        for kind in ["date_range", "integer_range", "ip_range"] {
            let body = format!(
                r#"{{"mappings":{{"properties":{{"a":{{"type":"{kind}","store":true}}}}}}}}"#
            );
            let mapping = parse_create_index_mapping("idx", body.as_bytes()).expect(kind);
            let rendered =
                serde_json::to_value(build_rendered_mapping_body(&mapping, false, false))
                    .expect("json");
            assert!(
                rendered["properties"]["a"].get("doc_values").is_none(),
                "{kind}: {rendered}"
            );
        }
        let ver = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"version","index":false}}}}"#,
        )
        .expect("version");
        let ver_json =
            serde_json::to_value(build_rendered_mapping_body(&ver, false, false)).expect("json");
        assert_eq!(ver_json["properties"]["a"]["index"], false);

        let knn = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"knn_vector","dimension":3,"doc_values":false}}}}"#,
        )
        .expect("knn");
        let knn_json =
            serde_json::to_value(build_rendered_mapping_body(&knn, false, false)).expect("json");
        assert_eq!(knn_json["properties"]["a"]["doc_values"], true);

        let derived = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"derived":{"d":{"type":"keyword"}}}}"#,
        )
        .expect("derived");
        let derived_json =
            serde_json::to_value(build_rendered_mapping_body(&derived, false, false))
                .expect("json");
        assert_eq!(derived_json["derived"]["d"]["type"], "keyword");

        // Derived inside properties rejects unknown params and derived context.
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"derived","analyzer":"keyword"}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.formatted_reason(),
            "Failed to parse mapping [_doc]: unknown parameter [analyzer] on mapper [a] of type [derived]"
        );
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"derived","store":true}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.formatted_reason(),
            "Failed to parse mapping [_doc]: Type [derived] isn't supported in Derived field context."
        );
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("illegal_argument_exception")
        );

        // Semantic reports missing model_id even when unknown parameters are present.
        for body in [
            r#"{"mappings":{"properties":{"a":{"type":"semantic","analyzer":"keyword"}}}}"#,
            r#"{"mappings":{"properties":{"a":{"type":"semantic","foo":1}}}}"#,
        ] {
            let err = parse_create_index_mapping("idx", body.as_bytes()).unwrap_err();
            assert_eq!(err.error_type(), "illegal_argument_exception");
            assert_eq!(
                err.formatted_reason(),
                "model_id is required for the semantic field at a"
            );
        }

        // xy_point rejects non-coordinate null_value.
        assert!(
            parse_create_index_mapping(
                "idx",
                br#"{"mappings":{"properties":{"a":{"type":"xy_point","null_value":"x"}}}}"#,
            )
            .is_err()
        );

        // _source: false, nested non-object property, dotted conflict, _routing unknown param, and date locale cause.
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"_source":false,"properties":{"k":{"type":"keyword"}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.formatted_reason(),
            "Failed to parse mapping [_doc]: [_parent] must be an object containing [type]"
        );
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("illegal_argument_exception")
        );
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"_routing":{"foo":1},"properties":{"k":{"type":"keyword"}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "mapper_parsing_exception",
                "unknown parameter [foo] on mapper [_routing] of type [null]"
            ))
        );
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"object","properties":{"b":5}}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.formatted_reason(),
            "Expect the field config at the path a.b should be a map."
        );
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"keyword"},"a.b":{"type":"keyword"}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.formatted_reason(),
            "Failed to parse mapping [_doc]: mapper [a] cannot be changed from type [keyword] to [ObjectMapper]"
        );
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("illegal_argument_exception")
        );
        for range_type in ["integer_range", "ip_range"] {
            let body = format!(
                r#"{{"mappings":{{"properties":{{"a":{{"type":"{range_type}","locale":"tr"}}}}}}}}"#
            );
            let parsed = parse_create_index_mapping("idx", body.as_bytes()).expect("range");
            let rendered = serde_json::to_value(build_rendered_mapping_body(&parsed, false, false))
                .expect("json");
            assert!(
                rendered["properties"]["a"].get("locale").is_none(),
                "{range_type}: {rendered}"
            );
        }
        let date_range = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"date_range","locale":"tr"}}}}"#,
        )
        .expect("date_range");
        let dr_json = serde_json::to_value(build_rendered_mapping_body(&date_range, false, false))
            .expect("json");
        assert_eq!(dr_json["properties"]["a"]["locale"], "tr");

        let dyn_err = parse_put_mapping_delta(
            "idx",
            IndexUuid::from_bytes([1u8; 16]),
            &IndexMapping::new(),
            br#"{"dynamic":"nope"}"#,
        )
        .unwrap_err();
        assert_eq!(
            dyn_err
                .to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "illegal_argument_exception",
                "Failed to parse value [nope] as only [true] or [false] are allowed."
            ))
        );

        let mut base_num = IndexMapping::new();
        let mut int_field = FieldMapping::new("n", FieldType::Integer);
        int_field.coerce = Some(false);
        base_num.fields.insert("n".to_owned(), int_field);
        let delta_num = parse_put_mapping_delta(
            "idx",
            IndexUuid::from_bytes([1u8; 16]),
            &base_num,
            br#"{"properties":{"n":{"type":"integer","ignore_malformed":true}}}"#,
        )
        .expect("update integer");
        let updated_n = delta_num.groups[0]
            .fields
            .iter()
            .find(|f| f.name == "n")
            .expect("n");
        assert_eq!(updated_n.coerce, None);
        assert_eq!(updated_n.ignore_malformed, Some(true));

        let mut base_txt = IndexMapping::new();
        let mut txt_field = FieldMapping::new("t", FieldType::Text);
        txt_field.meta = Some(BTreeMap::from([(
            super::super::text_params::FIELD_META_PARAMS.to_owned(),
            r#"{"norms":false}"#.to_owned(),
        )]));
        base_txt.fields.insert("t".to_owned(), txt_field);
        let conflict = parse_put_mapping_delta(
            "idx",
            IndexUuid::from_bytes([1u8; 16]),
            &base_txt,
            br#"{"properties":{"t":{"type":"text","store":true}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            conflict.formatted_reason(),
            "Mapper for [t] conflicts with existing mapper:\n\tCannot update parameter [store] from [false] to [true]\n\tCannot update parameter [norms] from [false] to [true]"
        );

        let mut sa_txt = IndexMapping::new();
        let mut sa_field = FieldMapping::new("t", FieldType::Text);
        sa_field.meta = Some(BTreeMap::from([(
            FIELD_META_SEARCH_ANALYZER.to_owned(),
            "keyword".to_owned(),
        )]));
        sa_txt.fields.insert("t".to_owned(), sa_field);
        let sa_delta = parse_put_mapping_delta(
            "idx",
            IndexUuid::from_bytes([1u8; 16]),
            &sa_txt,
            br#"{"properties":{"t":{"type":"text","fields":{"r":{"type":"keyword"}}}}}"#,
        )
        .expect("update text");
        let updated_t = sa_delta.groups[0]
            .fields
            .iter()
            .find(|f| f.name == "t")
            .expect("t");
        assert_eq!(field_search_analyzer(updated_t), None);
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"date","locale":"xx_YY"}}}}"#,
        )
        .unwrap_err();
        let env = err.to_envelope().error;
        assert_eq!(
            env.caused_by
                .as_deref()
                .and_then(|c| c.caused_by.as_deref())
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "missing_resource_exception",
                "Couldn't find 3-letter language code for xx"
            ))
        );

        // _routing non-boolean required and knn_vector dimension 0 carry illegal_argument_exception.
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"_routing":{"required":"x"},"properties":{"k":{"type":"keyword"}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("illegal_argument_exception")
        );
        let err = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"a":{"type":"knn_vector","dimension":0}}}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.to_envelope()
                .error
                .caused_by
                .as_deref()
                .map(|c| c.error_type.as_str()),
            Some("illegal_argument_exception")
        );

        // Update parsing errors and mapper conflict text match OpenSearch.
        let uuid = quorix_common::IndexUuid::from_bytes([1; 16]);
        let existing = parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"t":{"type":"text"},"k":{"type":"keyword"},"c":{"type":"constant_keyword","value":"v"}}}}"#,
        )
        .expect("existing");
        assert_eq!(
            parse_put_mapping_delta("idx", uuid, &existing, br#"{"dynamic":"nope"}"#)
                .unwrap_err()
                .formatted_reason(),
            "Could not convert [dynamic.dynamic] to boolean"
        );
        assert_eq!(
            parse_put_mapping_delta("idx", uuid, &existing, br#"{"properties":5}"#)
                .unwrap_err()
                .formatted_reason(),
            "properties must be a map type"
        );
        assert_eq!(
            parse_put_mapping_delta(
                "idx",
                uuid,
                &existing,
                br#"{"properties":{"t":{"type":"text","analyzer":"keyword"}}}"#,
            )
            .unwrap_err()
            .formatted_reason(),
            "Mapper for [t] conflicts with existing mapper:\n\tCannot update parameter [analyzer] from [default] to [keyword]"
        );
        assert_eq!(
            parse_put_mapping_delta(
                "idx",
                uuid,
                &existing,
                br#"{"properties":{"k":{"type":"keyword","index":false}}}"#,
            )
            .unwrap_err()
            .formatted_reason(),
            "Mapper for [k] conflicts with existing mapper:\n\tCannot update parameter [index] from [true] to [false]"
        );
        assert_eq!(
            parse_put_mapping_delta(
                "idx",
                uuid,
                &existing,
                br#"{"properties":{"c":{"type":"constant_keyword","value":"w"}}}"#,
            )
            .unwrap_err()
            .formatted_reason(),
            "Mapper for [c] conflicts with existing mapper:\n\tCannot update parameter [value] from [v] to [w]"
        );
    }
}
