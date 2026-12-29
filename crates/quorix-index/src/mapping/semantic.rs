//! OpenSearch 3.10.1 `semantic` field type mapping parameters, validation, and readback helpers.
//!
//! Stores parameters under reserved `__quorix_semantic_*` keys inside `FieldMapping.meta` so the
//! shared `quorix-common` on-disk codec stays unchanged while keeping internal keys hidden from
//! rendered user `meta`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{FieldMapping, FieldType, IndexMapping, QuorixError, QuorixResult};
use serde_json::{Map, Value};

/// Reserved meta key storing the semantic field `model_id`.
pub const FIELD_META_SEMANTIC_MODEL_ID: &str = "__quorix_semantic_model_id";
/// Reserved meta key storing the optional semantic field `search_model_id`.
pub const FIELD_META_SEMANTIC_SEARCH_MODEL_ID: &str = "__quorix_semantic_search_model_id";
/// Reserved meta key storing `raw_field_type` (default `"text"`).
pub const FIELD_META_SEMANTIC_RAW_FIELD_TYPE: &str = "__quorix_semantic_raw_field_type";
/// Reserved meta key storing optional custom `semantic_info_field_name`.
pub const FIELD_META_SEMANTIC_INFO_FIELD_NAME: &str = "__quorix_semantic_info_field_name";
/// Reserved meta key storing serialized `chunking` JSON (`true`, `false`, or array).
pub const FIELD_META_SEMANTIC_CHUNKING: &str = "__quorix_semantic_chunking";
/// Reserved meta key storing optional `semantic_field_search_analyzer`.
pub const FIELD_META_SEMANTIC_SEARCH_ANALYZER: &str = "__quorix_semantic_search_analyzer";
/// Reserved meta key storing serialized `dense_embedding_config` JSON object.
pub const FIELD_META_SEMANTIC_DENSE_CONFIG: &str = "__quorix_semantic_dense_config";
/// Reserved meta key storing serialized `sparse_encoding_config` JSON object.
pub const FIELD_META_SEMANTIC_SPARSE_CONFIG: &str = "__quorix_semantic_sparse_config";
/// Reserved meta key storing explicit `skip_existing_embedding` (`"true"` / `"false"`).
pub const FIELD_META_SEMANTIC_SKIP_EXISTING: &str = "__quorix_semantic_skip_existing";
/// Reserved meta key storing serialized normalized `model_selection` JSON object.
pub const FIELD_META_SEMANTIC_MODEL_SELECTION: &str = "__quorix_semantic_model_selection";

/// Default character limit for `fixed_char_length` chunking (matching OpenSearch 3.10.1).
pub const DEFAULT_FIXED_CHAR_LIMIT: usize = 2048;
/// Default maximum number of chunks per field (matching OpenSearch 3.10.1 `Chunker.DEFAULT_MAX_CHUNK_LIMIT`).
pub const DEFAULT_MAX_CHUNK_LIMIT: i64 = 100;
/// Sentinel disabling `max_chunk_limit` (matching OpenSearch 3.10.1 `Chunker.DISABLED_MAX_CHUNK_LIMIT`).
pub const DISABLED_MAX_CHUNK_LIMIT: i64 = -1;

/// Supported `model_selection.language_option` values (OpenSearch 3.10.1).
pub const SUPPORTED_LANGUAGE_OPTIONS: [&str; 2] = ["ENGLISH", "MULTILINGUAL"];
/// Supported `model_selection.model_type` values (OpenSearch 3.10.1).
pub const SUPPORTED_MODEL_TYPES: [&str; 2] = ["SPARSE", "DENSE"];

/// Default suffix appended to a semantic field leaf name for its generated info object.
pub const DEFAULT_SEMANTIC_INFO_SUFFIX: &str = "_semantic_info";

/// Raw field types accepted by OpenSearch 3.10.1 `SemanticFieldMapper`.
pub const SUPPORTED_RAW_FIELD_TYPES: [&str; 6] = [
    "text",
    "keyword",
    "match_only_text",
    "wildcard",
    "token_count",
    "binary",
];

/// Sparse pruning strategies accepted by OpenSearch 3.10.1 `SparseEncodingConfig`.
pub const SUPPORTED_PRUNE_TYPES: [&str; 5] =
    ["none", "top_k", "alpha_mass", "max_ratio", "abs_value"];

/// Unparsed semantic parameters captured on `RawFieldDef`.
#[derive(Debug, Default)]
pub(crate) struct RawSemanticParams<'a> {
    pub model_id: Option<&'a Value>,
    pub search_model_id: Option<&'a Value>,
    pub raw_field_type: Option<&'a Value>,
    pub semantic_info_field_name: Option<&'a Value>,
    pub chunking: Option<&'a Value>,
    pub semantic_field_search_analyzer: Option<&'a Value>,
    pub dense_embedding_config: Option<&'a Value>,
    pub sparse_encoding_config: Option<&'a Value>,
    pub skip_existing_embedding: Option<&'a Value>,
    pub model_selection: Option<&'a Value>,
}

impl RawSemanticParams<'_> {
    /// Returns the first present semantic parameter name, if any.
    pub(crate) fn first_present(&self) -> Option<&'static str> {
        [
            (self.model_id.is_some(), "model_id"),
            (self.search_model_id.is_some(), "search_model_id"),
            (self.raw_field_type.is_some(), "raw_field_type"),
            (
                self.semantic_info_field_name.is_some(),
                "semantic_info_field_name",
            ),
            (self.chunking.is_some(), "chunking"),
            (
                self.semantic_field_search_analyzer.is_some(),
                "semantic_field_search_analyzer",
            ),
            (
                self.dense_embedding_config.is_some(),
                "dense_embedding_config",
            ),
            (
                self.sparse_encoding_config.is_some(),
                "sparse_encoding_config",
            ),
            (
                self.skip_existing_embedding.is_some(),
                "skip_existing_embedding",
            ),
            (self.model_selection.is_some(), "model_selection"),
        ]
        .into_iter()
        .find_map(|(present, name)| present.then_some(name))
    }
}

/// Validated semantic parameters ready to persist into `FieldMapping.meta`.
#[derive(Debug, Clone)]
pub(crate) struct ParsedSemanticParams {
    pub model_id: Option<String>,
    pub model_selection_json: Option<String>,
    pub search_model_id: Option<String>,
    pub raw_field_type: String,
    pub semantic_info_field_name: Option<String>,
    pub chunking_json: Option<String>,
    pub semantic_field_search_analyzer: Option<String>,
    pub dense_config_json: Option<String>,
    pub sparse_config_json: Option<String>,
    pub skip_existing_embedding: Option<bool>,
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn mapper_err(index_name: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        reason: reason.into(),
        index: Some(index_name.to_owned()),
        caused_by: None,
    }
}

fn meta_str<'a>(field: &'a FieldMapping, key: &str) -> Option<&'a str> {
    field
        .meta
        .as_ref()
        .and_then(|m| m.get(key))
        .map(String::as_str)
}

fn set_meta(field: &mut FieldMapping, key: &str, value: Option<String>) {
    match value {
        Some(v) => {
            field
                .meta
                .get_or_insert_with(BTreeMap::new)
                .insert(key.to_owned(), v);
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

/// Parses a supported `raw_field_type` string into its [`FieldType`].
#[must_use]
pub fn raw_field_type_from_str(name: &str) -> FieldType {
    match name {
        "keyword" => FieldType::Keyword,
        "match_only_text" => FieldType::MatchOnlyText,
        "wildcard" => FieldType::Wildcard,
        "token_count" => FieldType::TokenCount,
        "binary" => FieldType::Binary,
        _ => FieldType::Text,
    }
}

/// Effective raw [`FieldType`] backing a `semantic` field (defaults to `FieldType::Text`).
#[must_use]
pub fn semantic_raw_field_type(field: &FieldMapping) -> FieldType {
    if field.field_type != FieldType::Semantic {
        return field.field_type;
    }
    raw_field_type_from_str(meta_str(field, FIELD_META_SEMANTIC_RAW_FIELD_TYPE).unwrap_or("text"))
}

/// Returns the semantic field's `raw_field_type` string (defaults to `"text"`).
#[must_use]
pub fn semantic_raw_field_type_str(field: &FieldMapping) -> &str {
    meta_str(field, FIELD_META_SEMANTIC_RAW_FIELD_TYPE).unwrap_or("text")
}

/// Returns the semantic field's `model_id`, if present.
#[must_use]
pub fn semantic_model_id(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_MODEL_ID)
}

/// Returns the semantic field's optional `search_model_id`.
#[must_use]
pub fn semantic_search_model_id(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_SEARCH_MODEL_ID)
}

/// Returns the semantic field's optional custom `semantic_info_field_name`.
#[must_use]
pub fn semantic_info_field_name(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_INFO_FIELD_NAME)
}

/// Returns the semantic field's optional `semantic_field_search_analyzer`.
#[must_use]
pub fn semantic_search_analyzer(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_SEARCH_ANALYZER)
}

/// Returns the serialized `chunking` JSON string if explicitly set.
#[must_use]
pub fn semantic_chunking_json(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_CHUNKING)
}

/// Returns the serialized `dense_embedding_config` JSON string if set.
#[must_use]
pub fn semantic_dense_config_json(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_DENSE_CONFIG)
}

/// Returns the serialized `sparse_encoding_config` JSON string if set.
#[must_use]
pub fn semantic_sparse_config_json(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_SPARSE_CONFIG)
}

/// Returns the explicit `skip_existing_embedding` flag if set.
#[must_use]
pub fn semantic_skip_existing(field: &FieldMapping) -> Option<bool> {
    meta_str(field, FIELD_META_SEMANTIC_SKIP_EXISTING).map(|v| v == "true")
}

/// Returns the serialized normalized `model_selection` JSON object if set.
#[must_use]
pub fn semantic_model_selection_json(field: &FieldMapping) -> Option<&str> {
    meta_str(field, FIELD_META_SEMANTIC_MODEL_SELECTION)
}

/// Validates and normalizes a `model_selection` JSON value matching OpenSearch 3.10.1
/// `ModelSelection`. Returns `(language_option, model_type)` in uppercase.
pub fn parse_model_selection_value(val: &Value) -> Result<(String, String), String> {
    let Some(map) = val.as_object() else {
        return Err("[model_selection] must be a Map".to_owned());
    };
    for key in map.keys() {
        if key != "language_option" && key != "model_type" {
            return Err(format!(
                "Unsupported parameter [{key}] in [model_selection]"
            ));
        }
    }
    let normalize = |raw: Option<&Value>, field: &str, default: &str, supported: &[&str]| {
        let Some(v) = raw.filter(|v| !v.is_null()) else {
            return Ok(default.to_owned());
        };
        let disp = match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let upper = disp.to_ascii_uppercase();
        if !supported.contains(&upper.as_str()) {
            return Err(format!(
                "Unsupported [{field}] value [{disp}]. It should be one of [{}].",
                supported.join(", ")
            ));
        }
        Ok(upper)
    };
    let lang = normalize(
        map.get("language_option"),
        "language_option",
        "ENGLISH",
        &SUPPORTED_LANGUAGE_OPTIONS,
    )?;
    let model_type = normalize(
        map.get("model_type"),
        "model_type",
        "SPARSE",
        &SUPPORTED_MODEL_TYPES,
    )?;
    Ok((lang, model_type))
}

/// Returns `true` when chunking is enabled (`true` or non-empty/empty array config).
#[must_use]
pub fn semantic_chunking_enabled(field: &FieldMapping) -> bool {
    let Some(raw) = semantic_chunking_json(field) else {
        return false;
    };
    raw == "true" || raw.trim_start().starts_with('[')
}

/// Computes the full dotted path of the sibling `*_semantic_info` object for a semantic field.
#[must_use]
pub fn semantic_info_field_path(full_path: &str, field: &FieldMapping) -> String {
    let info_leaf = match semantic_info_field_name(field) {
        Some(custom) => custom.to_owned(),
        None => {
            let leaf = full_path.rsplit('.').next().unwrap_or(full_path);
            format!("{leaf}{DEFAULT_SEMANTIC_INFO_SUFFIX}")
        }
    };
    match full_path.rsplit_once('.') {
        Some((parent, _)) => format!("{parent}.{info_leaf}"),
        None => info_leaf,
    }
}

/// Returns `true` when `mapping` declares at least one `FieldType::Semantic` field at any depth.
#[must_use]
pub fn mapping_has_semantic_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields
            .values()
            .any(|f| f.field_type == FieldType::Semantic || walk(&f.sub_fields))
    }
    walk(&mapping.fields)
}

/// Returns `true` when `mapping` declares at least one `FieldType::Semantic` field with
/// `skip_existing_embedding: true` at any depth.
#[must_use]
pub fn mapping_has_semantic_skip_existing(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields.values().any(|f| {
            (f.field_type == FieldType::Semantic && semantic_skip_existing(f) == Some(true))
                || walk(&f.sub_fields)
        })
    }
    walk(&mapping.fields)
}

/// Collects `(field_path, info_field_path)` pairs for every `semantic` field in `mapping`.
#[must_use]
pub fn collect_semantic_info_paths(mapping: &IndexMapping) -> Vec<(String, String)> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut Vec<(String, String)>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::Semantic {
                out.push((path.clone(), semantic_info_field_path(&path, field)));
            }
            if !field.sub_fields.is_empty() {
                walk(&path, &field.sub_fields, out);
            }
        }
    }
    let mut out = Vec::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Validates semantic parameters on a `FieldType::Semantic` mapping node and returns normalized
/// values to persist. Enforces OpenSearch 3.10.1 error wording.
pub(crate) fn parse_semantic_params(
    index_name: &str,
    full_path: &str,
    leaf_name: &str,
    raw: &RawSemanticParams<'_>,
) -> QuorixResult<ParsedSemanticParams> {
    let model_selection_json = match raw.model_selection {
        None | Some(Value::Null) => None,
        Some(val) => {
            let (lang, model_type) =
                parse_model_selection_value(val).map_err(|msg| mapper_err(index_name, msg))?;
            Some(
                serde_json::json!({
                    "language_option": lang,
                    "model_type": model_type,
                })
                .to_string(),
            )
        }
    };

    let model_id = match raw.model_id {
        None | Some(Value::Null) => {
            if model_selection_json.is_some() {
                None
            } else {
                return Err(illegal(format!(
                    "model_id is required for the semantic field at {full_path}"
                )));
            }
        }
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(illegal(format!(
                "model_id should be a non-empty string for the semantic field at {full_path}"
            )));
        }
    };

    let raw_field_type = match raw.raw_field_type {
        None => "text".to_owned(),
        Some(Value::String(s)) if SUPPORTED_RAW_FIELD_TYPES.contains(&s.as_str()) => s.clone(),
        Some(Value::String(s)) => {
            return Err(mapper_err(
                index_name,
                format!(
                    "raw_field_type {s} is not supported. It should be one of [{}]",
                    SUPPORTED_RAW_FIELD_TYPES.join(", ")
                ),
            ));
        }
        Some(Value::Null) => {
            return Err(mapper_err(
                index_name,
                format!(
                    "raw_field_type null is not supported. It should be one of [{}]",
                    SUPPORTED_RAW_FIELD_TYPES.join(", ")
                ),
            ));
        }
        Some(other) => {
            return Err(mapper_err(
                index_name,
                format!(
                    "raw_field_type {other} is not supported. It should be one of [{}]",
                    SUPPORTED_RAW_FIELD_TYPES.join(", ")
                ),
            ));
        }
    };

    let semantic_info_field_name = match raw.semantic_info_field_name {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => {
            return Err(illegal(format!(
                "semantic_info_field_name cannot be an empty string for the semantic field at {full_path}"
            )));
        }
        Some(Value::String(s)) if s.contains('.') => {
            return Err(illegal(format!(
                "semantic_info_field_name should not contain '.' for the semantic field at {full_path}"
            )));
        }
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(illegal(format!(
                "semantic_info_field_name should be a non-empty string for the semantic field at {full_path}"
            )));
        }
    };

    let search_model_id = match raw.search_model_id {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => {
            return Err(illegal(format!(
                "search_model_id can not be empty string in semantic field {leaf_name}"
            )));
        }
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(mapper_err(
                index_name,
                format!("[search_model_id] on field [{full_path}] must be a string"),
            ));
        }
    };

    let semantic_field_search_analyzer = match raw.semantic_field_search_analyzer {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => {
            return Err(illegal(format!(
                "semantic_field_search_analyzer can not be empty string in semantic field {leaf_name}"
            )));
        }
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(mapper_err(
                index_name,
                format!("[semantic_field_search_analyzer] on field [{full_path}] must be a string"),
            ));
        }
    };

    if search_model_id.is_some() && semantic_field_search_analyzer.is_some() {
        return Err(illegal(format!(
            "search_model_id can not coexist with semantic_field_search_analyzer in semantic field {leaf_name}"
        )));
    }

    let chunking_json = match raw.chunking {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(if *b { "true" } else { "false" }.to_owned()),
        Some(Value::Array(items)) => {
            for item in items {
                validate_chunking_entry(index_name, item)?;
            }
            Some(serde_json::to_string(items).unwrap_or_else(|_| "[]".to_owned()))
        }
        Some(_) => {
            return Err(mapper_err(
                index_name,
                "[chunking] must be either a List of Maps or a Boolean",
            ));
        }
    };

    let dense_config_json = match raw.dense_embedding_config {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            validate_dense_embedding_config(index_name, map)?;
            Some(serde_json::to_string(map).unwrap_or_else(|_| "{}".to_owned()))
        }
        Some(_) => {
            return Err(mapper_err(
                index_name,
                "[dense_embedding_config] must be an object",
            ));
        }
    };

    let sparse_config_json = match raw.sparse_encoding_config {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            validate_sparse_encoding_config(index_name, map)?;
            Some(serde_json::to_string(map).unwrap_or_else(|_| "{}".to_owned()))
        }
        Some(_) => {
            return Err(mapper_err(
                index_name,
                "[sparse_encoding_config] must be a Map",
            ));
        }
    };

    let skip_existing_embedding = match raw.skip_existing_embedding {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(Value::String(s)) if s == "true" => Some(true),
        Some(Value::String(s)) if s == "false" => Some(false),
        Some(other) => {
            let disp = match other {
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            return Err(mapper_err(
                index_name,
                format!("Failed to parse value [{disp}] as only [true] or [false] are allowed."),
            ));
        }
    };

    Ok(ParsedSemanticParams {
        model_id,
        model_selection_json,
        search_model_id,
        raw_field_type,
        semantic_info_field_name,
        chunking_json,
        semantic_field_search_analyzer,
        dense_config_json,
        sparse_config_json,
        skip_existing_embedding,
    })
}

fn parse_chunker_i64(val: &Value, param: &str, index_name: &str) -> QuorixResult<i64> {
    match val {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.parse::<i64>().ok(),
        _ => None,
    }
    .ok_or_else(|| {
        mapper_err(
            index_name,
            format!("Parameter [{param}] must be of java.lang.Integer type"),
        )
    })
}

fn parse_chunker_f64(val: &Value, param: &str, index_name: &str) -> QuorixResult<f64> {
    match val {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }
    .filter(|f| f.is_finite())
    .ok_or_else(|| {
        mapper_err(
            index_name,
            format!("Parameter [{param}] must be of java.lang.Double type"),
        )
    })
}

fn validate_chunking_entry(index_name: &str, item: &Value) -> QuorixResult<()> {
    let Some(obj) = item.as_object() else {
        return Err(mapper_err(
            index_name,
            "[chunking] must be either a List of Maps or a Boolean",
        ));
    };
    for key in obj.keys() {
        if key != "algorithm" && key != "parameters" {
            return Err(mapper_err(
                index_name,
                format!("[chunking] does not support parameters [[{key}]]"),
            ));
        }
    }
    let alg = obj
        .get("algorithm")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            mapper_err(
                index_name,
                "[algorithm] is required to configure the chunking strategy.",
            )
        })?;
    if alg != "fixed_token_length" && alg != "fixed_char_length" && alg != "delimiter" {
        return Err(mapper_err(
            index_name,
            format!(
                "[{alg}] is not a valid chunking algorithm. A valid algorithm should be [fixed_token_length, fixed_char_length, delimiter]."
            ),
        ));
    }
    if let Some(params) = obj.get("parameters") {
        let Some(pobj) = params.as_object() else {
            return Err(mapper_err(
                index_name,
                "parameters in chunking should be a Map.",
            ));
        };
        if let Some(max_limit) = pobj.get("max_chunk_limit") {
            let n = parse_chunker_i64(max_limit, "max_chunk_limit", index_name)?;
            if n <= 0 && n != DISABLED_MAX_CHUNK_LIMIT {
                return Err(mapper_err(
                    index_name,
                    "Parameter [max_chunk_limit] must be positive or -1 to disable this parameter",
                ));
            }
        }
        match alg {
            "fixed_token_length" => {
                if let Some(limit) = pobj.get("token_limit") {
                    let n = parse_chunker_i64(limit, "token_limit", index_name)?;
                    if n <= 0 {
                        return Err(mapper_err(
                            index_name,
                            "Parameter [token_limit] must be positive.",
                        ));
                    }
                }
                if let Some(overlap) = pobj.get("overlap_rate") {
                    let f = parse_chunker_f64(overlap, "overlap_rate", index_name)?;
                    if !(0.0..=0.5).contains(&f) {
                        return Err(mapper_err(
                            index_name,
                            format!(
                                "Parameter [overlap_rate] must be between 0.0 and 0.5, but was {f}"
                            ),
                        ));
                    }
                }
            }
            "fixed_char_length" => {
                if let Some(limit) = pobj.get("char_limit") {
                    let n = parse_chunker_i64(limit, "char_limit", index_name)?;
                    if n <= 0 {
                        return Err(mapper_err(
                            index_name,
                            "Parameter [char_limit] must be positive.",
                        ));
                    }
                }
                if let Some(overlap) = pobj.get("overlap_rate") {
                    let f = parse_chunker_f64(overlap, "overlap_rate", index_name)?;
                    if !(0.0..=0.5).contains(&f) {
                        return Err(mapper_err(
                            index_name,
                            format!(
                                "Parameter [overlap_rate] must be between 0.0 and 0.5, but was {f}"
                            ),
                        ));
                    }
                }
            }
            "delimiter" => {
                if let Some(delim) = pobj.get("delimiter")
                    && !delim.is_string()
                {
                    return Err(mapper_err(
                        index_name,
                        "[delimiter] delimiter parameter must be a string",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_dense_embedding_config(index_name: &str, map: &Map<String, Value>) -> QuorixResult<()> {
    for forbidden in ["dimension", "data_type", "space_type"] {
        if map.get(forbidden).is_some_and(|v| !v.is_null()) {
            return Err(illegal(format!(
                "Cannot configure {forbidden} in dense_embedding_config in the semantic field."
            )));
        }
    }
    if let Some(method) = map.get("method")
        && !method.is_null()
    {
        let Some(mobj) = method.as_object() else {
            return Err(mapper_err(
                index_name,
                "Cannot build the semantic info config because method must be a Map when provided.",
            ));
        };
        if mobj.get("space_type").is_some_and(|v| !v.is_null()) {
            return Err(illegal(
                "Cannot configure space_type in dense_embedding_config in the semantic field.",
            ));
        }
    }
    Ok(())
}

fn validate_sparse_encoding_config(index_name: &str, map: &Map<String, Value>) -> QuorixResult<()> {
    let mut unknown: Vec<&str> = Vec::new();
    for key in map.keys() {
        if key != "prune_type" && key != "prune_ratio" {
            unknown.push(key.as_str());
        }
    }
    if !unknown.is_empty() {
        return Err(mapper_err(
            index_name,
            format!(
                "Unsupported parameters {} in sparse_encoding_config",
                unknown.join(",")
            ),
        ));
    }

    let prune_type = match map.get("prune_type") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => Some("none"),
        Some(Value::String(s)) if SUPPORTED_PRUNE_TYPES.contains(&s.as_str()) => Some(s.as_str()),
        Some(_) => {
            return Err(mapper_err(
                index_name,
                format!(
                    "Invalid [prune_type]. Valid values are [{}].",
                    SUPPORTED_PRUNE_TYPES.join(",")
                ),
            ));
        }
    };

    let prune_ratio: Option<f64> = match map.get("prune_ratio") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let f = n
                .as_f64()
                .ok_or_else(|| mapper_err(index_name, "[prune_ratio] must be a Float"))?;
            if !f.is_finite() {
                return Err(mapper_err(index_name, "[prune_ratio] must be a Float"));
            }
            Some(f)
        }
        Some(Value::String(s)) => {
            let f = s
                .parse::<f64>()
                .map_err(|_| mapper_err(index_name, "[prune_ratio] must be a Float"))?;
            if !f.is_finite() {
                return Err(mapper_err(index_name, "[prune_ratio] must be a Float"));
            }
            Some(f)
        }
        Some(_) => return Err(mapper_err(index_name, "[prune_ratio] must be a Float")),
    };

    if prune_type.is_none() && prune_ratio.is_none() {
        return Ok(());
    }
    if prune_ratio.is_some() && matches!(prune_type, None | Some("none")) {
        return Err(mapper_err(
            index_name,
            "prune_ratio should not be defined when prune_type is none or null",
        ));
    }
    if prune_ratio.is_none() && !matches!(prune_type, None | Some("none")) {
        return Err(mapper_err(
            index_name,
            "prune_ratio is required when prune_type is defined and not none",
        ));
    }
    if let (Some(pt), Some(r)) = (prune_type, prune_ratio) {
        let valid = match pt {
            "top_k" => r > 0.0 && r == r.floor(),
            "alpha_mass" | "max_ratio" => (0.0..1.0).contains(&r),
            "abs_value" => r >= 0.0,
            _ => true,
        };
        if !valid {
            let desc = match pt {
                "top_k" => "prune_ratio should be positive integer.",
                "alpha_mass" | "max_ratio" => "prune_ratio should be in the range [0, 1).",
                "abs_value" => "prune_ratio should be non-negative.",
                _ => "prune_ratio field is not supported when prune_type is none",
            };
            return Err(mapper_err(
                index_name,
                format!("Illegal prune_ratio {r:.6} for prune_type: {pt}. {desc}"),
            ));
        }
    }
    Ok(())
}

/// Applies validated semantic parameters to `field`, rejecting updates to immutable parameters
/// when `existing` is `Some`.
pub(crate) fn apply_semantic_params(
    field: &mut FieldMapping,
    existing: Option<&FieldMapping>,
    full_path: &str,
    parsed: ParsedSemanticParams,
) -> QuorixResult<()> {
    if let Some(ex) = existing {
        let old_raw = semantic_raw_field_type_str(ex);
        if old_raw != parsed.raw_field_type {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [raw_field_type] from [{old_raw}] to [{}]",
                parsed.raw_field_type
            )));
        }
        let old_info = semantic_info_field_name(ex);
        if let Some(new_info) = parsed.semantic_info_field_name.as_deref()
            && old_info != Some(new_info)
        {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [semantic_info_field_name] from [{}] to [{new_info}]",
                old_info.unwrap_or("null")
            )));
        }
        let old_chunking = semantic_chunking_json(ex);
        if let Some(new_chunking) = parsed.chunking_json.as_deref()
            && old_chunking != Some(new_chunking)
        {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [chunking] from [{}] to [{new_chunking}]",
                old_chunking.unwrap_or("false")
            )));
        }
        if semantic_chunking_enabled(ex) && parsed.chunking_json.is_none() {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [chunking] from [{}] to [null]",
                old_chunking.unwrap_or("true")
            )));
        }
        let old_dense = semantic_dense_config_json(ex);
        if let Some(new_dense) = parsed.dense_config_json.as_deref()
            && old_dense != Some(new_dense)
        {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [dense_embedding_config] from [{}] to [{new_dense}]",
                old_dense.unwrap_or("null")
            )));
        }
        let old_sparse = semantic_sparse_config_json(ex);
        if let Some(new_sparse) = parsed.sparse_config_json.as_deref()
            && old_sparse != Some(new_sparse)
        {
            return Err(illegal(format!(
                "Mapper for [{full_path}] conflicts with existing mapper:\n\tCannot update parameter [sparse_encoding_config] from [{}] to [{new_sparse}]",
                old_sparse.unwrap_or("null")
            )));
        }
    }

    if let Some(model_id) = parsed.model_id {
        let model_changed =
            existing.is_some_and(|old| semantic_model_id(old) != Some(model_id.as_str()));
        set_meta(field, FIELD_META_SEMANTIC_MODEL_ID, Some(model_id));
        // Clear a stale `model_selection` when an update switches `model_id` explicitly without
        // supplying a matching `model_selection`, so `GET _mapping` remains re-applicable.
        if model_changed && parsed.model_selection_json.is_none() {
            set_meta(field, FIELD_META_SEMANTIC_MODEL_SELECTION, None);
        }
    }
    if existing.is_none() || parsed.model_selection_json.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_MODEL_SELECTION,
            parsed.model_selection_json,
        );
    }
    set_meta(
        field,
        FIELD_META_SEMANTIC_RAW_FIELD_TYPE,
        Some(parsed.raw_field_type),
    );
    if existing.is_none() || parsed.semantic_info_field_name.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_INFO_FIELD_NAME,
            parsed.semantic_info_field_name,
        );
    }
    if existing.is_none() || parsed.chunking_json.is_some() {
        set_meta(field, FIELD_META_SEMANTIC_CHUNKING, parsed.chunking_json);
    }
    if existing.is_none() || parsed.dense_config_json.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_DENSE_CONFIG,
            parsed.dense_config_json,
        );
    }
    if existing.is_none() || parsed.sparse_config_json.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_SPARSE_CONFIG,
            parsed.sparse_config_json,
        );
    }
    // Mutable fields: `search_model_id` and `semantic_field_search_analyzer` are mutually exclusive;
    // updating one replaces the other if present in the new definition.
    if parsed.search_model_id.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_SEARCH_MODEL_ID,
            parsed.search_model_id,
        );
        set_meta(field, FIELD_META_SEMANTIC_SEARCH_ANALYZER, None);
    } else if parsed.semantic_field_search_analyzer.is_some() {
        set_meta(
            field,
            FIELD_META_SEMANTIC_SEARCH_ANALYZER,
            parsed.semantic_field_search_analyzer,
        );
        set_meta(field, FIELD_META_SEMANTIC_SEARCH_MODEL_ID, None);
    }
    if let Some(skip) = parsed.skip_existing_embedding {
        set_meta(
            field,
            FIELD_META_SEMANTIC_SKIP_EXISTING,
            Some(if skip { "true" } else { "false" }.to_owned()),
        );
    }
    Ok(())
}
