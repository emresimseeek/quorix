//! OpenSearch 3.10.1 `semantic` field runtime support:
//! - Mapping transformation (`SemanticMappingTransformer` + `SemanticInfoConfigBuilder`)
//! - Automatic ingestion (`SemanticFieldProcessor`) reusing `ingest::processors` helpers
//! - `neural` query rewriting onto `knn` / `neural_sparse` (wrapped in `nested` when chunked)
//! - Field-level security coupling (hiding `*_semantic_info` whenever its source field is hidden)

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};

use quorix_common::{
    BreakerKind, COMPAT_SEMANTIC_OPTIONS_ATTR, CircuitBreakerRegistry, ClusterState, FieldMapping,
    FieldType, IndexMapping, MemoryReservation, QuorixError, QuorixResult, SecurityContext,
    node_supports_semantic_options,
};
use quorix_index::mapping::{
    DEFAULT_FIXED_CHAR_LIMIT, DEFAULT_MAX_CHUNK_LIMIT, DEFAULT_SEMANTIC_INFO_SUFFIX,
    DISABLED_MAX_CHUNK_LIMIT, SUPPORTED_RAW_FIELD_TYPES,
};
use quorix_index::{
    parse_model_selection_value, semantic_chunking_enabled, semantic_chunking_json,
    semantic_info_field_path, semantic_model_id, semantic_search_analyzer,
    semantic_search_model_id, semantic_skip_existing, semantic_sparse_config_json,
};
use quorix_query::{
    EmbeddingProvider, KnnQuery, NestedQuery, NestedScoreMode, NeuralQuery, NeuralSparseQuery,
    Query,
};
use quorix_search::{NeuralEmbeddingAdapter, NeuralInferenceProvider};
use serde_json::{Map, Value, json};

use crate::engine::ClusterSettings;
use crate::ingest::processors::{
    chunk_fixed_tokens, float_vec_to_ingest, prune_sparse_map, sparse_map_to_ingest,
};
use crate::ingest::{IngestDoc, IngestValue};
use crate::ml_handler::MlHttpState;

const MODEL_SELECTION_SETTING_PREFIX: &str = "plugins.neural_search.model_selection.model_id.";

const DEFAULT_PRUNE_RATIO: f64 = 0.1;
const DEFAULT_TOKEN_LIMIT: usize = 384;
/// Default document batch size for automatic semantic field ingestion, matching OpenSearch
/// `neural-search` 3.10 (`SemanticFieldProcessorFactory.DEFAULT_BATCH_SIZE` and
/// `index.neural_search.semantic_ingest_batch_size`).
const SEMANTIC_INGEST_BATCH_SIZE: usize = 10;
/// Maximum fallback provider calls allowed per batch invocation to isolate failing documents
/// without retrying every chunk one by one when a provider fails.
const MAX_SEMANTIC_FALLBACK_CALLS: usize = SEMANTIC_INGEST_BATCH_SIZE;
const SUPPORTED_MODEL_ALGORITHMS: &[&str] = &[
    "TEXT_EMBEDDING",
    "REMOTE",
    "SPARSE_ENCODING",
    "SPARSE_TOKENIZE",
];
const SUPPORTED_REMOTE_MODEL_TYPES: &[&str] =
    &["TEXT_EMBEDDING", "SPARSE_ENCODING", "SPARSE_TOKENIZE"];

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn missing_model_err(model_id: &str) -> QuorixError {
    QuorixError::Typed {
        status: 500,
        error_type: "runtime_exception".to_owned(),
        reason: format!(
            "Failed to fetch model [{model_id}]: Failed to find model with the provided model id: {model_id}"
        ),
        caused_by: None,
    }
}

#[derive(Debug, Clone)]
struct ResolvedModel {
    id: String,
    name: String,
    model_type: String,
    is_dense: bool,
    embedding_dimension: Option<u32>,
    space_type: Option<String>,
}

fn resolve_model(model_id: &str, ml_state: &MlHttpState) -> QuorixResult<ResolvedModel> {
    let record = ml_state
        .get_model(model_id)
        .ok_or_else(|| missing_model_err(model_id))?;
    let name = record
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let algo = record
        .get("algorithm")
        .and_then(Value::as_str)
        .unwrap_or("");
    let model_config = record.get("model_config").and_then(Value::as_object);
    let instruction = "After updating the model, you must update the semantic field in the index mapping with the new model ID. If the model ID remains the same, you still need to send an update mapping request that includes the semantic field to ensure the latest model configuration is applied.";

    let (model_type, is_dense) = match algo {
        "TEXT_EMBEDDING" => ("TEXT_EMBEDDING".to_owned(), true),
        "SPARSE_ENCODING" => ("SPARSE_ENCODING".to_owned(), false),
        "SPARSE_TOKENIZE" => ("SPARSE_TOKENIZE".to_owned(), false),
        "REMOTE" => {
            let Some(cfg) = model_config else {
                return Err(illegal(format!(
                    "Model config is required for the remote model {model_id} used for semantic fields. {instruction}"
                )));
            };
            let remote_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
            match remote_type {
                "TEXT_EMBEDDING" => ("REMOTE_TEXT_EMBEDDING".to_owned(), true),
                "SPARSE_ENCODING" => ("REMOTE_SPARSE_ENCODING".to_owned(), false),
                "SPARSE_TOKENIZE" => ("REMOTE_SPARSE_TOKENIZE".to_owned(), false),
                other => {
                    return Err(illegal(format!(
                        "Semantic field cannot support the remote model type {other} with the model id {model_id}. It should be one of [{}]. {instruction}",
                        SUPPORTED_REMOTE_MODEL_TYPES.join(",")
                    )));
                }
            }
        }
        other => {
            return Err(illegal(format!(
                "Semantic field cannot support the function name {other} with the model id {model_id}. It should be one of [{}]. {instruction}",
                SUPPORTED_MODEL_ALGORITHMS.join(",")
            )));
        }
    };

    let (embedding_dimension, space_type) = if is_dense {
        let dim = model_config
            .and_then(|c| c.get("embedding_dimension"))
            .and_then(Value::as_u64)
            .and_then(|d| u32::try_from(d).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| {
                illegal(format!(
                    "Model {model_id} is a text embedding model, but the embedding dimension is not defined in the model config."
                ))
            })?;
        let space = model_config
            .and_then(|c| c.get("additional_config"))
            .and_then(Value::as_object)
            .and_then(|ac| ac.get("space_type"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                illegal(format!(
                    "space_type is not defined or not a string in the additional_config of the model {model_id}."
                ))
            })?;
        (Some(dim), Some(space.to_owned()))
    } else {
        (None, None)
    };

    Ok(ResolvedModel {
        id: model_id.to_owned(),
        name,
        model_type,
        is_dense,
        embedding_dimension,
        space_type,
    })
}

pub(crate) use crate::engine::{index_has_semantic_fields, resolve_semantic_target_index};

// ---------------------------------------------------------------------------------------------
// Mapping Transformer (`SemanticMappingTransformer` + `SemanticInfoConfigBuilder`)
// ---------------------------------------------------------------------------------------------

struct ModelSelectionSpec {
    language_option: String,
    model_type: String,
    is_dense: bool,
}

impl ModelSelectionSpec {
    fn profile_key(&self) -> String {
        format!(
            "{}.{}",
            self.model_type.to_ascii_lowercase(),
            self.language_option.to_ascii_lowercase()
        )
    }

    fn normalized_json(&self) -> Value {
        json!({
            "language_option": self.language_option,
            "model_type": self.model_type,
        })
    }
}

struct PendingSemanticField {
    full_path: String,
    info_field_name: Option<String>,
    model_id: String,
    model_selection: Option<ModelSelectionSpec>,
    chunking_enabled: bool,
    search_analyzer_set: bool,
    dense_config: Option<Map<String, Value>>,
    sparse_config_defined: bool,
}

/// Transforms a create-index (`is_create_index = true`) or put-mapping (`is_create_index = false`)
/// JSON body by adding generated `*_semantic_info` sibling fields for every `semantic` field and
/// resolving any `model_selection` objects against `cluster_settings`.
///
/// Returns `Ok(None)` when the body contains no `semantic` fields (zero DOM allocation).
pub(crate) fn transform_semantic_mapping(
    index_name: &str,
    body: &[u8],
    ml_state: &MlHttpState,
    cluster_settings: &ClusterSettings,
    cluster_state: Option<&ClusterState>,
    is_create_index: bool,
) -> QuorixResult<Option<Vec<u8>>> {
    if !body.windows(8).any(|w| w == b"semantic") && !body.windows(2).any(|w| w == b"\\u") {
        return Ok(None);
    }
    let Ok(mut root) = serde_json::from_slice::<Value>(body) else {
        return Ok(None);
    };
    let props_opt = if is_create_index {
        root.get_mut("mappings")
            .and_then(Value::as_object_mut)
            .and_then(|m| {
                if m.get("_doc").is_some_and(Value::is_object) {
                    m.get_mut("_doc")
                        .and_then(Value::as_object_mut)
                        .and_then(|doc| doc.get_mut("properties"))
                } else {
                    m.get_mut("properties")
                }
            })
            .and_then(Value::as_object_mut)
    } else {
        root.as_object_mut()
            .and_then(|m| m.get_mut("properties"))
            .and_then(Value::as_object_mut)
    };
    let Some(properties) = props_opt else {
        return Ok(None);
    };

    let mut collected = Vec::new();
    collect_semantic_from_json(
        index_name,
        properties,
        "",
        0,
        cluster_settings,
        cluster_state,
        &mut collected,
    )?;
    if collected.is_empty() {
        return Ok(None);
    }

    struct SemanticAddition {
        full_path: String,
        info_field_name: Option<String>,
        info_cfg: Value,
        resolved_model_id: String,
        ms_json: Option<Value>,
    }

    let mut model_cache: HashMap<String, ResolvedModel> = HashMap::new();
    let mut additions: Vec<SemanticAddition> = Vec::with_capacity(collected.len());
    for pending in collected {
        let model = match model_cache.get(&pending.model_id) {
            Some(m) => m.clone(),
            None => {
                let m = resolve_model(&pending.model_id, ml_state).map_err(|err| {
                    // Surface missing model error clearly; wrap validation failures with field path.
                    if matches!(err, QuorixError::Typed { status: 500, .. }) {
                        err
                    } else {
                        illegal(format!(
                            "Failed to transform the mapping for the semantic field at {} due to {}",
                            pending.full_path,
                            err.formatted_reason()
                        ))
                    }
                })?;
                model_cache.insert(pending.model_id.clone(), m.clone());
                m
            }
        };
        if let Some(ref ms) = pending.model_selection
            && model.is_dense != ms.is_dense
        {
            let actual = if model.is_dense { "DENSE" } else { "SPARSE" };
            return Err(illegal(format!(
                "Failed to transform the mapping for the semantic field at {} due to The model [{}] is a {actual} model, which does not match the requested model_type [{}].",
                pending.full_path, model.id, ms.model_type
            )));
        }
        let info_cfg = build_semantic_info_json(&model, &pending).map_err(|err| {
            illegal(format!(
                "Failed to transform the mapping for the semantic field at {} due to {}",
                pending.full_path,
                err.formatted_reason()
            ))
        })?;
        let ms_json = pending
            .model_selection
            .as_ref()
            .map(ModelSelectionSpec::normalized_json);
        additions.push(SemanticAddition {
            full_path: pending.full_path,
            info_field_name: pending.info_field_name,
            info_cfg,
            resolved_model_id: pending.model_id,
            ms_json,
        });
    }

    for add in additions {
        set_semantic_info_field(
            properties,
            &add.full_path,
            add.info_field_name.as_deref(),
            add.info_cfg,
            Some(&add.resolved_model_id),
            add.ms_json,
        );
    }

    let out = serde_json::to_vec(&root).map_err(|e| QuorixError::Internal {
        reason: format!("failed to serialize transformed semantic mapping: {e}"),
        caused_by: None,
    })?;
    Ok(Some(out))
}

fn check_cluster_supports_semantic_option(
    cluster_state: Option<&ClusterState>,
    option: &str,
) -> QuorixResult<()> {
    let Some(state) = cluster_state else {
        return Ok(());
    };
    if let Some(old_node) = state
        .nodes
        .values()
        .filter(|n| n.present)
        .find(|n| !node_supports_semantic_options(n))
    {
        return Err(QuorixError::IllegalState {
            reason: format!(
                "Cannot use semantic field option [{option}] while node [{}] does not advertise support for semantic field options ({COMPAT_SEMANTIC_OPTIONS_ATTR}=true)",
                old_node.id
            ),
        });
    }
    Ok(())
}

fn collect_semantic_from_json(
    index_name: &str,
    properties: &Map<String, Value>,
    prefix: &str,
    depth: usize,
    cluster_settings: &ClusterSettings,
    cluster_state: Option<&ClusterState>,
    out: &mut Vec<PendingSemanticField>,
) -> QuorixResult<()> {
    if depth > 1000 {
        return Err(illegal(
            "Cannot transform the mapping for semantic fields because its depth exceeds the maximum allowed depth 1000.",
        ));
    }
    for (name, val) in properties {
        let Some(obj) = val.as_object() else {
            continue;
        };
        let full_path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if obj.get("type").and_then(Value::as_str) == Some("semantic") {
            if obj.get("model_selection").is_some_and(|v| !v.is_null()) {
                check_cluster_supports_semantic_option(cluster_state, "model_selection")?;
            }
            if obj
                .get("skip_existing_embedding")
                .is_some_and(|v| v == &Value::Bool(true) || v.as_str() == Some("true"))
            {
                check_cluster_supports_semantic_option(
                    cluster_state,
                    "skip_existing_embedding: true",
                )?;
            }
            if let Some(items) = obj.get("chunking").and_then(Value::as_array) {
                if items.iter().any(|it| {
                    it.get("algorithm").and_then(Value::as_str) == Some("fixed_char_length")
                }) {
                    check_cluster_supports_semantic_option(cluster_state, "fixed_char_length")?;
                }
                if items.iter().any(|it| {
                    it.get("parameters")
                        .and_then(|p| p.get("max_chunk_limit"))
                        .is_some_and(|v| !v.is_null())
                }) {
                    check_cluster_supports_semantic_option(cluster_state, "max_chunk_limit")?;
                }
            }
            let (model_id, model_selection) = match obj
                .get("model_selection")
                .filter(|v| !v.is_null())
            {
                Some(ms_val) => {
                    let (language_option, model_type) = parse_model_selection_value(ms_val)
                        .map_err(|msg| QuorixError::MapperParsing {
                            reason: msg,
                            index: Some(index_name.to_owned()),
                            caused_by: None,
                        })?;
                    let spec = ModelSelectionSpec {
                        is_dense: model_type == "DENSE",
                        language_option,
                        model_type,
                    };
                    let setting_key =
                        format!("{MODEL_SELECTION_SETTING_PREFIX}{}", spec.profile_key());
                    let resolved = crate::cluster_settings::stored_text(cluster_settings, &setting_key)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            illegal(format!(
                                "No model_id is configured for the model_selection [language_option={}, model_type={}]. Deploy a {} model and set the cluster setting [{setting_key}] to its model_id, then retry.",
                                spec.language_option, spec.model_type, spec.model_type
                            ))
                        })?;
                    if let Some(supplied) = obj.get("model_id").filter(|v| !v.is_null()) {
                        let Some(supplied_str) = supplied.as_str() else {
                            return Err(illegal(format!(
                                "The model_id for the semantic field at {full_path} must be a string."
                            )));
                        };
                        if supplied_str != resolved {
                            return Err(illegal(format!(
                                "The provided model_id [{supplied_str}] for the semantic field at {full_path} does not match the model_id [{resolved}] resolved from model_selection [language_option={}, model_type={}]. Provide the matching model_id or omit it.",
                                spec.language_option, spec.model_type
                            )));
                        }
                    }
                    (resolved, Some(spec))
                }
                None => {
                    let mid = match obj.get("model_id") {
                        None | Some(Value::Null) => {
                            return Err(illegal(format!(
                                "model_id is required for the semantic field at {full_path}"
                            )));
                        }
                        Some(Value::String(s)) if !s.is_empty() => s.clone(),
                        Some(_) => {
                            return Err(illegal(format!(
                                "model_id should be a non-empty string for the semantic field at {full_path}"
                            )));
                        }
                    };
                    (mid, None)
                }
            };
            let info_field_name = match obj.get("semantic_info_field_name") {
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
            if let Some(raw_ft) = obj.get("raw_field_type") {
                let ok = raw_ft
                    .as_str()
                    .is_some_and(|s| SUPPORTED_RAW_FIELD_TYPES.contains(&s));
                if !ok {
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: raw_field_type {} is not supported. It should be one of [{}]",
                            raw_ft
                                .as_str()
                                .map_or_else(|| raw_ft.to_string(), str::to_owned),
                            SUPPORTED_RAW_FIELD_TYPES.join(", ")
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: None,
                    });
                }
            }
            let chunking_enabled = match obj.get("chunking") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(Value::Array(_)) => true,
                Some(_) => {
                    return Err(illegal(format!(
                        "chunking should either be a boolean or a list of maps for the semantic field at {full_path}"
                    )));
                }
            };
            let search_analyzer_set = obj
                .get("semantic_field_search_analyzer")
                .is_some_and(|v| !v.is_null());
            let search_model_set = obj.get("search_model_id").is_some_and(|v| !v.is_null());
            if search_analyzer_set && search_model_set {
                let leaf = full_path.rsplit('.').next().unwrap_or(&full_path);
                return Err(illegal(format!(
                    "search_model_id can not coexist with semantic_field_search_analyzer in semantic field {leaf}"
                )));
            }
            let dense_config = match obj.get("dense_embedding_config") {
                None | Some(Value::Null) => None,
                Some(Value::Object(map)) => Some(map.clone()),
                Some(_) => {
                    return Err(illegal(format!(
                        "dense_embedding_config should be a Map<String, Object> for the semantic field at {full_path}"
                    )));
                }
            };
            let sparse_config_defined = obj.contains_key("sparse_encoding_config")
                && !obj
                    .get("sparse_encoding_config")
                    .is_some_and(Value::is_null);

            out.push(PendingSemanticField {
                full_path: full_path.clone(),
                info_field_name,
                model_id,
                model_selection,
                chunking_enabled,
                search_analyzer_set,
                dense_config,
                sparse_config_defined,
            });
        }
        if let Some(sub_props) = obj.get("properties").and_then(Value::as_object) {
            collect_semantic_from_json(
                index_name,
                sub_props,
                &full_path,
                depth + 1,
                cluster_settings,
                cluster_state,
                out,
            )?;
        }
    }
    Ok(())
}

fn build_semantic_info_json(
    model: &ResolvedModel,
    pending: &PendingSemanticField,
) -> QuorixResult<Value> {
    let embedding_cfg = if model.is_dense {
        if pending.search_analyzer_set {
            return Err(illegal(
                "Cannot build the semantic info config because the dense(text embedding) model cannot support semantic_field_search_analyzer",
            ));
        }
        if pending.sparse_config_defined {
            return Err(illegal(
                "Cannot build the semantic info config because the dense(text embedding) model cannot support sparse_encoding_config.",
            ));
        }
        let mut cfg = Map::new();
        cfg.insert("type".to_owned(), json!("knn_vector"));
        cfg.insert(
            "dimension".to_owned(),
            json!(model.embedding_dimension.unwrap_or(0)),
        );
        let mut method_cfg = Map::new();
        if let Some(ref dense) = pending.dense_config {
            for forbidden in ["dimension", "data_type", "space_type"] {
                if dense.get(forbidden).is_some_and(|v| !v.is_null()) {
                    return Err(illegal(format!(
                        "Cannot configure {forbidden} in dense_embedding_config in the semantic field."
                    )));
                }
            }
            for (k, v) in dense {
                if k == "method" {
                    continue;
                }
                cfg.insert(k.clone(), v.clone());
            }
            if let Some(mval) = dense.get("method")
                && !mval.is_null()
            {
                let Some(mobj) = mval.as_object() else {
                    return Err(illegal(
                        "Cannot build the semantic info config because method must be a Map when provided.",
                    ));
                };
                if mobj.get("space_type").is_some_and(|v| !v.is_null()) {
                    return Err(illegal(
                        "Cannot configure space_type in dense_embedding_config in the semantic field.",
                    ));
                }
                for (k, v) in mobj {
                    method_cfg.insert(k.clone(), v.clone());
                }
            }
        }
        method_cfg
            .entry("name".to_owned())
            .or_insert_with(|| json!("hnsw"));
        method_cfg.insert(
            "space_type".to_owned(),
            json!(model.space_type.as_deref().unwrap_or("l2")),
        );
        cfg.insert("method".to_owned(), Value::Object(method_cfg));
        Value::Object(cfg)
    } else {
        if pending.dense_config.is_some() {
            return Err(illegal(
                "Cannot build the semantic info config because dense_embedding_config is not supported by the sparse model.",
            ));
        }
        json!({ "type": "rank_features" })
    };

    let model_cfg = json!({
        "properties": {
            "id": { "type": "text", "index": false },
            "name": { "type": "text", "index": false },
            "type": { "type": "text", "index": false }
        }
    });

    if pending.chunking_enabled {
        Ok(json!({
            "properties": {
                "chunks": {
                    "type": "nested",
                    "properties": {
                        "text": { "type": "text" },
                        "embedding": embedding_cfg
                    }
                },
                "model": model_cfg
            }
        }))
    } else {
        Ok(json!({
            "properties": {
                "embedding": embedding_cfg,
                "model": model_cfg
            }
        }))
    }
}

fn set_semantic_info_field(
    root_props: &mut Map<String, Value>,
    full_path: &str,
    custom_info_name: Option<&str>,
    info_cfg: Value,
    resolved_model_id: Option<&str>,
    normalized_model_selection: Option<Value>,
) {
    let parts: Vec<&str> = full_path.split('.').collect();
    let leaf = parts[parts.len() - 1];
    let info_name = custom_info_name.map_or_else(
        || format!("{leaf}{DEFAULT_SEMANTIC_INFO_SUFFIX}"),
        str::to_owned,
    );

    let mut current = root_props;
    for &inter in &parts[..parts.len() - 1] {
        let next_map = current;
        if let Some(existing) = next_map.get(inter) {
            if !existing.is_object() {
                return;
            }
            if existing
                .as_object()
                .and_then(|o| o.get("properties"))
                .is_some_and(|p| !p.is_object())
            {
                return;
            }
        }
        let prefix = format!("{inter}.");
        let matching_keys: Vec<String> = next_map
            .keys()
            .filter(|k| k.starts_with(&prefix) && k.len() > prefix.len())
            .cloned()
            .collect();
        let mut moved = Vec::with_capacity(matching_keys.len());
        for key in matching_keys {
            if let Some(val) = next_map.remove(&key) {
                moved.push((key[prefix.len()..].to_owned(), val));
            }
        }
        let next = next_map
            .entry(inter.to_owned())
            .or_insert_with(|| json!({ "properties": {} }));
        let props = next
            .as_object_mut()
            .expect("checked object")
            .entry("properties".to_owned())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("properties must be an object");
        for (sub_key, val) in moved {
            props.insert(sub_key, val);
        }
        current = props;
    }
    if let Some(field_obj) = current.get_mut(leaf).and_then(Value::as_object_mut) {
        if let Some(mid) = resolved_model_id {
            field_obj.insert("model_id".to_owned(), Value::String(mid.to_owned()));
        }
        if let Some(ms) = normalized_model_selection {
            field_obj.insert("model_selection".to_owned(), ms);
        }
    }
    current.insert(info_name, info_cfg);
}

// ---------------------------------------------------------------------------------------------
// Automatic Semantic Field Ingestion (`SemanticFieldProcessor`)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum ChunkerSpec {
    FixedTokenLength {
        token_limit: usize,
        overlap_rate: f64,
        max_chunk_limit: i64,
    },
    FixedCharLength {
        char_limit: usize,
        overlap_rate: f64,
        max_chunk_limit: i64,
    },
    Delimiter {
        delimiter: String,
        max_chunk_limit: i64,
    },
}

impl ChunkerSpec {
    fn max_chunk_limit(&self) -> i64 {
        match self {
            Self::FixedTokenLength {
                max_chunk_limit, ..
            }
            | Self::FixedCharLength {
                max_chunk_limit, ..
            }
            | Self::Delimiter {
                max_chunk_limit, ..
            } => *max_chunk_limit,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedEmbedding {
    Dense(usize),
    Sparse,
    Any,
}

#[derive(Debug, Clone)]
struct SemanticFieldSpec {
    mapping_path: String,
    info_full_path: String,
    info_leaf: String,
    model_id: String,
    chunking_enabled: bool,
    skip_existing_embedding: bool,
    expected_embedding: ExpectedEmbedding,
    chunkers: Vec<ChunkerSpec>,
    prune_type: String,
    prune_ratio: Option<f64>,
}

fn expected_embedding_from_mapping(
    info_field: Option<&FieldMapping>,
    chunking_enabled: bool,
) -> ExpectedEmbedding {
    let Some(emb_field) = info_field.and_then(|info| {
        if chunking_enabled {
            info.sub_fields
                .get("chunks")
                .and_then(|c| c.sub_fields.get("embedding"))
        } else {
            info.sub_fields.get("embedding")
        }
    }) else {
        return ExpectedEmbedding::Any;
    };
    match emb_field.field_type {
        FieldType::KnnVector => emb_field.knn.as_ref().map_or(ExpectedEmbedding::Any, |k| {
            ExpectedEmbedding::Dense(k.dimension as usize)
        }),
        FieldType::SparseVector => ExpectedEmbedding::Sparse,
        _ => ExpectedEmbedding::Any,
    }
}

fn collect_semantic_specs(
    prefix: &str,
    fields: &BTreeMap<String, FieldMapping>,
    out: &mut Vec<SemanticFieldSpec>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if field.field_type == FieldType::Semantic {
            let Some(model_id) = semantic_model_id(field) else {
                continue;
            };
            let info_full = semantic_info_field_path(&path, field);
            let info_leaf = info_full
                .rsplit('.')
                .next()
                .unwrap_or(&info_full)
                .to_owned();
            let chunking_enabled = semantic_chunking_enabled(field);
            let skip_existing_embedding = semantic_skip_existing(field).unwrap_or(false);
            let expected_embedding =
                expected_embedding_from_mapping(fields.get(&info_leaf), chunking_enabled);
            let chunkers = parse_chunkers(semantic_chunking_json(field), chunking_enabled);
            let (prune_type, prune_ratio) = parse_sparse_prune(semantic_sparse_config_json(field));
            out.push(SemanticFieldSpec {
                mapping_path: path,
                info_full_path: info_full,
                info_leaf,
                model_id: model_id.to_owned(),
                chunking_enabled,
                skip_existing_embedding,
                expected_embedding,
                chunkers,
                prune_type,
                prune_ratio,
            });
            continue;
        }
        if !field.sub_fields.is_empty() {
            collect_semantic_specs(&path, &field.sub_fields, out);
        }
    }
}

fn parse_chunkers(raw: Option<&str>, enabled: bool) -> Vec<ChunkerSpec> {
    if !enabled {
        return Vec::new();
    }
    let Some(json_str) = raw else {
        return Vec::new();
    };
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(json_str) else {
        return vec![ChunkerSpec::FixedTokenLength {
            token_limit: DEFAULT_TOKEN_LIMIT,
            overlap_rate: 0.0,
            max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
        }];
    };
    let mut chunkers = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let alg = obj
            .get("algorithm")
            .and_then(Value::as_str)
            .unwrap_or("fixed_token_length");
        let params = obj.get("parameters").and_then(Value::as_object);
        let explicit_max_chunk_limit = params
            .and_then(|p| p.get("max_chunk_limit"))
            .and_then(|v| v.as_i64().or_else(|| v.as_str()?.parse::<i64>().ok()));
        match alg {
            "delimiter" => {
                let delim = params
                    .and_then(|p| p.get("delimiter"))
                    .and_then(Value::as_str)
                    .unwrap_or("\n\n")
                    .to_owned();
                chunkers.push(ChunkerSpec::Delimiter {
                    delimiter: delim,
                    // Omitted `max_chunk_limit` stays unlimited to preserve 1.2.1 index behavior.
                    max_chunk_limit: explicit_max_chunk_limit.unwrap_or(DISABLED_MAX_CHUNK_LIMIT),
                });
            }
            "fixed_char_length" => {
                let limit = params
                    .and_then(|p| p.get("char_limit"))
                    .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse::<u64>().ok()))
                    .map_or(DEFAULT_FIXED_CHAR_LIMIT, |n| (n as usize).max(1));
                let overlap = params
                    .and_then(|p| p.get("overlap_rate"))
                    .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse::<f64>().ok()))
                    .unwrap_or(0.0)
                    .clamp(0.0, 0.5);
                chunkers.push(ChunkerSpec::FixedCharLength {
                    char_limit: limit,
                    overlap_rate: overlap,
                    max_chunk_limit: explicit_max_chunk_limit.unwrap_or(DEFAULT_MAX_CHUNK_LIMIT),
                });
            }
            _ => {
                let limit = params
                    .and_then(|p| p.get("token_limit"))
                    .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse::<u64>().ok()))
                    .map_or(DEFAULT_TOKEN_LIMIT, |n| (n as usize).max(1));
                let overlap = params
                    .and_then(|p| p.get("overlap_rate"))
                    .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse::<f64>().ok()))
                    .unwrap_or(0.0)
                    .clamp(0.0, 0.5);
                chunkers.push(ChunkerSpec::FixedTokenLength {
                    token_limit: limit,
                    overlap_rate: overlap,
                    // Omitted `max_chunk_limit` stays unlimited to preserve 1.2.1 index behavior.
                    max_chunk_limit: explicit_max_chunk_limit.unwrap_or(DISABLED_MAX_CHUNK_LIMIT),
                });
            }
        }
    }
    if chunkers.is_empty() {
        chunkers.push(ChunkerSpec::FixedTokenLength {
            token_limit: DEFAULT_TOKEN_LIMIT,
            overlap_rate: 0.0,
            max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
        });
    }
    chunkers
}

fn parse_sparse_prune(raw: Option<&str>) -> (String, Option<f64>) {
    let Some(json_str) = raw else {
        return ("max_ratio".to_owned(), Some(DEFAULT_PRUNE_RATIO));
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(json_str) else {
        return ("max_ratio".to_owned(), Some(DEFAULT_PRUNE_RATIO));
    };
    let prune_type = map
        .get("prune_type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("max_ratio");
    if prune_type == "none" {
        return ("none".to_owned(), None);
    }
    let ratio = map
        .get("prune_ratio")
        .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse::<f64>().ok()))
        .unwrap_or(DEFAULT_PRUNE_RATIO);
    (prune_type.to_owned(), Some(ratio))
}

fn hits_max_chunk_limit(
    chunk_result_size: usize,
    runtime_max_chunk_limit: i64,
    chunk_string_count: usize,
) -> bool {
    runtime_max_chunk_limit != DISABLED_MAX_CHUNK_LIMIT
        && (chunk_result_size as i64).saturating_add(chunk_string_count as i64)
            >= runtime_max_chunk_limit
}

/// Minimum estimated allocation size (bytes) below which semantic chunking skips atomic
/// request circuit-breaker accounting.
const SEMANTIC_BREAKER_THRESHOLD_BYTES: u64 = 64 * 1024;
/// Estimated heap cost per chunk across `String`, `IngestValue::Object`, `ModelBatch`, and JSON.
const ESTIMATED_BYTES_PER_CHUNK: u64 = 256;

fn advance_utf16(text: &str, start_b: usize, units: usize) -> usize {
    let mut used = 0usize;
    let mut pos = start_b;
    for ch in text[start_b..].chars() {
        pos += ch.len_utf8();
        used += ch.len_utf16();
        if used >= units {
            return pos;
        }
    }
    text.len()
}

/// Tracks cumulative estimated chunking memory across a whole field value and all chunker
/// stages, reserving increments from `BreakerKind::Request` once total exceeds the threshold.
struct ChunkBudget<'a> {
    breakers: Option<&'a CircuitBreakerRegistry>,
    reservations: &'a mut Vec<MemoryReservation>,
    accounted_bytes: u64,
    reserved_bytes: u64,
}

impl<'a> ChunkBudget<'a> {
    fn new(
        breakers: Option<&'a CircuitBreakerRegistry>,
        reservations: &'a mut Vec<MemoryReservation>,
    ) -> Self {
        Self {
            breakers,
            reservations,
            accounted_bytes: 0,
            reserved_bytes: 0,
        }
    }

    fn charge(&mut self, bytes: u64) -> QuorixResult<()> {
        self.accounted_bytes = self.accounted_bytes.saturating_add(bytes);
        let need = self.accounted_bytes.saturating_sub(self.reserved_bytes);
        if self.accounted_bytes > SEMANTIC_BREAKER_THRESHOLD_BYTES
            && need >= SEMANTIC_BREAKER_THRESHOLD_BYTES
            && let Some(br) = self.breakers
        {
            self.reservations
                .push(br.reserve(BreakerKind::Request, need)?);
            self.reserved_bytes = self.reserved_bytes.saturating_add(need);
        }
        Ok(())
    }
}

fn chunk_fixed_chars(
    text: &str,
    char_limit: usize,
    overlap_rate: f64,
    runtime_max_chunk_limit: i64,
    chunk_string_count: usize,
    budget: &mut ChunkBudget<'_>,
) -> QuorixResult<Vec<String>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let limit = char_limit.max(1);
    let overlap = ((limit as f64) * overlap_rate).floor() as usize;
    let step = limit.saturating_sub(overlap).max(1);

    // UTF-8 byte length is an exact upper bound on UTF-16 code units (4B -> 2 units, 1-3B -> 1).
    let raw_est = text.len().div_ceil(step) as u64;
    let est_chunks = if runtime_max_chunk_limit != DISABLED_MAX_CHUNK_LIMIT {
        let cap = (runtime_max_chunk_limit - chunk_string_count as i64).max(1) as u64;
        raw_est.min(cap)
    } else {
        raw_est
    };
    let est_bytes = est_chunks
        .saturating_mul(ESTIMATED_BYTES_PER_CHUNK.saturating_add(limit.min(text.len()) as u64));
    budget.charge(est_bytes)?;

    let total_bytes = text.len();
    let mut out = Vec::new();
    let mut start_b = 0usize;
    while start_b < total_bytes {
        if hits_max_chunk_limit(out.len(), runtime_max_chunk_limit, chunk_string_count) {
            let rest_bytes = (total_bytes - start_b) as u64;
            let extra = rest_bytes.saturating_sub(limit.min(total_bytes) as u64);
            budget.charge(extra)?;
            out.push(text[start_b..].to_owned());
            break;
        }
        let end_b = advance_utf16(text, start_b, limit);
        if end_b >= total_bytes {
            out.push(text[start_b..].to_owned());
            break;
        }
        out.push(text[start_b..end_b].to_owned());
        // Always advance strictly past `start_b` so a character outside the BMP is never repeated.
        start_b = if overlap == 0 {
            end_b
        } else {
            advance_utf16(text, start_b, step)
        };
    }
    Ok(out)
}

fn apply_chunkers(
    text: &str,
    chunkers: &[ChunkerSpec],
    budget: &mut ChunkBudget<'_>,
) -> QuorixResult<Vec<String>> {
    let Some((first, rest)) = chunkers.split_first() else {
        return Ok(vec![text.to_owned()]);
    };
    let mut current = if text.is_empty() {
        Vec::new()
    } else {
        run_one_chunker(text, first, first.max_chunk_limit(), 1, budget)?
    };
    for chunker in rest {
        let mut next = Vec::new();
        let mut runtime_max = chunker.max_chunk_limit();
        let mut remaining = current.len();
        for s in &current {
            if s.is_empty() {
                remaining = remaining.saturating_sub(1);
                continue;
            }
            let produced = run_one_chunker(s, chunker, runtime_max, remaining, budget)?;
            remaining = remaining.saturating_sub(1);
            if runtime_max != DISABLED_MAX_CHUNK_LIMIT {
                runtime_max -= produced.len() as i64;
            }
            next.extend(produced);
        }
        current = next;
    }
    Ok(current)
}

fn chunk_fixed_tokens_limited(
    text: &str,
    token_limit: usize,
    overlap_rate: f64,
    runtime_max_chunk_limit: i64,
    chunk_string_count: usize,
    budget: &mut ChunkBudget<'_>,
) -> QuorixResult<Vec<String>> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let limit = token_limit.max(1);
    if tokens.len() <= limit {
        return Ok(vec![tokens.join(" ")]);
    }
    let overlap = ((limit as f64) * overlap_rate).floor() as usize;
    let step = limit.saturating_sub(overlap).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < tokens.len() {
        if hits_max_chunk_limit(chunks.len(), runtime_max_chunk_limit, chunk_string_count) {
            let rest_bytes: u64 = tokens[start..]
                .iter()
                .map(|t| (t.len() as u64).saturating_add(1))
                .sum();
            budget.charge(rest_bytes)?;
            chunks.push(tokens[start..].join(" "));
            break;
        }
        let end = (start + limit).min(tokens.len());
        let mut chunk = tokens[start..end].join(" ");
        if end < tokens.len() {
            chunk.push(' ');
        }
        chunks.push(chunk);
        if end == tokens.len() {
            break;
        }
        start += step;
    }
    Ok(chunks)
}

fn run_one_chunker(
    text: &str,
    chunker: &ChunkerSpec,
    runtime_max_chunk_limit: i64,
    chunk_string_count: usize,
    budget: &mut ChunkBudget<'_>,
) -> QuorixResult<Vec<String>> {
    match chunker {
        ChunkerSpec::FixedTokenLength {
            token_limit,
            overlap_rate,
            ..
        } => {
            // Count tokens in O(1) memory before allocating `Vec<&str>` or chunk strings.
            let token_count = text.split_whitespace().count();
            if token_count == 0 {
                return Ok(Vec::new());
            }
            let limit = (*token_limit).max(1);
            let overlap = ((limit as f64) * overlap_rate).floor() as usize;
            let step = limit.saturating_sub(overlap).max(1);
            let raw_chunks = if token_count <= limit {
                1u64
            } else {
                token_count.saturating_sub(limit).div_ceil(step) as u64 + 1
            };
            let est_chunks = if runtime_max_chunk_limit != DISABLED_MAX_CHUNK_LIMIT {
                let cap = (runtime_max_chunk_limit - chunk_string_count as i64).max(1) as u64;
                raw_chunks.min(cap)
            } else {
                raw_chunks
            };
            let token_vec_bytes =
                (token_count as u64).saturating_mul(std::mem::size_of::<&str>() as u64);
            let avg_chunk_bytes = (text.len() as u64).div_ceil(raw_chunks.max(1));
            budget.charge(
                token_vec_bytes.saturating_add(
                    est_chunks
                        .saturating_mul(ESTIMATED_BYTES_PER_CHUNK.saturating_add(avg_chunk_bytes)),
                ),
            )?;
            if runtime_max_chunk_limit == DISABLED_MAX_CHUNK_LIMIT {
                Ok(chunk_fixed_tokens(text, *token_limit, *overlap_rate))
            } else {
                chunk_fixed_tokens_limited(
                    text,
                    *token_limit,
                    *overlap_rate,
                    runtime_max_chunk_limit,
                    chunk_string_count,
                    budget,
                )
            }
        }
        ChunkerSpec::FixedCharLength {
            char_limit,
            overlap_rate,
            ..
        } => chunk_fixed_chars(
            text,
            *char_limit,
            *overlap_rate,
            runtime_max_chunk_limit,
            chunk_string_count,
            budget,
        ),
        ChunkerSpec::Delimiter { delimiter, .. } => {
            if delimiter.is_empty() {
                budget.charge(ESTIMATED_BYTES_PER_CHUNK.saturating_add(text.len() as u64))?;
                return Ok(vec![text.to_owned()]);
            }
            let mut out = Vec::new();
            let mut start = 0usize;
            while let Some(rel) = text[start..].find(delimiter.as_str()) {
                if hits_max_chunk_limit(out.len(), runtime_max_chunk_limit, chunk_string_count) {
                    break;
                }
                let end = start + rel + delimiter.len();
                budget.charge(ESTIMATED_BYTES_PER_CHUNK.saturating_add((end - start) as u64))?;
                out.push(text[start..end].to_owned());
                start = end;
            }
            if start < text.len() {
                budget.charge(
                    ESTIMATED_BYTES_PER_CHUNK.saturating_add((text.len() - start) as u64),
                )?;
                out.push(text[start..].to_owned());
            }
            Ok(out)
        }
    }
}

#[derive(Debug, Clone)]
enum PathSeg {
    Key(String),
    Index(usize),
}

struct SemanticWorkItem {
    doc_idx: usize,
    spec_idx: usize,
    info_path: Vec<PathSeg>,
    model_idx: usize,
    /// Indices into `model_batches[model_idx].texts`.
    chunk_ids: Vec<usize>,
}

enum InfoCleanup {
    Remove(Vec<PathSeg>),
    SetNull(Vec<PathSeg>),
    TruncateArray {
        path: Vec<PathSeg>,
        len: usize,
    },
    SetValue {
        path: Vec<PathSeg>,
        value: IngestValue,
    },
}

struct ModelBatch<'a> {
    model_id: &'a str,
    is_dense: bool,
    texts: Vec<String>,
    /// Number of work item chunk references pointing to each text slot.
    ref_counts: Vec<usize>,
    /// First `doc_idx` referencing each text slot.
    owner_doc: Vec<usize>,
    /// Whether more than one document references each text slot.
    shared: Vec<bool>,
}

fn value_kind_name(val: &IngestValue) -> &'static str {
    match val {
        IngestValue::Null => "null",
        IngestValue::Bool(_) => "Boolean",
        IngestValue::Int(_) => "Integer",
        IngestValue::Float(_) => "Double",
        IngestValue::Str(_) => "String",
        IngestValue::Array(_) => "List",
        IngestValue::Object(_) => "Map",
    }
}

fn embedding_value_matches(val: &IngestValue, expected: ExpectedEmbedding) -> bool {
    match expected {
        ExpectedEmbedding::Dense(dim) => matches!(
            val,
            IngestValue::Array(a)
                if a.len() == dim
                    && a.iter()
                        .all(|e| matches!(e, IngestValue::Float(_) | IngestValue::Int(_)))
        ),
        ExpectedEmbedding::Sparse => matches!(val, IngestValue::Object(_)),
        ExpectedEmbedding::Any => matches!(val, IngestValue::Array(_) | IngestValue::Object(_)),
    }
}

fn info_matches_spec(info: &IngestValue, spec: &SemanticFieldSpec) -> bool {
    let IngestValue::Object(map) = info else {
        return false;
    };
    let Some(IngestValue::Object(model_map)) = map.get("model") else {
        return false;
    };
    if model_map.get("id").and_then(IngestValue::as_str) != Some(spec.model_id.as_str()) {
        return false;
    }
    if spec.chunking_enabled {
        let Some(IngestValue::Array(chunks)) = map.get("chunks") else {
            return false;
        };
        !map.contains_key("embedding")
            && chunks.iter().all(|c| {
                matches!(
                    c,
                    IngestValue::Object(cm)
                        if cm
                            .get("embedding")
                            .is_some_and(|e| embedding_value_matches(e, spec.expected_embedding))
                )
            })
    } else {
        !map.contains_key("chunks")
            && map
                .get("embedding")
                .is_some_and(|e| embedding_value_matches(e, spec.expected_embedding))
    }
}

fn existing_chunks_match(info: &IngestValue, expected_chunks: &[String]) -> bool {
    let IngestValue::Object(map) = info else {
        return false;
    };
    let Some(IngestValue::Array(existing_chunks)) = map.get("chunks") else {
        return false;
    };
    if existing_chunks.len() != expected_chunks.len() {
        return false;
    }
    existing_chunks.iter().zip(expected_chunks).all(|(c, exp)| {
        matches!(
            c,
            IngestValue::Object(cm)
                if cm.get("text").and_then(IngestValue::as_str) == Some(exp.as_str())
        )
    })
}

/// Checks whether an existing document's `*_semantic_info` can be reused for `spec` and `chunks`
/// (matching OpenSearch 3.10.1 `SemanticFieldProcessor.applyReusableEmbeddingsAndFilterUnprocessedFields`).
fn can_reuse_existing_info(
    spec: &SemanticFieldSpec,
    existing_val: Option<&IngestValue>,
    incoming_val: &IngestValue,
    existing_info: Option<&IngestValue>,
    computed_chunks: Option<&[String]>,
) -> bool {
    if existing_val != Some(incoming_val) {
        return false;
    }
    let Some(info) = existing_info else {
        return false;
    };
    if !info_matches_spec(info, spec) {
        return false;
    }
    if spec.chunking_enabled {
        let Some(chunks) = computed_chunks else {
            return false;
        };
        if !existing_chunks_match(info, chunks) {
            return false;
        }
    }
    true
}

struct DocWorkCtx<'a, 'b> {
    doc_idx: usize,
    spec_idx: usize,
    spec: &'a SemanticFieldSpec,
    parts: &'a [&'a str],
    pending: &'a mut Vec<PendingWorkItem>,
    cleanups: &'a mut Vec<InfoCleanup>,
    skip_empty: bool,
    has_doc_id: bool,
    can_reuse_for_caller: bool,
    chunk_budget: &'a mut ChunkBudget<'b>,
}

struct PendingWorkItem {
    doc_idx: usize,
    spec_idx: usize,
    info_path: Vec<PathSeg>,
    chunks: PendingChunks,
}

enum PendingChunks {
    Single(String),
    Many(Vec<String>),
}

impl PendingChunks {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::Single(s) => std::slice::from_ref(s),
            Self::Many(v) => v.as_slice(),
        }
    }
}

fn path_with_leaf(current_path: &[PathSeg], leaf: &str) -> Vec<PathSeg> {
    let mut path = Vec::with_capacity(current_path.len() + 1);
    path.extend_from_slice(current_path);
    path.push(PathSeg::Key(leaf.to_owned()));
    path
}

fn collect_doc_work_obj(
    map: &BTreeMap<String, IngestValue>,
    prev_map: Option<&BTreeMap<String, IngestValue>>,
    depth: usize,
    current_path: &mut Vec<PathSeg>,
    ctx: &mut DocWorkCtx<'_, '_>,
) -> QuorixResult<()> {
    let key = ctx.parts[depth];
    let val_opt = map.get(key);
    let prev_val_opt = prev_map.and_then(|pm| pm.get(key));

    if depth + 1 == ctx.parts.len() {
        let info_val_opt = map.get(&ctx.spec.info_leaf);
        let prev_info_val_opt = prev_map.and_then(|pm| pm.get(&ctx.spec.info_leaf));
        match val_opt {
            None | Some(IngestValue::Null) => {
                // OpenSearch 3.10.1 keeps existing `*_semantic_info` when the source field is set
                // to `null` or removed during an update.
                Ok(())
            }
            Some(IngestValue::Str(text)) => {
                if text.trim().is_empty() && ctx.skip_empty {
                    return Ok(());
                }
                let info_path = path_with_leaf(current_path, &ctx.spec.info_leaf);
                let val_ref = val_opt.expect("matched Some(Str)");
                if ctx.spec.chunking_enabled {
                    let chunks = apply_chunkers(text, &ctx.spec.chunkers, ctx.chunk_budget)?;
                    if chunks.is_empty() {
                        return Err(illegal("empty docs"));
                    }
                    if ctx.spec.skip_existing_embedding
                        && ctx.has_doc_id
                        && ctx.can_reuse_for_caller
                        && can_reuse_existing_info(
                            ctx.spec,
                            prev_val_opt,
                            val_ref,
                            prev_info_val_opt,
                            Some(&chunks),
                        )
                    {
                        if let Some(ex_info) = prev_info_val_opt
                            && info_val_opt != Some(ex_info)
                        {
                            ctx.cleanups.push(InfoCleanup::SetValue {
                                path: info_path,
                                value: ex_info.clone(),
                            });
                        }
                        return Ok(());
                    }
                    ctx.pending.push(PendingWorkItem {
                        doc_idx: ctx.doc_idx,
                        spec_idx: ctx.spec_idx,
                        info_path,
                        chunks: PendingChunks::Many(chunks),
                    });
                } else {
                    if ctx.spec.skip_existing_embedding
                        && ctx.has_doc_id
                        && ctx.can_reuse_for_caller
                        && can_reuse_existing_info(
                            ctx.spec,
                            prev_val_opt,
                            val_ref,
                            prev_info_val_opt,
                            None,
                        )
                    {
                        if let Some(ex_info) = prev_info_val_opt
                            && info_val_opt != Some(ex_info)
                        {
                            ctx.cleanups.push(InfoCleanup::SetValue {
                                path: info_path,
                                value: ex_info.clone(),
                            });
                        }
                        return Ok(());
                    }
                    ctx.pending.push(PendingWorkItem {
                        doc_idx: ctx.doc_idx,
                        spec_idx: ctx.spec_idx,
                        info_path,
                        chunks: PendingChunks::Single(text.clone()),
                    });
                }
                Ok(())
            }
            Some(IngestValue::Array(items)) => {
                // OpenSearch 3.10.1 rejects top-level arrays on `semantic` fields, so keep the
                // previous array cleanup behavior (remove empty/all-null, null elements, truncate).
                if items.is_empty() || items.iter().all(|it| matches!(it, IngestValue::Null)) {
                    if info_val_opt.is_some() {
                        ctx.cleanups.push(InfoCleanup::Remove(path_with_leaf(
                            current_path,
                            &ctx.spec.info_leaf,
                        )));
                    }
                    return Ok(());
                }
                let prev_arr = prev_val_opt.and_then(|v| match v {
                    IngestValue::Array(a) => Some(a.as_slice()),
                    _ => None,
                });
                let info_arr = info_val_opt.and_then(|v| match v {
                    IngestValue::Array(a) => Some(a.as_slice()),
                    _ => None,
                });
                let prev_info_arr = prev_info_val_opt.and_then(|v| match v {
                    IngestValue::Array(a) => Some(a.as_slice()),
                    _ => None,
                });
                for (i, item) in items.iter().enumerate() {
                    let prev_item = prev_arr.and_then(|a| a.get(i));
                    let info_elem = info_arr.and_then(|a| a.get(i));
                    let prev_info_elem = prev_info_arr.and_then(|a| a.get(i));
                    match item {
                        IngestValue::Null => {
                            if !matches!(info_elem, Some(IngestValue::Null)) {
                                let mut p = path_with_leaf(current_path, &ctx.spec.info_leaf);
                                p.push(PathSeg::Index(i));
                                ctx.cleanups.push(InfoCleanup::SetNull(p));
                            }
                        }
                        IngestValue::Str(text) => {
                            if text.trim().is_empty() && ctx.skip_empty {
                                if !matches!(info_elem, Some(IngestValue::Null)) {
                                    let mut p = path_with_leaf(current_path, &ctx.spec.info_leaf);
                                    p.push(PathSeg::Index(i));
                                    ctx.cleanups.push(InfoCleanup::SetNull(p));
                                }
                                continue;
                            }
                            let mut info_path = path_with_leaf(current_path, &ctx.spec.info_leaf);
                            info_path.push(PathSeg::Index(i));
                            if ctx.spec.chunking_enabled {
                                let chunks =
                                    apply_chunkers(text, &ctx.spec.chunkers, ctx.chunk_budget)?;
                                if chunks.is_empty() {
                                    return Err(illegal("empty docs"));
                                }
                                if ctx.spec.skip_existing_embedding
                                    && ctx.has_doc_id
                                    && ctx.can_reuse_for_caller
                                    && can_reuse_existing_info(
                                        ctx.spec,
                                        prev_item,
                                        item,
                                        prev_info_elem,
                                        Some(&chunks),
                                    )
                                {
                                    if let Some(ex_info) = prev_info_elem
                                        && info_elem != Some(ex_info)
                                    {
                                        ctx.cleanups.push(InfoCleanup::SetValue {
                                            path: info_path,
                                            value: ex_info.clone(),
                                        });
                                    }
                                    continue;
                                }
                                ctx.pending.push(PendingWorkItem {
                                    doc_idx: ctx.doc_idx,
                                    spec_idx: ctx.spec_idx,
                                    info_path,
                                    chunks: PendingChunks::Many(chunks),
                                });
                            } else {
                                if ctx.spec.skip_existing_embedding
                                    && ctx.has_doc_id
                                    && ctx.can_reuse_for_caller
                                    && can_reuse_existing_info(
                                        ctx.spec,
                                        prev_item,
                                        item,
                                        prev_info_elem,
                                        None,
                                    )
                                {
                                    if let Some(ex_info) = prev_info_elem
                                        && info_elem != Some(ex_info)
                                    {
                                        ctx.cleanups.push(InfoCleanup::SetValue {
                                            path: info_path,
                                            value: ex_info.clone(),
                                        });
                                    }
                                    continue;
                                }
                                ctx.pending.push(PendingWorkItem {
                                    doc_idx: ctx.doc_idx,
                                    spec_idx: ctx.spec_idx,
                                    info_path,
                                    chunks: PendingChunks::Single(text.clone()),
                                });
                            }
                        }
                        other => {
                            return Err(illegal(format!(
                                "Expect the semantic field at path: {} to be a string but found: {}.",
                                ctx.spec.mapping_path,
                                value_kind_name(other)
                            )));
                        }
                    }
                }
                if let Some(ia) = info_arr
                    && ia.len() > items.len()
                {
                    ctx.cleanups.push(InfoCleanup::TruncateArray {
                        path: path_with_leaf(current_path, &ctx.spec.info_leaf),
                        len: items.len(),
                    });
                }
                Ok(())
            }
            Some(other) => Err(illegal(format!(
                "Expect the semantic field at path: {} to be a string but found: {}.",
                ctx.spec.mapping_path,
                value_kind_name(other)
            ))),
        }
    } else {
        let Some(next) = val_opt else {
            return Ok(());
        };
        current_path.push(PathSeg::Key(key.to_owned()));
        let res = collect_doc_work_intermediate(next, prev_val_opt, depth + 1, current_path, ctx);
        current_path.pop();
        res
    }
}

fn collect_doc_work_intermediate(
    node: &IngestValue,
    prev_node: Option<&IngestValue>,
    depth: usize,
    current_path: &mut Vec<PathSeg>,
    ctx: &mut DocWorkCtx<'_, '_>,
) -> QuorixResult<()> {
    match node {
        IngestValue::Object(map) => {
            let prev_map = prev_node.and_then(|v| match v {
                IngestValue::Object(m) => Some(m),
                _ => None,
            });
            collect_doc_work_obj(map, prev_map, depth, current_path, ctx)
        }
        IngestValue::Array(items) => {
            let prev_arr = prev_node.and_then(|v| match v {
                IngestValue::Array(a) => Some(a.as_slice()),
                _ => None,
            });
            for (i, item) in items.iter().enumerate() {
                current_path.push(PathSeg::Index(i));
                let res = collect_doc_work_intermediate(
                    item,
                    prev_arr.and_then(|a| a.get(i)),
                    depth,
                    current_path,
                    ctx,
                );
                current_path.pop();
                res?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn apply_info_cleanup(root: &mut BTreeMap<String, IngestValue>, cleanup: InfoCleanup) -> bool {
    match cleanup {
        InfoCleanup::Remove(path) => remove_ingest_at_path(root, &path),
        InfoCleanup::SetNull(path) => {
            set_ingest_at_path(root, &path, IngestValue::Null);
            true
        }
        InfoCleanup::TruncateArray { path, len } => truncate_ingest_array(root, &path, len),
        InfoCleanup::SetValue { path, value } => {
            set_ingest_at_path(root, &path, value);
            true
        }
    }
}

fn remove_ingest_at_path(root: &mut BTreeMap<String, IngestValue>, path: &[PathSeg]) -> bool {
    fn recurse_obj(map: &mut BTreeMap<String, IngestValue>, path: &[PathSeg]) -> bool {
        let Some((head, tail)) = path.split_first() else {
            return false;
        };
        let PathSeg::Key(key) = head else {
            return false;
        };
        if tail.is_empty() {
            return map.remove(key).is_some();
        }
        map.get_mut(key).is_some_and(|next| recurse_val(next, tail))
    }

    fn recurse_val(node: &mut IngestValue, path: &[PathSeg]) -> bool {
        let Some((head, tail)) = path.split_first() else {
            return false;
        };
        match (head, node) {
            (PathSeg::Key(key), IngestValue::Object(map)) => {
                if tail.is_empty() {
                    map.remove(key).is_some()
                } else {
                    map.get_mut(key).is_some_and(|next| recurse_val(next, tail))
                }
            }
            (PathSeg::Index(idx), IngestValue::Array(arr)) => {
                if tail.is_empty() {
                    if *idx < arr.len() {
                        arr[*idx] = IngestValue::Null;
                        true
                    } else {
                        false
                    }
                } else {
                    arr.get_mut(*idx)
                        .is_some_and(|next| recurse_val(next, tail))
                }
            }
            _ => false,
        }
    }

    recurse_obj(root, path)
}

fn truncate_ingest_array(
    root: &mut BTreeMap<String, IngestValue>,
    path: &[PathSeg],
    len: usize,
) -> bool {
    fn get_mut<'a>(
        map: &'a mut BTreeMap<String, IngestValue>,
        path: &[PathSeg],
    ) -> Option<&'a mut IngestValue> {
        let (first, rest) = path.split_first()?;
        let PathSeg::Key(key) = first else {
            return None;
        };
        let mut cur = map.get_mut(key)?;
        for seg in rest {
            cur = match (seg, cur) {
                (PathSeg::Key(k), IngestValue::Object(m)) => m.get_mut(k)?,
                (PathSeg::Index(i), IngestValue::Array(a)) => a.get_mut(*i)?,
                _ => return None,
            };
        }
        Some(cur)
    }

    if let Some(IngestValue::Array(arr)) = get_mut(root, path)
        && arr.len() > len
    {
        arr.truncate(len);
        return true;
    }
    false
}

fn set_ingest_at_path(
    root: &mut BTreeMap<String, IngestValue>,
    path: &[PathSeg],
    value: IngestValue,
) {
    fn recurse_obj(map: &mut BTreeMap<String, IngestValue>, path: &[PathSeg], value: IngestValue) {
        let Some((head, tail)) = path.split_first() else {
            return;
        };
        let PathSeg::Key(key) = head else {
            return;
        };
        if tail.is_empty() {
            map.insert(key.clone(), value);
            return;
        }
        let next = map
            .entry(key.clone())
            .or_insert_with(|| match tail.first() {
                Some(PathSeg::Index(_)) => IngestValue::Array(Vec::new()),
                _ => IngestValue::Object(BTreeMap::new()),
            });
        recurse_val(next, tail, value);
    }

    fn recurse_val(node: &mut IngestValue, path: &[PathSeg], value: IngestValue) {
        let Some((head, tail)) = path.split_first() else {
            return;
        };
        match head {
            PathSeg::Key(key) => {
                if !matches!(node, IngestValue::Object(_)) {
                    *node = IngestValue::Object(BTreeMap::new());
                }
                if let IngestValue::Object(map) = node {
                    if tail.is_empty() {
                        map.insert(key.clone(), value);
                    } else {
                        let next = map
                            .entry(key.clone())
                            .or_insert_with(|| match tail.first() {
                                Some(PathSeg::Index(_)) => IngestValue::Array(Vec::new()),
                                _ => IngestValue::Object(BTreeMap::new()),
                            });
                        recurse_val(next, tail, value);
                    }
                }
            }
            PathSeg::Index(idx) => {
                if !matches!(node, IngestValue::Array(_)) {
                    *node = IngestValue::Array(Vec::new());
                }
                if let IngestValue::Array(arr) = node {
                    if arr.len() <= *idx {
                        arr.resize_with(*idx + 1, || IngestValue::Null);
                    }
                    if tail.is_empty() {
                        arr[*idx] = value;
                    } else {
                        recurse_val(&mut arr[*idx], tail, value);
                    }
                }
            }
        }
    }

    recurse_obj(root, path, value);
}

enum EmbeddingResult {
    Dense(Vec<f32>),
    Sparse(HashMap<String, f32>),
}

/// Batch lookup callback returning the current stored `_source` of each `(id, routing)` pair
/// in order for `skip_existing_embedding: true` reuse checks.
pub(crate) type ExistingDocLookup<'a> =
    dyn Fn(&[(String, Option<String>)]) -> QuorixResult<Vec<Option<hyper::body::Bytes>>> + 'a;

/// Applies automatic semantic field chunking and embedding generation across a batch of documents.
///
/// Reuses `provider` in bounded batches of [`SEMANTIC_INGEST_BATCH_SIZE`] documents/texts, with a
/// bounded fallback budget to isolate failing documents without retrying every chunk one by one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_semantic_fields_batch(
    mapping: &IndexMapping,
    ml_state: &MlHttpState,
    docs: &mut [IngestDoc],
    errors: &mut [Option<QuorixError>],
    provider: Option<&dyn NeuralInferenceProvider>,
    existing_lookup: Option<&ExistingDocLookup<'_>>,
    caller_sec: Option<&SecurityContext>,
    breakers: Option<&CircuitBreakerRegistry>,
) {
    let positions: Vec<usize> = (0..docs.len()).collect();
    apply_semantic_fields_subset(
        mapping,
        ml_state,
        docs,
        errors,
        &positions,
        provider,
        existing_lookup,
        caller_sec,
        breakers,
    );
}

/// Applies automatic semantic field ingestion to the subset of `docs` named by `positions`
/// without cloning the documents.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_semantic_fields_subset(
    mapping: &IndexMapping,
    ml_state: &MlHttpState,
    docs: &mut [IngestDoc],
    errors: &mut [Option<QuorixError>],
    positions: &[usize],
    provider: Option<&dyn NeuralInferenceProvider>,
    existing_lookup: Option<&ExistingDocLookup<'_>>,
    caller_sec: Option<&SecurityContext>,
    breakers: Option<&CircuitBreakerRegistry>,
) {
    let mut specs = Vec::new();
    collect_semantic_specs("", &mapping.fields, &mut specs);
    if specs.is_empty() || positions.is_empty() {
        return;
    }
    let spec_parts: Vec<Vec<&str>> = specs
        .iter()
        .map(|s| s.mapping_path.split('.').collect())
        .collect();
    let mut models: HashMap<&str, Result<ResolvedModel, QuorixError>> = HashMap::new();
    let mut remaining_fallback = MAX_SEMANTIC_FALLBACK_CALLS;

    for chunk_positions in positions.chunks(SEMANTIC_INGEST_BATCH_SIZE) {
        let _ = run_semantic_sub_batch(
            &specs,
            &spec_parts,
            ml_state,
            docs,
            errors,
            chunk_positions,
            None,
            existing_lookup,
            caller_sec,
            breakers,
            &mut models,
            &mut remaining_fallback,
            provider,
            None,
        );
    }
}

/// Applies automatic semantic field ingestion to a single updated document, reusing existing
/// `*_semantic_info` when `skip_existing_embedding: true` and the field's value, model ID, and
/// chunking texts are unchanged.
///
/// When `before_model` is provided, it is called once immediately before the first model call
/// (never when no model call is needed).
///
/// Returns `Ok(true)` when the document was modified.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_semantic_fields_update(
    mapping: &IndexMapping,
    ml_state: &MlHttpState,
    doc: &mut IngestDoc,
    prev_source: Option<&BTreeMap<String, IngestValue>>,
    provider: Option<&dyn NeuralInferenceProvider>,
    caller_sec: Option<&SecurityContext>,
    breakers: Option<&CircuitBreakerRegistry>,
    before_model: Option<&mut dyn FnMut() -> QuorixResult<()>>,
) -> QuorixResult<bool> {
    let mut specs = Vec::new();
    collect_semantic_specs("", &mapping.fields, &mut specs);
    if specs.is_empty() {
        return Ok(false);
    }
    let spec_parts: Vec<Vec<&str>> = specs
        .iter()
        .map(|s| s.mapping_path.split('.').collect())
        .collect();
    let mut models: HashMap<&str, Result<ResolvedModel, QuorixError>> = HashMap::new();
    let mut remaining_fallback = MAX_SEMANTIC_FALLBACK_CALLS;
    let mut errs = [None];
    let docs = std::slice::from_mut(doc);
    let positions = [0usize];
    let modified = run_semantic_sub_batch(
        &specs,
        &spec_parts,
        ml_state,
        docs,
        &mut errs,
        &positions,
        prev_source,
        None,
        caller_sec,
        breakers,
        &mut models,
        &mut remaining_fallback,
        provider,
        before_model,
    );
    if let Some(err) = errs[0].take() {
        return Err(err);
    }
    Ok(modified)
}

#[allow(clippy::too_many_arguments)]
fn run_semantic_sub_batch<'a>(
    specs: &'a [SemanticFieldSpec],
    spec_parts: &[Vec<&str>],
    ml_state: &MlHttpState,
    docs: &mut [IngestDoc],
    errors: &mut [Option<QuorixError>],
    positions: &[usize],
    single_prev: Option<&BTreeMap<String, IngestValue>>,
    existing_lookup: Option<&ExistingDocLookup<'_>>,
    caller_sec: Option<&SecurityContext>,
    breakers: Option<&CircuitBreakerRegistry>,
    models: &mut HashMap<&'a str, Result<ResolvedModel, QuorixError>>,
    remaining_fallback: &mut usize,
    provider: Option<&dyn NeuralInferenceProvider>,
    mut before_model: Option<&mut dyn FnMut() -> QuorixResult<()>>,
) -> bool {
    let mut pending: Vec<PendingWorkItem> = Vec::new();
    let mut cleanups: Vec<(usize, InfoCleanup)> = Vec::new();
    let mut path_buf = Vec::new();
    let mut doc_cleanups: Vec<InfoCleanup> = Vec::new();
    let mut reservations: Vec<MemoryReservation> = Vec::new();

    type ExistingDocCache =
        HashMap<(String, Option<String>), Option<BTreeMap<String, IngestValue>>>;
    // Load existing docs once per sub-batch (at most SEMANTIC_INGEST_BATCH_SIZE entries) when any
    // semantic field enables `skip_existing_embedding`.
    let any_skip = specs.iter().any(|s| s.skip_existing_embedding);
    let mut existing_cache: ExistingDocCache = HashMap::new();
    if single_prev.is_none()
        && any_skip
        && let Some(lookup) = existing_lookup
    {
        let mut keys_to_fetch: Vec<(String, Option<String>)> = Vec::new();
        for &doc_idx in positions {
            if docs[doc_idx].dropped || errors[doc_idx].is_some() {
                continue;
            }
            let Some(ref id) = docs[doc_idx].id else {
                continue;
            };
            let key = (id.clone(), docs[doc_idx].routing.clone());
            if !keys_to_fetch.contains(&key) {
                keys_to_fetch.push(key);
            }
        }
        if !keys_to_fetch.is_empty() {
            let decoded = lookup(&keys_to_fetch).and_then(|found| {
                keys_to_fetch
                    .iter()
                    .zip(found)
                    .map(|((id, routing), src_opt)| {
                        src_opt
                            .map(|src| {
                                IngestDoc::from_json_source(
                                    String::new(),
                                    Some(id.clone()),
                                    routing.clone(),
                                    &src,
                                )
                                .map(|doc| doc.source)
                            })
                            .transpose()
                    })
                    .collect::<QuorixResult<Vec<_>>>()
            });
            match decoded {
                Ok(found) => {
                    for (key, doc_opt) in keys_to_fetch.into_iter().zip(found) {
                        existing_cache.insert(key, doc_opt);
                    }
                }
                Err(err) => {
                    for &doc_idx in positions {
                        if docs[doc_idx].dropped || errors[doc_idx].is_some() {
                            continue;
                        }
                        if docs[doc_idx].id.is_some() {
                            errors[doc_idx] = Some(err.clone());
                        }
                    }
                }
            }
        }
    }

    // One chunking budget covers the whole sub-batch (all documents, fields, array elements, and
    // chunker stages); `reservations` is dropped on every exit path.
    let mut chunk_budget = ChunkBudget::new(breakers, &mut reservations);
    for &doc_idx in positions {
        if docs[doc_idx].dropped || errors[doc_idx].is_some() {
            continue;
        }
        let prev_map = if positions.len() == 1 && single_prev.is_some() {
            single_prev
        } else if !existing_cache.is_empty() {
            docs[doc_idx].id.as_ref().and_then(|id| {
                existing_cache
                    .get(&(id.clone(), docs[doc_idx].routing.clone()))
                    .and_then(Option::as_ref)
            })
        } else {
            None
        };
        let has_doc_id = docs[doc_idx].id.is_some();
        let pending_start = pending.len();
        doc_cleanups.clear();
        let mut failed = false;
        for (spec_idx, spec) in specs.iter().enumerate() {
            let can_reuse_for_caller = caller_sec.is_none_or(|s| {
                let rules = crate::field_rules::FieldRules::from_resolved(s);
                rules.is_field_and_target_unmasked(&spec.mapping_path, &spec.info_full_path)
            });
            path_buf.clear();
            let mut ctx = DocWorkCtx {
                doc_idx,
                spec_idx,
                spec,
                parts: &spec_parts[spec_idx],
                pending: &mut pending,
                cleanups: &mut doc_cleanups,
                skip_empty: provider.is_none(),
                has_doc_id,
                can_reuse_for_caller,
                chunk_budget: &mut chunk_budget,
            };
            if let Err(err) =
                collect_doc_work_obj(&docs[doc_idx].source, prev_map, 0, &mut path_buf, &mut ctx)
            {
                errors[doc_idx] = Some(err);
                pending.truncate(pending_start);
                doc_cleanups.clear();
                failed = true;
                break;
            }
        }
        if !failed {
            for cleanup in doc_cleanups.drain(..) {
                cleanups.push((doc_idx, cleanup));
            }
        }
    }

    let mut modified = false;
    for (doc_idx, cleanup) in cleanups {
        if errors[doc_idx].is_none() {
            modified |= apply_info_cleanup(&mut docs[doc_idx].source, cleanup);
        }
    }

    pending.retain(|it| errors[it.doc_idx].is_none());
    if pending.is_empty() {
        return modified;
    }

    // Resolve unique model metadata once; fail only docs referencing an invalid model.
    for item in &pending {
        let model_id = specs[item.spec_idx].model_id.as_str();
        models
            .entry(model_id)
            .or_insert_with(|| resolve_model(model_id, ml_state));
    }
    for item in &pending {
        let model_id = specs[item.spec_idx].model_id.as_str();
        if let Some(Err(err)) = models.get(model_id)
            && errors[item.doc_idx].is_none()
        {
            errors[item.doc_idx] = Some(err.clone());
        }
    }
    pending.retain(|it| errors[it.doc_idx].is_none());
    if pending.is_empty() {
        return modified;
    }

    let Some(provider) = provider else {
        for item in &pending {
            if errors[item.doc_idx].is_none() {
                let model_id = specs[item.spec_idx].model_id.as_str();
                errors[item.doc_idx] = Some(quorix_search::model_unavailable_error(model_id));
            }
        }
        return modified;
    };

    // Deduplicate unique chunk texts per model into dense integer ids.
    let mut model_index_map: HashMap<&'a str, usize> = HashMap::new();
    let mut model_batches: Vec<ModelBatch<'a>> = Vec::new();
    let mut text_maps: Vec<HashMap<String, usize>> = Vec::new();
    let mut work_items: Vec<SemanticWorkItem> = Vec::with_capacity(pending.len());

    for item in pending {
        let model_id = specs[item.spec_idx].model_id.as_str();
        let Some(Ok(model)) = models.get(model_id) else {
            continue;
        };
        let model_idx = *model_index_map.entry(model_id).or_insert_with(|| {
            let idx = model_batches.len();
            model_batches.push(ModelBatch {
                model_id,
                is_dense: model.is_dense,
                texts: Vec::new(),
                ref_counts: Vec::new(),
                owner_doc: Vec::new(),
                shared: Vec::new(),
            });
            text_maps.push(HashMap::new());
            idx
        });
        let batch = &mut model_batches[model_idx];
        let seen = &mut text_maps[model_idx];
        let slice = item.chunks.as_slice();
        let mut chunk_ids = Vec::with_capacity(slice.len());
        for text in slice {
            let tid = if let Some(&existing) = seen.get(text.as_str()) {
                batch.ref_counts[existing] += 1;
                if batch.owner_doc[existing] != item.doc_idx {
                    batch.shared[existing] = true;
                }
                existing
            } else {
                let id = batch.texts.len();
                batch.texts.push(text.clone());
                batch.ref_counts.push(1);
                batch.owner_doc.push(item.doc_idx);
                batch.shared.push(false);
                seen.insert(text.clone(), id);
                id
            };
            chunk_ids.push(tid);
        }
        work_items.push(SemanticWorkItem {
            doc_idx: item.doc_idx,
            spec_idx: item.spec_idx,
            info_path: item.info_path,
            model_idx,
            chunk_ids,
        });
    }
    drop(text_maps);

    // Track which documents still need each shared text id so later slices skip failed docs.
    let mut shared_docs: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for item in &work_items {
        let batch = &model_batches[item.model_idx];
        for &tid in &item.chunk_ids {
            if batch.shared[tid] {
                let list = shared_docs.entry((item.model_idx, tid)).or_default();
                if !list.contains(&item.doc_idx) {
                    list.push(item.doc_idx);
                }
            }
        }
    }

    // Reserve estimated heap bytes for dense embeddings copied into each work item.
    if let Some(br) = breakers {
        let mut emb_bytes: u64 = 0;
        let elem_bytes = std::mem::size_of::<IngestValue>() as u64;
        for item in &work_items {
            let model_id = specs[item.spec_idx].model_id.as_str();
            if let Some(Ok(model)) = models.get(model_id)
                && let Some(dim) = model.embedding_dimension
            {
                let item_bytes = (item.chunk_ids.len() as u64)
                    .saturating_mul(u64::from(dim))
                    .saturating_mul(elem_bytes);
                emb_bytes = emb_bytes.saturating_add(item_bytes);
            }
        }
        if emb_bytes > SEMANTIC_BREAKER_THRESHOLD_BYTES {
            match br.reserve(BreakerKind::Request, emb_bytes) {
                Ok(res) => reservations.push(res),
                Err(err) => {
                    for item in &work_items {
                        if errors[item.doc_idx].is_none() {
                            errors[item.doc_idx] = Some(err.clone());
                        }
                    }
                    return modified;
                }
            }
        }
    }

    let mut model_results: Vec<Vec<Option<Result<EmbeddingResult, QuorixError>>>> = model_batches
        .iter()
        .map(|b| (0..b.texts.len()).map(|_| None).collect())
        .collect();

    for (model_idx, batch) in model_batches.iter().enumerate() {
        let results = &mut model_results[model_idx];
        for slice_start in (0..batch.texts.len()).step_by(SEMANTIC_INGEST_BATCH_SIZE) {
            let slice_end = (slice_start + SEMANTIC_INGEST_BATCH_SIZE).min(batch.texts.len());
            let mut active_ids: Vec<usize> = Vec::with_capacity(slice_end - slice_start);
            let mut active_texts: Vec<String> = Vec::with_capacity(slice_end - slice_start);
            for tid in slice_start..slice_end {
                let still_needed = if batch.shared[tid] {
                    shared_docs
                        .get(&(model_idx, tid))
                        .is_some_and(|ds| ds.iter().any(|&d| errors[d].is_none()))
                } else {
                    errors[batch.owner_doc[tid]].is_none()
                };
                if still_needed {
                    active_ids.push(tid);
                    active_texts.push(batch.texts[tid].clone());
                }
            }
            if active_ids.is_empty() {
                continue;
            }
            if let Some(cb) = before_model.take()
                && let Err(err) = cb()
            {
                for &doc_idx in positions {
                    if errors[doc_idx].is_none() {
                        errors[doc_idx] = Some(err.clone());
                    }
                }
                return modified;
            }
            match invoke_embedding_batch(provider, batch.model_id, batch.is_dense, &active_texts) {
                Ok(outs) => {
                    for (tid, out) in active_ids.into_iter().zip(outs) {
                        results[tid] = Some(Ok(out));
                    }
                }
                Err(batch_err) => {
                    // Group by owning document (isolating shared texts separately) so fallback
                    // retries per document rather than per chunk, capped by `remaining_fallback`.
                    let mut groups: BTreeMap<(bool, usize), Vec<usize>> = BTreeMap::new();
                    for tid in active_ids {
                        let key = if batch.shared[tid] {
                            (true, tid)
                        } else {
                            (false, batch.owner_doc[tid])
                        };
                        groups.entry(key).or_default().push(tid);
                    }
                    if groups.len() <= 1 || *remaining_fallback == 0 {
                        for tid in groups.into_values().flatten() {
                            if !batch.shared[tid] && errors[batch.owner_doc[tid]].is_none() {
                                errors[batch.owner_doc[tid]] = Some(batch_err.clone());
                            }
                            results[tid] = Some(Err(batch_err.clone()));
                        }
                        continue;
                    }
                    for ((is_shared, owner), tids) in groups {
                        if *remaining_fallback == 0 {
                            for tid in tids {
                                if !is_shared && errors[owner].is_none() {
                                    errors[owner] = Some(batch_err.clone());
                                }
                                results[tid] = Some(Err(batch_err.clone()));
                            }
                            continue;
                        }
                        *remaining_fallback -= 1;
                        let group_texts: Vec<String> =
                            tids.iter().map(|&tid| batch.texts[tid].clone()).collect();
                        match invoke_embedding_batch(
                            provider,
                            batch.model_id,
                            batch.is_dense,
                            &group_texts,
                        ) {
                            Ok(outs) => {
                                for (tid, out) in tids.into_iter().zip(outs) {
                                    results[tid] = Some(Ok(out));
                                }
                            }
                            Err(err) => {
                                for tid in tids {
                                    if !is_shared && errors[owner].is_none() {
                                        errors[owner] = Some(err.clone());
                                    }
                                    results[tid] = Some(Err(err.clone()));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for item in work_items {
        if errors[item.doc_idx].is_some() {
            continue;
        }
        let spec = &specs[item.spec_idx];
        let Some(Ok(model)) = models.get(spec.model_id.as_str()) else {
            continue;
        };
        let mut model_obj = BTreeMap::new();
        model_obj.insert("id".to_owned(), IngestValue::Str(model.id.clone()));
        model_obj.insert("name".to_owned(), IngestValue::Str(model.name.clone()));
        model_obj.insert(
            "type".to_owned(),
            IngestValue::Str(model.model_type.clone()),
        );

        let batch = &mut model_batches[item.model_idx];
        let results = &mut model_results[item.model_idx];
        let built = (|| -> QuorixResult<IngestValue> {
            let mut info_obj = BTreeMap::new();
            info_obj.insert("model".to_owned(), IngestValue::Object(model_obj));
            if spec.chunking_enabled {
                let mut chunks_arr = Vec::with_capacity(item.chunk_ids.len());
                for tid in item.chunk_ids {
                    let take_owned = batch.ref_counts[tid] <= 1;
                    if batch.ref_counts[tid] > 0 {
                        batch.ref_counts[tid] -= 1;
                    }
                    let emb_val = render_embedding(results, tid, take_owned, spec)?;
                    let chunk_text = if take_owned {
                        std::mem::take(&mut batch.texts[tid])
                    } else {
                        batch.texts[tid].clone()
                    };
                    let mut chunk_map = BTreeMap::new();
                    chunk_map.insert("text".to_owned(), IngestValue::Str(chunk_text));
                    chunk_map.insert("embedding".to_owned(), emb_val);
                    chunks_arr.push(IngestValue::Object(chunk_map));
                }
                info_obj.insert("chunks".to_owned(), IngestValue::Array(chunks_arr));
            } else {
                let tid = item.chunk_ids[0];
                let take_owned = batch.ref_counts[tid] <= 1;
                if batch.ref_counts[tid] > 0 {
                    batch.ref_counts[tid] -= 1;
                }
                let emb_val = render_embedding(results, tid, take_owned, spec)?;
                info_obj.insert("embedding".to_owned(), emb_val);
            }
            Ok(IngestValue::Object(info_obj))
        })();

        match built {
            Ok(val) => {
                set_ingest_at_path(&mut docs[item.doc_idx].source, &item.info_path, val);
                modified = true;
            }
            Err(err) => errors[item.doc_idx] = Some(err),
        }
    }
    modified
}

fn invoke_embedding_batch(
    provider: &dyn NeuralInferenceProvider,
    model_id: &str,
    is_dense: bool,
    texts: &[String],
) -> QuorixResult<Vec<EmbeddingResult>> {
    if is_dense {
        let vecs = provider.embed_dense(model_id, texts)?;
        if vecs.len() != texts.len() {
            return Err(illegal(format!(
                "provider returned {} embeddings for {} inputs",
                vecs.len(),
                texts.len()
            )));
        }
        Ok(vecs.into_iter().map(EmbeddingResult::Dense).collect())
    } else {
        let maps = provider.encode_sparse(model_id, texts)?;
        if maps.len() != texts.len() {
            return Err(illegal(format!(
                "provider returned {} sparse maps for {} inputs",
                maps.len(),
                texts.len()
            )));
        }
        Ok(maps.into_iter().map(EmbeddingResult::Sparse).collect())
    }
}

fn render_embedding(
    results: &mut [Option<Result<EmbeddingResult, QuorixError>>],
    tid: usize,
    take_owned: bool,
    spec: &SemanticFieldSpec,
) -> QuorixResult<IngestValue> {
    if take_owned {
        match results[tid].take() {
            Some(Ok(EmbeddingResult::Dense(v))) => Ok(float_vec_to_ingest(v)),
            Some(Ok(EmbeddingResult::Sparse(m))) => {
                let pruned = prune_sparse_map(m, Some(&spec.prune_type), spec.prune_ratio);
                Ok(sparse_map_to_ingest(pruned))
            }
            Some(Err(err)) => Err(err),
            None => Err(illegal(format!(
                "missing generated embedding for semantic field [{}]",
                spec.mapping_path
            ))),
        }
    } else {
        match results[tid].as_ref() {
            Some(Ok(EmbeddingResult::Dense(v))) => Ok(float_vec_to_ingest(v.clone())),
            Some(Ok(EmbeddingResult::Sparse(m))) => {
                let pruned = prune_sparse_map(m.clone(), Some(&spec.prune_type), spec.prune_ratio);
                Ok(sparse_map_to_ingest(pruned))
            }
            Some(Err(err)) => Err(err.clone()),
            None => Err(illegal(format!(
                "missing generated embedding for semantic field [{}]",
                spec.mapping_path
            ))),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// `neural` Query Rewriting for `semantic` Fields (`NeuralQueryBuilder`)
// ---------------------------------------------------------------------------------------------

/// Per-request embedding cache preventing duplicate model calls across shards/targets.
#[derive(Default)]
pub(crate) struct SemanticQueryCache {
    dense: HashMap<(String, String), Vec<f32>>,
    sparse: HashMap<(String, String), Vec<(String, f32)>>,
}

/// Returns `true` if any `Query::Neural` node in `query` targets a non-sparse field (either a
/// dense semantic field or a regular `knn_vector` field) and therefore requires a dense provider.
/// Returns `true` when any `Query::Neural` inside `query` requires a model call (i.e. is not a
/// sparse `semantic` field configured with `semantic_field_search_analyzer` and no explicit
/// `model_id`).
#[must_use]
pub(crate) fn query_needs_model_for_mapping(query: &Query, mapping: &IndexMapping) -> bool {
    match query {
        Query::Neural(q) => {
            if q.model_id.is_none()
                && let Some(field) = mapping.get_field_path(&q.field)
                && field.field_type == FieldType::Semantic
                && semantic_search_analyzer(field).is_some()
            {
                let info_path = semantic_info_field_path(&q.field, field);
                let emb_path = if semantic_chunking_enabled(field) {
                    format!("{info_path}.chunks.embedding")
                } else {
                    format!("{info_path}.embedding")
                };
                if let Some(emb) = mapping.get_field_path(&emb_path)
                    && emb.field_type == FieldType::RankFeatures
                {
                    return q
                        .filter
                        .as_deref()
                        .is_some_and(|f| query_needs_model_for_mapping(f, mapping));
                }
            }
            true
        }
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .any(|c| query_needs_model_for_mapping(c, mapping)),
        Query::ConstantScore(cs) => query_needs_model_for_mapping(&cs.filter, mapping),
        Query::Boosting(b) => {
            query_needs_model_for_mapping(&b.positive, mapping)
                || query_needs_model_for_mapping(&b.negative, mapping)
        }
        Query::DisMax(dm) => dm
            .queries
            .iter()
            .any(|c| query_needs_model_for_mapping(c, mapping)),
        Query::FunctionScore(fs) => {
            query_needs_model_for_mapping(&fs.query, mapping)
                || fs.functions.iter().any(|f| {
                    f.filter
                        .as_ref()
                        .is_some_and(|c| query_needs_model_for_mapping(c, mapping))
                })
        }
        Query::Hybrid(h) => {
            h.queries
                .iter()
                .any(|c| query_needs_model_for_mapping(c, mapping))
                || h.filter
                    .as_deref()
                    .is_some_and(|f| query_needs_model_for_mapping(f, mapping))
        }
        Query::Pinned(p) => query_needs_model_for_mapping(&p.organic, mapping),
        Query::Nested(n) => query_needs_model_for_mapping(&n.query, mapping),
        Query::HasChild(hc) => query_needs_model_for_mapping(&hc.query, mapping),
        Query::HasParent(hp) => query_needs_model_for_mapping(&hp.query, mapping),
        Query::Knn(k) => k
            .filter
            .as_deref()
            .is_some_and(|f| query_needs_model_for_mapping(f, mapping)),
        _ => false,
    }
}

#[must_use]
pub(crate) fn query_needs_dense_embedding_for_mapping(
    query: &Query,
    mapping: &IndexMapping,
) -> bool {
    match query {
        Query::Neural(q) => {
            if let Some(field) = mapping.get_field_path(&q.field)
                && field.field_type == FieldType::Semantic
            {
                let info_path = semantic_info_field_path(&q.field, field);
                let emb_path = if semantic_chunking_enabled(field) {
                    format!("{info_path}.chunks.embedding")
                } else {
                    format!("{info_path}.embedding")
                };
                if let Some(emb) = mapping.get_field_path(&emb_path)
                    && emb.field_type == FieldType::RankFeatures
                {
                    return q
                        .filter
                        .as_deref()
                        .is_some_and(|f| query_needs_dense_embedding_for_mapping(f, mapping));
                }
            }
            true
        }
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .any(|c| query_needs_dense_embedding_for_mapping(c, mapping)),
        Query::ConstantScore(cs) => query_needs_dense_embedding_for_mapping(&cs.filter, mapping),
        Query::Boosting(b) => {
            query_needs_dense_embedding_for_mapping(&b.positive, mapping)
                || query_needs_dense_embedding_for_mapping(&b.negative, mapping)
        }
        Query::DisMax(dm) => dm
            .queries
            .iter()
            .any(|c| query_needs_dense_embedding_for_mapping(c, mapping)),
        Query::FunctionScore(fs) => {
            query_needs_dense_embedding_for_mapping(&fs.query, mapping)
                || fs.functions.iter().any(|f| {
                    f.filter
                        .as_ref()
                        .is_some_and(|c| query_needs_dense_embedding_for_mapping(c, mapping))
                })
        }
        Query::Hybrid(h) => {
            h.queries
                .iter()
                .any(|c| query_needs_dense_embedding_for_mapping(c, mapping))
                || h.filter
                    .as_deref()
                    .is_some_and(|f| query_needs_dense_embedding_for_mapping(f, mapping))
        }
        Query::Pinned(p) => query_needs_dense_embedding_for_mapping(&p.organic, mapping),
        Query::Nested(n) => query_needs_dense_embedding_for_mapping(&n.query, mapping),
        Query::HasChild(hc) => query_needs_dense_embedding_for_mapping(&hc.query, mapping),
        Query::HasParent(hp) => query_needs_dense_embedding_for_mapping(&hp.query, mapping),
        Query::Knn(k) => k
            .filter
            .as_deref()
            .is_some_and(|f| query_needs_dense_embedding_for_mapping(f, mapping)),
        _ => false,
    }
}

/// Returns the `model_id` of the first `Query::Neural` node in `query`, resolving semantic field
/// defaults from `mapping` when supplied.
#[must_use]
pub(crate) fn first_neural_model_id(
    query: &Query,
    mapping: Option<&IndexMapping>,
) -> Option<String> {
    match query {
        Query::Neural(q) => {
            if let Some(mid) = q.model_id.as_deref().filter(|s| !s.is_empty()) {
                return Some(mid.to_owned());
            }
            if let Some(field) = mapping.and_then(|m| m.get_field_path(&q.field))
                && field.field_type == FieldType::Semantic
                && let Some(mid) =
                    semantic_search_model_id(field).or_else(|| semantic_model_id(field))
            {
                return Some(mid.to_owned());
            }
            q.filter
                .as_deref()
                .and_then(|f| first_neural_model_id(f, mapping))
        }
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .find_map(|c| first_neural_model_id(c, mapping)),
        Query::ConstantScore(cs) => first_neural_model_id(&cs.filter, mapping),
        Query::Boosting(b) => first_neural_model_id(&b.positive, mapping)
            .or_else(|| first_neural_model_id(&b.negative, mapping)),
        Query::DisMax(dm) => dm
            .queries
            .iter()
            .find_map(|c| first_neural_model_id(c, mapping)),
        Query::FunctionScore(fs) => first_neural_model_id(&fs.query, mapping).or_else(|| {
            fs.functions.iter().find_map(|f| {
                f.filter
                    .as_ref()
                    .and_then(|c| first_neural_model_id(c, mapping))
            })
        }),
        Query::Hybrid(h) => h
            .queries
            .iter()
            .find_map(|c| first_neural_model_id(c, mapping))
            .or_else(|| {
                h.filter
                    .as_deref()
                    .and_then(|f| first_neural_model_id(f, mapping))
            }),
        Query::Pinned(p) => first_neural_model_id(&p.organic, mapping),
        Query::Nested(n) => first_neural_model_id(&n.query, mapping),
        Query::HasChild(hc) => first_neural_model_id(&hc.query, mapping),
        Query::HasParent(hp) => first_neural_model_id(&hp.query, mapping),
        Query::Knn(k) => k
            .filter
            .as_deref()
            .and_then(|f| first_neural_model_id(f, mapping)),
        _ => None,
    }
}

/// Rewrites every `Query::Neural` targeting a `FieldType::Semantic` field in `mapping` into
/// `Query::Knn` (dense) or `Query::NeuralSparse` (sparse), wrapping in `Query::Nested` with
/// `score_mode: max` when chunking is enabled.
///
/// Returns `(rewritten_query, dense_text_embeddings_computed)`.
pub(crate) fn rewrite_semantic_neural_for_mapping(
    query: &Query,
    mapping: &IndexMapping,
    dense_provider: Option<&dyn EmbeddingProvider>,
    sparse_provider: Option<&dyn NeuralInferenceProvider>,
    cache: &mut SemanticQueryCache,
) -> QuorixResult<(Query, usize)> {
    match query {
        Query::Neural(q) => {
            let Some(field) = mapping.get_field_path(&q.field) else {
                return Ok((query.clone(), 0));
            };
            if field.field_type != FieldType::Semantic {
                let mut out = q.clone();
                let mut count = 0;
                if let Some(ref mut f) = out.filter {
                    let (rw, c) = rewrite_semantic_neural_for_mapping(
                        f,
                        mapping,
                        dense_provider,
                        sparse_provider,
                        cache,
                    )?;
                    **f = rw;
                    count = c;
                }
                return Ok((Query::Neural(out), count));
            }
            rewrite_one_semantic_neural(q, field, mapping, dense_provider, sparse_provider, cache)
        }
        Query::Bool(b) => {
            let mut out = b.clone();
            let mut count = 0;
            for clause in out
                .must
                .iter_mut()
                .chain(&mut out.filter)
                .chain(&mut out.should)
                .chain(&mut out.must_not)
            {
                let (rw, c) = rewrite_semantic_neural_for_mapping(
                    clause,
                    mapping,
                    dense_provider,
                    sparse_provider,
                    cache,
                )?;
                *clause = rw;
                count += c;
            }
            Ok((Query::Bool(out), count))
        }
        Query::ConstantScore(cs) => {
            let mut out = cs.clone();
            let (rw, c) = rewrite_semantic_neural_for_mapping(
                &out.filter,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.filter = rw;
            Ok((Query::ConstantScore(out), c))
        }
        Query::Boosting(b) => {
            let mut out = b.clone();
            let (pos, c1) = rewrite_semantic_neural_for_mapping(
                &out.positive,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            let (neg, c2) = rewrite_semantic_neural_for_mapping(
                &out.negative,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.positive = pos;
            *out.negative = neg;
            Ok((Query::Boosting(out), c1 + c2))
        }
        Query::DisMax(dm) => {
            let mut out = dm.clone();
            let mut count = 0;
            for sub in &mut out.queries {
                let (rw, c) = rewrite_semantic_neural_for_mapping(
                    sub,
                    mapping,
                    dense_provider,
                    sparse_provider,
                    cache,
                )?;
                *sub = rw;
                count += c;
            }
            Ok((Query::DisMax(out), count))
        }
        Query::FunctionScore(fs) => {
            let mut out = fs.clone();
            let (inner, mut count) = rewrite_semantic_neural_for_mapping(
                &out.query,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.query = inner;
            for func in &mut out.functions {
                if let Some(ref mut f) = func.filter {
                    let (rw, c) = rewrite_semantic_neural_for_mapping(
                        f,
                        mapping,
                        dense_provider,
                        sparse_provider,
                        cache,
                    )?;
                    *f = rw;
                    count += c;
                }
            }
            Ok((Query::FunctionScore(out), count))
        }
        Query::Hybrid(h) => {
            let mut out = h.clone();
            let mut count = 0;
            for sub in &mut out.queries {
                let (rw, c) = rewrite_semantic_neural_for_mapping(
                    sub,
                    mapping,
                    dense_provider,
                    sparse_provider,
                    cache,
                )?;
                *sub = rw;
                count += c;
            }
            if let Some(ref mut f) = out.filter {
                let (rw, c) = rewrite_semantic_neural_for_mapping(
                    f,
                    mapping,
                    dense_provider,
                    sparse_provider,
                    cache,
                )?;
                **f = rw;
                count += c;
            }
            Ok((Query::Hybrid(out), count))
        }
        Query::Pinned(p) => {
            let mut out = p.clone();
            let (rw, c) = rewrite_semantic_neural_for_mapping(
                &out.organic,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.organic = rw;
            Ok((Query::Pinned(out), c))
        }
        Query::Nested(n) => {
            let mut out = n.clone();
            let (rw, c) = rewrite_semantic_neural_for_mapping(
                &out.query,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.query = rw;
            Ok((Query::Nested(out), c))
        }
        Query::HasChild(hc) => {
            let mut out = hc.clone();
            let (rw, c) = rewrite_semantic_neural_for_mapping(
                &out.query,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.query = rw;
            Ok((Query::HasChild(out), c))
        }
        Query::HasParent(hp) => {
            let mut out = hp.clone();
            let (rw, c) = rewrite_semantic_neural_for_mapping(
                &out.query,
                mapping,
                dense_provider,
                sparse_provider,
                cache,
            )?;
            *out.query = rw;
            Ok((Query::HasParent(out), c))
        }
        Query::Knn(k) => {
            let mut out = k.clone();
            let mut count = 0;
            if let Some(ref mut f) = out.filter {
                let (rw, c) = rewrite_semantic_neural_for_mapping(
                    f,
                    mapping,
                    dense_provider,
                    sparse_provider,
                    cache,
                )?;
                **f = rw;
                count = c;
            }
            Ok((Query::Knn(out), count))
        }
        other => Ok((other.clone(), 0)),
    }
}

fn rewrite_one_semantic_neural(
    q: &NeuralQuery,
    field: &FieldMapping,
    mapping: &IndexMapping,
    dense_provider: Option<&dyn EmbeddingProvider>,
    sparse_provider: Option<&dyn NeuralInferenceProvider>,
    cache: &mut SemanticQueryCache,
) -> QuorixResult<(Query, usize)> {
    let info_path = semantic_info_field_path(&q.field, field);
    let chunking = semantic_chunking_enabled(field);
    let chunks_path = format!("{info_path}.chunks");
    let emb_path = if chunking {
        format!("{chunks_path}.embedding")
    } else {
        format!("{info_path}.embedding")
    };
    let emb_field = mapping.get_field_path(&emb_path).ok_or_else(|| {
        QuorixError::Internal {
            reason: format!(
                "Failed to rewrite the neural query against the semantic field {}. Expect the embedding field exists in the index mapping but not able to find it.",
                q.field
            ),
            caused_by: None,
        }
    })?;

    if q.model_id.as_deref() == Some("") {
        return Err(illegal(
            "Invalid neural query: model_id field can not be empty",
        ));
    }

    let search_model_id = q
        .model_id
        .as_deref()
        .or_else(|| semantic_search_model_id(field))
        .or_else(|| semantic_model_id(field))
        .ok_or_else(|| {
            illegal(format!(
                "model_id is required for the semantic field at {}",
                q.field
            ))
        })?;

    match emb_field.field_type {
        FieldType::KnnVector => {
            let provider = dense_provider
                .ok_or_else(|| quorix_search::model_unavailable_error(search_model_id))?;
            let (rewritten_filter, filter_count) = match q.filter.as_deref() {
                Some(f) => {
                    let (rw, c) = rewrite_semantic_neural_for_mapping(
                        f,
                        mapping,
                        Some(provider),
                        sparse_provider,
                        cache,
                    )?;
                    (Some(Box::new(rw)), c)
                }
                None => (None, 0),
            };
            let (vector, own_count) = match (q.query_text.as_deref(), q.query_image.as_deref()) {
                (Some(text), None) if !text.trim().is_empty() => {
                    let key = (search_model_id.to_owned(), text.to_owned());
                    if let Some(cached) = cache.dense.get(&key) {
                        (cached.clone(), 0)
                    } else {
                        let vec = provider.embed_text(Some(search_model_id), text)?;
                        cache.dense.insert(key, vec.clone());
                        (vec, 1)
                    }
                }
                (None, Some(img)) if !img.trim().is_empty() => {
                    (provider.embed_image(Some(search_model_id), img)?, 1)
                }
                (Some(text), Some(img)) if !text.trim().is_empty() || !img.trim().is_empty() => (
                    provider.embed_multimodal(
                        Some(search_model_id),
                        (!text.trim().is_empty()).then_some(text),
                        (!img.trim().is_empty()).then_some(img),
                    )?,
                    1,
                ),
                _ => {
                    return Err(illegal(
                        "Invalid neural query: Either query_text or query_image must be provided.",
                    ));
                }
            };
            let k = if q.k.is_none() && q.min_score.is_none() && q.max_distance.is_none() {
                Some(quorix_query::neural::DEFAULT_NEURAL_K)
            } else {
                q.k
            };
            let knn = Query::Knn(Box::new(KnnQuery {
                field: emb_path,
                vector,
                k,
                min_score: q.min_score,
                max_distance: q.max_distance,
                filter: rewritten_filter,
                ef_search: q.method_parameters.as_ref().and_then(|mp| mp.ef_search),
                rescore: None,
                oversample_factor: None,
                expand_nested_docs: q
                    .method_parameters
                    .as_ref()
                    .and_then(|mp| mp.expand_nested_docs)
                    .unwrap_or(false),
                boost: q.boost,
            }));
            let wrapped = if chunking {
                Query::Nested(NestedQuery {
                    path: chunks_path,
                    query: Box::new(knn),
                    score_mode: NestedScoreMode::Max,
                    ignore_unmapped: false,
                    inner_hits: None,
                    boost: 1.0,
                })
            } else {
                knn
            };
            Ok((wrapped, filter_count + own_count))
        }
        FieldType::RankFeatures => {
            let mut dense_only = Vec::new();
            if q.query_image.is_some() {
                dense_only.push("query_image");
            }
            if q.k.is_some() {
                dense_only.push("k");
            }
            if q.max_distance.is_some() {
                dense_only.push("max_distance");
            }
            if q.min_score.is_some() {
                dense_only.push("min_score");
            }
            if q.filter.is_some() {
                dense_only.push("filter");
            }
            if q.method_parameters.is_some() {
                dense_only.push("method_parameters");
            }
            if !dense_only.is_empty() {
                return Err(illegal(format!(
                    "Invalid neural query: Target field is a semantic field using a sparse model. [{}] are not supported since they are for the dense model.",
                    dense_only.join(", ")
                )));
            }
            let text = q.query_text.as_deref().ok_or_else(|| {
                illegal("Invalid neural query: Either query_text or query_tokens must be provided")
            })?;
            if text.is_empty() {
                return Err(illegal(
                    "Invalid neural query: query_text field can not be empty",
                ));
            }
            let ns = if let Some(search_analyzer) = semantic_search_analyzer(field)
                && q.model_id.is_none()
            {
                Query::NeuralSparse(NeuralSparseQuery {
                    field: emb_path,
                    query_text: Some(text.to_owned()),
                    model_id: None,
                    analyzer: Some(search_analyzer.to_owned()),
                    boost: q.boost,
                    name: q.name.clone(),
                    ..NeuralSparseQuery::default()
                })
            } else {
                let sparse_provider = sparse_provider
                    .ok_or_else(|| quorix_search::model_unavailable_error(search_model_id))?;
                let key = (search_model_id.to_owned(), text.to_owned());
                let tokens = if let Some(cached) = cache.sparse.get(&key) {
                    cached.clone()
                } else {
                    let mut batch =
                        sparse_provider.encode_sparse(search_model_id, &[text.to_owned()])?;
                    let weights = batch.pop().ok_or_else(|| QuorixError::Internal {
                        reason: "neural provider returned empty sparse encoding batch".to_owned(),
                        caused_by: None,
                    })?;
                    let mut toks: Vec<(String, f32)> = weights
                        .into_iter()
                        .filter(|(_, w)| w.is_finite() && *w > 0.0)
                        .collect();
                    toks.sort_by(|a, b| a.0.cmp(&b.0));
                    cache.sparse.insert(key, toks.clone());
                    toks
                };
                Query::NeuralSparse(NeuralSparseQuery {
                    field: emb_path,
                    query_text: Some(text.to_owned()),
                    model_id: Some(search_model_id.to_owned()),
                    query_tokens: tokens,
                    query_tokens_present: true,
                    boost: q.boost,
                    name: q.name.clone(),
                    ..NeuralSparseQuery::default()
                })
            };
            let wrapped = if chunking {
                Query::Nested(NestedQuery {
                    path: chunks_path,
                    query: Box::new(ns),
                    score_mode: NestedScoreMode::Max,
                    ignore_unmapped: false,
                    inner_hits: None,
                    boost: 1.0,
                })
            } else {
                ns
            };
            Ok((wrapped, 0))
        }
        other => Err(illegal(format!(
            "Failed to rewrite the neural query against the semantic field {}. Expect the embedding field type to be knn_vector or rank_features but found unsupported embedding field type: {other}",
            q.field
        ))),
    }
}

/// Convenience helper returning an [`EmbeddingProvider`] from `explicit` or `neural`.
pub(crate) fn as_embedding_provider(
    explicit: Option<std::sync::Arc<dyn EmbeddingProvider>>,
    neural: Option<std::sync::Arc<dyn NeuralInferenceProvider>>,
) -> Option<Box<dyn EmbeddingProvider>> {
    if let Some(p) = explicit {
        Some(Box::new(ArcEmbedding(p)))
    } else {
        neural.map(|n| Box::new(NeuralEmbeddingAdapter(n)) as Box<dyn EmbeddingProvider>)
    }
}

struct ArcEmbedding(std::sync::Arc<dyn EmbeddingProvider>);

impl EmbeddingProvider for ArcEmbedding {
    fn embed_text(&self, model_id: Option<&str>, text: &str) -> QuorixResult<Vec<f32>> {
        self.0.embed_text(model_id, text)
    }

    fn embed_image(&self, model_id: Option<&str>, image: &str) -> QuorixResult<Vec<f32>> {
        self.0.embed_image(model_id, image)
    }

    fn embed_multimodal(
        &self,
        model_id: Option<&str>,
        text: Option<&str>,
        image: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        self.0.embed_multimodal(model_id, text, image)
    }
}

/// Default [`crate::engine_hooks::SemanticHook`] implementation backed by this module.
pub(crate) struct DefaultSemanticHook;

impl crate::engine_hooks::SemanticHook for DefaultSemanticHook {
    fn transform_mapping(
        &self,
        engine: &crate::engine::SingleNodeEngine,
        index_name: &str,
        body: &[u8],
        cluster_settings: &crate::engine::ClusterSettings,
        cluster_state: Option<&ClusterState>,
        is_create_index: bool,
    ) -> QuorixResult<Option<Vec<u8>>> {
        transform_semantic_mapping(
            index_name,
            body,
            engine.ml_state(),
            cluster_settings,
            cluster_state,
            is_create_index,
        )
    }

    fn query_needs_model_for_mapping(&self, query: &Query, mapping: &IndexMapping) -> bool {
        query_needs_model_for_mapping(query, mapping)
    }

    fn query_needs_dense_embedding_for_mapping(
        &self,
        query: &Query,
        mapping: &IndexMapping,
    ) -> bool {
        query_needs_dense_embedding_for_mapping(query, mapping)
    }

    fn first_neural_model_id(
        &self,
        query: &Query,
        mapping: Option<&IndexMapping>,
    ) -> Option<String> {
        first_neural_model_id(query, mapping)
    }

    fn rewrite_semantic_neural(
        &self,
        engine: &crate::engine::SingleNodeEngine,
        query: &Query,
        mapping: &IndexMapping,
    ) -> QuorixResult<(Query, usize)> {
        let dense = as_embedding_provider(engine.embedding_provider(), engine.neural_provider());
        let sparse = engine.neural_provider();
        let mut cache = SemanticQueryCache::default();
        rewrite_semantic_neural_for_mapping(
            query,
            mapping,
            dense.as_deref(),
            sparse.as_deref(),
            &mut cache,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{
        AliasAction, AliasDefinition, ClusterStateDelta, IndexSettings, IndexUuid,
    };

    #[test]
    fn resolve_semantic_target_index_handles_aliases_and_escaped_mapping() {
        let mut state = ClusterState::empty(IndexUuid::from_bytes([0x10; 16]), "c");
        let idx_uuid = IndexUuid::from_bytes([0x11; 16]);
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid: idx_uuid,
                name: "sem-v1".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        state = state
            .apply_delta_pure(ClusterStateDelta::UpdateAliases {
                actions: vec![AliasAction::Add {
                    index: "sem-v1".to_owned(),
                    alias: "sem-write".to_owned(),
                    definition: AliasDefinition {
                        is_write_index: Some(true),
                        ..AliasDefinition::default()
                    },
                }],
            })
            .expect("alias")
            .next_state;
        assert_eq!(
            resolve_semantic_target_index(&state, "sem-write"),
            Some("sem-v1")
        );

        let ml = MlHttpState::new();
        let settings = ClusterSettings::default();
        let err = transform_semantic_mapping(
            "sem-v1",
            br#"{"mappings":{"properties":{"passage":{"type":"\u0073emantic","model_id":"missing"}}}}"#,
            &ml,
            &settings,
            None,
            true,
        )
        .expect_err("unicode-escaped semantic type must not bypass mapping transformer");
        assert!(err.to_string().contains("missing"), "{err}");

        // Rolling upgrade guard: refuse new options while any cluster node lacks compat attr.
        let mut old_node = quorix_common::ClusterNode {
            id: quorix_common::NodeId::new("old-1").expect("node id"),
            raft_id: 1,
            name: "old-1".to_owned(),
            control_addr: "127.0.0.1:1".to_owned(),
            data_addr: "127.0.0.1:2".to_owned(),
            http_addr: "127.0.0.1:3".to_owned(),
            roles: vec!["data".to_owned()],
            version: "1.2.1".to_owned(),
            attributes: BTreeMap::new(),
            present: true,
            placement_version: 5,
            process_id: String::new(),
        };
        let mixed = state
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: old_node.clone(),
            })
            .expect("join old")
            .next_state;
        for body in [
            br#"{"mappings":{"properties":{"p":{"type":"semantic","model_selection":{"language_option":"ENGLISH","model_type":"DENSE"}}}}}"#.as_slice(),
            br#"{"mappings":{"properties":{"p":{"type":"semantic","model_id":"m1","skip_existing_embedding":true}}}}"#.as_slice(),
            br#"{"mappings":{"properties":{"p":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"fixed_char_length"}]}}}}"#.as_slice(),
            br#"{"mappings":{"properties":{"p":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"fixed_token_length","parameters":{"max_chunk_limit":50}}]}}}}"#.as_slice(),
            br#"{"mappings":{"properties":{"p":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"delimiter","parameters":{"max_chunk_limit":50}}]}}}}"#.as_slice(),
        ] {
            let err = transform_semantic_mapping("sem-v1", body, &ml, &settings, Some(&mixed), true)
                .expect_err("older node must block new semantic option");
            assert!(err.to_string().contains("old-1"), "{err}");
            assert!(err.to_string().contains(COMPAT_SEMANTIC_OPTIONS_ATTR), "{err}");
        }
        // A node that left (`present: false`) must not block forever.
        let departed_state = mixed
            .apply_delta_pure(ClusterStateDelta::NodeLeft {
                node_id: old_node.id.clone(),
            })
            .expect("node left")
            .next_state;
        assert!(
            check_cluster_supports_semantic_option(Some(&departed_state), "max_chunk_limit")
                .is_ok()
        );
        old_node
            .attributes
            .insert(COMPAT_SEMANTIC_OPTIONS_ATTR.to_owned(), "true".to_owned());
        let upgraded = state
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: old_node })
            .expect("join upgraded")
            .next_state;
        assert!(
            check_cluster_supports_semantic_option(Some(&upgraded), "fixed_char_length").is_ok()
        );

        // Omitted `max_chunk_limit` stays unlimited on 1.2.1 chunkers and defaults to 100 on
        // `fixed_char_length`.
        let tok_c = parse_chunkers(
            Some(r#"[{"algorithm":"fixed_token_length","parameters":{"token_limit":10}}]"#),
            true,
        );
        assert_eq!(tok_c[0].max_chunk_limit(), DISABLED_MAX_CHUNK_LIMIT);
        let del_c = parse_chunkers(
            Some(r#"[{"algorithm":"delimiter","parameters":{"delimiter":","}}]"#),
            true,
        );
        assert_eq!(del_c[0].max_chunk_limit(), DISABLED_MAX_CHUNK_LIMIT);
        let chr_c = parse_chunkers(
            Some(r#"[{"algorithm":"fixed_char_length","parameters":{"char_limit":10}}]"#),
            true,
        );
        assert_eq!(chr_c[0].max_chunk_limit(), DEFAULT_MAX_CHUNK_LIMIT);
    }

    #[test]
    fn mixed_object_and_dotted_semantic_mapping_stay_under_same_parent() {
        let mut root_props = json!({
            "a": { "properties": { "b": { "type": "text" } } },
            "a.c": { "type": "semantic", "model_id": "m-dense" }
        })
        .as_object()
        .expect("object")
        .clone();
        set_semantic_info_field(
            &mut root_props,
            "a.c",
            None,
            json!({ "properties": { "embedding": { "type": "knn_vector" } } }),
            None,
            None,
        );
        assert!(
            !root_props.contains_key("a.c"),
            "a.c must move under a.properties: {root_props:?}"
        );
        let a_props = root_props["a"]["properties"].as_object().expect("a.props");
        assert_eq!(a_props["b"]["type"], "text");
        assert_eq!(a_props["c"]["type"], "semantic");
        assert_eq!(
            a_props["c_semantic_info"]["properties"]["embedding"]["type"],
            "knn_vector"
        );

        let mut nested_props = json!({
            "a": { "properties": { "x": { "type": "keyword" } } },
            "a.b.c": { "type": "semantic", "model_id": "m-dense" }
        })
        .as_object()
        .expect("object")
        .clone();
        set_semantic_info_field(
            &mut nested_props,
            "a.b.c",
            None,
            json!({ "properties": { "embedding": { "type": "knn_vector" } } }),
            None,
            None,
        );
        assert!(!nested_props.contains_key("a.b.c"), "{nested_props:?}");
        let nb = nested_props["a"]["properties"]["b"]["properties"]
            .as_object()
            .expect("a.b.props");
        assert_eq!(nb["c"]["type"], "semantic");
        assert!(nb.contains_key("c_semantic_info"));
    }

    #[test]
    fn fixed_char_length_handles_surrogates_without_duplicating_and_trips_breaker() {
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(None, &mut res);
        assert_eq!(
            chunk_fixed_chars("😀ab", 1, 0.0, DISABLED_MAX_CHUNK_LIMIT, 1, &mut b).unwrap(),
            vec!["😀", "a", "b"]
        );
        assert_eq!(
            chunk_fixed_chars("😀ab", 2, 0.5, DISABLED_MAX_CHUNK_LIMIT, 1, &mut b).unwrap(),
            vec!["😀", "ab"]
        );
        assert_eq!(
            chunk_fixed_chars("a😀b😀c😀d", 5, 0.2, DISABLED_MAX_CHUNK_LIMIT, 1, &mut b).unwrap(),
            vec!["a😀b😀", "😀c😀", "d"]
        );
        assert_eq!(
            chunk_fixed_chars("abcdefghijklm", 3, 0.0, 2, 1, &mut b).unwrap(),
            vec!["abc", "defghijklm"]
        );

        let breakers = quorix_common::CircuitBreakerRegistry::with_batch_size(
            quorix_common::BreakerLimits {
                parent: 1024 * 1024,
                request: 1024 * 1024,
                in_flight_requests: 1024 * 1024,
                fielddata: 1024 * 1024,
                knn: 1024 * 1024,
                script: 1024 * 1024,
            },
            0,
        );
        // 1. fixed_char_length unlimited on 10 MiB trips breaker.
        let big = "x".repeat(10 * 1024 * 1024);
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let err = chunk_fixed_chars(&big, 1, 0.0, DISABLED_MAX_CHUNK_LIMIT, 1, &mut b)
            .expect_err("10 MiB text with char_limit=1 and unlimited chunks must trip breaker");
        assert_eq!(err.status_code(), 429, "{err}");

        // 1b. fixed_char_length char_limit=1, max_chunk_limit=1 on 10 MiB reserves the remainder.
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let err = chunk_fixed_chars(&big, 1, 0.0, 1, 1, &mut b)
            .expect_err("10 MiB remainder chunk must trip breaker before copying");
        assert_eq!(err.status_code(), 429, "{err}");

        // 2. delimiter unlimited trips breaker.
        let delim_big = "a,".repeat(10_000);
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let err = apply_chunkers(
            &delim_big,
            &[ChunkerSpec::Delimiter {
                delimiter: ",".to_owned(),
                max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
            }],
            &mut b,
        )
        .expect_err("delimiter with unlimited chunks must trip breaker");
        assert_eq!(err.status_code(), 429, "{err}");

        // 3. fixed_token_length unlimited trips breaker before allocating tokens.
        let tok_big = "a ".repeat(10_000);
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let err = apply_chunkers(
            &tok_big,
            &[ChunkerSpec::FixedTokenLength {
                token_limit: 1,
                overlap_rate: 0.0,
                max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
            }],
            &mut b,
        )
        .expect_err("fixed_token_length with unlimited chunks must trip breaker");
        assert_eq!(err.status_code(), 429, "{err}");

        // 4. Chain of chunkers where each piece is small individually still trips the shared
        // breaker.
        let piece = (0..100).map(|_| "w").collect::<Vec<_>>().join(",");
        let chain_text = (0..100)
            .map(|_| piece.as_str())
            .collect::<Vec<_>>()
            .join(";");
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let err = apply_chunkers(
            &chain_text,
            &[
                ChunkerSpec::Delimiter {
                    delimiter: ";".to_owned(),
                    max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
                },
                ChunkerSpec::Delimiter {
                    delimiter: ",".to_owned(),
                    max_chunk_limit: DISABLED_MAX_CHUNK_LIMIT,
                },
            ],
            &mut b,
        )
        .expect_err("chained chunkers exceeding breaker across whole field must return 429");
        assert_eq!(err.status_code(), 429, "{err}");

        // 5. Many array elements sharing one batch budget trip the breaker before allocating 50 MB.
        let elem = "a".repeat(200);
        let mut res = Vec::new();
        let mut b = ChunkBudget::new(Some(&breakers), &mut res);
        let mut tripped = None;
        for _ in 0..1_000 {
            if let Err(err) = chunk_fixed_chars(&elem, 1, 0.0, DISABLED_MAX_CHUNK_LIMIT, 1, &mut b)
            {
                tripped = Some(err);
                break;
            }
        }
        let err = tripped.expect("1000 array elements must trip the shared batch breaker");
        assert_eq!(err.status_code(), 429, "{err}");

        // 6. Reuse check verifies embedding presence and dense dimension from the mapping.
        let spec_dense = SemanticFieldSpec {
            mapping_path: "p".to_owned(),
            info_full_path: "p_semantic_info".to_owned(),
            info_leaf: "p_semantic_info".to_owned(),
            model_id: "m1".to_owned(),
            chunking_enabled: true,
            skip_existing_embedding: true,
            expected_embedding: ExpectedEmbedding::Dense(2),
            chunkers: Vec::new(),
            prune_type: "max_ratio".to_owned(),
            prune_ratio: None,
        };
        let make_info = |chunks: Vec<IngestValue>| {
            IngestValue::Object(BTreeMap::from([
                (
                    "model".to_owned(),
                    IngestValue::Object(BTreeMap::from([(
                        "id".to_owned(),
                        IngestValue::Str("m1".to_owned()),
                    )])),
                ),
                ("chunks".to_owned(), IngestValue::Array(chunks)),
            ]))
        };
        let make_chunk = |text: &str, emb: Option<IngestValue>| {
            let mut m = BTreeMap::from([("text".to_owned(), IngestValue::Str(text.to_owned()))]);
            if let Some(e) = emb {
                m.insert("embedding".to_owned(), e);
            }
            IngestValue::Object(m)
        };
        let good = make_info(vec![make_chunk(
            "hi",
            Some(IngestValue::Array(vec![
                IngestValue::Float(1.0),
                IngestValue::Int(0),
            ])),
        )]);
        let missing_emb = make_info(vec![make_chunk("hi", None)]);
        let wrong_dim = make_info(vec![make_chunk(
            "hi",
            Some(IngestValue::Array(vec![IngestValue::Float(1.0)])),
        )]);
        assert!(info_matches_spec(&good, &spec_dense));
        assert!(!info_matches_spec(&missing_emb, &spec_dense));
        assert!(!info_matches_spec(&wrong_dim, &spec_dense));

        // 7. Skipped array slots align with `null` instead of `{}`.
        let mut root = BTreeMap::new();
        set_ingest_at_path(
            &mut root,
            &[
                PathSeg::Key("p_semantic_info".to_owned()),
                PathSeg::Index(1),
            ],
            IngestValue::Str("info".to_owned()),
        );
        set_ingest_at_path(
            &mut root,
            &[
                PathSeg::Key("p_semantic_info".to_owned()),
                PathSeg::Index(2),
            ],
            IngestValue::Null,
        );
        assert_eq!(
            root.get("p_semantic_info"),
            Some(&IngestValue::Array(vec![
                IngestValue::Null,
                IngestValue::Str("info".to_owned()),
                IngestValue::Null,
            ]))
        );
    }

    #[test]
    fn embedding_whole_numbers_serialize_as_floats_and_top_k_ties_are_deterministic() {
        let mut buf = Vec::new();
        float_vec_to_ingest(vec![1.0, 0.0, -0.0, 1.5]).write_json(&mut buf);
        assert_eq!(buf, b"[1.0,0.0,-0.0,1.5]");

        let mut sparse_buf = Vec::new();
        sparse_map_to_ingest(HashMap::from([("tok".to_owned(), 1.0_f32)]))
            .write_json(&mut sparse_buf);
        assert_eq!(sparse_buf, br#"{"tok":1.0}"#);

        let raw: HashMap<String, f32> = ["alpha", "beta", "gamma", "delta"]
            .into_iter()
            .map(|k| (k.to_owned(), 1.5_f32))
            .collect();
        for _ in 0..16 {
            let pruned = prune_sparse_map(raw.clone(), Some("top_k"), Some(2.0));
            let mut keys: Vec<String> = pruned.into_keys().collect();
            keys.sort();
            assert_eq!(keys, vec!["alpha", "beta"]);

            let alpha_pruned = prune_sparse_map(raw.clone(), Some("alpha_mass"), Some(0.5));
            let mut alpha_keys: Vec<String> = alpha_pruned.into_keys().collect();
            alpha_keys.sort();
            assert_eq!(alpha_keys, vec!["alpha", "beta"]);
        }
    }
}
