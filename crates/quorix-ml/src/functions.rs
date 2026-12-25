//! Built-in OpenSearch 3.10.1 connector `pre_process_function` / `post_process_function`
//! handlers plus sandboxed Painless script evaluation for custom functions.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{CausedBy, QuorixError, QuorixResult};
use quorix_search::quorix_painless::{
    DefValue, ScriptArena, ScriptContext, Tier0Inputs, Tier0Vm, ValueTag, compile_tier0,
};
use serde_json::{Map, Value, json};

use crate::connector::extract_jsonpath;

/// Default instruction fuel cap for connector pre/post-process Painless scripts.
const CONNECTOR_SCRIPT_FUEL_LIMIT: i64 = 5_000_000;
const MAX_JSON_DEPTH: usize = 64;
const MAX_SCRIPT_OUTPUT_NODES: usize = 100_000;

fn ml_exception(reason: impl Into<String>, caused_by: Option<CausedBy>) -> QuorixError {
    QuorixError::Typed {
        status: 500,
        error_type: "m_l_exception".to_owned(),
        reason: reason.into(),
        caused_by: caused_by.map(Box::new),
    }
}

fn path_not_found(reason: impl Into<String>) -> CausedBy {
    CausedBy::new("path_not_found_exception", reason)
}

/// Applies `pre_process_function` (built-in name or Painless script) to produce the parameter
/// map fed into URL, header, and `request_body` templates.
///
/// When `spec` is `None`, common input aliases (`texts`, `input`, `text_docs`) are normalized so
/// simple templates such as `{"texts": ${parameters.texts}}` work directly without boilerplate.
pub fn apply_pre_process(
    spec: Option<&str>,
    base_parameters: &BTreeMap<String, Value>,
    runtime_input: &BTreeMap<String, Value>,
) -> QuorixResult<BTreeMap<String, Value>> {
    let mut merged = base_parameters.clone();
    for (k, v) in runtime_input {
        merged.insert(k.clone(), v.clone());
    }

    let Some(raw_spec) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        normalize_default_input_params(&mut merged);
        return Ok(merged);
    };

    if raw_spec.starts_with("connector.pre_process.") {
        apply_builtin_pre_process(raw_spec, &mut merged)?;
        return Ok(merged);
    }

    // Custom Painless script: receives `params` map containing runtime inputs and base parameters.
    let script_out = eval_connector_painless(raw_spec, &Value::Object(map_to_json(&merged)))?;
    let parsed = match script_out {
        Value::String(s) => serde_json::from_str::<Value>(&s).map_err(|err| {
            ml_exception(
                format!("pre_process_function returned invalid JSON: {err}"),
                None,
            )
        })?,
        other => other,
    };
    if let Some(obj) = parsed.as_object() {
        if let Some(Value::Object(p)) = obj.get("parameters") {
            for (k, v) in p {
                merged.insert(k.clone(), v.clone());
            }
        } else {
            for (k, v) in obj {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(merged)
}

/// Applies `pre_process_function` for a `TEXT_SIMILARITY` (rerank) connector invocation,
/// matching OpenSearch `ConnectorUtils.processMLInput` and `MLInput.toXContent`.
///
/// Unlike `TEXT_DOCS` embeddings, `TEXT_SIMILARITY` has no implicit default when
/// `pre_process_function` is absent and fails with HTTP 400 `illegal_argument_exception`.
pub fn apply_rerank_pre_process(
    spec: Option<&str>,
    base_parameters: &BTreeMap<String, Value>,
    query_text: &str,
    text_docs: &[String],
) -> QuorixResult<BTreeMap<String, Value>> {
    if text_docs.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "No text documents were provided".to_owned(),
        });
    }
    let Some(raw_spec) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(QuorixError::IllegalArgument {
            reason: "pre_process_function not defined in connector".to_owned(),
        });
    };

    let docs_arr = Value::Array(text_docs.iter().map(|d| Value::String(d.clone())).collect());
    let mut merged = base_parameters.clone();

    if raw_spec.starts_with("connector.pre_process.") {
        match raw_spec {
            "connector.pre_process.cohere.rerank" | "connector.pre_process.default.rerank" => {
                merged.insert("query".to_owned(), Value::String(query_text.to_owned()));
                merged.insert("documents".to_owned(), docs_arr);
                merged.insert("top_n".to_owned(), json!(text_docs.len()));
                return Ok(merged);
            }
            "connector.pre_process.bedrock.rerank" => {
                let queries = json!([{
                    "textQuery": { "text": query_text },
                    "type": "TEXT"
                }]);
                let sources: Vec<Value> = text_docs
                    .iter()
                    .map(|doc| {
                        json!({
                            "inlineDocumentSource": {
                                "textDocument": { "text": doc },
                                "type": "TEXT"
                            },
                            "type": "INLINE"
                        })
                    })
                    .collect();
                merged.insert("queries".to_owned(), queries);
                merged.insert("sources".to_owned(), Value::Array(sources));
                merged.insert("numberOfResults".to_owned(), json!(text_docs.len()));
                return Ok(merged);
            }
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "This pre_process_function [{other}] can only support its expected input dataset"
                    ),
                });
            }
        }
    }

    // Custom Painless script receives `MLInput.toXContent` fields for TEXT_SIMILARITY.
    let mut script_params = base_parameters.clone();
    script_params.insert("algorithm".to_owned(), json!("TEXT_SIMILARITY"));
    script_params.insert(
        "query_text".to_owned(),
        Value::String(query_text.to_owned()),
    );
    script_params.insert("text_docs".to_owned(), docs_arr);
    let script_out =
        eval_connector_painless(raw_spec, &Value::Object(map_to_json(&script_params)))?;
    let parsed = match script_out {
        Value::String(s) => serde_json::from_str::<Value>(&s).map_err(|err| {
            ml_exception(
                format!("pre_process_function returned invalid JSON: {err}"),
                None,
            )
        })?,
        other => other,
    };
    if let Some(obj) = parsed.as_object() {
        let source = obj
            .get("parameters")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        for (k, v) in source {
            merged.insert(k.clone(), v.clone());
        }
    }
    Ok(merged)
}

/// Extracts `TEXT_SIMILARITY` rerank scores from a connector response output, matching
/// OpenSearch `MLCommonsClientAccessor.inferenceSimilarity` and `RescoringRerankProcessor`.
pub fn extract_similarity_scores(
    output: Option<&Value>,
    has_post_process: bool,
    connector_id: &str,
    expected_len: usize,
) -> QuorixResult<Vec<f32>> {
    let missing_response_err = || {
        QuorixError::Typed {
        status: 500,
        error_type: "illegal_state_exception".to_owned(),
        reason: "The remote model response is missing the required 'response' key. Ensure the connector's post_process_function returns: {\"response\": [[float, float, ...], ...]}".to_owned(),
        caused_by: None,
    }
    };

    let scores = if !has_post_process {
        output
            .and_then(extract_nested_response_scores)
            .ok_or_else(missing_response_err)?
    } else {
        output
            .and_then(|v| {
                crate::connector::extract_rerank_scores(v)
                    .or_else(|| extract_nested_response_scores(v))
            })
            .ok_or_else(|| {
                ml_exception(
                    format!(
                        "Fail to execute PREDICT in connector [{connector_id}]: response did not contain rerank scores"
                    ),
                    None,
                )
            })?
    };

    if scores.len() != expected_len {
        return Err(QuorixError::Typed {
            status: 500,
            error_type: "illegal_state_exception".to_owned(),
            reason: "scores and hits are not the same length".to_owned(),
            caused_by: None,
        });
    }
    Ok(scores.into_iter().map(|s| s as f32).collect())
}

fn extract_nested_response_scores(value: &Value) -> Option<Vec<f64>> {
    let obj = value.as_object()?;
    let resp = obj
        .get("dataAsMap")
        .and_then(Value::as_object)
        .and_then(|m| m.get("response"))
        .or_else(|| obj.get("response"))?
        .as_array()?;
    resp.iter()
        .map(|entry| {
            let num = match entry {
                Value::Array(inner) => inner.first()?.as_f64()?,
                other => other.as_f64()?,
            };
            (num.is_finite() && (num as f32).is_finite()).then_some(num)
        })
        .collect()
}

/// Applies `post_process_function` (built-in name, JSONPath expression, or Painless script) to a
/// remote HTTP 2xx response body.
pub fn apply_post_process(
    spec: Option<&str>,
    raw_json: Option<&Value>,
    raw_body: &[u8],
) -> QuorixResult<Option<Value>> {
    let Some(raw_spec) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(raw_json.cloned());
    };

    let Some(json) = raw_json else {
        let preview = String::from_utf8_lossy(&raw_body[..raw_body.len().min(200)]);
        return Err(ml_exception(
            "Fail to execute PREDICT in connector",
            Some(path_not_found(format!(
                "Expected JSON response for post_process_function [{raw_spec}] but found non-JSON payload: {preview}"
            ))),
        ));
    };

    if raw_spec.starts_with("connector.post_process.") {
        return apply_builtin_post_process(raw_spec, json).map(Some);
    }

    if raw_spec == "$" || raw_spec.starts_with("$.") || raw_spec.starts_with("$[") {
        return extract_jsonpath(json, raw_spec).map(Some).ok_or_else(|| {
            ml_exception(
                "Fail to execute PREDICT in connector",
                Some(path_not_found(format!("No results for path: {raw_spec}"))),
            )
        });
    }

    // Custom Painless script.
    let script_out = eval_connector_painless(raw_spec, json)?;
    let parsed = match script_out {
        Value::String(s) => serde_json::from_str::<Value>(&s).map_err(|err| {
            ml_exception(
                format!("post_process_function returned invalid JSON: {err}"),
                None,
            )
        })?,
        other => other,
    };
    Ok(Some(parsed))
}

fn map_to_json(m: &BTreeMap<String, Value>) -> Map<String, Value> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn extract_texts_input(params: &BTreeMap<String, Value>) -> Option<Vec<Value>> {
    for key in ["text_docs", "texts", "input"] {
        if let Some(val) = params.get(key) {
            match val {
                Value::Array(arr) => return Some(arr.clone()),
                Value::String(s) => return Some(vec![Value::String(s.clone())]),
                _ => {}
            }
        }
    }
    if let Some(Value::String(s)) = params.get("text") {
        return Some(vec![Value::String(s.clone())]);
    }
    None
}

fn normalize_default_input_params(params: &mut BTreeMap<String, Value>) {
    if let Some(texts) = extract_texts_input(params) {
        params
            .entry("text_docs".to_owned())
            .or_insert_with(|| Value::Array(texts.clone()));
        params
            .entry("texts".to_owned())
            .or_insert_with(|| Value::Array(texts.clone()));
        params
            .entry("input".to_owned())
            .or_insert_with(|| Value::Array(texts));
    }
}

fn apply_builtin_pre_process(name: &str, params: &mut BTreeMap<String, Value>) -> QuorixResult<()> {
    match name {
        "connector.pre_process.default.embedding"
        | "connector.pre_process.openai.embedding"
        | "connector.pre_process.bedrock.embedding" => {
            let texts =
                extract_texts_input(params).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("pre_process_function [{name}] requires [text_docs] input"),
                })?;
            params.insert("text_docs".to_owned(), Value::Array(texts.clone()));
            params.insert("input".to_owned(), Value::Array(texts.clone()));
            if let Some(first) = texts.first() {
                params
                    .entry("inputText".to_owned())
                    .or_insert_with(|| first.clone());
            }
            Ok(())
        }
        "connector.pre_process.cohere.embedding" => {
            let texts =
                extract_texts_input(params).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("pre_process_function [{name}] requires [text_docs] input"),
                })?;
            params.insert("texts".to_owned(), Value::Array(texts));
            Ok(())
        }
        "connector.pre_process.cohere.rerank" | "connector.pre_process.default.rerank" => {
            if let (Some(q), Some(Value::Array(docs))) = (
                params.get("query_text").cloned(),
                params.get("text_docs").cloned(),
            ) {
                params.insert("query".to_owned(), q);
                params.insert("top_n".to_owned(), json!(docs.len()));
                params.insert("documents".to_owned(), Value::Array(docs));
                params.remove("query_text");
                params.remove("text_docs");
            } else if let Some(docs) = params.get("documents").cloned() {
                params
                    .entry("documents_json".to_owned())
                    .or_insert_with(|| docs.clone());
                params.insert("documents".to_owned(), docs);
            } else {
                return Err(QuorixError::IllegalArgument {
                    reason: "This pre_process_function can only support TextSimilarityInputDataSet"
                        .to_owned(),
                });
            }
            Ok(())
        }
        "connector.pre_process.bedrock.rerank" => {
            let Some(query_text) = params
                .remove("query_text")
                .and_then(|v| v.as_str().map(str::to_owned))
            else {
                return Err(QuorixError::IllegalArgument {
                    reason: "This pre_process_function can only support TextSimilarityInputDataSet"
                        .to_owned(),
                });
            };
            let Some(Value::Array(docs)) = params.remove("text_docs") else {
                return Err(QuorixError::IllegalArgument {
                    reason: "This pre_process_function can only support TextSimilarityInputDataSet"
                        .to_owned(),
                });
            };
            let queries = json!([{
                "textQuery": { "text": query_text },
                "type": "TEXT"
            }]);
            let sources: Vec<Value> = docs
                .iter()
                .map(|doc| {
                    json!({
                        "inlineDocumentSource": {
                            "textDocument": { "text": doc },
                            "type": "TEXT"
                        },
                        "type": "INLINE"
                    })
                })
                .collect();
            params.insert("queries".to_owned(), queries);
            params.insert("sources".to_owned(), Value::Array(sources));
            params.insert("numberOfResults".to_owned(), json!(docs.len()));
            Ok(())
        }
        "connector.pre_process.bedrock.multimodal_embedding" => {
            if let Some(t) = params.get("text").cloned() {
                params.entry("inputText".to_owned()).or_insert(t);
            }
            if let Some(img) = params.get("image").cloned() {
                params.entry("inputImage".to_owned()).or_insert(img);
            }
            Ok(())
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!("unknown built-in pre_process_function [{other}]"),
        }),
    }
}

fn apply_builtin_post_process(name: &str, json: &Value) -> QuorixResult<Value> {
    match name {
        "connector.post_process.cohere.embedding" => {
            let embeddings = json
                .get("embeddings")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ml_exception(
                        "Fail to execute PREDICT in connector",
                        Some(path_not_found(
                            "Expected to find an object with property ['embeddings'] in path $",
                        )),
                    )
                })?;
            if embeddings.is_empty() {
                return Err(QuorixError::Typed {
                    status: 500,
                    error_type: "null_pointer_exception".to_owned(),
                    reason: "Cannot invoke \"java.util.List.iterator()\" because \"tensorsList\" is null".to_owned(),
                    caused_by: None,
                });
            }
            Ok(Value::Array(embeddings.clone()))
        }
        "connector.post_process.openai.embedding" => {
            let data = json.get("data").and_then(Value::as_array).ok_or_else(|| {
                ml_exception(
                    "Fail to execute PREDICT in connector",
                    Some(path_not_found(
                        "Expected to find an object with property ['data'] in path $",
                    )),
                )
            })?;
            if data.is_empty() {
                return Err(QuorixError::Typed {
                    status: 500,
                    error_type: "null_pointer_exception".to_owned(),
                    reason: "Cannot invoke \"java.util.List.iterator()\" because \"tensorsList\" is null".to_owned(),
                    caused_by: None,
                });
            }
            let mut indexed: Vec<(usize, Value)> = Vec::with_capacity(data.len());
            let mut seen = vec![false; data.len()];
            let any_explicit_index = data.iter().any(|item| item.get("index").is_some());
            for (pos, item) in data.iter().enumerate() {
                let idx = if any_explicit_index {
                    item.get("index")
                        .and_then(Value::as_u64)
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            ml_exception(
                                "Fail to execute PREDICT in connector",
                                Some(path_not_found(
                                    "Expected valid integer ['index'] on every item in path $.data[*]",
                                )),
                            )
                        })?
                } else {
                    pos
                };
                if idx >= data.len() || seen[idx] {
                    return Err(ml_exception(
                        format!(
                            "Fail to execute PREDICT in connector: invalid or duplicate embedding index [{idx}] for batch size {}",
                            data.len()
                        ),
                        None,
                    ));
                }
                seen[idx] = true;
                let emb = item.get("embedding").cloned().ok_or_else(|| {
                    ml_exception(
                        "Fail to execute PREDICT in connector",
                        Some(path_not_found(
                            "Expected to find an object with property ['embedding'] in path $.data[*]",
                        )),
                    )
                })?;
                indexed.push((idx, emb));
            }
            indexed.sort_by_key(|(idx, _)| *idx);
            Ok(Value::Array(
                indexed.into_iter().map(|(_, emb)| emb).collect(),
            ))
        }
        "connector.post_process.bedrock.embedding"
        | "connector.post_process.bedrock.multimodal_embedding" => {
            if let Some(emb) = json.get("embedding") {
                return Ok(Value::Array(vec![emb.clone()]));
            }
            if let Some(embs) = json.get("embeddings").and_then(Value::as_array) {
                return Ok(Value::Array(embs.clone()));
            }
            Err(ml_exception(
                "Fail to execute PREDICT in connector",
                Some(path_not_found(
                    "Expected to find property ['embedding'] or ['embeddings'] in path $",
                )),
            ))
        }
        "connector.post_process.default.embedding" => {
            if let Some(arr) = json.as_array() {
                return Ok(Value::Array(arr.clone()));
            }
            if let Some(embs) = json.get("embeddings").and_then(Value::as_array) {
                return Ok(Value::Array(embs.clone()));
            }
            if let Some(emb) = json.get("embedding") {
                return Ok(Value::Array(vec![emb.clone()]));
            }
            if let Some(data) = json.get("data").and_then(Value::as_array) {
                let out: Option<Vec<Value>> =
                    data.iter().map(|d| d.get("embedding").cloned()).collect();
                if let Some(v) = out {
                    return Ok(Value::Array(v));
                }
            }
            Err(ml_exception(
                "Fail to execute PREDICT in connector",
                Some(path_not_found(
                    "Expected embedding array in connector response",
                )),
            ))
        }
        "connector.post_process.cohere.rerank" => {
            let results = json
                .get("results")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ml_exception(
                        "Fail to execute PREDICT in connector",
                        Some(path_not_found(
                            "Expected to find an object with property ['results'] in path $",
                        )),
                    )
                })?;
            parse_rerank_results_array(results, "relevance_score")
        }
        "connector.post_process.default.rerank" => {
            let results = json.as_array().ok_or_else(|| {
                ml_exception(
                    "Fail to execute PREDICT in connector",
                    Some(path_not_found("Expected JSON array in path $[*]")),
                )
            })?;
            parse_rerank_results_array(results, "relevance_score")
        }
        "connector.post_process.bedrock.rerank" => {
            let results = json
                .get("results")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ml_exception(
                        "Fail to execute PREDICT in connector",
                        Some(path_not_found(
                            "Expected to find an object with property ['results'] in path $",
                        )),
                    )
                })?;
            parse_rerank_results_array(results, "relevanceScore")
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!("unknown built-in post_process_function [{other}]"),
        }),
    }
}

fn parse_rerank_results_array(results: &[Value], score_field: &str) -> QuorixResult<Value> {
    let mut scores = vec![Value::Null; results.len()];
    let mut seen = vec![false; results.len()];
    for item in results {
        let idx = item
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| {
                ml_exception(
                    "Fail to execute PREDICT in connector",
                    Some(path_not_found(
                        "Expected valid integer ['index'] on every rerank result item",
                    )),
                )
            })?;
        if idx >= results.len() || seen[idx] {
            return Err(ml_exception(
                format!(
                    "Fail to execute PREDICT in connector: invalid or duplicate rerank index [{idx}] for batch size {}",
                    results.len()
                ),
                None,
            ));
        }
        seen[idx] = true;
        let score = item.get(score_field).cloned().ok_or_else(|| {
            ml_exception(
                "Fail to execute PREDICT in connector",
                Some(path_not_found(format!(
                    "Expected to find {score_field} in rerank result item"
                ))),
            )
        })?;
        let num = score.as_f64().ok_or_else(|| {
            ml_exception(
                "Fail to execute PREDICT in connector: rerank score must be a finite number",
                None,
            )
        })?;
        if !num.is_finite() || !(num as f32).is_finite() {
            return Err(ml_exception(
                "Fail to execute PREDICT in connector: rerank score is non-finite or overflows f32",
                None,
            ));
        }
        scores[idx] = score;
    }
    Ok(Value::Array(scores))
}

/// Evaluates a sandboxed Painless script with `params` bound to `params_json`.
pub fn eval_connector_painless(source: &str, params_json: &Value) -> QuorixResult<Value> {
    let compiled =
        compile_tier0(source, ScriptContext::PainlessTest).map_err(|err| QuorixError::Typed {
            status: 400,
            error_type: "script_exception".to_owned(),
            reason: format!("failed to compile connector Painless script: {err}"),
            caused_by: None,
        })?;
    let mut arena = ScriptArena::with_default_limits().with_large_strings();
    let params_val = json_to_def(&mut arena, params_json, 0)?;
    let inputs = Tier0Inputs::new().with_params(params_val);
    let vm = Tier0Vm::default().with_fuel(CONNECTOR_SCRIPT_FUEL_LIMIT);
    let output = vm
        .execute(&compiled, &mut arena, &inputs)
        .map_err(|err| ml_exception(format!("connector Painless script failed: {err:?}"), None))?;
    let mut remaining_nodes = MAX_SCRIPT_OUTPUT_NODES;
    def_to_json(&arena, output.value, 0, &mut remaining_nodes)
}

fn json_to_def(arena: &mut ScriptArena, value: &Value, depth: usize) -> QuorixResult<DefValue> {
    if depth > MAX_JSON_DEPTH {
        return Err(ml_exception("connector script JSON nesting too deep", None));
    }
    match value {
        Value::Null => Ok(DefValue::null()),
        Value::Bool(b) => Ok(DefValue::from_bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(DefValue::from_i64(i))
            } else if let Some(f) = n.as_f64() {
                Ok(DefValue::from_f64(f))
            } else {
                Err(ml_exception(
                    "unsupported JSON number in connector script",
                    None,
                ))
            }
        }
        Value::String(s) => arena
            .alloc_str(s)
            .map_err(|err| ml_exception(format!("connector script string limit: {err:?}"), None)),
        Value::Array(items) => {
            let list = arena.alloc_list().map_err(|err| {
                ml_exception(format!("connector script arena error: {err:?}"), None)
            })?;
            let handle = list
                .as_chunk_ref()
                .ok_or_else(|| ml_exception("allocated list missing handle", None))?;
            for item in items {
                let dv = json_to_def(arena, item, depth + 1)?;
                arena.list_push(handle, dv).map_err(|err| {
                    ml_exception(format!("connector script list error: {err:?}"), None)
                })?;
            }
            Ok(list)
        }
        Value::Object(map) => {
            let m = arena.alloc_map().map_err(|err| {
                ml_exception(format!("connector script arena error: {err:?}"), None)
            })?;
            let handle = m
                .as_chunk_ref()
                .ok_or_else(|| ml_exception("allocated map missing handle", None))?;
            for (k, v) in map {
                let kd = arena.alloc_str(k).map_err(|err| {
                    ml_exception(format!("connector script string limit: {err:?}"), None)
                })?;
                let vd = json_to_def(arena, v, depth + 1)?;
                arena.map_insert(handle, kd, vd).map_err(|err| {
                    ml_exception(format!("connector script map error: {err:?}"), None)
                })?;
            }
            Ok(m)
        }
    }
}

fn def_to_json(
    arena: &ScriptArena,
    value: DefValue,
    depth: usize,
    remaining_nodes: &mut usize,
) -> QuorixResult<Value> {
    if depth > MAX_JSON_DEPTH {
        return Err(ml_exception(
            "connector script output nesting too deep",
            None,
        ));
    }
    if *remaining_nodes == 0 {
        return Err(ml_exception(
            "connector script output exceeded maximum node count",
            None,
        ));
    }
    *remaining_nodes -= 1;
    match value.tag() {
        ValueTag::Null => Ok(Value::Null),
        ValueTag::Bool => Ok(Value::Bool(value.as_bool().unwrap_or(false))),
        ValueTag::I32 | ValueTag::I64 => Ok(json!(value.as_i64().unwrap_or(0))),
        ValueTag::F64 => {
            let f = value.as_f64().unwrap_or(0.0);
            if !f.is_finite() {
                return Err(ml_exception(
                    "connector script returned non-finite floating-point value",
                    None,
                ));
            }
            let num = serde_json::Number::from_f64(f).ok_or_else(|| {
                ml_exception(
                    "connector script returned invalid floating-point value",
                    None,
                )
            })?;
            Ok(Value::Number(num))
        }
        ValueTag::Str => {
            let handle = value
                .as_chunk_ref()
                .ok_or_else(|| ml_exception("script string missing handle", None))?;
            let s = arena
                .get_str(handle)
                .ok_or_else(|| ml_exception("script string handle invalid", None))?;
            Ok(Value::String(s.to_owned()))
        }
        ValueTag::List => {
            let handle = value
                .as_chunk_ref()
                .ok_or_else(|| ml_exception("script list missing handle", None))?;
            let len = arena
                .list_len(handle)
                .ok_or_else(|| ml_exception("script list handle invalid", None))?;
            let mut out = Vec::with_capacity(len as usize);
            for i in 0..len {
                let item = arena
                    .list_get(handle, i)
                    .ok_or_else(|| ml_exception("script list index invalid", None))?;
                out.push(def_to_json(arena, item, depth + 1, remaining_nodes)?);
            }
            Ok(Value::Array(out))
        }
        ValueTag::Map => {
            let handle = value
                .as_chunk_ref()
                .ok_or_else(|| ml_exception("script map missing handle", None))?;
            let mut out = Map::new();
            let entries = arena
                .map_entries(handle)
                .ok_or_else(|| ml_exception("script map handle invalid", None))?;
            for (k, v) in entries {
                let key = match k.tag() {
                    ValueTag::Str => k
                        .as_chunk_ref()
                        .and_then(|h| arena.get_str(h))
                        .unwrap_or("")
                        .to_owned(),
                    _ => def_to_json(arena, k, depth + 1, remaining_nodes)?.to_string(),
                };
                out.insert(key, def_to_json(arena, v, depth + 1, remaining_nodes)?);
            }
            Ok(Value::Object(out))
        }
        other => Err(ml_exception(
            format!("unsupported connector script return type [{other:?}]"),
            None,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_embedding_post_process_rejects_bad_indices() {
        let dup = json!({
            "data": [
                { "index": 0, "embedding": [1.0] },
                { "index": 0, "embedding": [2.0] }
            ]
        });
        assert!(
            apply_builtin_post_process("connector.post_process.openai.embedding", &dup).is_err()
        );

        let oob = json!({
            "data": [
                { "index": 0, "embedding": [1.0] },
                { "index": 5, "embedding": [2.0] }
            ]
        });
        assert!(
            apply_builtin_post_process("connector.post_process.openai.embedding", &oob).is_err()
        );

        let mixed = json!({
            "data": [
                { "index": 1, "embedding": [1.0] },
                { "embedding": [2.0] }
            ]
        });
        assert!(
            apply_builtin_post_process("connector.post_process.openai.embedding", &mixed).is_err()
        );
    }

    #[test]
    fn rerank_post_process_rejects_duplicate_oob_and_overflow() {
        for bad in [
            json!({ "results": [{ "index": 0, "relevance_score": 0.5 }, { "index": 0, "relevance_score": 0.9 }] }),
            json!({ "results": [{ "index": 0, "relevance_score": 0.5 }, { "index": 4, "relevance_score": 0.9 }] }),
            json!({ "results": [{ "index": 0, "relevance_score": 1e40 }] }),
        ] {
            assert!(
                apply_builtin_post_process("connector.post_process.cohere.rerank", &bad).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn painless_rejects_non_finite_outputs_and_bounds_dag_expansion() {
        assert!(eval_connector_painless("return 0.0 / 0.0;", &json!({})).is_err());
        assert!(eval_connector_painless("return 1.0 / 0.0;", &json!({})).is_err());

        let dag_bomb = r#"
            def cur = [1];
            for (int i = 0; i < 20; i++) {
                def next = [cur, cur];
                cur = next;
            }
            return cur;
        "#;
        assert!(eval_connector_painless(dag_bomb, &json!({})).is_err());
    }

    #[test]
    fn rerank_pre_and_post_process_match_ml_commons() {
        let docs = vec!["alpha".to_owned(), "beta".to_owned()];
        let base = BTreeMap::new();

        // Missing pre_process_function fails for TEXT_SIMILARITY.
        let err = apply_rerank_pre_process(None, &base, "q", &docs).expect_err("missing pre");
        assert_eq!(err.status_code(), 400);
        assert!(
            err.to_string()
                .contains("pre_process_function not defined in connector")
        );

        // cohere.rerank and default.rerank emit query, documents, top_n (no query_text/text_docs leak).
        for name in [
            "connector.pre_process.cohere.rerank",
            "connector.pre_process.default.rerank",
        ] {
            let p = apply_rerank_pre_process(Some(name), &base, "q", &docs).expect(name);
            assert_eq!(p.get("query"), Some(&json!("q")));
            assert_eq!(p.get("documents"), Some(&json!(["alpha", "beta"])));
            assert_eq!(p.get("top_n"), Some(&json!(2)));
            assert!(!p.contains_key("query_text"));
            assert!(!p.contains_key("text_docs"));
        }

        // bedrock.rerank emits queries, sources, numberOfResults.
        let bp = apply_rerank_pre_process(
            Some("connector.pre_process.bedrock.rerank"),
            &base,
            "q",
            &docs,
        )
        .expect("bedrock pre");
        assert_eq!(bp.get("numberOfResults"), Some(&json!(2)));
        assert_eq!(bp["queries"][0]["textQuery"]["text"], json!("q"));
        assert_eq!(
            bp["sources"][1]["inlineDocumentSource"]["textDocument"]["text"],
            json!("beta")
        );

        // Custom Painless script receives query_text and text_docs.
        let script = r#"return '{"parameters":{"q":"' + params.query_text + '","n":' + params.text_docs.size() + '}}';"#;
        let sp = apply_rerank_pre_process(Some(script), &base, "hi", &docs).expect("script pre");
        assert_eq!(sp.get("q"), Some(&json!("hi")));
        assert_eq!(sp.get("n"), Some(&json!(2)));

        // default.rerank post-process accepts bare array; cohere/bedrock require matching score field.
        let def_out = apply_builtin_post_process(
            "connector.post_process.default.rerank",
            &json!([{ "index": 1, "relevance_score": 0.9 }, { "index": 0, "relevance_score": 0.2 }]),
        )
        .expect("default post");
        assert_eq!(def_out, json!([0.2, 0.9]));

        let br_out = apply_builtin_post_process(
            "connector.post_process.bedrock.rerank",
            &json!({ "results": [{ "index": 1, "relevanceScore": 0.8 }, { "index": 0, "relevanceScore": 0.1 }] }),
        )
        .expect("bedrock post");
        assert_eq!(br_out, json!([0.1, 0.8]));
        assert!(
            apply_builtin_post_process(
                "connector.post_process.cohere.rerank",
                &json!({ "results": [{ "index": 0, "relevanceScore": 0.8 }] }),
            )
            .is_err()
        );

        // Missing post_process_function requires {"response": [[...]]}.
        let err = extract_similarity_scores(
            Some(&json!({ "results": [{ "index": 0, "relevance_score": 0.5 }] })),
            false,
            "c1",
            1,
        )
        .expect_err("missing response key");
        assert_eq!(err.status_code(), 500);
        assert_eq!(err.error_type(), "illegal_state_exception");
        assert_eq!(
            extract_similarity_scores(Some(&json!({ "response": [[0.5], [0.9]] })), false, "c1", 2)
                .expect("nested response"),
            vec![0.5f32, 0.9f32]
        );
    }

    #[test]
    fn jsonpath_post_process_errors_on_no_match() {
        let err = apply_post_process(
            Some("$.data[*].missing"),
            Some(&json!({ "data": [{ "embedding": [1.0, 2.0] }] })),
            b"",
        )
        .expect_err("unmatched jsonpath must error");
        match err {
            QuorixError::Typed {
                status,
                error_type,
                caused_by: Some(cause),
                ..
            } => {
                assert_eq!(status, 500);
                assert_eq!(error_type, "m_l_exception");
                assert_eq!(cause.error_type, "path_not_found_exception");
                assert!(cause.reason.contains("No results for path"), "{cause:?}");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn painless_handles_large_json_string_embedding_batches() {
        for dims in [1536usize, 3072usize] {
            let batch: Vec<Vec<f32>> = (0..10)
                .map(|b| (0..dims).map(|i| ((b * 7 + i) as f32) * 0.001).collect())
                .collect();
            let serialized = serde_json::to_string(&batch).expect("serialize batch");
            assert!(
                serialized.len() > 65_531,
                "dims={dims} batch should exceed legacy 65531-byte limit (got {})",
                serialized.len()
            );
            let out = eval_connector_painless(
                "return params.payload;",
                &json!({ "payload": serialized }),
            )
            .expect("large string round-trip must succeed");
            assert_eq!(out.as_str(), Some(serialized.as_str()));
        }
    }
}
