//! HTTP handlers for OpenSearch 3.10.1 stored scripts and Painless execute APIs:
//! - `PUT|POST /_scripts/{id}` and `PUT|POST /_scripts/{id}/{context}`
//! - `GET /_scripts/{id}`
//! - `DELETE /_scripts/{id}`
//! - `GET|POST /_scripts/painless/_execute`
//!
//! Parsing uses the streaming zero-DOM [`parse_ingest_value`] representation and responses are
//! emitted via [`crate::json_out`] writers. Script compilation and execution go through
//! [`quorix_search::quorix_painless::ScriptCache`] (S3-FIFO + `150/5m` rate limiter).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use quorix_search::quorix_painless::{
    DefValue, DocValuesFieldKind, DocValuesProvider, DocValuesRef, ScriptArena, ScriptCacheError,
    ScriptContext, ScriptError, Tier0Inputs, ValueTag,
};

use crate::engine::SingleNodeEngine;
use crate::ingest::{IngestValue, parse_ingest_value};
use crate::json_out::{write_bool, write_f64, write_i64, write_json_str, write_key};
use crate::server::{
    FullBytesBody, HttpRequestContext, error_envelope_response, error_response, json_response,
};

type Resp = Response<FullBytesBody>;

/// Maximum JSON nesting depth accepted by the `_execute` parameter/document converters.
const MAX_SCRIPT_REQUEST_DEPTH: usize = 64;

/// Stored script record held by [`SingleNodeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredScriptRecord {
    /// Stored script identifier.
    pub id: String,
    /// Script language (`"painless"`).
    pub lang: String,
    /// Painless source text.
    pub source: String,
    /// Optional context bound at storage time (`PUT /_scripts/{id}/{context}`).
    pub context: Option<ScriptContext>,
    /// Compiler options (`content_type` of a search template).
    pub options: BTreeMap<String, String>,
}

/// Dispatches all `put_script`, `get_script`, `delete_script`, and
/// `scripts_painless_execute` routes in `OPENAPI_ROUTES`.
pub async fn dispatch_scripts(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "put_script" => Some(op_put_script(engine, ctx)),
        "get_script" => Some(op_get_script(engine, ctx)),
        "delete_script" => Some(op_delete_script(engine, ctx)),
        "scripts_painless_execute" => Some(op_execute_script(engine, ctx)),
        "scripts_painless_context" => Some(crate::script_context_api::op_painless_context(ctx)),
        _ => None,
    }
}

fn required_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
    ctx.matched
        .param(name)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn ack_ok() -> Resp {
    json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    )
}

fn cache_error_response(err: &ScriptCacheError) -> Resp {
    match err {
        ScriptCacheError::Compile(compile) => error_envelope_response(&compile.to_envelope()),
        ScriptCacheError::RateLimitExceeded { .. } | ScriptCacheError::Tier1Compilation(_) => {
            error_response(&err.to_quorix_error())
        }
    }
}

fn script_error_response(err: &ScriptError) -> Resp {
    error_envelope_response(&err.to_envelope())
}

fn script_runtime_error_response(
    err: &ScriptError,
    source: &str,
    byte_offset: Option<u32>,
) -> Resp {
    let offset = byte_offset.and_then(|at| {
        let at = at as usize;
        source.get(..at).map(|head| head.chars().count())
    });
    let (kind, reason) = err.java_cause();
    let failure = quorix_search::quorix_painless::script_failure(
        "runtime error",
        source,
        "painless",
        offset,
        Some(quorix_common::CausedBy::new(kind, reason)),
    );
    error_envelope_response(&failure.to_envelope())
}

/// A parsed `PUT /_scripts/{id}` body.
struct ScriptSource {
    lang: String,
    source: String,
    options: BTreeMap<String, String>,
}

fn parse_script_request(body: &[u8]) -> QuorixResult<ScriptSource> {
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let root = parse_ingest_value(trimmed, true)?;
    let IngestValue::Object(map) = root else {
        return Err(QuorixError::Parsing {
            reason: "request body must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let Some(script_val) = map.get("script") else {
        return Err(QuorixError::IllegalArgument {
            reason: "request body is missing required [script]".to_owned(),
        });
    };
    let plain = |lang: String, source: String| ScriptSource {
        lang,
        source,
        options: BTreeMap::new(),
    };
    match script_val {
        IngestValue::Str(source) => Ok(plain("painless".to_owned(), source.clone())),
        IngestValue::Object(script_obj) => {
            let lang = match script_obj.get("lang") {
                None | Some(IngestValue::Null) => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "must specify lang for stored script".to_owned(),
                    });
                }
                Some(IngestValue::Str(s)) => s.clone(),
                Some(_) => {
                    return Err(QuorixError::Parsing {
                        reason: "[script.lang] must be a string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
            };
            let mut options = BTreeMap::new();
            if let Some(IngestValue::Object(given)) = script_obj.get("options") {
                for (key, value) in given {
                    if let IngestValue::Str(value) = value {
                        options.insert(key.clone(), value.clone());
                    }
                }
            }
            let source = match script_obj.get("source") {
                Some(IngestValue::Str(s)) => s.clone(),
                // A template given as an object is stored as JSON text.
                Some(IngestValue::Object(_)) => {
                    options.insert("content_type".to_owned(), "application/json".to_owned());
                    let root: serde_json::Value =
                        serde_json::from_slice(trimmed).map_err(|err| QuorixError::Parsing {
                            reason: format!("Failed to parse request body: {err}"),
                            line: None,
                            col: None,
                            caused_by: None,
                        })?;
                    root.pointer("/script/source")
                        .map(serde_json::Value::to_string)
                        .unwrap_or_default()
                }
                Some(_) => {
                    return Err(QuorixError::Parsing {
                        reason: "[script.source] must be a string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
                None => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "request body [script] is missing [source]".to_owned(),
                    });
                }
            };
            if options.len() > 1 || options.keys().any(|key| key != "content_type") {
                let listed: Vec<String> = options.iter().map(|(k, v)| format!("{k}={v}")).collect();
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "illegal compiler options [{{{}}}] specified",
                        listed.join(", ")
                    ),
                });
            }
            Ok(ScriptSource {
                lang,
                source,
                options,
            })
        }
        _ => Err(QuorixError::Parsing {
            reason: "[script] must be a string or an object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn validate_lang(lang: &str) -> QuorixResult<()> {
    if lang.eq_ignore_ascii_case("painless") || lang.eq_ignore_ascii_case("expression") {
        Ok(())
    } else {
        Err(QuorixError::IllegalArgument {
            reason: format!("unable to put stored script with unsupported lang [{lang}]"),
        })
    }
}

fn op_put_script(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let id = required_param(ctx, "id")?;
    let context_param = ctx.matched.param("context");
    let explicit_context = match context_param {
        Some(raw) => Some(
            ScriptContext::from_name(raw).ok_or_else(|| QuorixError::Typed {
                status: 400,
                error_type: "illegal_argument_exception".to_owned(),
                reason: format!("failed to parse/compile stored script [{id}]"),
                caused_by: Some(Box::new(quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    format!("Unknown context [{raw}]"),
                ))),
            })?,
        ),
        None => None,
    };

    let ScriptSource {
        lang,
        source,
        options,
    } = parse_script_request(ctx.effective_body.as_ref())?;
    let is_template = lang.eq_ignore_ascii_case("mustache");
    if !is_template {
        validate_lang(&lang)?;
    }
    if !is_template && source.trim().is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "script source must not be empty".to_owned(),
        });
    }

    if let (Some(script_context), false) = (explicit_context, is_template)
        && lang.eq_ignore_ascii_case("painless")
        && let Err(err) =
            quorix_search::quorix_painless::compile_tier0(source.as_str(), script_context)
    {
        return Err(err.to_script_failure(&source, "painless"));
    }

    engine.put_stored_script(StoredScriptRecord {
        id,
        lang: if is_template {
            "mustache"
        } else if lang.eq_ignore_ascii_case("expression") {
            "expression"
        } else {
            "painless"
        }
        .to_owned(),
        source,
        context: explicit_context,
        options,
    })?;
    Ok(ack_ok())
}

fn op_get_script(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let id = required_param(ctx, "id")?;
    if let Some(record) = engine.try_get_stored_script(&id)? {
        let mut out = Vec::with_capacity(record.source.len() + id.len() + 96);
        out.push(b'{');
        write_key(&mut out, "_id");
        write_json_str(&mut out, &record.id);
        out.extend_from_slice(b",\"found\":true,\"script\":{");
        write_key(&mut out, "lang");
        write_json_str(&mut out, &record.lang);
        out.push(b',');
        write_key(&mut out, "source");
        write_json_str(&mut out, &record.source);
        if !record.options.is_empty() {
            out.extend_from_slice(b",\"options\":{");
            for (index, (key, value)) in record.options.iter().enumerate() {
                if index > 0 {
                    out.push(b',');
                }
                write_key(&mut out, key);
                write_json_str(&mut out, value);
            }
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
        Ok(json_response(StatusCode::OK, Bytes::from(out)))
    } else {
        let mut out = Vec::with_capacity(id.len() + 48);
        out.push(b'{');
        write_key(&mut out, "_id");
        write_json_str(&mut out, &id);
        out.extend_from_slice(b",\"found\":false}");
        Ok(json_response(StatusCode::NOT_FOUND, Bytes::from(out)))
    }
}

fn op_delete_script(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = required_param(ctx, "id")?;
    if engine.delete_stored_script(&id)? {
        Ok(ack_ok())
    } else {
        Err(QuorixError::ResourceNotFound {
            resource_type: String::new(),
            resource_id: id.clone(),
            reason: format!("stored script [{id}] does not exist and cannot be deleted"),
        })
    }
}

fn op_execute_script(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let body = ctx.effective_body.as_ref();
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let root = parse_ingest_value(trimmed, true)?;
    let IngestValue::Object(map) = root else {
        return Err(QuorixError::Parsing {
            reason: "request body must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };

    let Some(script_val) = map.get("script") else {
        return Err(QuorixError::IllegalArgument {
            reason: "request body is missing required [script]".to_owned(),
        });
    };
    let (lang, source, params_val) = match script_val {
        IngestValue::Str(source) => ("painless".to_owned(), source.clone(), None),
        IngestValue::Object(script_obj) => {
            let lang = match script_obj.get("lang") {
                None | Some(IngestValue::Null) => "painless".to_owned(),
                Some(IngestValue::Str(s)) => s.clone(),
                Some(_) => {
                    return Err(QuorixError::Parsing {
                        reason: "[script.lang] must be a string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
            };
            let source = match script_obj.get("source") {
                Some(IngestValue::Str(s)) => s.clone(),
                Some(_) => {
                    return Err(QuorixError::Parsing {
                        reason: "[script.source] must be a string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
                None => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "request body [script] is missing [source]".to_owned(),
                    });
                }
            };
            (lang, source, script_obj.get("params"))
        }
        _ => {
            return Err(QuorixError::Parsing {
                reason: "[script] must be a string or an object".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    validate_lang(&lang)?;

    let context_name = match map.get("context") {
        None | Some(IngestValue::Null) => "painless_test",
        Some(IngestValue::Str(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "[context] must be a string".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let context =
        ScriptContext::from_name(context_name).ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("unknown Painless script context [{context_name}]"),
        })?;
    if !matches!(
        context,
        ScriptContext::PainlessTest
            | ScriptContext::Score
            | ScriptContext::Filter
            | ScriptContext::Field
    ) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "context [{}] is not supported by _scripts/painless/_execute",
                context.as_str()
            ),
        });
    }

    let context_setup = match map.get("context_setup") {
        None | Some(IngestValue::Null) => None,
        Some(IngestValue::Object(setup)) => Some(setup),
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "[context_setup] must be an object".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let index_name = match context_setup.and_then(|setup| setup.get("index")) {
        None | Some(IngestValue::Null) => "index",
        Some(IngestValue::Str(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "[context_setup.index] must be a string".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let score = match context_setup.and_then(|setup| setup.get("_score")) {
        None | Some(IngestValue::Null) => 0.0_f32,
        Some(IngestValue::Int(i)) => *i as f32,
        Some(IngestValue::Float(f)) => *f as f32,
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "[context_setup._score] must be a number".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let document_value = context_setup.and_then(|setup| setup.get("document"));

    let param_schema = param_schema_for(params_val);
    let cache = engine.script_cache();
    let lookup = match cache.get_or_compile(&source, context, &param_schema) {
        Ok(lookup) => lookup,
        Err(err) => return Ok(cache_error_response(&err)),
    };

    let mut arena = ScriptArena::with_default_limits();
    let params_def = match params_val {
        None | Some(IngestValue::Null) => None,
        Some(value) => match json_value_to_def_value(&mut arena, value, 0) {
            Ok(def) => Some(def),
            Err(err) => return Ok(script_error_response(&err)),
        },
    };

    let mut doc_fields: BTreeMap<String, DocFieldData> = BTreeMap::new();
    let mut doc_keywords: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if let Some(IngestValue::Object(doc_map)) = document_value {
        build_document_fields(doc_map, &mut doc_fields, &mut doc_keywords);
    }
    let keyword_refs: BTreeMap<String, Vec<&str>> = doc_keywords
        .iter()
        .map(|(field, values)| (field.clone(), values.iter().map(String::as_str).collect()))
        .collect();
    let doc_provider = document_value.map(|_| DocumentDocValuesProvider {
        index: index_name,
        fields: &doc_fields,
        keywords: &keyword_refs,
    });

    let mut inputs = Tier0Inputs::new().with_score(score);
    if let Some(params) = params_def {
        inputs.params = Some(params);
    }
    if let Some(ref provider) = doc_provider {
        inputs.doc_values = Some(provider);
    }

    let output = match lookup
        .script
        .execute(cache.slab_engine(), &mut arena, &inputs)
    {
        Ok(output) => output,
        Err(err) => {
            return Ok(script_runtime_error_response(
                &err,
                &source,
                arena.error_offset(),
            ));
        }
    };

    let mut out = Vec::with_capacity(96);
    if let Err(err) = arena.check_walkable(output.value) {
        return Ok(script_error_response(&err));
    }
    out.extend_from_slice(b"{\"result\":");
    match context {
        ScriptContext::Score => match def_value_as_f64(&arena, output.value) {
            Some(value) => write_score_float(&mut out, value),
            None => {
                return Ok(script_error_response(&ScriptError::TypeError));
            }
        },
        ScriptContext::Filter => match output.value.as_bool() {
            Some(value) => write_bool(&mut out, value),
            None => {
                return Ok(script_error_response(&ScriptError::TypeError));
            }
        },
        ScriptContext::Field => {
            if output.value.tag() == ValueTag::List {
                write_def_value_json(&mut out, &arena, output.value, 0);
            } else {
                out.push(b'[');
                write_def_value_json(&mut out, &arena, output.value, 0);
                out.push(b']');
            }
        }
        ScriptContext::PainlessTest => {
            let text = def_value_to_string(&arena, output.value);
            write_json_str(&mut out, &text);
        }
        _ => unreachable!("contexts are restricted above"),
    }
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

fn param_schema_for(params: Option<&IngestValue>) -> String {
    let Some(IngestValue::Object(map)) = params else {
        return String::new();
    };
    let mut schema = String::new();
    for (idx, (key, value)) in map.iter().enumerate() {
        if idx > 0 {
            schema.push(',');
        }
        schema.push_str(key);
        schema.push(':');
        schema.push_str(match value {
            IngestValue::Null => "null",
            IngestValue::Bool(_) => "boolean",
            IngestValue::Int(_) => "long",
            IngestValue::Float(_) => "double",
            IngestValue::Str(_) => "string",
            IngestValue::Array(_) => "array",
            IngestValue::Object(_) => "object",
        });
    }
    schema
}

fn json_value_to_def_value(
    arena: &mut ScriptArena,
    value: &IngestValue,
    depth: usize,
) -> Result<DefValue, ScriptError> {
    if depth > MAX_SCRIPT_REQUEST_DEPTH {
        return Err(ScriptError::IllegalArgumentMessage(format!(
            "JSON nesting depth exceeds maximum ({MAX_SCRIPT_REQUEST_DEPTH})"
        )));
    }
    match value {
        IngestValue::Null => Ok(DefValue::null()),
        IngestValue::Bool(b) => Ok(DefValue::from_bool(*b)),
        IngestValue::Int(i) => Ok(DefValue::from_i64(*i)),
        IngestValue::Float(f) => Ok(DefValue::from_f64(*f)),
        IngestValue::Str(s) => arena.alloc_str(s),
        IngestValue::Array(items) => {
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for item in items {
                let converted = json_value_to_def_value(arena, item, depth + 1)?;
                arena.list_push(handle, converted)?;
            }
            Ok(list)
        }
        IngestValue::Object(map) => {
            let map_def = arena.alloc_map()?;
            let handle = map_def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for (key, val) in map {
                let key_def = arena.alloc_str(key)?;
                let converted = json_value_to_def_value(arena, val, depth + 1)?;
                arena.map_insert(handle, key_def, converted)?;
            }
            Ok(map_def)
        }
    }
}

fn write_def_value_json(out: &mut Vec<u8>, arena: &ScriptArena, value: DefValue, depth: usize) {
    if depth > MAX_SCRIPT_REQUEST_DEPTH {
        out.extend_from_slice(b"null");
        return;
    }
    match value.tag() {
        ValueTag::Null => out.extend_from_slice(b"null"),
        ValueTag::Bool => write_bool(out, value.as_bool().unwrap_or(false)),
        ValueTag::I32 => write_i64(out, i64::from(value.as_i32().unwrap_or(0))),
        ValueTag::I64 => write_i64(out, value.as_i64().unwrap_or(0)),
        ValueTag::F64 => write_f64(out, value.as_f64().unwrap_or(0.0)),
        ValueTag::Str => {
            let text = value
                .as_chunk_ref()
                .and_then(|handle| arena.get_str(handle))
                .unwrap_or("");
            write_json_str(out, text);
        }
        ValueTag::List => {
            out.push(b'[');
            if let Some(handle) = value.as_chunk_ref() {
                let len = arena.list_len(handle).unwrap_or(0);
                for idx in 0..len {
                    if idx > 0 {
                        out.push(b',');
                    }
                    let item = arena.list_get(handle, idx).unwrap_or_else(DefValue::null);
                    write_def_value_json(out, arena, item, depth + 1);
                }
            }
            out.push(b']');
        }
        ValueTag::Map => {
            out.push(b'{');
            if let Some(handle) = value.as_chunk_ref() {
                for (idx, (key, val)) in arena
                    .map_entries(handle)
                    .unwrap_or_default()
                    .into_iter()
                    .enumerate()
                {
                    if idx > 0 {
                        out.push(b',');
                    }
                    let key_text = key
                        .as_chunk_ref()
                        .and_then(|key_handle| arena.get_str(key_handle))
                        .map(str::to_owned)
                        .unwrap_or_else(|| def_value_to_string(arena, key));
                    write_key(out, &key_text);
                    write_def_value_json(out, arena, val, depth + 1);
                }
            }
            out.push(b'}');
        }
        ValueTag::Date => write_i64(out, value.payload as i64),
        ValueTag::Pattern | ValueTag::Function | ValueTag::Object => out.extend_from_slice(b"null"),
    }
}

fn def_value_as_f64(arena: &ScriptArena, value: DefValue) -> Option<f64> {
    match value.tag() {
        ValueTag::F64 => value.as_f64(),
        ValueTag::I64 => value.as_i64().map(|v| v as f64),
        ValueTag::I32 => value.as_i32().map(f64::from),
        ValueTag::Str => value
            .as_chunk_ref()
            .and_then(|handle| arena.get_str(handle))
            .and_then(|text| text.trim().parse::<f64>().ok()),
        _ => None,
    }
}

fn write_score_float(out: &mut Vec<u8>, value: f64) {
    if !value.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    let start = out.len();
    write_f64(out, value);
    let rendered = std::str::from_utf8(&out[start..]).unwrap_or("");
    if !rendered.contains(['.', 'e', 'E']) {
        out.extend_from_slice(b".0");
    }
}

fn def_value_to_string(arena: &ScriptArena, value: DefValue) -> String {
    match value.tag() {
        ValueTag::Null => "null".to_owned(),
        ValueTag::Bool => value.as_bool().unwrap_or(false).to_string(),
        ValueTag::I32 => value.as_i32().unwrap_or(0).to_string(),
        ValueTag::I64 => value.as_i64().unwrap_or(0).to_string(),
        ValueTag::F64 => value.as_f64().unwrap_or(0.0).to_string(),
        ValueTag::Str => value
            .as_chunk_ref()
            .and_then(|handle| arena.get_str(handle))
            .unwrap_or("")
            .to_owned(),
        ValueTag::List | ValueTag::Map => {
            let mut out = Vec::new();
            write_def_value_json(&mut out, arena, value, 0);
            String::from_utf8(out).unwrap_or_default()
        }
        ValueTag::Date => (value.payload as i64).to_string(),
        ValueTag::Pattern | ValueTag::Function | ValueTag::Object => "null".to_owned(),
    }
}

enum DocFieldData {
    Long(Vec<i64>),
    Double(Vec<f64>),
    Boolean(Vec<bool>),
    Keyword,
}

struct DocumentDocValuesProvider<'a> {
    index: &'a str,
    fields: &'a BTreeMap<String, DocFieldData>,
    keywords: &'a BTreeMap<String, Vec<&'a str>>,
}

impl DocValuesProvider for DocumentDocValuesProvider<'_> {
    fn index_name(&self) -> &str {
        self.index
    }

    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        Some(match self.fields.get(field)? {
            DocFieldData::Long(_) => DocValuesFieldKind::NumericLong,
            DocFieldData::Double(_) => DocValuesFieldKind::NumericDouble,
            DocFieldData::Boolean(_) => DocValuesFieldKind::Boolean,
            DocFieldData::Keyword => DocValuesFieldKind::Keyword,
        })
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        match self.fields.get(field)? {
            DocFieldData::Long(values) => Some(DocValuesRef::Long(values)),
            DocFieldData::Double(values) => Some(DocValuesRef::Double(values)),
            DocFieldData::Boolean(values) => Some(DocValuesRef::Boolean(values)),
            DocFieldData::Keyword => self
                .keywords
                .get(field)
                .map(|values| DocValuesRef::Keyword(values.as_slice())),
        }
    }
}

fn build_document_fields(
    document: &BTreeMap<String, IngestValue>,
    fields: &mut BTreeMap<String, DocFieldData>,
    keywords: &mut BTreeMap<String, Vec<String>>,
) {
    for (field, value) in document {
        let items: Vec<&IngestValue> = match value {
            IngestValue::Array(items) => items.iter().collect(),
            other => vec![other],
        };
        if items.is_empty() {
            continue;
        }
        let mut all_int = true;
        let mut all_numeric = true;
        let mut all_bool = true;
        let mut all_str = true;
        for item in &items {
            match item {
                IngestValue::Int(_) => {
                    all_bool = false;
                    all_str = false;
                }
                IngestValue::Float(_) => {
                    all_int = false;
                    all_bool = false;
                    all_str = false;
                }
                IngestValue::Bool(_) => {
                    all_int = false;
                    all_numeric = false;
                    all_str = false;
                }
                IngestValue::Str(_) => {
                    all_int = false;
                    all_numeric = false;
                    all_bool = false;
                }
                _ => {
                    all_int = false;
                    all_numeric = false;
                    all_bool = false;
                    all_str = false;
                }
            }
        }
        if all_int {
            let values: Vec<i64> = items
                .iter()
                .filter_map(|item| match item {
                    IngestValue::Int(i) => Some(*i),
                    _ => None,
                })
                .collect();
            fields.insert(field.clone(), DocFieldData::Long(values));
        } else if all_numeric {
            let values: Vec<f64> = items
                .iter()
                .filter_map(|item| match item {
                    IngestValue::Int(i) => Some(*i as f64),
                    IngestValue::Float(f) => Some(*f),
                    _ => None,
                })
                .collect();
            fields.insert(field.clone(), DocFieldData::Double(values));
        } else if all_bool {
            let values: Vec<bool> = items
                .iter()
                .filter_map(|item| match item {
                    IngestValue::Bool(b) => Some(*b),
                    _ => None,
                })
                .collect();
            fields.insert(field.clone(), DocFieldData::Boolean(values));
        } else if all_str {
            let values: Vec<String> = items
                .iter()
                .filter_map(|item| match item {
                    IngestValue::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect();
            fields.insert(field.clone(), DocFieldData::Keyword);
            keywords.insert(field.clone(), values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_schema_is_sorted_by_key_and_value_type() {
        let parsed = parse_ingest_value(
            br#"{"b":1.5,"a":"x","c":true,"d":[1,2],"e":{"k":1},"f":null}"#,
            true,
        )
        .expect("parse params");
        assert_eq!(
            param_schema_for(Some(&parsed)),
            "a:string,b:double,c:boolean,d:array,e:object,f:null"
        );
        assert_eq!(param_schema_for(None), "");
    }
}
