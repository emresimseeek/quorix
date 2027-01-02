//! HTTP handlers for all 4 OpenSearch 3.10.1 `search_pipeline.*` routes:
//! - `PUT /_search/pipeline/{id}` (`search_pipeline.put`)
//! - `GET /_search/pipeline` (`search_pipeline.get`)
//! - `GET /_search/pipeline/{id}` (`search_pipeline.get`)
//! - `DELETE /_search/pipeline/{id}` (`search_pipeline.delete`)

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, wildcard_match};
use quorix_search::{PipelineExecutionTelemetry, SearchPipelineDefinition};

use crate::engine::SingleNodeEngine;
use crate::ingest::{IngestValue, parse_ingest_value};
use crate::json_out::{write_json_str, write_key, write_u64};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

/// Dispatches all 4 `search_pipeline.*` routes in `OPENAPI_ROUTES`.
pub async fn dispatch_search_pipeline(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "search_pipeline.put" => Some(op_put_pipeline(engine, ctx)),
        "search_pipeline.get" => Some(op_get_pipeline(engine, ctx)),
        "search_pipeline.delete" => Some(op_delete_pipeline(engine, ctx)),
        _ => None,
    }
}

fn op_put_pipeline(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let id = ctx
        .matched
        .param("id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing search pipeline id path parameter".to_owned(),
        })?
        .to_owned();
    let mut def = match SearchPipelineDefinition::parse(&id, ctx.effective_body.as_ref()) {
        Ok(def) => def,
        Err(err @ QuorixError::Parsing { .. }) => {
            // A definition with unknown or malformed parts is a `parse_exception`.
            let mut envelope = crate::server::err_to_http_envelope(&err);
            envelope.error.error_type = "parse_exception".to_owned();
            for rc in &mut envelope.error.root_cause {
                rc.error_type = "parse_exception".to_owned();
            }
            return Ok(crate::server::error_envelope_response(&envelope));
        }
        Err(err) => return Err(err),
    };
    def.canonicalize_for_107();
    if let Some(feature) = def.requires_108_reason() {
        let state = engine.metadata_store().current_state();
        if let Some(old_node) = state
            .nodes
            .values()
            .find(|n| !quorix_common::node_supports_108_features(n))
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Cannot create search pipeline [{id}] using {feature} while node [{}] does not support 1.0.8 features ({}=true)",
                    old_node.id,
                    quorix_common::COMPAT_108_ATTR
                ),
            });
        }
    }
    engine.put_search_pipeline(def)?;
    Ok(json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    ))
}

fn op_get_pipeline(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let all: Vec<(String, String)> = {
        let mut entries: BTreeMap<String, String> = engine
            .list_search_pipelines()
            .into_iter()
            .map(|def| (def.id.clone(), def.definition_json.clone()))
            .collect();
        for (id, raw) in engine.list_unreadable_search_pipelines() {
            entries.entry(id).or_insert(raw);
        }
        entries.into_iter().collect()
    };
    let raw_id = ctx.matched.param("id");
    let mut matched: BTreeMap<String, String> = BTreeMap::new();

    match raw_id {
        None | Some("") | Some("_all") | Some("*") => {
            for (id, raw) in all {
                matched.insert(id, raw);
            }
        }
        Some(expr) => {
            let parts: Vec<&str> = expr
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let has_wildcard = parts.iter().any(|p| p.contains('*'));
            for part in &parts {
                for (id, raw) in &all {
                    let hit = if part.contains('*') {
                        wildcard_match(part, id)
                    } else {
                        id.as_str() == *part
                    };
                    if hit {
                        matched.insert(id.clone(), raw.clone());
                    }
                }
            }
            if matched.is_empty() && !has_wildcard {
                return Ok(json_response(
                    StatusCode::NOT_FOUND,
                    Bytes::from_static(b"{}"),
                ));
            }
        }
    }

    let mut out = Vec::with_capacity(matched.len() * 128 + 4);
    out.push(b'{');
    let mut wrote = false;
    for (id, raw) in &matched {
        let valid_json = sonic_rs::from_str::<serde::de::IgnoredAny>(raw).is_ok();
        if !valid_json {
            if matched.len() == 1 && raw_id.is_some_and(|p| !p.contains('*')) {
                return Err(QuorixError::StorageCorruption {
                    reason: format!("search pipeline [{id}] is not valid JSON"),
                    caused_by: None,
                });
            }
            continue;
        }
        if wrote {
            out.push(b',');
        }
        wrote = true;
        write_key(&mut out, id);
        out.extend_from_slice(raw.as_bytes());
    }
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

fn op_delete_pipeline(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx
        .matched
        .param("id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing search pipeline id path parameter".to_owned(),
        })?;
    engine.delete_search_pipeline(id)?;
    Ok(json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    ))
}

/// Extracts `index.search.default_pipeline` from a create-index request body into `extra`
/// under canonical `index.search.default_pipeline` without allocating a generic JSON DOM.
pub fn extract_search_pipeline_settings(body: &[u8], extra: &mut BTreeMap<String, String>) {
    if body.iter().all(u8::is_ascii_whitespace) {
        return;
    }
    let Ok(IngestValue::Object(root)) = parse_ingest_value(body, true) else {
        return;
    };
    let Some(IngestValue::Object(settings)) = root.get("settings") else {
        return;
    };
    for raw_key in ["index.search.default_pipeline", "search.default_pipeline"] {
        if let Some(IngestValue::Str(val)) = settings.get(raw_key) {
            extra.insert("index.search.default_pipeline".to_owned(), val.clone());
        }
    }
    if let Some(IngestValue::Object(search_obj)) = settings.get("search")
        && let Some(IngestValue::Str(val)) = search_obj.get("default_pipeline")
    {
        extra.insert("index.search.default_pipeline".to_owned(), val.clone());
    }
    if let Some(IngestValue::Object(index_obj)) = settings.get("index") {
        if let Some(IngestValue::Str(val)) = index_obj.get("search.default_pipeline") {
            extra.insert("index.search.default_pipeline".to_owned(), val.clone());
        }
        if let Some(IngestValue::Object(search_obj)) = index_obj.get("search")
            && let Some(IngestValue::Str(val)) = search_obj.get("default_pipeline")
        {
            extra.insert("index.search.default_pipeline".to_owned(), val.clone());
        }
    }
}

/// Default [`crate::engine_hooks::SearchPipelineSettingsHook`] delegating to
/// [`extract_search_pipeline_settings`].
pub(crate) struct DefaultSearchPipelineSettingsHook;

impl crate::engine_hooks::SearchPipelineSettingsHook for DefaultSearchPipelineSettingsHook {
    fn extract_settings(&self, body: &[u8], extra: &mut BTreeMap<String, String>) {
        extract_search_pipeline_settings(body, extra);
    }
}

/// Serializes search pipeline execution telemetry into `out` as an OpenSearch `ext` fragment:
/// `"ext":{"search_pipeline":{"pipeline_id":...,"total_took_nanos":...,"processor_results":[...]}}`.
pub fn write_pipeline_telemetry(out: &mut Vec<u8>, telemetry: &PipelineExecutionTelemetry) {
    out.extend_from_slice(b"{\"search_pipeline\":{");
    write_key(out, "pipeline_id");
    write_json_str(out, &telemetry.pipeline_id);
    out.push(b',');
    write_key(out, "total_took_nanos");
    write_u64(out, telemetry.total_took_nanos);
    out.extend_from_slice(b",\"processor_results\":[");
    for (i, pr) in telemetry.processor_results.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(out, "stage");
        write_json_str(out, pr.stage.as_str());
        out.push(b',');
        write_key(out, "processor_type");
        write_json_str(out, &pr.processor_type);
        if let Some(ref tag) = pr.tag {
            out.push(b',');
            write_key(out, "tag");
            write_json_str(out, tag);
        }
        if let Some(ref desc) = pr.description {
            out.push(b',');
            write_key(out, "description");
            write_json_str(out, desc);
        }
        out.push(b',');
        write_key(out, "took_nanos");
        write_u64(out, pr.took_nanos);
        out.push(b',');
        write_key(out, "status");
        write_json_str(out, pr.status);
        if let Some(ref err) = pr.error {
            out.push(b',');
            write_key(out, "error");
            write_json_str(out, err);
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"]}}");
}
