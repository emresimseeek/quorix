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
    let def = match SearchPipelineDefinition::parse(&id, ctx.effective_body.as_ref()) {
        Ok(def) => def,
        Err(QuorixError::Parsing { reason, .. }) => {
            let cause = serde_json::json!({"type": "parse_exception", "reason": reason});
            let body = serde_json::json!({
                "error": {
                    "root_cause": [cause.clone()],
                    "type": "parse_exception",
                    "reason": cause["reason"],
                },
                "status": 400
            });
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                Bytes::from(body.to_string()),
            ));
        }
        Err(other) => return Err(other),
    };
    engine.put_search_pipeline(def)?;
    Ok(json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    ))
}

fn op_get_pipeline(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let all = engine.list_search_pipelines();
    let raw_id = ctx.matched.param("id");
    let mut matched: BTreeMap<String, Arc<SearchPipelineDefinition>> = BTreeMap::new();

    match raw_id {
        None | Some("") | Some("_all") | Some("*") => {
            for def in all {
                matched.insert(def.id.clone(), def);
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
                for def in &all {
                    let hit = if part.contains('*') {
                        wildcard_match(part, &def.id)
                    } else {
                        def.id.as_str() == *part
                    };
                    if hit {
                        matched.insert(def.id.clone(), Arc::clone(def));
                    }
                }
            }
            if matched.is_empty() && !has_wildcard {
                return Err(QuorixError::ResourceNotFound {
                    resource_type: "search_pipeline".to_owned(),
                    resource_id: expr.to_owned(),
                    reason: format!("search pipeline [{expr}] is missing"),
                });
            }
        }
    }

    let mut out = Vec::with_capacity(matched.len() * 128 + 4);
    out.push(b'{');
    for (i, (id, def)) in matched.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, id);
        out.extend_from_slice(def.definition_json.as_bytes());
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
