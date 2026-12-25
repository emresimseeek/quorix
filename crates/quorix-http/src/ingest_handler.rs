//! HTTP handlers for all 5 OpenSearch 3.10.1 `ingest.*` operation groups (9 routes)
//! : `ingest.put_pipeline`, `ingest.get_pipeline`, `ingest.delete_pipeline`,
//! `ingest.simulate`, and `ingest.processor_grok`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{
    ClusterStateDelta, IngestPipelineMetadata, QuorixError, QuorixResult, wildcard_match,
};

use crate::engine::SingleNodeEngine;
use crate::ingest::{
    IngestDoc, IngestValue, PipelineDef, PipelineExecutor, SimulateDocOutcome,
    builtin_grok_patterns, parse_ingest_value,
};
use crate::json_out::{write_bool, write_json_str, write_key};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

/// Dispatches all 5 `ingest.*` operation groups (9 routes in `OPENAPI_ROUTES`).
pub async fn dispatch_ingest(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "ingest.put_pipeline" => Some(op_put_pipeline(engine, ctx).await),
        "ingest.get_pipeline" => Some(op_get_pipeline(engine, ctx)),
        "ingest.delete_pipeline" => Some(op_delete_pipeline(engine, ctx).await),
        "ingest.simulate" => Some(op_simulate(engine, ctx)),
        "ingest.processor_grok" => Some(Ok(op_processor_grok())),
        _ => None,
    }
}

async fn op_put_pipeline(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx
        .matched
        .param("id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing pipeline id path parameter".to_owned(),
        })?
        .to_owned();
    let body = ctx.effective_body.as_ref();
    let def = match PipelineDef::parse_config(&id, body).and_then(|d| {
        d.validate_scripts()?;
        Ok(d)
    }) {
        Ok(def) => def,
        Err(err) => return Ok(config_error_response(&err)),
    };
    let definition_json = String::from_utf8(body.to_vec()).map_err(|_| QuorixError::Parsing {
        reason: "pipeline body must be valid UTF-8".to_owned(),
        line: None,
        col: None,
        caused_by: None,
    })?;
    let meta = IngestPipelineMetadata {
        id,
        description: def.description,
        version: def.version,
        definition_json,
    };
    engine
        .store()
        .apply_delta_sync(ClusterStateDelta::PutIngestPipeline(meta))?;
    Ok(json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    ))
}

fn op_get_pipeline(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let state = engine.store().current_state();
    let raw_id = ctx.matched.param("id");
    let mut matched: BTreeMap<&str, &IngestPipelineMetadata> = BTreeMap::new();

    match raw_id {
        None | Some("") | Some("_all") | Some("*") => {
            for (k, v) in state.ingest_pipelines.iter() {
                matched.insert(k.as_str(), v.as_ref());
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
                for (k, v) in state.ingest_pipelines.iter() {
                    let hit = if part.contains('*') {
                        wildcard_match(part, k)
                    } else {
                        k.as_str() == *part
                    };
                    if hit {
                        matched.insert(k.as_str(), v.as_ref());
                    }
                }
            }
            if matched.is_empty() && !has_wildcard {
                // OpenSearch 3.10.1 answers a missing exact pipeline id with HTTP 404 and `{}`.
                return Ok(json_response(
                    StatusCode::NOT_FOUND,
                    Bytes::from_static(b"{}"),
                ));
            }
        }
    }

    let mut out = Vec::with_capacity(matched.len() * 128 + 4);
    out.push(b'{');
    for (i, (id, meta)) in matched.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, id);
        out.extend_from_slice(meta.definition_json.as_bytes());
    }
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

async fn op_delete_pipeline(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx
        .matched
        .param("id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing pipeline id path parameter".to_owned(),
        })?
        .to_owned();
    engine
        .store()
        .apply_delta_sync(ClusterStateDelta::DeleteIngestPipeline { id })?;
    Ok(json_response(
        StatusCode::OK,
        Bytes::from_static(br#"{"acknowledged":true}"#),
    ))
}

fn config_error_response(err: &crate::ingest::config::ConfigError) -> Resp {
    json_response(StatusCode::BAD_REQUEST, Bytes::from(err.to_error_json()))
}

fn error_object_json(err: &QuorixError) -> Vec<u8> {
    serde_json::to_vec(&crate::server::err_to_http_envelope(err).error)
        .unwrap_or_else(|_| b"{}".to_vec())
}

fn parse_long_param(map: &BTreeMap<String, IngestValue>, key: &str) -> QuorixResult<Option<i64>> {
    match map.get(key) {
        None | Some(IngestValue::Null) => Ok(None),
        Some(IngestValue::Int(i)) => Ok(Some(*i)),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: format!("Failed to parse parameter [{key}], only int or long is accepted"),
        }),
    }
}

fn op_simulate(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let verbose = ctx
        .query
        .extra
        .get("verbose")
        .is_some_and(|v| v.is_empty() || v.eq_ignore_ascii_case("true"));
    let body_val = parse_ingest_value(ctx.effective_body.as_ref(), false)?;
    let IngestValue::Object(map) = body_val else {
        return Err(QuorixError::IllegalArgument {
            reason: "simulate body must be a JSON object".to_owned(),
        });
    };

    let state = engine.store().current_state();
    let pipeline = if let Some(inline_val) = map.get("pipeline") {
        let mut buf = Vec::with_capacity(128);
        inline_val.write_json(&mut buf);
        let id = ctx.matched.param("id").unwrap_or("_simulate_pipeline");
        match PipelineDef::parse_config(id, &buf).and_then(|d| {
            d.validate_scripts()?;
            Ok(d)
        }) {
            Ok(def) => def,
            Err(err) => return Ok(config_error_response(&err)),
        }
    } else if let Some(id) = ctx.matched.param("id") {
        let meta = state
            .ingest_pipeline(id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "pipeline".to_owned(),
                resource_id: id.to_owned(),
                reason: format!("pipeline [{id}] is missing"),
            })?;
        PipelineDef::parse(&meta.id, meta.definition_json.as_bytes())?
    } else {
        return Ok(config_error_response(
            &crate::ingest::config::ConfigError::property(
                "",
                None,
                "pipeline",
                "required property is missing",
            ),
        ));
    };

    let mut docs = Vec::new();
    match map.get("docs") {
        Some(IngestValue::Array(items)) => {
            if items.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "must specify at least one document in [docs]".to_owned(),
                });
            }
            for item in items {
                let IngestValue::Object(doc_obj) = item else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "each item in simulate [docs] must be an object".to_owned(),
                    });
                };
                let text = |key: &str| doc_obj.get(key).map(IngestValue::to_string_value);
                let source = match doc_obj.get("_source") {
                    Some(IngestValue::Object(src)) => src.clone(),
                    Some(_) | None => {
                        return Ok(config_error_response(
                            &crate::ingest::config::ConfigError::property(
                                "",
                                None,
                                "_source",
                                "required property is missing",
                            ),
                        ));
                    }
                };
                let mut doc = IngestDoc::new(
                    text("_index").unwrap_or_else(|| "_index".to_owned()),
                    Some(text("_id").unwrap_or_else(|| "_id".to_owned())),
                    text("_routing"),
                    source,
                );
                doc.version = parse_long_param(doc_obj, "_version")?;
                doc.version_type = text("_version_type");
                doc.if_seq_no = parse_long_param(doc_obj, "_if_seq_no")?;
                doc.if_primary_term = parse_long_param(doc_obj, "_if_primary_term")?;
                docs.push(doc);
            }
        }
        _ => {
            return Ok(config_error_response(
                &crate::ingest::config::ConfigError::property(
                    "",
                    None,
                    "docs",
                    "required property is missing",
                ),
            ));
        }
    }

    let outcomes = PipelineExecutor::simulate(&state, &pipeline, docs, verbose);
    for outcome in &outcomes {
        let missing = outcome
            .processor_results
            .iter()
            .filter_map(|r| r.error.as_ref())
            .chain(outcome.error.as_ref())
            .find(|e| {
                matches!(e, QuorixError::IllegalArgument { reason }
                    if reason.starts_with("Pipeline processor configured for non-existent"))
            });
        if let Some(e) = missing {
            return Err(e.clone());
        }
    }
    let mut out = Vec::with_capacity(outcomes.len() * 192 + 32);
    out.extend_from_slice(b"{\"docs\":[");
    for (i, outcome) in outcomes.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_simulate_outcome(&mut out, outcome, verbose);
    }
    out.extend_from_slice(b"]}");
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

fn write_simulate_outcome(out: &mut Vec<u8>, outcome: &SimulateDocOutcome, verbose: bool) {
    if !verbose && outcome.error.is_none() && outcome.doc.is_none() {
        // A dropped document.
        out.extend_from_slice(b"null");
        return;
    }
    out.push(b'{');
    if verbose {
        out.extend_from_slice(b"\"processor_results\":[");
        for (i, tr) in outcome.processor_results.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.push(b'{');
            write_key(out, "processor_type");
            write_json_str(out, &tr.processor_type);
            out.push(b',');
            write_key(out, "status");
            write_json_str(out, tr.status);
            if let Some(ref desc) = tr.description {
                out.push(b',');
                write_key(out, "description");
                write_json_str(out, desc);
            }
            if let Some(ref tag) = tr.tag {
                out.push(b',');
                write_key(out, "tag");
                write_json_str(out, tag);
            }
            if let Some((ref src, held)) = tr.condition {
                out.extend_from_slice(b",\"if\":{\"condition\":");
                write_json_str(out, src);
                out.extend_from_slice(b",\"result\":");
                write_bool(out, held);
                out.push(b'}');
            }
            if let Some(ref err) = tr.error {
                if tr.doc.is_some() {
                    out.extend_from_slice(b",\"ignored_error\":{\"error\":");
                    out.extend_from_slice(&error_object_json(err));
                    out.push(b'}');
                } else {
                    out.extend_from_slice(b",\"error\":");
                    out.extend_from_slice(&error_object_json(err));
                }
            }
            if let Some(ref doc) = tr.doc {
                out.extend_from_slice(b",\"doc\":");
                doc.write_envelope_json(out);
            }
            out.push(b'}');
        }
        out.push(b']');
    } else if let Some(ref err) = outcome.error {
        out.extend_from_slice(b"\"error\":");
        out.extend_from_slice(&error_object_json(err));
    } else if let Some(ref doc) = outcome.doc {
        out.extend_from_slice(b"\"doc\":");
        doc.write_envelope_json(out);
    }
    out.push(b'}');
}

fn op_processor_grok() -> Resp {
    let patterns = builtin_grok_patterns();
    let mut out = Vec::with_capacity(patterns.len() * 64 + 32);
    out.extend_from_slice(b"{\"patterns\":{");
    for (i, (k, v)) in patterns.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, k);
        write_json_str(&mut out, v);
    }
    out.extend_from_slice(b"}}");
    json_response(StatusCode::OK, Bytes::from(out))
}
