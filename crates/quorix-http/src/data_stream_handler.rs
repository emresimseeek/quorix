//! HTTP handlers for `_data_stream` lifecycle, stats, and atomic `_rollover`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{DataStreamMetadata, QuorixError, QuorixResult};
use quorix_index::{RolloverConditions, parse_byte_size, parse_duration_ms};
use serde_json::{Map, Value, json};

use crate::engine::{DataStreamStats, RolloverOutcome, SingleNodeEngine};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
where
    T: Send + 'static,
    Fun: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(res) => res,
        Err(err) => Err(QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        }),
    }
}

fn ok_json_value(status: StatusCode, value: &Value) -> QuorixResult<Resp> {
    let bytes = serde_json::to_vec(value).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize data stream response: {err}"),
        caused_by: None,
    })?;
    Ok(json_response(status, Bytes::from(bytes)))
}

fn ack_ok() -> QuorixResult<Resp> {
    ok_json_value(StatusCode::OK, &json!({ "acknowledged": true }))
}

fn required_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
    ctx.matched
        .param(name)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn param_bool(params: &BTreeMap<String, String>, name: &str, default: bool) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
            ),
        }),
    }
}

fn data_stream_to_json(ds: &DataStreamMetadata) -> Value {
    let indices: Vec<Value> = ds
        .backing_indices
        .iter()
        .map(|name| {
            json!({
                "index_name": name,
                "index_uuid": name,
            })
        })
        .collect();
    json!({
        "name": ds.name,
        "timestamp_field": { "name": ds.timestamp_field },
        "indices": indices,
        "generation": ds.generation,
        "status": "GREEN",
        "template": ds.template,
    })
}

fn data_stream_stats_to_json(stats: &[DataStreamStats]) -> Value {
    let total_backing: usize = stats.iter().map(|s| s.backing_indices).sum();
    let total_size: u64 = stats.iter().map(|s| s.store_size_bytes).sum();
    let entries: Vec<Value> = stats
        .iter()
        .map(|s| {
            json!({
                "data_stream": s.name,
                "backing_indices": s.backing_indices,
                "store_size_bytes": s.store_size_bytes,
                "maximum_timestamp": s.maximum_timestamp,
            })
        })
        .collect();
    json!({
        "_shards": { "total": total_backing, "successful": total_backing, "failed": 0 },
        "data_stream_count": stats.len(),
        "backing_indices": total_backing,
        "total_store_size_bytes": total_size,
        "data_streams": entries,
    })
}

fn rollover_outcome_to_json(out: &RolloverOutcome) -> Value {
    let mut cond_map = Map::new();
    for (k, v) in &out.conditions {
        cond_map.insert(k.clone(), Value::Bool(*v));
    }
    json!({
        "acknowledged": out.acknowledged,
        "shards_acknowledged": out.shards_acknowledged,
        "old_index": out.old_index,
        "new_index": out.new_index,
        "rolled_over": out.rolled_over,
        "dry_run": out.dry_run,
        "conditions": Value::Object(cond_map),
    })
}

fn parse_rollover_body(body: &[u8]) -> QuorixResult<(RolloverConditions, Vec<u8>)> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok((RolloverConditions::default(), Vec::new()));
    }
    let val: Value = serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse rollover request body: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    let Some(map) = val.as_object() else {
        return Err(QuorixError::Parsing {
            reason: "rollover request body must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };

    let mut conditions = RolloverConditions::default();
    if let Some(cond_val) = map.get("conditions") {
        let Some(cond_obj) = cond_val.as_object() else {
            return Err(QuorixError::Parsing {
                reason: "[conditions] must be a JSON object".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        for (k, v) in cond_obj {
            match k.as_str() {
                "max_age" => {
                    let raw = v.as_str().ok_or_else(|| QuorixError::Parsing {
                        reason: "[conditions.max_age] must be a duration string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    let ms = parse_duration_ms(raw)?;
                    conditions.max_age = Some((raw.to_owned(), ms));
                }
                "max_docs" => {
                    let n = v.as_u64().ok_or_else(|| QuorixError::Parsing {
                        reason: "[conditions.max_docs] must be a non-negative integer".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    conditions.max_docs = Some(n);
                }
                "max_size" => {
                    let raw = v.as_str().ok_or_else(|| QuorixError::Parsing {
                        reason: "[conditions.max_size] must be a byte size string".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    let bytes = parse_byte_size(raw)?;
                    conditions.max_size = Some((raw.to_owned(), bytes));
                }
                "max_primary_shard_size" => {
                    let raw = v.as_str().ok_or_else(|| QuorixError::Parsing {
                        reason: "[conditions.max_primary_shard_size] must be a byte size string"
                            .to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    let bytes = parse_byte_size(raw)?;
                    conditions.max_primary_shard_size = Some((raw.to_owned(), bytes));
                }
                other => {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "{}[rollover] failed to parse field [conditions]",
                            crate::sax::parser::XCONTENT_PARSE_PREFIX
                        ),
                        line: None,
                        col: None,
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "x_content_parse_exception",
                            format!("[conditions] unknown field [{other}]"),
                        ))),
                    });
                }
            }
        }
    }

    let mut create_body = Map::new();
    for key in ["settings", "mappings", "aliases"] {
        if let Some(v) = map.get(key) {
            create_body.insert(key.to_owned(), v.clone());
        }
    }
    let create_bytes = if create_body.is_empty() {
        Vec::new()
    } else {
        serde_json::to_vec(&Value::Object(create_body)).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize rollover index body: {err}"),
            caused_by: None,
        })?
    };

    Ok((conditions, create_bytes))
}

/// Dispatches the 5 data stream & rollover OpenAPI operation groups.
///
/// Returns `None` if `ctx.matched.route.operation_group` does not belong to this handler.
pub async fn dispatch_data_stream_or_rollover(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "indices.create_data_stream" => Some(op_create_data_stream(engine, ctx).await),
        "indices.get_data_stream" => Some(op_get_data_stream(engine, ctx).await),
        "indices.delete_data_stream" => Some(op_delete_data_stream(engine, ctx).await),
        "indices.data_streams_stats" => Some(op_data_streams_stats(engine, ctx).await),
        "indices.rollover" => Some(op_rollover(engine, ctx).await),
        _ => None,
    }
}

async fn op_create_data_stream(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        engine.create_data_stream(&name)?;
        Ok(())
    })
    .await?;
    ack_ok()
}

async fn op_get_data_stream(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = ctx.matched.param("name").map(str::to_owned);
    let engine = Arc::clone(engine);
    let streams = blocking(move || Ok(engine.get_data_streams(name.as_deref()))).await?;
    if let Some(req_name) = ctx.matched.param("name")
        && !req_name.contains('*')
        && !req_name.contains(',')
        && streams.is_empty()
    {
        return Err(QuorixError::IndexNotFound {
            index: req_name.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        });
    }
    let arr: Vec<Value> = streams.iter().map(|ds| data_stream_to_json(ds)).collect();
    ok_json_value(StatusCode::OK, &json!({ "data_streams": arr }))
}

async fn op_delete_data_stream(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        let state = engine.metadata_store().current_state();
        let mut names: Vec<String> = Vec::new();
        for part in name.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if part.contains('*') || part == "_all" {
                names.extend(
                    state
                        .data_streams
                        .keys()
                        .filter(|existing| {
                            part == "_all" || quorix_common::wildcard_match(part, existing)
                        })
                        .cloned(),
                );
            } else if state.data_streams.contains_key(part) {
                names.push(part.to_owned());
            }
        }
        names.sort();
        names.dedup();
        for stream in &names {
            engine.delete_data_stream(stream)?;
        }
        Ok(())
    })
    .await?;
    ack_ok()
}

async fn op_data_streams_stats(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = ctx.matched.param("name").map(str::to_owned);
    let engine = Arc::clone(engine);
    let stats = blocking(move || Ok(engine.data_stream_stats(name.as_deref()))).await?;
    ok_json_value(StatusCode::OK, &data_stream_stats_to_json(&stats))
}

async fn op_rollover(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let target = required_param(ctx, "alias")?;
    let new_index = ctx.matched.param("new_index").map(str::to_owned);
    let dry_run = param_bool(&ctx.query.extra, "dry_run", false)?;
    if let Some(raw) = ctx.query.extra.get("wait_for_active_shards") {
        crate::cluster_health::parse_active_shards(raw)?;
    }
    let (conditions, create_body) = parse_rollover_body(&ctx.effective_body)?;
    let engine = Arc::clone(engine);
    let outcome = blocking(move || {
        engine.rollover(
            &target,
            new_index.as_deref(),
            &conditions,
            &create_body,
            dry_run,
        )
    })
    .await?;
    ok_json_value(StatusCode::OK, &rollover_outcome_to_json(&outcome))
}
