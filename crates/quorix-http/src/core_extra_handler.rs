//! Handlers for remaining OpenSearch 3.10.1 `core`, `tasks`, and `asynchronous_search`
//! operations, completing 100% (`815/815`) OpenAPI route coverage:
//!
//! - `tasks.list`, `tasks.get`, `tasks.cancel` (`/_tasks*`)
//! - `asynchronous_search.{search,get,delete,stats}` (`/_plugins/_asynchronous_search*`, `/_opendistro/_asynchronous_search*`)
//! - `scroll`, `clear_scroll` (`/_search/scroll*`)
//! - `create_pit`, `delete_pit`, `get_all_pits`, `delete_all_pits` (`/_search/point_in_time*`, `/{index}/_search/point_in_time`)
//! - `search_shards` (`[/{index}]/_search_shards`)
//! - `render_search_template`, `search_template`, `msearch_template`
//! - `rank_eval` (`[/{index}]/_rank_eval`)
//! - `reindex`, `reindex_rethrottle` (`/_reindex*`)
//! - `delete_by_query`, `delete_by_query_rethrottle`
//! - `update_by_query`, `update_by_query_rethrottle`
//! - `get_script_context` (`/_script_context`), `get_script_languages` (`/_script_language`)

#![deny(unsafe_code)]

use std::sync::Arc;

use hyper::StatusCode;
use quorix_common::{QuorixError, QuorixResult};
use serde_json::{Value, json};

use crate::by_query::Kind;
use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext, error_envelope_response, json_response};

type Resp = hyper::Response<FullBytesBody>;

fn json_ok(status: StatusCode, value: Value) -> QuorixResult<Resp> {
    let bytes = serde_json::to_vec(&value).map_err(|e| QuorixError::Internal {
        reason: format!("failed to serialize response JSON: {e}"),
        caused_by: None,
    })?;
    Ok(json_response(status, bytes))
}

fn parse_body_json(ctx: &HttpRequestContext) -> Value {
    if ctx.effective_body.is_empty() {
        return json!({});
    }
    serde_json::from_slice(&ctx.effective_body).unwrap_or_else(|_| json!({}))
}

/// Dispatches remaining `core`, `tasks`, and `asynchronous_search` OpenAPI routes.
/// Returns `None` if `ctx.matched.route.operation_group` is not owned by this module.
pub async fn dispatch_core_extra(
    engine: &Arc<SingleNodeEngine>,
    cluster_name: &str,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let group = ctx.matched.route.operation_group;
    match group {
        // Tasks API (4 ops)
        "tasks.list" => Some(tasks_json(crate::tasks_api::list(ctx))),
        "tasks.get" => Some(tasks_json(crate::tasks_api::get(engine, ctx).await)),
        "tasks.cancel" => Some(tasks_json(crate::tasks_api::cancel(ctx))),

        // Asynchronous Search API (8 ops: /_plugins/_asynchronous_search* + /_opendistro/_asynchronous_search*)
        "asynchronous_search.search" => Some(crate::async_search::submit(engine, ctx).await),
        "asynchronous_search.get" => Some(crate::async_search::get(engine, ctx).await),
        "asynchronous_search.delete" => Some(crate::async_search::delete(engine, ctx)),
        "asynchronous_search.stats" => Some(crate::async_search::stats(engine, cluster_name)),

        // Scroll API (6 ops)
        "scroll" => Some(op_scroll(engine, ctx)),
        "clear_scroll" => Some(op_clear_scroll(engine, ctx)),

        // Point-in-Time API (4 ops)
        "create_pit" => Some(op_create_pit(engine, ctx)),
        "delete_pit" => Some(op_delete_pit(engine, ctx)),
        "get_all_pits" => Some(op_get_all_pits(engine)),
        "delete_all_pits" => Some(op_delete_all_pits(engine)),

        // Search Shards API (4 ops)
        "search_shards" => Some(op_search_shards(engine, ctx)),

        // Search Templates API (12 ops)
        "render_search_template" => Some(
            blocking_search(
                engine,
                ctx,
                crate::search_template::op_render_search_template,
            )
            .await,
        ),
        "search_template" => {
            Some(blocking_search(engine, ctx, crate::search_template::op_search_template).await)
        }
        "msearch_template" => {
            Some(blocking_search(engine, ctx, crate::search_template::op_msearch_template).await)
        }

        // Rank Eval API (4 ops)
        "rank_eval" => Some(blocking_search(engine, ctx, crate::rank_eval::op_rank_eval).await),

        // Reindex / Delete-by-Query / Update-by-Query & Rethrottle (6 ops)
        "reindex" => Some(op_by_query(engine, Kind::Reindex, ctx).await),
        "delete_by_query" => Some(op_by_query(engine, Kind::Delete, ctx).await),
        "update_by_query" => Some(op_by_query(engine, Kind::Update, ctx).await),
        "reindex_rethrottle" | "delete_by_query_rethrottle" | "update_by_query_rethrottle" => {
            Some(tasks_json(crate::tasks_api::rethrottle(ctx)))
        }

        // Script introspection API (2 ops)
        "get_script_context" => Some(op_get_script_context()),
        "get_script_languages" => Some(op_get_script_languages()),

        _ => None,
    }
}

/// Returns `true` when `id` matches the compact 25-byte URL-safe base64 envelope emitted by
/// Quorix scroll contexts (as opposed to an unparseable foreign/typo identifier).
fn looks_like_quorix_scroll_id(id: &str) -> bool {
    id.len() == 34
        && id.starts_with("AV")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn op_scroll(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx);
    // A body value replaces the one of the URL.
    let scroll_id = body
        .get("scroll_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| ctx.matched.param("scroll_id").map(str::to_owned))
        .ok_or_else(|| QuorixError::ResourceNotFound {
            resource_type: "scroll".to_owned(),
            resource_id: String::new(),
            reason: "No search context found for id []".to_owned(),
        })?;
    let keep_alive = body
        .get("scroll")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| ctx.query.extra.get("scroll").cloned());
    let sec = ctx.security_context.clone();
    let mut out = Vec::with_capacity(4096);
    match crate::core_handler::run_scroll(engine, &scroll_id, keep_alive.as_deref(), &sec, &mut out)
    {
        Ok(()) => Ok(json_response(StatusCode::OK, out)),
        Err(QuorixError::ResourceNotFound { resource_type, .. })
            if resource_type == "scroll" && !looks_like_quorix_scroll_id(&scroll_id) =>
        {
            Err(QuorixError::IllegalArgument {
                reason: "Cannot parse scroll id".to_owned(),
            })
        }
        Err(err) => Err(err),
    }
}

fn op_clear_scroll(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx);
    let sec = ctx.security_context.clone();
    // A body replaces the id of the URL.
    let mut ids = Vec::new();
    if let Some(arr) = body.get("scroll_id").and_then(Value::as_array) {
        ids.extend(arr.iter().filter_map(Value::as_str).map(str::to_owned));
    } else if let Some(s) = body.get("scroll_id").and_then(Value::as_str) {
        ids.push(s.to_owned());
    } else if let Some(id) = ctx.matched.param("scroll_id") {
        ids.push(id.to_owned());
    }
    if ids.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "scroll_id is required".to_owned(),
        });
    }
    let out = if ids.iter().any(|id| id == "_all") {
        engine.clear_all_scroll_ids()
    } else {
        engine.clear_scroll_ids(&ids, &sec)?
    };
    // Nothing freed answers 404, like OpenSearch.
    let status = if out.num_freed > 0 {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    };
    json_ok(
        status,
        json!({ "succeeded": out.succeeded, "num_freed": out.num_freed }),
    )
}

fn op_create_pit(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx);
    let keep_alive = ctx
        .query
        .extra
        .get("keep_alive")
        .cloned()
        .or_else(|| {
            body.get("keep_alive")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .ok_or_else(|| QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: keep alive not specified;".to_owned(),
        })?;
    crate::keep_alive_limit::check_pit_keep_alive(engine, &keep_alive)?;
    let index = ctx.matched.param("index").map(str::to_owned);
    let resolved = engine.resolve_search_targets(index.as_deref(), false, false)?;
    if resolved.indices.is_empty() {
        return Err(QuorixError::IndexNotFound {
            index: index.unwrap_or_else(|| "_all".to_owned()),
            index_uuid: Some("_na_".to_owned()),
        });
    }
    let sec = ctx.security_context.clone();
    let total = resolved.indices.len() as u64;
    let out = engine.create_pit_snapshot(resolved, &keep_alive, &sec)?;
    json_ok(
        StatusCode::OK,
        json!({
            "pit_id": out.pit_id,
            "_shards": { "total": total, "successful": total, "skipped": 0, "failed": 0 },
            "creation_time": out.creation_time
        }),
    )
}

fn op_delete_pit(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx);
    let mut ids = Vec::new();
    if let Some(arr) = body.get("pit_id").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                ids.push(s.to_owned());
            }
        }
    } else if let Some(s) = body.get("pit_id").and_then(Value::as_str) {
        ids.push(s.to_owned());
    }
    let sec = ctx.security_context.clone();
    let out = engine.delete_pit_ids(&ids, &sec)?;
    let pits: Vec<Value> = out
        .pits
        .iter()
        .map(|p| json!({ "pit_id": p.pit_id, "successful": p.successful }))
        .collect();
    json_ok(StatusCode::OK, json!({ "pits": pits }))
}

fn op_get_all_pits(engine: &Arc<SingleNodeEngine>) -> QuorixResult<Resp> {
    let pits: Vec<Value> = engine
        .list_pit_snapshots()
        .into_iter()
        .map(|p| {
            json!({
                "pit_id": p.pit_id,
                "creation_time": p.creation_time,
                "keep_alive": p.keep_alive
            })
        })
        .collect();
    json_ok(StatusCode::OK, json!({ "pits": pits }))
}

fn op_delete_all_pits(engine: &Arc<SingleNodeEngine>) -> QuorixResult<Resp> {
    let out = engine.delete_all_pit_ids();
    let pits: Vec<Value> = out
        .pits
        .iter()
        .map(|p| json!({ "pit_id": p.pit_id, "successful": p.successful }))
        .collect();
    json_ok(StatusCode::OK, json!({ "pits": pits }))
}

fn op_search_shards(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let requested = ctx.matched.param("index");
    let names = engine.resolve_indices(requested, false, true)?;
    let view = crate::cluster_view::ClusterView::of(engine);
    let indices = view.select(Some(&names));
    let body = parse_body_json(ctx);
    let slice = body.get("slice").map(|s| {
        let read = |key: &str| s.get(key).and_then(Value::as_u64);
        (read("id"), read("max"))
    });
    if let Some((id, max)) = slice {
        let (Some(id), Some(max)) = (id, max) else {
            return Err(QuorixError::IllegalArgument {
                reason: "[slice] requires [id] and [max]".to_owned(),
            });
        };
        if max < 2 || id >= max {
            return Err(QuorixError::IllegalArgument {
                reason: "[slice] needs a [max] of at least 2 and an [id] below it".to_owned(),
            });
        }
    }
    // `_shards:0,2` limits the answer to those shards.
    let only: Option<Vec<u32>> = ctx
        .query
        .extra
        .get("preference")
        .and_then(|p| p.strip_prefix("_shards:"))
        .map(|list| {
            list.split(',')
                .take_while(|part| !part.starts_with('|'))
                .filter_map(|part| part.trim().parse().ok())
                .collect()
        });
    let keep = |index: &crate::cluster_view::IndexView, shard: u32| {
        if only.as_ref().is_some_and(|only| !only.contains(&shard)) {
            return false;
        }
        let Some((Some(id), Some(max))) = slice else {
            return true;
        };
        // The slice is applied to the position among the shards that are searched.
        let mut searched: Vec<u32> = index
            .routing
            .iter()
            .map(|r| r.shard_id.as_u32())
            .filter(|s| only.as_ref().is_none_or(|only| only.contains(s)))
            .collect();
        searched.sort_unstable();
        searched.dedup();
        let Some(ordinal) = searched.iter().position(|s| *s == shard) else {
            return false;
        };
        let (id, max, count) = (id as usize, max as usize, searched.len());
        // Same split as a `slice` query: spread over the shards, or the shards over the slices.
        if max >= count {
            ordinal == id % count
        } else {
            ordinal % max == id
        }
    };
    let details = |index: &crate::cluster_view::IndexView| {
        crate::search_shards_aliases::describe(&view.state, &index.name, requested)
    };
    let mut out = Vec::with_capacity(512);
    crate::cluster_report::write_search_shards(&mut out, &view, &indices, &keep, &details);
    Ok(crate::server::json_response(
        StatusCode::OK,
        hyper::body::Bytes::from(out),
    ))
}

/// Runs a search template or ranking evaluation on a blocking thread.
async fn blocking_search<F>(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    op: F,
) -> QuorixResult<Resp>
where
    F: FnOnce(&Arc<SingleNodeEngine>, &crate::search_template::SearchInput) -> QuorixResult<Resp>
        + Send
        + 'static,
{
    let input = crate::search_template::SearchInput::from_ctx(ctx);
    let engine = Arc::clone(engine);
    blocking(move || op(&engine, &input)).await
}

async fn blocking<T, F>(f: F) -> QuorixResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(res) => res,
        Err(err) => Err(QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        }),
    }
}

fn value_to_script_param(value: &Value) -> quorix_query::ScriptParam {
    match value {
        Value::Null => quorix_query::ScriptParam::Null,
        Value::Bool(b) => quorix_query::ScriptParam::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                quorix_query::ScriptParam::Int(i)
            } else if let Some(f) = n.as_f64() {
                quorix_query::ScriptParam::Float(f)
            } else {
                quorix_query::ScriptParam::Null
            }
        }
        Value::String(s) => quorix_query::ScriptParam::String(s.clone()),
        Value::Array(a) => {
            let mut all_numeric = !a.is_empty();
            let mut floats = Vec::with_capacity(a.len());
            for item in a {
                if let Some(f) = item.as_f64() {
                    floats.push(f as f32);
                } else {
                    all_numeric = false;
                    break;
                }
            }
            if all_numeric {
                quorix_query::ScriptParam::FloatArray(floats)
            } else {
                quorix_query::ScriptParam::Array(a.iter().map(value_to_script_param).collect())
            }
        }
        Value::Object(o) => {
            let mut map = std::collections::BTreeMap::new();
            for (k, v) in o {
                map.insert(k.clone(), value_to_script_param(v));
            }
            quorix_query::ScriptParam::Object(map)
        }
    }
}

pub(crate) fn parse_script_value(value: &Value) -> QuorixResult<quorix_query::ScriptSpec> {
    match value {
        Value::String(src) => {
            let spec = quorix_query::ScriptSpec::painless(src.clone());
            spec.validate()?;
            Ok(spec)
        }
        Value::Object(obj) => {
            let mut spec = quorix_query::ScriptSpec::default();
            for (k, v) in obj {
                match k.as_str() {
                    "source" | "inline" => {
                        spec.source = v
                            .as_str()
                            .ok_or_else(|| QuorixError::IllegalArgument {
                                reason: "script [source] must be a string".to_owned(),
                            })?
                            .to_owned();
                    }
                    "lang" => {
                        spec.lang = v
                            .as_str()
                            .ok_or_else(|| QuorixError::IllegalArgument {
                                reason: "script [lang] must be a string".to_owned(),
                            })?
                            .to_owned();
                    }
                    "params" => {
                        let params = v.as_object().ok_or_else(|| QuorixError::IllegalArgument {
                            reason: "script [params] must be an object".to_owned(),
                        })?;
                        for (pk, pv) in params {
                            spec.params.insert(pk.clone(), value_to_script_param(pv));
                        }
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unknown field [{other}] in [script]"),
                        });
                    }
                }
            }
            spec.validate()?;
            Ok(spec)
        }
        _ => Err(QuorixError::IllegalArgument {
            reason: "[script] must be a string or object".to_owned(),
        }),
    }
}

fn tasks_json(result: QuorixResult<Value>) -> QuorixResult<Resp> {
    json_ok(StatusCode::OK, result?)
}

async fn op_by_query(
    engine: &Arc<SingleNodeEngine>,
    kind: Kind,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    match crate::by_query::handle(engine, ctx, kind).await {
        Ok((status, body)) => json_ok(status, body),
        Err(err) => {
            if let QuorixError::IllegalArgument { ref reason } = err
                && (reason.starts_with("painless compile error")
                    || reason.starts_with("painless runtime error"))
            {
                let mut envelope = err.to_envelope();
                envelope.error.error_type = "script_exception".to_owned();
                for rc in &mut envelope.error.root_cause {
                    rc.error_type = "script_exception".to_owned();
                }
                return Ok(error_envelope_response(&envelope));
            }
            Err(err)
        }
    }
}

fn op_get_script_context() -> QuorixResult<Resp> {
    crate::script_context_api::op_get_script_context()
}

fn op_get_script_languages() -> QuorixResult<Resp> {
    json_ok(
        StatusCode::OK,
        json!({
            "types_allowed": ["inline", "stored"],
            "language_contexts": [
                {
                    "language": "painless",
                    "contexts": [
                        "aggs", "aggs_combine", "aggs_init", "aggs_map", "aggs_reduce",
                        "derived_field", "field", "filter", "ingest", "number_sort",
                        "score", "similarity", "similarity_weight", "string_sort",
                        "terms_set", "update"
                    ]
                },
                {
                    "language": "mustache",
                    "contexts": ["search_template"]
                }
            ]
        }),
    )
}
