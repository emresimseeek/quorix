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
        "scroll" => Some(op_scroll(engine, ctx).await),
        "clear_scroll" => Some(op_clear_scroll(engine, ctx).await),

        // Point-in-Time API (4 ops)
        "create_pit" => Some(op_create_pit(engine, ctx).await),
        "delete_pit" => Some(op_delete_pit(engine, ctx).await),
        "get_all_pits" => Some(op_get_all_pits(engine)),
        "delete_all_pits" => Some(op_delete_all_pits(engine, ctx).await),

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

/// The body of a request that reads or closes a context. A key that is not known is refused.
struct ContextBody {
    /// The ids, `None` when the body names none.
    ids: Option<Vec<String>>,
    /// `scroll`.
    keep_alive: Option<String>,
}

/// Reads `{"<id_key>": ...}`. `one` is the form of a request that reads the next page: a single
/// id, and `scroll` beside it.
fn context_body(ctx: &HttpRequestContext, id_key: &str, one: bool) -> QuorixResult<ContextBody> {
    let illegal = |reason: String| QuorixError::IllegalArgument { reason };
    let mut out = ContextBody {
        ids: None,
        keep_alive: None,
    };
    if ctx.effective_body.trim_ascii().is_empty() {
        return Ok(out);
    }
    let body: Value =
        serde_json::from_slice(&ctx.effective_body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse JSON: {err}"),
            line: u32::try_from(err.line()).ok(),
            col: u32::try_from(err.column()).ok(),
            caused_by: None,
        })?;
    let Value::Object(body) = body else {
        return Err(illegal(
            "Malformed content, must start with an object".to_owned(),
        ));
    };
    let text = |value: &Value| match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    };
    for (key, value) in body {
        match value {
            Value::String(id) if one && key == id_key => out.ids = Some(vec![id]),
            Value::String(time) if one && key == "scroll" => out.keep_alive = Some(time),
            Value::Array(items) if !one && key == id_key => {
                let ids: Option<Vec<String>> = items.iter().map(text).collect();
                out.ids = Some(ids.ok_or_else(|| {
                    illegal(format!(
                        "{id_key} array element should only contain {id_key}"
                    ))
                })?);
            }
            value if !one && key == id_key => {
                let id = text(&value).ok_or_else(|| {
                    illegal(format!("{id_key} element should only contain {id_key}"))
                })?;
                out.ids = Some(vec![id]);
            }
            other => {
                let token = match other {
                    Value::Null => "VALUE_NULL",
                    Value::Bool(_) => "VALUE_BOOLEAN",
                    Value::Number(_) => "VALUE_NUMBER",
                    Value::String(_) => "VALUE_STRING",
                    Value::Array(_) => "START_ARRAY",
                    Value::Object(_) => "START_OBJECT",
                };
                return Err(illegal(format!(
                    "Unknown parameter [{key}] in request body or parameter is of the wrong type[{token}] "
                )));
            }
        }
    }
    Ok(out)
}

/// The ids of the points in time that the body names.
pub(crate) fn pit_ids_of(ctx: &HttpRequestContext) -> QuorixResult<Vec<String>> {
    Ok(context_body(ctx, "pit_id", false)?.ids.unwrap_or_default())
}

/// `scroll_id` of the URL, as part of the path or as a parameter.
fn url_scroll_id(ctx: &HttpRequestContext) -> Option<String> {
    ctx.matched
        .param("scroll_id")
        .map(str::to_owned)
        .or_else(|| ctx.query.extra.get("scroll_id").cloned())
}

fn validation_failed(what: &str) -> QuorixError {
    QuorixError::ActionRequestValidation {
        reason: format!("Validation Failed: 1: {what};"),
    }
}

async fn op_scroll(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = context_body(ctx, "scroll_id", true)?;
    // A body value replaces the one of the URL.
    let scroll_id = body
        .ids
        .and_then(|mut ids| ids.pop())
        .or_else(|| url_scroll_id(ctx))
        .ok_or_else(|| validation_failed("scrollId is missing"))?;
    let keep_alive = body
        .keep_alive
        .or_else(|| ctx.query.extra.get("scroll").cloned());
    let sec = ctx.security_context.clone();
    if crate::cross_cursor::is_cross(&scroll_id)
        && let Some(cursor) =
            crate::remote_clusters::decode_cross_pit_for_access(engine, &scroll_id)
    {
        let eng = Arc::clone(engine);
        let sec_for_local = sec.clone();
        let out = crate::remote_clusters::execute_scroll_page_with_local(
            engine,
            &scroll_id,
            &cursor,
            keep_alive.as_deref(),
            &sec,
            move |local_id, ka| {
                let eng = Arc::clone(&eng);
                let sec_for_local = sec_for_local.clone();
                async move {
                    blocking(move || {
                        let mut out = Vec::with_capacity(4096);
                        crate::core_handler::run_scroll(
                            &eng,
                            &local_id,
                            ka.as_deref(),
                            &sec_for_local,
                            &mut out,
                        )?;
                        if ka.is_none() {
                            eng.clear_scroll_ids(std::slice::from_ref(&local_id), &sec_for_local)?;
                        }
                        Ok(out)
                    })
                    .await
                }
            },
            None,
        )
        .await?;
        return Ok(json_response(StatusCode::OK, out));
    }
    let mut out = Vec::with_capacity(4096);
    match crate::core_handler::run_scroll(engine, &scroll_id, keep_alive.as_deref(), &sec, &mut out)
    {
        Ok(()) => {
            // A page that asks for no more time is the last one.
            if keep_alive.is_none() {
                engine.clear_scroll_ids(std::slice::from_ref(&scroll_id), &sec)?;
            }
            Ok(json_response(StatusCode::OK, out))
        }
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

async fn op_clear_scroll(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let sec = ctx.security_context.clone();
    // A body replaces the id of the URL.
    let ids = context_body(ctx, "scroll_id", false)?
        .ids
        .unwrap_or_else(|| {
            url_scroll_id(ctx)
                .unwrap_or_default()
                .split(',')
                .filter(|id| !id.is_empty())
                .map(str::to_owned)
                .collect()
        });
    if ids.is_empty() {
        return Err(validation_failed("no scroll ids specified"));
    }
    if ids.iter().any(|id| id == "_all") {
        let drained = if engine.is_security_enforced() {
            let allow_all = sec.allows_cluster("*");
            let owner = crate::remote_search::ContextOwner {
                user: &sec.principal.username,
                tenant: &sec.tenant,
                security_epoch: sec.security_epoch,
                node: "",
            };
            crate::remote_clusters::remote_scroll_contexts(engine).take_all_authorized(
                owner,
                allow_all,
                std::time::Instant::now(),
                "scroll",
            )?
        } else {
            crate::remote_clusters::remote_scroll_contexts(engine).take_all()
        };
        let (remote_ok, remote_freed) =
            crate::remote_clusters::close_drained_scroll_states(engine, drained).await;
        let out = engine.clear_all_scroll_ids();
        let num_freed = (out.num_freed as u64).saturating_add(remote_freed);
        let status = if num_freed > 0 {
            StatusCode::OK
        } else {
            StatusCode::NOT_FOUND
        };
        return json_ok(
            status,
            json!({ "succeeded": out.succeeded && remote_ok, "num_freed": num_freed }),
        );
    }
    let has_remote = ids.iter().any(|id| {
        crate::cross_cursor::is_cross(id)
            && crate::remote_clusters::decode_cross_pit_for_access(engine, id).is_some()
    });
    if has_remote {
        let mut succeeded = true;
        let mut num_freed = 0u64;
        let mut saw_missing = false;
        for id in &ids {
            if crate::cross_cursor::is_cross(id)
                && let Some(cursor) =
                    crate::remote_clusters::decode_cross_pit_for_access(engine, id)
            {
                let eng = Arc::clone(engine);
                let sec_for_local = sec.clone();
                let (ok, n, miss) = crate::remote_clusters::clear_remote_scroll_with_local(
                    engine,
                    id,
                    &cursor,
                    &sec,
                    move |local_id| async move {
                        match eng.clear_scroll_ids(&[local_id], &sec_for_local) {
                            Ok(out) => (out.succeeded, out.num_freed as u64, out.num_freed == 0),
                            Err(_) => (false, 0, false),
                        }
                    },
                )
                .await?;
                succeeded &= ok;
                num_freed = num_freed.saturating_add(n);
                saw_missing |= miss;
            } else {
                let out = engine.clear_scroll_ids(std::slice::from_ref(id), &sec)?;
                succeeded &= out.succeeded;
                num_freed = num_freed.saturating_add(out.num_freed as u64);
                saw_missing |= out.num_freed == 0;
            }
        }
        let status = if num_freed == 0 && saw_missing {
            StatusCode::NOT_FOUND
        } else if num_freed > 0 {
            StatusCode::OK
        } else {
            StatusCode::NOT_FOUND
        };
        return json_ok(
            status,
            json!({ "succeeded": succeeded, "num_freed": num_freed }),
        );
    }
    let out = engine.clear_scroll_ids(&ids, &sec)?;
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

async fn op_create_pit(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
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
    if crate::remote_clusters::has_remote_target(index.as_deref()) {
        let ignore = ctx
            .query
            .extra
            .get("ignore_unavailable")
            .is_some_and(|v| v != "false");
        let allow = ctx
            .query
            .extra
            .get("allow_no_indices")
            .is_none_or(|v| v != "false");
        let split = crate::remote_clusters::split_targets(
            engine.remote_clusters(),
            index.as_deref(),
            ignore,
            allow,
        )?;
        let eng = Arc::clone(engine);
        let sec = ctx.security_context.clone();
        let sec_for_local = sec.clone();
        let keep_for_local = keep_alive.clone();
        let out = crate::remote_clusters::execute_create_pit_with_local(
            engine,
            &split,
            &ctx.effective_body,
            &ctx.query.extra,
            &sec,
            move |local_expr, _body, _params| async move {
                let resolved = eng.resolve_search_targets(local_expr.as_deref(), false, false)?;
                if resolved.indices.is_empty() {
                    return Err(QuorixError::IndexNotFound {
                        index: local_expr.unwrap_or_else(|| "_all".to_owned()),
                        index_uuid: Some("_na_".to_owned()),
                    });
                }
                let total = u64::from(eng.shard_total_of(&resolved));
                let out = eng.create_pit_snapshot(resolved, &keep_for_local, &sec_for_local)?;
                serde_json::to_vec(&json!({
                    "pit_id": out.pit_id,
                    "_shards": { "total": total, "successful": total, "skipped": 0, "failed": 0 },
                    "creation_time": out.creation_time
                }))
                .map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize local create_pit response: {err}"),
                    caused_by: None,
                })
            },
            None,
        )
        .await?;
        return Ok(json_response(StatusCode::OK, out));
    }
    let mut resolved = engine.resolve_search_targets(index.as_deref(), false, false)?;
    if let Some(filters) = crate::core_handler::decode_header_filters(engine, &ctx.headers)? {
        resolved.index_filters = filters
            .into_iter()
            .filter(|(name, list)| !list.is_empty() && resolved.indices.contains(name))
            .collect();
    }
    if let Some(raw_units) = ctx
        .headers
        .get(crate::remote_search::UNITS_HEADER)
        .and_then(|v| v.to_str().ok())
    {
        let units: std::collections::BTreeMap<String, Vec<u32>> =
            serde_json::from_str(raw_units).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid unit header: {err}"),
            })?;
        if !units.is_empty() {
            engine.check_local_in_sync_units(&resolved.indices, &units)?;
            for name in &resolved.indices {
                if let Some(list) = units.get(name) {
                    resolved
                        .index_shards
                        .insert(name.clone(), list.iter().copied().collect());
                }
            }
        }
    }
    if resolved.indices.is_empty() {
        return Err(QuorixError::IndexNotFound {
            index: index.unwrap_or_else(|| "_all".to_owned()),
            index_uuid: Some("_na_".to_owned()),
        });
    }
    let sec = ctx.security_context.clone();
    let total = u64::from(engine.shard_total_of(&resolved));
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

async fn op_delete_pit(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let ids = pit_ids_of(ctx)?;
    if ids.is_empty() {
        return Err(validation_failed("no pit ids specified"));
    }
    let sec = ctx.security_context.clone();
    let has_remote = ids.iter().any(|id| {
        crate::cross_cursor::is_cross(id)
            && crate::remote_clusters::decode_cross_pit_for_access(engine, id).is_some()
    });
    if has_remote {
        let mut pits = Vec::with_capacity(ids.len());
        for id in &ids {
            if crate::cross_cursor::is_cross(id)
                && let Some(cursor) =
                    crate::remote_clusters::decode_cross_pit_for_access(engine, id)
            {
                let eng = Arc::clone(engine);
                let sec_for_local = sec.clone();
                let ok = crate::remote_clusters::delete_remote_pit_with_local(
                    engine,
                    id,
                    &cursor,
                    &sec,
                    move |local_id| async move {
                        eng.delete_pit_ids(&[local_id], &sec_for_local)
                            .is_ok_and(|out| out.pits.iter().all(|p| p.successful))
                    },
                )
                .await?;
                pits.push(json!({ "pit_id": id, "successful": ok }));
            } else {
                let out = engine.delete_pit_ids(std::slice::from_ref(id), &sec)?;
                for p in out.pits {
                    pits.push(json!({ "pit_id": p.pit_id, "successful": p.successful }));
                }
            }
        }
        return json_ok(StatusCode::OK, json!({ "pits": pits }));
    }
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
        .list_pit_snapshots_with_attachments()
        .into_iter()
        .map(|(meta, attachment)| {
            let mixed = attachment
                .as_ref()
                .and_then(|att| att.downcast_ref::<crate::remote_clusters::RemotePitState>());
            let pit_id = mixed.map_or(meta.pit_id.as_str(), |st| st.client_id());
            json!({
                "pit_id": pit_id,
                "creation_time": meta.creation_time_ms,
                "keep_alive": meta.keep_alive_ms
            })
        })
        .collect();
    json_ok(StatusCode::OK, json!({ "pits": pits }))
}

async fn op_delete_all_pits(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let sec = &ctx.security_context;
    // OpenSearch `_all` deletes local and mixed PITs only; purely remote PITs are left open.
    let auth_drained = if engine.is_security_enforced() {
        let allow_all = sec.allows_cluster("*");
        let owner = crate::remote_search::ContextOwner {
            user: &sec.principal.username,
            tenant: &sec.tenant,
            security_epoch: sec.security_epoch,
            node: "",
        };
        Some(
            crate::remote_clusters::remote_pit_contexts(engine).take_all_matching_authorized(
                owner,
                allow_all,
                std::time::Instant::now(),
                "pit",
                |st| st.local_id().is_some(),
            )?,
        )
    } else {
        None
    };
    let local_drained = engine.delete_all_pit_ids_with_attachments();
    let mut mixed_states = Vec::new();
    let mut pure_local_ids = Vec::new();
    let mut seen_local_ids = std::collections::HashSet::new();
    for (local_id, attachment) in local_drained {
        if let Some(mixed) = attachment
            .as_ref()
            .and_then(|att| att.downcast_ref::<crate::remote_clusters::RemotePitState>())
        {
            seen_local_ids.insert(local_id);
            mixed_states.push(mixed.clone());
        } else {
            pure_local_ids.push(local_id);
        }
    }
    let mut pits = crate::remote_clusters::close_drained_pit_states(engine, mixed_states).await;
    if let Some(extra) = auth_drained {
        // Close any mixed remote halves whose local snapshot had already expired.
        let unattached: Vec<_> = extra
            .into_iter()
            .filter(|st| st.local_id().is_none_or(|id| !seen_local_ids.contains(id)))
            .collect();
        if !unattached.is_empty() {
            let _ = crate::remote_clusters::close_drained_pit_states(engine, unattached).await;
        }
    }
    for local_id in pure_local_ids {
        pits.push(json!({ "pit_id": local_id, "successful": true }));
    }
    json_ok(StatusCode::OK, json!({ "pits": pits }))
}

fn op_search_shards(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let requested = ctx.matched.param("index");
    let names = engine.resolve_indices(requested, false, true)?;
    let mut resolved = engine.resolve_search_targets(requested, false, true)?;
    engine.restrict_search_routing(&mut resolved, requested, &ctx.query.extra)?;
    if let Ok(body) = serde_json::from_slice::<Value>(&ctx.effective_body)
        && let Some(slice) = body.get("slice")
    {
        let number = |key: &str| {
            slice
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
        };
        if let (Some(id), Some(max)) = (number("id"), number("max")) {
            crate::routing_ops::restrict_by_slice(
                &engine.metadata_store().current_state(),
                &mut resolved,
                id,
                max,
            );
        }
    }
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
    let (_, preference) = crate::routing_ops::parse_preference_checked(
        ctx.query.extra.get("preference").map(String::as_str),
    )?;
    let mut out = Vec::with_capacity(512);
    let aliases = crate::routing_ops::search_shards_aliases(
        &engine.metadata_store().current_state(),
        requested,
    );
    crate::cluster_report::write_search_shards(
        &mut out,
        &view,
        &indices,
        &resolved.index_shards,
        &aliases,
        &preference,
    )?;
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
                let mut envelope = crate::server::err_to_http_envelope(&err);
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
