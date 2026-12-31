//! HTTP handlers and unified dispatcher for all remaining `indices.*` operations
//! plus `field_caps` and `explain`.
//!
//! Uses streaming `sonic-rs` SAX parsing ([`crate::sax`]) and zero-DOM JSON writers
//! ([`crate::json_out`]) exclusively.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::render_mapping_json_with_analyzers;
use quorix_search::ScoreExplanation;
use quorix_search::response::ExactNumber;

use crate::engine::SingleNodeEngine;
use crate::indices_ops::FieldCapEntry;
use crate::json_out::{write_bool, write_f32, write_f64, write_json_str, write_key, write_u64};
use crate::sax::{DocArenaPool, parse_document_dedup};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

pub(crate) type Resp = Response<FullBytesBody>;

pub(crate) async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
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

pub(crate) fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
}

pub(crate) fn required_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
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

fn param_u64(params: &BTreeMap<String, String>, name: &str) -> QuorixResult<Option<u64>> {
    match params.get(name).map(String::as_str) {
        None | Some("") => Ok(None),
        Some(raw) => raw
            .parse::<u64>()
            .map(Some)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("Failed to parse int parameter [{name}] with value [{raw}]"),
            }),
    }
}

fn split_csv(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn write_shards_header(out: &mut Vec<u8>, total: u64, successful: u64) {
    out.extend_from_slice(b"\"_shards\":{\"total\":");
    write_u64(out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(out, successful);
    out.extend_from_slice(b",\"failed\":0}");
}

fn write_string_array(out: &mut Vec<u8>, items: &[String]) {
    out.push(b'[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(out, item);
    }
    out.push(b']');
}

fn write_str_slice_array(out: &mut Vec<u8>, items: &[&str]) {
    out.push(b'[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(out, item);
    }
    out.push(b']');
}

fn write_ack_with_index(index: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + index.len());
    out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"index\":");
    write_json_str(&mut out, index);
    out.push(b'}');
    out
}

fn write_explanation(out: &mut Vec<u8>, exp: &ScoreExplanation) {
    out.extend_from_slice(b"{\"value\":");
    match exp.exact {
        Some(ExactNumber::Long(value)) => out.extend_from_slice(value.to_string().as_bytes()),
        Some(ExactNumber::Double(value)) => write_f64(out, value),
        None => write_f32(out, exp.value),
    }
    out.extend_from_slice(b",\"description\":");
    write_json_str(out, &exp.description);
    out.extend_from_slice(b",\"details\":[");
    for (i, child) in exp.details.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_explanation(out, child);
    }
    out.extend_from_slice(b"]}");
}

/// Extracts the inner `query` JSON slice from a body (`{"query": {...}}` or raw query object),
/// returning `{"match_all":{}}` if empty. Uses zero DOM allocations.
/// Returns the raw byte slice of the top-level `"query"` value padded on the left with spaces
/// (preserving newlines) so downstream Query DSL parse errors keep the request's `line`/`col`.
fn raw_query_value_padded(body: &[u8]) -> Option<String> {
    let mut i = 0usize;
    while i < body.len() && body[i].is_ascii_whitespace() {
        i += 1;
    }
    if body.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    while i < body.len() && body[i].is_ascii_whitespace() {
        i += 1;
    }
    if body.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    let key_start = i;
    while i < body.len() && body[i] != b'"' {
        if body[i] == b'\\' {
            i += 1;
        }
        i += 1;
    }
    let key = std::str::from_utf8(body.get(key_start..i)?).ok()?;
    if key != "query" {
        return None;
    }
    i += 1;
    while i < body.len() && body[i].is_ascii_whitespace() {
        i += 1;
    }
    if body.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    while i < body.len() && body[i].is_ascii_whitespace() {
        i += 1;
    }
    let val_start = i;
    let mut end = body.len();
    while end > val_start && body[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if body.get(end.checked_sub(1)?) != Some(&b'}') {
        return None;
    }
    end -= 1;
    while end > val_start && body[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut padded = Vec::with_capacity(end);
    for &b in &body[..val_start] {
        padded.push(if b == b'\n' { b'\n' } else { b' ' });
    }
    padded.extend_from_slice(&body[val_start..end]);
    String::from_utf8(padded).ok()
}

fn extract_query_json_slice(ctx: &HttpRequestContext) -> QuorixResult<String> {
    let body = ctx.effective_body.as_ref();
    if !body.iter().all(u8::is_ascii_whitespace) {
        let mut arena = DocArenaPool::new();
        let parsed = parse_document_dedup(body, &mut arena)?;
        let mut has_query = false;
        let mut query_json = None;
        for field in parsed.root.iter() {
            let (key, value) = (field.key, &field.value);
            if key != "query" {
                return Err(QuorixError::Parsing {
                    reason: format!("request does not support [{key}]"),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
            has_query = true;
            if parsed.duplicate_overrides == 0 && query_json.is_none() {
                query_json = raw_query_value_padded(body);
            }
            if query_json.is_none() {
                let mut out = Vec::with_capacity(body.len());
                crate::json_out::write_arena_value(&mut out, value);
                query_json = String::from_utf8(out).ok();
            }
        }
        return Ok(if has_query {
            query_json.unwrap_or_else(|| "{\"match_all\":{}}".to_owned())
        } else {
            "{\"match_all\":{}}".to_owned()
        });
    }
    if let Some(dsl) = crate::search_dsl::query_from_q(&ctx.query.extra)?
        && let Ok(text) = String::from_utf8(dsl)
    {
        return Ok(text);
    }
    Ok("{\"match_all\":{}}".to_owned())
}

/// Dispatches all remaining `indices.*` operations plus `field_caps`, `explain`,
/// `termvectors`, and `mtermvectors`.
///
/// Returns `None` if `ctx.matched.route.operation_group` is not handled here.
pub async fn dispatch_indices_extended(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "indices.close" => Some(op_close(engine, ctx).await),
        "indices.open" => Some(op_open(engine, ctx).await),
        "indices.add_block" => Some(op_add_block(engine, ctx).await),
        "indices.shrink" => Some(op_shrink(engine, ctx).await),
        "indices.split" => Some(op_split(engine, ctx).await),
        "indices.clone" => Some(op_clone(engine, ctx).await),
        "indices.convert_shards" => {
            Some(crate::convert_shards::op_convert_shards(engine, ctx).await)
        }
        "indices.forcemerge" => Some(op_forcemerge(engine, ctx).await),
        "indices.clear_cache" => Some(op_clear_cache(engine, ctx).await),
        "indices.recovery" => Some(op_recovery(engine, ctx).await),
        "indices.segments" => Some(op_segments(engine, ctx).await),
        "indices.shard_stores" => Some(op_shard_stores(engine, ctx).await),
        "indices.resolve_index" => Some(op_resolve_index(engine, ctx).await),
        "indices.get_field_mapping" => Some(op_get_field_mapping(engine, ctx).await),
        "indices.validate_query" => Some(op_validate_query(engine, ctx).await),
        "indices.upgrade" => Some(op_upgrade(engine, ctx).await),
        "indices.get_upgrade" => Some(op_get_upgrade(engine, ctx).await),
        "field_caps" => Some(op_field_caps(engine, ctx).await),
        "explain" => Some(op_explain(engine, ctx).await),
        "termvectors" => Some(crate::term_vectors::op_termvectors(engine, ctx).await),
        "mtermvectors" => Some(crate::term_vectors::op_mtermvectors(engine, ctx).await),
        _ => None,
    }
}

async fn op_close(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let opts = crate::index_expr::options_of(
        ctx,
        quorix_index::IndicesOptions {
            allow_data_streams: false,
            ..quorix_index::IndicesOptions::strict_expand_open()
        },
    )?;
    let eng = Arc::clone(engine);
    let targets = blocking(move || {
        eng.fail_destructive(&index)?;
        let state = eng.metadata_store().current_state();
        let targets = quorix_index::resolve_indices_with(&state, Some(&index), &opts)?;
        let write_indices: Vec<&str> = state
            .data_streams
            .values()
            .filter_map(|ds| ds.current_write_index())
            .filter(|write| targets.iter().any(|name| name == write))
            .collect();
        if !write_indices.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot close the following data stream write indices [{}]",
                    write_indices.join(",")
                ),
            });
        }
        for name in &targets {
            eng.close_index(name)?;
        }
        Ok(targets)
    })
    .await?;
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"indices\":{");
    for (i, name) in targets.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, name);
        out.extend_from_slice(b"{\"closed\":true}");
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_open(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let opts = crate::index_expr::options_of(
        ctx,
        quorix_index::IndicesOptions {
            expand_closed: true,
            expand_open: false,
            allow_data_streams: false,
            ..quorix_index::IndicesOptions::strict_expand_open()
        },
    )?;
    let wait = param_bool(&ctx.query.extra, "wait_for_completion", true)?;
    let eng = Arc::clone(engine);
    let work = move || -> QuorixResult<serde_json::Value> {
        eng.fail_destructive(&index)?;
        let state = eng.metadata_store().current_state();
        let targets = quorix_index::resolve_indices_with(&state, Some(&index), &opts)?;
        for name in &targets {
            eng.open_index(name)?;
        }
        Ok(serde_json::json!({"acknowledged": true, "shards_acknowledged": true}))
    };
    if !wait {
        let description = format!(
            "open indices [{}]",
            ctx.matched.param("index").unwrap_or_default()
        );
        let id = crate::admin_task::start(
            &ctx.security_context,
            "indices:admin/open",
            description,
            Vec::new(),
            work,
        );
        return Ok(ok_json(
            StatusCode::OK,
            serde_json::to_vec(&crate::admin_task::started(&id)).unwrap_or_default(),
        ));
    }
    let body = blocking(work).await?;
    Ok(ok_json(
        StatusCode::OK,
        serde_json::to_vec(&body).unwrap_or_default(),
    ))
}

async fn op_add_block(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let block = required_param(ctx, "block")?;
    let eng = Arc::clone(engine);
    let out_targets = blocking(move || {
        eng.fail_destructive(&index)?;
        let targets = eng.resolve_indices(Some(&index), false, false)?;
        for name in &targets {
            eng.add_block(name, &block)?;
        }
        Ok(targets)
    })
    .await?;
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"indices\":[");
    for (i, name) in out_targets.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, name);
        out.extend_from_slice(b",\"blocked\":true}");
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

type ResizeFn =
    fn(&SingleNodeEngine, &str, &str, &[u8]) -> QuorixResult<Arc<quorix_common::IndexMetadata>>;

async fn resize(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    verb: &'static str,
    run: ResizeFn,
) -> QuorixResult<Resp> {
    if ctx
        .query
        .extra
        .get("copy_settings")
        .is_some_and(|v| v == "false")
    {
        return Err(QuorixError::IllegalArgument {
            reason: "[copySettings] can not be explicitly set to [false]".to_owned(),
        });
    }
    let index = required_param(ctx, "index")?;
    let target = required_param(ctx, "target")?;
    let body = ctx.effective_body.clone();
    let wait = param_bool(&ctx.query.extra, "wait_for_completion", true)?;
    let eng = Arc::clone(engine);
    let (src, dst) = (index.clone(), target.clone());
    let work = move || run(&eng, &src, &dst, &body);
    if !wait {
        // Match OpenSearch 3.10.1: only our placement-version 5 readiness gate runs before the
        // task is created; request errors are recorded inside the task result.
        engine.check_resize_placement_ready()?;
        let id = crate::admin_task::start_with_cancellable(
            &ctx.security_context,
            "indices:admin/resize",
            format!("{verb} from [{index}] to [{target}]"),
            vec![index.clone(), target.clone()],
            false,
            move || {
                let meta = work()?;
                Ok(
                    serde_json::json!({"acknowledged": true, "shards_acknowledged": true, "index": meta.name}),
                )
            },
        );
        return Ok(ok_json(
            StatusCode::OK,
            serde_json::to_vec(&crate::admin_task::started(&id)).unwrap_or_default(),
        ));
    }
    let meta = blocking(work).await?;
    Ok(ok_json(StatusCode::OK, write_ack_with_index(&meta.name)))
}

async fn op_shrink(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    resize(engine, ctx, "shrink", |e, i, t, b| e.shrink_index(i, t, b)).await
}

async fn op_split(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    resize(engine, ctx, "split", |e, i, t, b| e.split_index(i, t, b)).await
}

async fn op_clone(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    resize(engine, ctx, "clone", |e, i, t, b| e.clone_index(i, t, b)).await
}

async fn op_forcemerge(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    // The Java client always sends it, `-1` when the caller names no number; 0 and below mean the default.
    let max_num_segments = match ctx.query.extra.get("max_num_segments") {
        Some(raw) if raw.parse::<i64>().is_ok_and(|n| n <= 0) => None,
        _ => param_u64(&ctx.query.extra, "max_num_segments")?,
    };
    let only_expunge_deletes = param_bool(&ctx.query.extra, "only_expunge_deletes", false)?;
    let flush = param_bool(&ctx.query.extra, "flush", true)?;
    let primary_only = param_bool(&ctx.query.extra, "primary_only", false)?;
    let wait = param_bool(&ctx.query.extra, "wait_for_completion", true)?;
    let opts =
        crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
    let eng = Arc::clone(engine);
    let run = move || -> QuorixResult<crate::indices_ops::BroadcastShardsResult> {
        let state = eng.metadata_store().current_state();
        let targets = quorix_index::resolve_indices_with(&state, expr.as_deref(), &opts)?;
        crate::indices_ops::run_broadcast_shards(&eng, &targets, primary_only, true, |shard| {
            eng.forcemerge_shard(shard, max_num_segments, only_expunge_deletes, flush)
        })
    };
    if !wait {
        let shown = ctx.matched.param("index").unwrap_or_default();
        let description = format!(
            "Force-merge indices [{shown}], maxSegments[{}], onlyExpungeDeletes[{only_expunge_deletes}], flush[{flush}], primaryOnly[{primary_only}]",
            max_num_segments.map_or_else(|| "-1".to_owned(), |n| n.to_string()),
        );
        let id = crate::admin_task::start(
            &ctx.security_context,
            "indices:admin/forcemerge",
            description,
            Vec::new(),
            move || run().map(|result| result.to_json()),
        );
        return Ok(ok_json(
            StatusCode::OK,
            serde_json::to_vec(&crate::admin_task::started(&id)).unwrap_or_default(),
        ));
    }
    let result = blocking(run).await?;
    let mut out = Vec::with_capacity(64);
    result.write_json(&mut out);
    Ok(ok_json(result.status_code(), out))
}

async fn op_clear_cache(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let eng = Arc::clone(engine);
    let result = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        let mut cleared = false;
        let result =
            crate::indices_ops::run_broadcast_shards(&eng, &targets, false, false, |_| {
                cleared = true;
                Ok(())
            })?;
        if cleared || targets.is_empty() {
            eng.clear_request_cache();
        }
        Ok(result)
    })
    .await?;
    let mut out = Vec::with_capacity(64);
    result.write_json(&mut out);
    Ok(ok_json(result.status_code(), out))
}

fn write_recovery_node(out: &mut Vec<u8>, node: &quorix_common::ClusterNode) {
    out.extend_from_slice(b"{\"id\":");
    write_json_str(out, node.id.as_str());
    out.extend_from_slice(b",\"host\":");
    write_json_str(out, crate::cluster_view::host_of(&node.data_addr));
    out.extend_from_slice(b",\"transport_address\":");
    let host = crate::cluster_view::host_of(&node.data_addr);
    let port = node.data_addr.rsplit_once(':').map_or("9300", |(_, p)| p);
    write_json_str(out, &format!("{host}:{port}"));
    out.extend_from_slice(b",\"ip\":");
    write_json_str(out, crate::cluster_view::host_of(&node.data_addr));
    out.extend_from_slice(b",\"name\":");
    write_json_str(out, &node.name);
    out.push(b'}');
}

/// An expression that matches nothing is an error when empty results are not allowed.
fn none_matched(
    targets: &[String],
    expr: Option<&str>,
    allow_no_indices: bool,
) -> QuorixResult<()> {
    if allow_no_indices || !targets.is_empty() {
        return Ok(());
    }
    Err(QuorixError::IndexNotFound {
        index: expr.filter(|e| !e.is_empty()).unwrap_or("_all").to_owned(),
        index_uuid: None,
    })
}

async fn op_recovery(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let eng = Arc::clone(engine);
    let infos = blocking(move || {
        let mut targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        // The nodes that hold the other indices answer for those.
        crate::cluster_view::ClusterView::of(&eng).retain_held(&mut targets);
        eng.recovery_info(&targets)
    })
    .await?;
    let view = crate::cluster_view::ClusterView::of(engine);
    let active_only = ctx
        .query
        .extra
        .get("active_only")
        .is_some_and(|v| v.is_empty() || v == "true");
    let detailed = ctx
        .query
        .extra
        .get("detailed")
        .is_some_and(|v| v.is_empty() || v == "true");
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    let mut first_index = true;
    for info in &infos {
        let Some(index) = view.index(&info.index) else {
            continue;
        };
        let mut first = true;
        let mut body = Vec::new();
        let is_split = index.is_split();
        let clustered = view.data_node_count() >= 2;
        for routing in &index.routing {
            let Some(target) = routing.node_id.as_ref().and_then(|id| view.node(id)) else {
                continue;
            };
            if is_split && clustered && target.id != view.local.id {
                continue;
            }
            let done = routing.state == quorix_common::ShardState::Started;
            if active_only && done {
                continue;
            }
            if !first {
                body.push(b',');
            }
            first = false;
            let source = crate::cluster_report::copy_source(&view, index, routing);
            let peer = source.is_some();
            let restored = if routing.primary && !peer {
                engine
                    .get_index_metadata(&info.index)
                    .ok()
                    .and_then(|m| engine.snapshot_engine().restore_note(&m.uuid.to_string()))
            } else {
                None
            };
            body.extend_from_slice(b"{\"id\":");
            write_u64(&mut body, u64::from(routing.shard_id.as_u32()));
            let closed = engine
                .metadata_store()
                .current_state()
                .index_by_name(&info.index)
                .is_some_and(|m| crate::indices_ops::is_index_closed(m));
            body.extend_from_slice(if peer {
                b",\"type\":\"PEER\""
            } else if restored.is_some() {
                b",\"type\":\"SNAPSHOT\""
            } else if closed {
                b",\"type\":\"EXISTING_STORE\""
            } else {
                b",\"type\":\"EMPTY_STORE\""
            });
            body.extend_from_slice(if done {
                b",\"stage\":\"DONE\""
            } else {
                b",\"stage\":\"INDEX\""
            });
            body.extend_from_slice(b",\"primary\":");
            write_bool(&mut body, routing.primary);
            let (now, stop) = restored.as_ref().map_or_else(
                || {
                    let created = crate::cluster_report::creation_millis(&view, index);
                    (created, created)
                },
                |note| (note.start_time_in_millis, note.stop_time_in_millis),
            );
            let took = stop.saturating_sub(now);
            let took_text = crate::cat_list::format_time_ms(took, None);
            if ctx.query.human {
                let stamp = crate::cluster_alloc_handler::iso_utc(now);
                body.extend_from_slice(b",\"start_time\":");
                write_json_str(&mut body, &stamp);
            }
            body.extend_from_slice(b",\"start_time_in_millis\":");
            write_u64(&mut body, now);
            if ctx.query.human {
                let stamp = crate::cluster_alloc_handler::iso_utc(stop);
                body.extend_from_slice(b",\"stop_time\":");
                write_json_str(&mut body, &stamp);
            }
            body.extend_from_slice(b",\"stop_time_in_millis\":");
            write_u64(&mut body, stop);
            if ctx.query.human {
                body.extend_from_slice(b",\"total_time\":");
                write_json_str(&mut body, &took_text);
            }
            body.extend_from_slice(
                format!(",\"total_time_in_millis\":{took},\"source\":").as_bytes(),
            );
            match (&restored, source) {
                (Some(note), _) => body.extend_from_slice(
                    serde_json::json!({
                        "repository": note.repository,
                        "snapshot": note.snapshot,
                        "version": "3.10.1",
                        "index": note.source_index,
                    })
                    .to_string()
                    .as_bytes(),
                ),
                (None, Some(source)) => write_recovery_node(&mut body, source),
                (None, None) => body.extend_from_slice(b"{}"),
            }
            body.extend_from_slice(b",\"target\":");
            write_recovery_node(&mut body, target);
            let empty = !peer && !closed && restored.is_none();
            let size = match &restored {
                Some(note) => note.bytes,
                None if empty => 0,
                None if index.is_split() => info
                    .unit_bytes
                    .get(&routing.shard_id.as_u32())
                    .copied()
                    .unwrap_or(0),
                None => info.size_in_bytes,
            };
            let copied = peer || restored.is_some();
            let recovered = if copied && done { size } else { 0 };
            let files = restored.as_ref().map_or(0, |note| note.files);
            let percent = if (done && !empty) || recovered > 0 {
                "100.0%"
            } else {
                "0.0%"
            };
            let human_size = |body: &mut Vec<u8>, key: &str, bytes: u64| {
                if ctx.query.human {
                    body.extend_from_slice(format!(",\"{key}\":").as_bytes());
                    write_json_str(body, &crate::cat_list::format_bytes(bytes, None));
                }
                body.extend_from_slice(format!(",\"{key}_in_bytes\":{bytes}").as_bytes());
            };
            body.extend_from_slice(b",\"index\":{\"size\":{");
            let mark = body.len();
            human_size(&mut body, "total", size);
            human_size(&mut body, "reused", if copied || empty { 0 } else { size });
            human_size(&mut body, "recovered", recovered);
            body[mark] = b' ';
            body.extend_from_slice(b",\"percent\":");
            write_json_str(&mut body, percent);
            body.extend_from_slice(
                format!(
                    "}},\"files\":{{\"total\":{files},\"reused\":0,\"recovered\":{files},\"percent\":"
                )
                .as_bytes(),
            );
            write_json_str(&mut body, if empty { "0.0%" } else { "100.0%" });
            if detailed {
                body.extend_from_slice(b",\"details\":[]");
            }
            body.extend_from_slice(b"}");
            if ctx.query.human {
                body.extend_from_slice(b",\"total_time\":\"0s\"");
            }
            body.extend_from_slice(b",\"total_time_in_millis\":0");
            if ctx.query.human {
                body.extend_from_slice(b",\"source_throttle_time\":\"-1\"");
            }
            body.extend_from_slice(b",\"source_throttle_time_in_millis\":0");
            if ctx.query.human {
                body.extend_from_slice(b",\"target_throttle_time\":\"-1\"");
            }
            body.extend_from_slice(b",\"target_throttle_time_in_millis\":0},\"translog\":{\"recovered\":0,\"total\":0,\"percent\":\"100.0%\",\"total_on_start\":0");
            if ctx.query.human {
                body.extend_from_slice(b",\"total_time\":\"0s\"");
            }
            body.extend_from_slice(b",\"total_time_in_millis\":0},\"verify_index\":{");
            if ctx.query.human {
                body.extend_from_slice(b"\"check_index_time\":\"0s\",");
            }
            body.extend_from_slice(b"\"check_index_time_in_millis\":0,");
            if ctx.query.human {
                body.extend_from_slice(b"\"total_time\":\"0s\",");
            }
            body.extend_from_slice(b"\"total_time_in_millis\":0}}");
        }
        if body.is_empty() && active_only {
            continue;
        }
        if !first_index {
            out.push(b',');
        }
        first_index = false;
        write_key(&mut out, &info.index);
        out.extend_from_slice(b"{\"shards\":[");
        out.extend_from_slice(&body);
        out.extend_from_slice(b"]}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

/// Lucene's name of the segment with this generation: `_` and the number in base 36.
fn segment_name(generation: u64) -> String {
    let mut digits = Vec::new();
    let mut n = generation;
    loop {
        digits.push(char::from_digit((n % 36) as u32, 36).unwrap_or('0'));
        n /= 36;
        if n == 0 {
            break;
        }
    }
    digits.push('_');
    digits.iter().rev().collect()
}

async fn op_segments(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let flag = |key: &str, default: bool| {
        ctx.query
            .extra
            .get(key)
            .map_or(default, |v| v.is_empty() || v == "true")
    };
    let (ignore_unavailable, allow_no_indices) = (
        flag("ignore_unavailable", false),
        flag("allow_no_indices", true),
    );
    let eng = Arc::clone(engine);
    let infos = blocking(move || {
        let mut targets = eng
            .resolve_search_targets(expr.as_deref(), ignore_unavailable, allow_no_indices)?
            .indices;
        none_matched(&targets, expr.as_deref(), allow_no_indices)?;
        // The nodes that hold the other indices answer for those.
        crate::cluster_view::ClusterView::of(&eng).retain_held(&mut targets);
        eng.segments_info(&targets)
    })
    .await?;
    let view = crate::cluster_view::ClusterView::of(engine);
    let held_names: Vec<String> = infos.iter().map(|i| i.index.clone()).collect();
    let counts = view.local_primary_counts(&held_names);
    let total = counts.active + counts.initializing + counts.unassigned;
    let successful = counts.active;
    let local_id = view.local.id.clone();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_shards_header(&mut out, total, successful);
    out.extend_from_slice(b",\"indices\":{");
    for (i, idx) in infos.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, &idx.index);
        out.extend_from_slice(b"{\"shards\":{");
        let index_view = view.index(&idx.index);
        let held_shards: Vec<(u32, bool, &[crate::indices_ops::SegmentInfoEntry])> =
            match index_view {
                Some(index) if index.is_split() => index
                    .routing
                    .iter()
                    .filter(|r| r.node_id.as_ref() == Some(&local_id))
                    .filter_map(|r| {
                        let shard_id = r.shard_id.as_u32();
                        let unit = idx.by_unit.iter().find(|u| u.shard == shard_id)?;
                        Some((shard_id, r.primary, unit.segments.as_slice()))
                    })
                    .collect(),
                Some(index) => vec![(
                    0,
                    index.allocation.primary.as_ref() == Some(&local_id),
                    idx.segments.as_slice(),
                )],
                None => vec![(0, true, idx.segments.as_slice())],
            };
        for (slot, (shard_id, is_primary, segments)) in held_shards.iter().enumerate() {
            if slot > 0 {
                out.push(b',');
            }
            write_key(&mut out, &shard_id.to_string());
            out.extend_from_slice(b"[{\"routing\":{\"state\":\"STARTED\",\"primary\":");
            write_bool(&mut out, *is_primary);
            out.extend_from_slice(b",\"node\":");
            write_json_str(&mut out, local_id.as_str());
            out.extend_from_slice(b"},\"num_committed_segments\":");
            write_u64(&mut out, segments.len() as u64);
            out.extend_from_slice(b",\"num_search_segments\":");
            write_u64(&mut out, segments.len() as u64);
            out.extend_from_slice(b",\"segments\":{");
            for (si, seg) in segments.iter().enumerate() {
                if si > 0 {
                    out.push(b',');
                }
                write_key(&mut out, &segment_name(si as u64));
                out.extend_from_slice(b"{\"generation\":");
                write_u64(&mut out, si as u64);
                out.extend_from_slice(b",\"num_docs\":");
                write_u64(&mut out, seg.num_docs);
                out.extend_from_slice(b",\"deleted_docs\":");
                write_u64(&mut out, seg.deleted_docs);
                out.extend_from_slice(b",\"size_in_bytes\":");
                write_u64(&mut out, seg.size_in_bytes);
                out.extend_from_slice(b",\"memory_in_bytes\":");
                write_u64(&mut out, seg.memory_in_bytes);
                out.extend_from_slice(b",\"committed\":");
                write_bool(&mut out, seg.committed);
                out.extend_from_slice(b",\"search\":");
                write_bool(&mut out, seg.search);
                out.extend_from_slice(b",\"version\":");
                write_json_str(&mut out, &seg.version);
                out.extend_from_slice(b",\"compound\":");
                write_bool(&mut out, seg.compound);
                out.push(b'}');
            }
            out.extend_from_slice(b"}}]");
        }
        out.extend_from_slice(b"}}");
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_shard_stores(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let flag = |key: &str, default: bool| {
        ctx.query
            .extra
            .get(key)
            .map_or(default, |v| v.is_empty() || v == "true")
    };
    let (ignore_unavailable, allow_no_indices) = (
        flag("ignore_unavailable", false),
        flag("allow_no_indices", true),
    );
    let wanted: Vec<String> = ctx.query.extra.get("status").map_or_else(
        || vec!["yellow".to_owned(), "red".to_owned()],
        |raw| {
            raw.split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .collect()
        },
    );
    if let Some(unknown) = wanted
        .iter()
        .find(|name| !matches!(name.as_str(), "all" | "green" | "yellow" | "red"))
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("unknown cluster health status [{unknown}]"),
        });
    }
    let eng = Arc::clone(engine);
    let names = blocking(move || {
        let targets = quorix_index::resolve_indices_with(
            &eng.metadata_store().current_state(),
            expr.as_deref(),
            &quorix_index::IndicesOptions {
                ignore_unavailable,
                allow_no_indices,
                ..quorix_index::IndicesOptions::strict_expand_open()
            },
        )?;
        none_matched(&targets, expr.as_deref(), allow_no_indices)?;
        Ok(targets)
    })
    .await?;
    let view = crate::cluster_view::ClusterView::of(engine);
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"indices\":{");
    let mut first_index = true;
    for index in view.select(Some(&names)) {
        // An index is listed when one of its shards has a colour that was asked for.
        let health = crate::cluster_health::index_status(index);
        if !wanted
            .iter()
            .any(|name| name == "all" || *name == health.as_str())
        {
            continue;
        }
        if !first_index {
            out.push(b',');
        }
        first_index = false;
        write_key(&mut out, &index.name);
        out.extend_from_slice(b"{\"shards\":{");
        for shard in 0..index.number_of_shards {
            if shard > 0 {
                out.push(b',');
            }
            write_key(&mut out, &shard.to_string());
            out.extend_from_slice(b"{\"stores\":[");
            let alloc = index.unit_allocation(shard);
            let mut first = true;
            for node_id in &alloc.in_sync {
                let Some(node) = view.node(node_id) else {
                    continue;
                };
                if !first {
                    out.push(b',');
                }
                first = false;
                out.push(b'{');
                write_key(&mut out, node.id.as_str());
                out.extend_from_slice(b"{\"name\":");
                write_json_str(&mut out, &node.name);
                out.extend_from_slice(b",\"ephemeral_id\":");
                write_json_str(&mut out, node.id.as_str());
                out.extend_from_slice(b",\"transport_address\":");
                write_json_str(&mut out, &node.data_addr);
                out.extend_from_slice(b",\"attributes\":{}},\"allocation_id\":");
                write_json_str(
                    &mut out,
                    &crate::cluster_report::allocation_id(index, shard, node_id),
                );
                out.extend_from_slice(b",\"allocation\":");
                let kind = if alloc.primary.as_ref() == Some(node_id) {
                    "primary"
                } else {
                    "replica"
                };
                write_json_str(&mut out, kind);
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
        out.extend_from_slice(b"}}");
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_resolve_index(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let opts = crate::index_expr::options_of(
        ctx,
        quorix_index::IndicesOptions {
            ignore_unavailable: true,
            allow_no_indices: true,
            ..quorix_index::IndicesOptions::strict_expand_open()
        },
    )?;
    if crate::remote_clusters::has_remote_target(Some(&name)) {
        let split = crate::remote_clusters::split_targets(
            engine.remote_clusters(),
            Some(&name),
            opts.ignore_unavailable,
            opts.allow_no_indices,
        )?;
        let eng = Arc::clone(engine);
        let body = crate::remote_clusters::execute_resolve_index_with_local(
            engine,
            &split,
            &ctx.query.extra,
            &ctx.security_context,
            move |local_expr| async move {
                blocking(move || {
                    Ok(render_resolve_index(
                        &eng.resolve_index_info(&local_expr, &opts),
                    ))
                })
                .await
            },
        )
        .await?;
        return Ok(ok_json(StatusCode::OK, body));
    }
    let eng = Arc::clone(engine);
    let info = blocking(move || Ok(eng.resolve_index_info(&name, &opts))).await?;
    Ok(ok_json(StatusCode::OK, render_resolve_index(&info)))
}

fn render_resolve_index(info: &crate::indices_ops::ResolvedIndexInfo) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"indices\":[");
    for (i, idx) in info.indices.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, &idx.name);
        if !idx.aliases.is_empty() {
            out.extend_from_slice(b",\"aliases\":");
            write_string_array(&mut out, &idx.aliases);
        }
        out.extend_from_slice(b",\"attributes\":");
        write_str_slice_array(&mut out, &idx.attributes);
        if let Some(stream) = &idx.data_stream {
            out.extend_from_slice(b",\"data_stream\":");
            write_json_str(&mut out, stream);
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"],\"aliases\":[");
    for (i, alias) in info.aliases.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, &alias.name);
        out.extend_from_slice(b",\"indices\":");
        write_string_array(&mut out, &alias.indices);
        out.push(b'}');
    }
    out.extend_from_slice(b"],\"data_streams\":[");
    for (i, ds) in info.data_streams.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, &ds.name);
        out.extend_from_slice(b",\"timestamp_field\":");
        write_json_str(&mut out, &ds.timestamp_field);
        out.extend_from_slice(b",\"backing_indices\":");
        write_string_array(&mut out, &ds.backing_indices);
        out.push(b'}');
    }
    out.extend_from_slice(b"]}");
    out
}

async fn op_get_field_mapping(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let fields_raw = required_param(ctx, "fields")?;
    let include_defaults = param_bool(&ctx.query.extra, "include_defaults", false)?;
    let patterns = split_csv(Some(&fields_raw));
    let patterns_for_meta = patterns.clone();
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let result = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        eng.field_mappings(&targets, &patterns, &sec)
    })
    .await?;
    let state = engine.metadata_store().current_state();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    for (i, (index_name, fields)) in result.iter().enumerate() {
        let meta = state.index_by_name(index_name);
        let (has_ds, has_dsq) = meta
            .map(|meta| {
                crate::templates_handler::default_search_analyzer_flags(&meta.settings.extra)
            })
            .unwrap_or((false, false));
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, index_name);
        out.extend_from_slice(b"{\"mappings\":{");
        let mut emitted = 0usize;
        for (path, fm) in fields {
            if emitted > 0 {
                out.push(b',');
            }
            emitted += 1;
            write_key(&mut out, path);
            out.extend_from_slice(b"{\"full_name\":");
            write_json_str(&mut out, path);
            out.extend_from_slice(b",\"mapping\":{");
            write_key(&mut out, &fm.name);
            let mut single = quorix_common::IndexMapping::new();
            single.fields.insert(fm.name.clone(), fm.clone());
            // Extract inner property mapping via render_mapping_json_with_analyzers.
            let rendered = render_mapping_json_with_analyzers(&single, has_ds, has_dsq)?;
            if let Some(start) = rendered.find("\"properties\":{\"")
                && let Some(val_start) = rendered[start + 13..].find(':')
            {
                let inner = &rendered[start + 13 + val_start + 1..];
                let inner = inner.strip_suffix("}}").unwrap_or(inner);
                match serde_json::from_str::<serde_json::Value>(inner) {
                    Ok(serde_json::Value::Object(mut object)) if include_defaults => {
                        crate::field_defaults::with_defaults(&mut object);
                        if let Some(fields) = object
                            .get_mut("fields")
                            .and_then(|fields| fields.as_object_mut())
                        {
                            for field in fields.values_mut().filter_map(|f| f.as_object_mut()) {
                                crate::field_defaults::with_defaults(field);
                            }
                        }
                        out.extend_from_slice(
                            serde_json::to_string(&object)
                                .unwrap_or_default()
                                .as_bytes(),
                        );
                    }
                    _ => out.extend_from_slice(inner.as_bytes()),
                }
            } else {
                out.extend_from_slice(b"{\"type\":\"object\"}");
            }
            out.extend_from_slice(b"}}");
            if let Some(join) = fm.join.as_ref() {
                for (parent, _) in &join.relations {
                    let parent_field = format!("{path}#{parent}");
                    if crate::indices_ops::matches_any_glob(&parent_field, &patterns_for_meta) {
                        if emitted > 0 {
                            out.push(b',');
                        }
                        emitted += 1;
                        write_key(&mut out, &parent_field);
                        out.extend_from_slice(b"{\"full_name\":");
                        write_json_str(&mut out, &parent_field);
                        out.extend_from_slice(b",\"mapping\":{");
                        write_key(&mut out, &parent_field);
                        if include_defaults {
                            out.extend_from_slice(
                                br#"{"type":"parent","boost":1.0,"index":true,"doc_values":true,"store":false,"meta":{}}"#,
                            );
                        } else {
                            out.extend_from_slice(br#"{"type":"parent"}"#);
                        }
                        out.extend_from_slice(b"}}");
                    }
                }
            }
        }
        const META_FIELDS: &[&str] = &[
            "_data_stream_timestamp",
            "_doc_count",
            "_feature",
            "_field_names",
            "_id",
            "_ignored",
            "_index",
            "_nested_path",
            "_routing",
            "_seq_no",
            "_source",
            "_version",
        ];
        for &meta_name in META_FIELDS {
            if !fields.contains_key(meta_name)
                && crate::indices_ops::matches_any_glob(meta_name, &patterns_for_meta)
            {
                if emitted > 0 {
                    out.push(b',');
                }
                emitted += 1;
                write_key(&mut out, meta_name);
                out.extend_from_slice(b"{\"full_name\":");
                write_json_str(&mut out, meta_name);
                out.extend_from_slice(b",\"mapping\":{}}");
            }
        }
        let has_join = meta.is_some_and(|m| m.mapping.fields.values().any(|f| f.join.is_some()));
        if has_join && crate::indices_ops::matches_any_glob("_parent_join", &patterns_for_meta) {
            if emitted > 0 {
                out.push(b',');
            }
            out.extend_from_slice(
                b"\"_parent_join\":{\"full_name\":\"_parent_join\",\"mapping\":{\"_parent_join\":",
            );
            if include_defaults {
                out.extend_from_slice(
                    br#"{"type":"parent_join","boost":1.0,"index":false,"doc_values":false,"store":false,"meta":{}}"#,
                );
            } else {
                out.extend_from_slice(
                    br#"{"type":"parent_join","index":false,"doc_values":false}"#,
                );
            }
            out.extend_from_slice(b"}}");
        }
        out.extend_from_slice(b"}}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn requested_units_header(ctx: &HttpRequestContext) -> QuorixResult<BTreeMap<String, Vec<u32>>> {
    match ctx
        .headers
        .get(crate::remote_search::UNITS_HEADER)
        .and_then(|v| v.to_str().ok())
    {
        Some(raw) => serde_json::from_str(raw).map_err(|err| QuorixError::IllegalArgument {
            reason: format!("invalid unit header: {err}"),
        }),
        None => Ok(BTreeMap::new()),
    }
}

async fn op_field_caps(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let patterns = split_csv(ctx.query.extra.get("fields").map(String::as_str));
    if patterns.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "specified fields can't be null or empty".to_owned(),
        });
    }
    if patterns.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "Required [fields]".to_owned(),
        });
    }
    let include_unmapped = param_bool(&ctx.query.extra, "include_unmapped", false)?;
    let requested_units = requested_units_header(ctx)?;
    let header_filters = crate::core_handler::decode_header_filters(engine, &ctx.headers)?;
    if crate::remote_clusters::has_remote_target(expr.as_deref()) {
        let ignore = param_bool(&ctx.query.extra, "ignore_unavailable", false)?;
        let allow = param_bool(&ctx.query.extra, "allow_no_indices", true)?;
        let split = crate::remote_clusters::split_targets(
            engine.remote_clusters(),
            expr.as_deref(),
            ignore,
            allow,
        )?;
        let eng = Arc::clone(engine);
        let sec = ctx.security_context.clone();
        let body = crate::remote_clusters::execute_field_caps_with_local(
            engine,
            &split,
            &ctx.effective_body,
            &ctx.query.extra,
            &ctx.security_context,
            move |local_expr, fwd_body, _fwd_params| async move {
                let patterns = patterns.clone();
                blocking(move || {
                    compute_field_caps(
                        &eng,
                        local_expr.as_deref(),
                        &patterns,
                        &fwd_body,
                        include_unmapped,
                        &std::collections::BTreeMap::new(),
                        None,
                        &sec,
                    )
                })
                .await
            },
        )
        .await?;
        return Ok(ok_json(StatusCode::OK, body));
    }
    let body_bytes = ctx.effective_body.clone();
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let out = blocking(move || {
        compute_field_caps(
            &eng,
            expr.as_deref(),
            &patterns,
            &body_bytes,
            include_unmapped,
            &requested_units,
            header_filters.as_ref(),
            &sec,
        )
    })
    .await?;
    Ok(ok_json(StatusCode::OK, out))
}

#[allow(clippy::too_many_arguments)]
fn compute_field_caps(
    eng: &SingleNodeEngine,
    expr: Option<&str>,
    patterns: &[String],
    body: &[u8],
    include_unmapped: bool,
    requested_units: &std::collections::BTreeMap<String, Vec<u32>>,
    header_filters: Option<&std::collections::BTreeMap<String, Vec<String>>>,
    sec: &SecurityContext,
) -> QuorixResult<Vec<u8>> {
    let index_filter = index_filter_from_body(body)?;
    let state = eng.metadata_store().current_state();
    let mut resolved = quorix_index::resolve_targets(
        &state,
        expr,
        quorix_index::TargetOptions {
            ignore_unavailable: false,
            allow_no_indices: true,
        },
    )?;
    if let Some(filters) = header_filters {
        resolved.index_filters = filters
            .iter()
            .filter(|(name, list)| !list.is_empty() && resolved.indices.contains(*name))
            .map(|(name, list)| (name.clone(), list.clone()))
            .collect();
    }
    // A closed index has no fields to search.
    let mut targets = resolved.indices;
    targets.retain(|name| {
        eng.get_index_metadata(name)
            .is_ok_and(|meta| !crate::indices_ops::is_index_closed(&meta))
    });
    resolved
        .index_filters
        .retain(|name, _| targets.contains(name));
    if !requested_units.is_empty() {
        eng.check_local_in_sync_units(&targets, requested_units)?;
    }
    if let Some(query) = index_filter {
        // An index leaves when the filter (combined with any alias filter) can match nothing in
        // it. A filter that merely finds no document keeps it; for split unit requests, an index
        // stays if any unit may match.
        let mut kept = Vec::with_capacity(targets.len());
        for target in targets {
            let alias_filters = resolved
                .index_filters
                .get(&target)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let effective_query = if alias_filters.is_empty() {
                query.clone()
            } else {
                crate::engine::wrap_query_with_alias_filters(&query, alias_filters)?
            };
            if let Some(units) = requested_units.get(&target) {
                let mut keep = false;
                for &unit in units {
                    let mut unit_resolved = quorix_index::ResolvedTarget {
                        indices: vec![target.clone()],
                        index_filters: if alias_filters.is_empty() {
                            BTreeMap::new()
                        } else {
                            BTreeMap::from([(target.clone(), alias_filters.to_vec())])
                        },
                        ..quorix_index::ResolvedTarget::default()
                    };
                    unit_resolved
                        .index_shards
                        .insert(target.clone(), std::collections::BTreeSet::from([unit]));
                    let (scope, scoped_sec) =
                        eng.scope_for_user(Arc::new(eng.open_search_scope(unit_resolved)?), sec)?;
                    let request = quorix_search::CountRequest::new(query.clone());
                    let hits = eng.count_scope(&scope, &request, &scoped_sec)?;
                    if hits.response.count > 0
                        || !crate::can_match::matches_nothing_in_scope(
                            eng,
                            &target,
                            &scope,
                            &effective_query,
                            &scoped_sec,
                        )?
                    {
                        keep = true;
                        break;
                    }
                }
                if keep {
                    kept.push(target);
                }
            } else if alias_filters.is_empty() {
                let request = quorix_search::CountRequest::new(query.clone());
                let hits = eng.count_with_security(std::slice::from_ref(&target), &request, sec)?;
                if hits.response.count > 0
                    || !crate::can_match::matches_nothing(eng, &target, &query, sec)?
                {
                    kept.push(target);
                }
            } else {
                let one_resolved = quorix_index::ResolvedTarget {
                    indices: vec![target.clone()],
                    index_filters: BTreeMap::from([(target.clone(), alias_filters.to_vec())]),
                    ..quorix_index::ResolvedTarget::default()
                };
                let (scope, scoped_sec) =
                    eng.scope_for_user(Arc::new(eng.open_search_scope(one_resolved)?), sec)?;
                let request = quorix_search::CountRequest::new(query.clone());
                let hits = eng.count_scope(&scope, &request, &scoped_sec)?;
                if hits.response.count > 0
                    || !crate::can_match::matches_nothing_in_scope(
                        eng,
                        &target,
                        &scope,
                        &effective_query,
                        &scoped_sec,
                    )?
                {
                    kept.push(target);
                }
            }
        }
        targets = kept;
    }
    let (indices, mut caps) = eng.field_caps(&targets, patterns, sec)?;
    if include_unmapped {
        add_unmapped_field_caps(&indices, &mut caps);
    }

    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"{\"indices\":");
    write_string_array(&mut out, &indices);
    out.extend_from_slice(b",\"fields\":{");
    for (fi, (field, types)) in caps.iter().enumerate() {
        if fi > 0 {
            out.push(b',');
        }
        write_key(&mut out, field);
        out.push(b'{');
        for (ti, (ftype, entry)) in types.iter().enumerate() {
            if ti > 0 {
                out.push(b',');
            }
            write_field_cap_entry(&mut out, ftype, entry, indices.len(), types.len() > 1);
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"}}");
    Ok(out)
}

/// The query of the `index_filter` of a field caps body.
fn index_filter_from_body(body: &[u8]) -> QuorixResult<Option<quorix_query::Query>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let mut arena = DocArenaPool::new();
    let parsed = parse_document_dedup(body, &mut arena)?;
    if let Some(other) = parsed.root.iter().find(|f| f.key != "index_filter") {
        return Err(QuorixError::Parsing {
            reason: format!("request does not support [{}]", other.key),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let Some(filter) = parsed.root.get("index_filter") else {
        return Ok(None);
    };
    let mut raw = Vec::with_capacity(body.len());
    crate::json_out::write_arena_value(&mut raw, filter);
    let text = String::from_utf8(raw).map_err(|_| QuorixError::Parsing {
        reason: "[index_filter] must be valid UTF-8".to_owned(),
        line: None,
        col: None,
        caused_by: None,
    })?;
    quorix_query::parse_query_dsl(&text).map(Some)
}

/// Adds an `unmapped` type to every field for the indices that do not map it.
fn add_unmapped_field_caps(
    indices: &[String],
    caps: &mut std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, FieldCapEntry>,
    >,
) {
    for types in caps.values_mut() {
        let mapped: std::collections::BTreeSet<&String> = types
            .values()
            .flat_map(|entry| entry.indices.iter())
            .collect();
        let missing: Vec<String> = indices
            .iter()
            .filter(|index| !mapped.contains(index))
            .cloned()
            .collect();
        if !missing.is_empty() {
            types.insert(
                "unmapped".to_owned(),
                FieldCapEntry {
                    field_type: "unmapped".to_owned(),
                    searchable: false,
                    aggregatable: false,
                    indices: missing,
                    non_searchable_indices: Vec::new(),
                    non_aggregatable_indices: Vec::new(),
                    meta: std::collections::BTreeMap::new(),
                },
            );
        }
    }
}

fn write_field_cap_entry(
    out: &mut Vec<u8>,
    ftype: &str,
    entry: &FieldCapEntry,
    _total_indices: usize,
    multiple_types: bool,
) {
    write_key(out, ftype);
    out.extend_from_slice(b"{\"type\":");
    write_json_str(out, &entry.field_type);
    out.extend_from_slice(b",\"searchable\":");
    write_bool(out, entry.searchable);
    out.extend_from_slice(b",\"aggregatable\":");
    write_bool(out, entry.aggregatable);
    if multiple_types {
        out.extend_from_slice(b",\"indices\":");
        write_string_array(out, &entry.indices);
    }
    if !entry.non_searchable_indices.is_empty()
        && entry.non_searchable_indices.len() < entry.indices.len()
    {
        out.extend_from_slice(b",\"non_searchable_indices\":");
        write_string_array(out, &entry.non_searchable_indices);
    }
    if !entry.non_aggregatable_indices.is_empty()
        && entry.non_aggregatable_indices.len() < entry.indices.len()
    {
        out.extend_from_slice(b",\"non_aggregatable_indices\":");
        write_string_array(out, &entry.non_aggregatable_indices);
    }
    if !entry.meta.is_empty() {
        out.extend_from_slice(b",\"meta\":{");
        for (i, (key, values)) in entry.meta.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(out, key);
            out.push(b'[');
            for (j, value) in values.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                write_json_str(out, value);
            }
            out.push(b']');
        }
        out.push(b'}');
    }
    out.push(b'}');
}

async fn op_validate_query(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let explain = param_bool(&ctx.query.extra, "explain", false)?;
    let rewrite = param_bool(&ctx.query.extra, "rewrite", false)?;
    let all_shards = param_bool(&ctx.query.extra, "all_shards", false)?;
    let requested_units = requested_units_header(ctx)?;
    crate::validate_query::require_query(ctx)?;
    let query_dsl = crate::validate_query::read_query(ctx);
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let res = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        if !requested_units.is_empty() {
            eng.check_local_in_sync_units(&targets, &requested_units)?;
        }
        Ok(eng.validate_query_units(
            &targets,
            &query_dsl,
            explain,
            rewrite,
            all_shards,
            &requested_units,
            &sec,
        ))
    })
    .await?;
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    if res.valid || !res.explanations.is_empty() {
        write_shards_header(&mut out, res.shards_total, res.shards_successful);
        out.extend_from_slice(b",\"valid\":");
    } else {
        out.extend_from_slice(b"\"valid\":");
    }
    write_bool(&mut out, res.valid);
    if let Some(error) = &res.error {
        out.extend_from_slice(b",\"error\":");
        write_json_str(&mut out, error);
    }
    if !res.explanations.is_empty() {
        out.extend_from_slice(b",\"explanations\":[");
        for (i, exp) in res.explanations.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"index\":");
            write_json_str(&mut out, &exp.index);
            if let Some(shard) = exp.shard {
                out.extend_from_slice(b",\"shard\":");
                write_u64(&mut out, u64::from(shard));
            }
            out.extend_from_slice(b",\"valid\":");
            write_bool(&mut out, exp.valid);
            if !exp.explanation.is_empty() {
                out.extend_from_slice(b",\"explanation\":");
                write_json_str(&mut out, &exp.explanation);
            }
            if let Some(err) = &exp.error {
                out.extend_from_slice(b",\"error\":");
                write_json_str(&mut out, err);
            }
            out.push(b'}');
        }
        out.push(b']');
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_explain(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let id = required_param(ctx, "id")?;
    let has_query = if ctx.effective_body.trim_ascii().is_empty() {
        ctx.query.extra.get("q").is_some_and(|q| !q.is_empty())
    } else {
        let mut arena = DocArenaPool::new();
        // What cannot be read is reported below.
        parse_document_dedup(&ctx.effective_body, &mut arena)
            .map_or(true, |parsed| parsed.root.iter().next().is_some())
    };
    if !has_query {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: query is missing;".to_owned(),
        });
    }
    let query_dsl = extract_query_json_slice(ctx)?;
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let index_for_err = index.clone();
    let id_for_err = id.clone();
    let routing = ctx.query.extra.get("routing").cloned();
    let res =
        match blocking(move || eng.explain_doc(&index, &id, routing.as_deref(), &query_dsl, &sec))
            .await
        {
            Ok(res) => res,
            Err(QuorixError::ResourceNotFound { resource_type, .. })
                if resource_type == "document" =>
            {
                let mut out = Vec::with_capacity(96);
                out.extend_from_slice(b"{\"_index\":");
                write_json_str(&mut out, &index_for_err);
                out.extend_from_slice(b",\"_id\":");
                write_json_str(&mut out, &id_for_err);
                out.extend_from_slice(b",\"matched\":false}");
                return Ok(ok_json(StatusCode::NOT_FOUND, out));
            }
            Err(err) => return Err(err),
        };
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"_index\":");
    write_json_str(&mut out, &res.index);
    out.extend_from_slice(b",\"_id\":");
    write_json_str(&mut out, &res.id);
    out.extend_from_slice(b",\"matched\":");
    write_bool(&mut out, res.matched);
    out.extend_from_slice(b",\"explanation\":");
    write_explanation(&mut out, &res.explanation);
    let extra = &ctx.query.extra;
    let stored = crate::doc_reads::stored_field_names(extra);
    let source_asked = crate::doc_reads::source_param_given(extra);
    let filter =
        crate::search_dsl::source_filter_from_params(extra, quorix_search::SourceFilter::All);
    let wants_source = !matches!(filter, quorix_search::SourceFilter::None);
    if stored.is_some() || (source_asked && wants_source) {
        let eng = Arc::clone(engine);
        let sec = ctx.security_context.clone();
        let (index, id) = (res.index.clone(), res.id.clone());
        let doc =
            blocking(move || eng.get_doc_with_security(&index, &id, true, false, &sec)).await?;
        if let Some(doc) = doc {
            out.extend_from_slice(b",\"get\":{\"_seq_no\":");
            out.extend_from_slice(doc.seq_no.to_string().as_bytes());
            out.extend_from_slice(b",\"_primary_term\":");
            write_u64(&mut out, doc.primary_term);
            out.extend_from_slice(b",\"found\":true");
            let hidden = crate::doc_reads::hides_source(&stored, source_asked)
                || crate::doc_reads::source_hidden(engine, &res.index);
            if !hidden
                && let Some(source) =
                    quorix_search::project_source(&doc.source, &filter, &ctx.security_context)?
            {
                out.extend_from_slice(b",\"_source\":");
                out.extend_from_slice(&source);
            }
            if let Some(names) = &stored
                && let Ok(meta) = engine.get_index_metadata(&res.index)
                && let Some(fields) =
                    crate::doc_reads::stored_fields_json(&meta, &doc.source, names)
            {
                out.extend_from_slice(b",\"fields\":");
                out.extend_from_slice(&fields);
            }
            out.push(b'}');
        }
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_upgrade(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let opts =
        crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
    let eng = Arc::clone(engine);
    let (infos, counts) = blocking(move || {
        let state = eng.metadata_store().current_state();
        let mut targets = quorix_index::resolve_indices_with(&state, expr.as_deref(), &opts)?;
        let view = crate::cluster_view::ClusterView::of(&eng);
        view.retain_held(&mut targets);
        let infos = eng.upgrade_info(&targets)?;
        let counts = view.local_primary_counts(&targets);
        Ok((infos, counts))
    })
    .await?;
    let mut upgraded = serde_json::Map::new();
    for info in &infos {
        upgraded.insert(
            info.index.clone(),
            serde_json::json!({
                "upgrade_version": "3.10.1",
                "oldest_lucene_segment_version": "10.6.0",
            }),
        );
    }
    let body = serde_json::json!({
        "_shards": {
            "total": counts.active + counts.initializing + counts.unassigned,
            "successful": counts.active,
            "failed": 0,
        },
        "upgraded_indices": upgraded,
    });
    Ok(ok_json(
        StatusCode::OK,
        serde_json::to_vec(&body).unwrap_or_default(),
    ))
}

async fn op_get_upgrade(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let eng = Arc::clone(engine);
    let infos = blocking(move || {
        let mut targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        crate::cluster_view::ClusterView::of(&eng).retain_held(&mut targets);
        eng.upgrade_info(&targets)
    })
    .await?;
    let mut out = Vec::with_capacity(128);
    out.push(b'{');
    for (i, info) in infos.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, &info.index);
        out.extend_from_slice(b"{\"size_in_bytes\":");
        write_u64(&mut out, info.size_in_bytes);
        out.extend_from_slice(b",\"size_to_sync_in_bytes\":");
        write_u64(&mut out, info.size_to_sync_in_bytes);
        out.extend_from_slice(b",\"size_in_bytes_upgraded\":");
        write_u64(&mut out, info.size_in_bytes_upgraded);
        out.extend_from_slice(b",\"oldest_lucene_segment_version\":\"10.6.0\"}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}
