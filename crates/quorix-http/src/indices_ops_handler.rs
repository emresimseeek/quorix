//! HTTP handlers and unified dispatcher for all remaining `indices.*` operations
//! plus `field_caps`, `explain`, `termvectors`, and `mtermvectors`.
//!
//! Uses streaming `sonic-rs` SAX parsing ([`crate::sax`]) and zero-DOM JSON writers
//! ([`crate::json_out`]) exclusively.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use quorix_index::render_mapping_json;
use quorix_search::ScoreExplanation;

use crate::engine::SingleNodeEngine;
use crate::indices_ops::{FieldCapEntry, TermVectorsRequest, TermVectorsResult};
use crate::json_out::{write_bool, write_f32, write_json_str, write_key, write_u64};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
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

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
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

fn param_u64(params: &BTreeMap<String, String>, name: &str) -> QuorixResult<Option<u64>> {
    match params.get(name).map(String::as_str) {
        None | Some("") => Ok(None),
        Some(raw) => raw
            .parse::<u64>()
            .map(Some)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("failed to parse integer value [{raw}] for parameter [{name}]"),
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
    if exp.is_count() {
        write_u64(out, exp.value as u64);
    } else {
        write_f32(out, exp.value);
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

fn write_term_vectors_result(out: &mut Vec<u8>, res: &TermVectorsResult) {
    out.extend_from_slice(b"{\"_index\":");
    write_json_str(out, &res.index);
    if let Some(id) = &res.id {
        out.extend_from_slice(b",\"_id\":");
        write_json_str(out, id);
    }
    if let Some(ver) = res.version {
        out.extend_from_slice(b",\"_version\":");
        write_u64(out, ver);
    } else if !res.found {
        out.extend_from_slice(b",\"_version\":0");
    }
    out.extend_from_slice(b",\"found\":");
    write_bool(out, res.found);
    out.extend_from_slice(b",\"took\":");
    write_u64(out, res.took_ms);
    if !res.found {
        out.push(b'}');
        return;
    }
    out.extend_from_slice(b",\"term_vectors\":{");
    for (fi, ftv) in res.term_vectors.iter().enumerate() {
        if fi > 0 {
            out.push(b',');
        }
        write_key(out, &ftv.field);
        out.extend_from_slice(b"{\"field_statistics\":{\"sum_doc_freq\":");
        write_u64(out, ftv.sum_doc_freq);
        out.extend_from_slice(b",\"doc_count\":");
        write_u64(out, ftv.doc_count);
        out.extend_from_slice(b",\"sum_ttf\":");
        write_u64(out, ftv.sum_total_term_freq);
        out.extend_from_slice(b"},\"terms\":{");
        for (ti, term) in ftv.terms.iter().enumerate() {
            if ti > 0 {
                out.push(b',');
            }
            write_key(out, &term.term);
            out.extend_from_slice(b"{\"term_freq\":");
            write_u64(out, term.term_freq);
            if let Some(df) = term.doc_freq {
                out.extend_from_slice(b",\"doc_freq\":");
                write_u64(out, df);
            }
            if let Some(ttf) = term.ttf {
                out.extend_from_slice(b",\"ttf\":");
                write_u64(out, ttf);
            }
            if !term.tokens.is_empty() {
                out.extend_from_slice(b",\"tokens\":[");
                for (ki, tok) in term.tokens.iter().enumerate() {
                    if ki > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(b"{\"position\":");
                    write_u64(out, u64::from(tok.position));
                    out.extend_from_slice(b",\"start_offset\":");
                    write_u64(out, u64::from(tok.start_offset));
                    out.extend_from_slice(b",\"end_offset\":");
                    write_u64(out, u64::from(tok.end_offset));
                    if let Some(payload) = &tok.payload {
                        out.extend_from_slice(b",\"payload\":");
                        write_json_str(out, payload);
                    }
                    out.push(b'}');
                }
                out.push(b']');
            }
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
    }
    out.extend_from_slice(b"}}");
}

/// Extracts the inner `query` JSON slice from a body (`{"query": {...}}` or raw query object),
/// returning `{"match_all":{}}` if empty. Uses zero DOM allocations.
fn extract_query_json_slice(ctx: &HttpRequestContext) -> QuorixResult<String> {
    let body = ctx.effective_body.as_ref();
    if !body.iter().all(u8::is_ascii_whitespace) {
        let mut arena = DocArenaPool::new();
        let parsed = parse_document_dedup(body, &mut arena)?;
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
            let mut out = Vec::with_capacity(body.len());
            crate::json_out::write_arena_value(&mut out, value);
            query_json = String::from_utf8(out).ok();
        }
        return Ok(query_json.unwrap_or_else(|| "{\"match_all\":{}}".to_owned()));
    }
    if let Some(dsl) = crate::search_dsl::query_from_q(&ctx.query.extra)?
        && let Ok(text) = String::from_utf8(dsl)
    {
        return Ok(text);
    }
    Ok("{\"match_all\":{}}".to_owned())
}

type InlineDocAndFields = (Option<Vec<u8>>, Option<Vec<String>>);

/// Extracts the `doc` object raw JSON bytes from a `_termvectors` request body if present.
fn extract_inline_doc_and_fields(body: &[u8]) -> QuorixResult<InlineDocAndFields> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok((None, None));
    }
    let mut arena = DocArenaPool::new();
    let parsed = parse_document_dedup(body, &mut arena)?;
    let inline_doc = parsed.root.get("doc").map(|val| {
        let mut out = Vec::new();
        crate::json_out::write_arena_value(&mut out, val);
        out
    });
    let fields = parsed.root.get("fields").and_then(|val| match val {
        ArenaValue::Array(items) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items.iter() {
                if let ArenaValue::Str(s) = item {
                    list.push((*s).to_owned());
                }
            }
            Some(list)
        }
        ArenaValue::Str(s) => Some(split_csv(Some(s))),
        _ => None,
    });
    Ok((inline_doc, fields))
}

/// Fields an item of `docs` of a multi term vectors request may carry.
const MTV_ITEM_KEYS: &[&str] = &[
    "_index",
    "_id",
    "doc",
    "fields",
    "field_statistics",
    "offsets",
    "positions",
    "payloads",
    "preference",
    "routing",
    "term_statistics",
    "version",
    "version_type",
    "filter",
    "per_field_analyzer",
    "realtime",
];

#[allow(clippy::too_many_arguments)]
fn parse_mtermvectors_requests(
    default_index: Option<&str>,
    body: &[u8],
    default_positions: bool,
    default_offsets: bool,
    default_field_stats: bool,
    default_term_stats: bool,
    default_realtime: bool,
    default_routing: Option<&str>,
) -> QuorixResult<Vec<TermVectorsRequest>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(Vec::new());
    }
    let default_payloads = true;
    let mut arena = DocArenaPool::new();
    let parsed = parse_document_dedup(body, &mut arena)?;
    let mut reqs = Vec::new();
    if let Some(ArenaValue::Array(docs)) = parsed.root.get("docs") {
        for item in docs.iter() {
            let ArenaValue::Object(obj) = item else {
                continue;
            };
            for field in obj.iter() {
                if !MTV_ITEM_KEYS.contains(&field.key) {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "failed to parse term vectors request. unknown field [{}]",
                            field.key
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
            }
            let index = obj
                .get("_index")
                .and_then(|v| match v {
                    ArenaValue::Str(s) => Some(*s),
                    _ => None,
                })
                .or(default_index)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "mtermvectors item missing required [_index]".to_owned(),
                })?
                .to_owned();
            let id = obj.get("_id").and_then(|v| match v {
                ArenaValue::Str(s) => Some((*s).to_owned()),
                _ => None,
            });
            let routing = obj
                .get("routing")
                .and_then(|v| match v {
                    ArenaValue::Str(s) => Some((*s).to_owned()),
                    _ => None,
                })
                .or_else(|| default_routing.map(str::to_owned));
            let inline_doc = obj.get("doc").map(|v| {
                let mut buf = Vec::new();
                crate::json_out::write_arena_value(&mut buf, v);
                buf
            });
            let fields = obj.get("fields").and_then(|v| match v {
                ArenaValue::Array(arr) => {
                    let mut list = Vec::new();
                    for f in arr.iter() {
                        if let ArenaValue::Str(s) = f {
                            list.push((*s).to_owned());
                        }
                    }
                    Some(list)
                }
                ArenaValue::Str(s) => Some(split_csv(Some(s))),
                _ => None,
            });
            let term_statistics = obj
                .get("term_statistics")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_term_stats);
            let field_statistics = obj
                .get("field_statistics")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_field_stats);
            let positions = obj
                .get("positions")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_positions);
            let offsets = obj
                .get("offsets")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_offsets);
            let payloads = obj
                .get("payloads")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_payloads);
            let realtime = obj
                .get("realtime")
                .and_then(ArenaValue::as_bool)
                .unwrap_or(default_realtime);
            reqs.push(TermVectorsRequest {
                index,
                id,
                routing,
                inline_doc,
                fields,
                positions,
                offsets,
                payloads,
                field_statistics,
                term_statistics,
                realtime,
            });
        }
    } else if let Some(ArenaValue::Array(ids)) = parsed.root.get("ids") {
        let index = default_index
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "mtermvectors with [ids] requires an index in the URL path".to_owned(),
            })?
            .to_owned();
        let params_obj = parsed.root.get("parameters").and_then(|v| match v {
            ArenaValue::Object(o) => Some(o),
            _ => None,
        });
        let fields = params_obj
            .and_then(|o| o.get("fields"))
            .and_then(|v| match v {
                ArenaValue::Array(arr) => {
                    let mut list = Vec::new();
                    for f in arr.iter() {
                        if let ArenaValue::Str(s) = f {
                            list.push((*s).to_owned());
                        }
                    }
                    Some(list)
                }
                ArenaValue::Str(s) => Some(split_csv(Some(s))),
                _ => None,
            });
        let term_statistics = params_obj
            .and_then(|o| o.get("term_statistics"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_term_stats);
        let field_statistics = params_obj
            .and_then(|o| o.get("field_statistics"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_field_stats);
        let positions = params_obj
            .and_then(|o| o.get("positions"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_positions);
        let offsets = params_obj
            .and_then(|o| o.get("offsets"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_offsets);
        let payloads = params_obj
            .and_then(|o| o.get("payloads"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_payloads);
        let realtime = params_obj
            .and_then(|o| o.get("realtime"))
            .and_then(ArenaValue::as_bool)
            .unwrap_or(default_realtime);
        for item in ids.iter() {
            if let ArenaValue::Str(id) = item {
                reqs.push(TermVectorsRequest {
                    index: index.clone(),
                    id: Some((*id).to_owned()),
                    routing: params_obj
                        .and_then(|o| o.get("routing"))
                        .and_then(|v| match v {
                            ArenaValue::Str(s) => Some((*s).to_owned()),
                            _ => None,
                        })
                        .or_else(|| default_routing.map(str::to_owned)),
                    inline_doc: None,
                    fields: fields.clone(),
                    positions,
                    offsets,
                    payloads,
                    field_statistics,
                    term_statistics,
                    realtime,
                });
            }
        }
    }
    Ok(reqs)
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
        "termvectors" => Some(op_termvectors(engine, ctx).await),
        "mtermvectors" => Some(op_mtermvectors(engine, ctx).await),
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
        let id = crate::admin_task::start(
            &ctx.security_context,
            "indices:admin/resize",
            format!("{verb} from [{index}] to [{target}]"),
            vec![index.clone(), target.clone()],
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
    let max_num_segments = param_u64(&ctx.query.extra, "max_num_segments")?;
    let only_expunge_deletes = param_bool(&ctx.query.extra, "only_expunge_deletes", false)?;
    let flush = param_bool(&ctx.query.extra, "flush", true)?;
    let primary_only = param_bool(&ctx.query.extra, "primary_only", false)?;
    let wait = param_bool(&ctx.query.extra, "wait_for_completion", true)?;
    let opts =
        crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
    let eng = Arc::clone(engine);
    let work = move || -> QuorixResult<serde_json::Value> {
        let state = eng.metadata_store().current_state();
        let targets = quorix_index::resolve_indices_with(&state, expr.as_deref(), &opts)?;
        eng.forcemerge_indices(&targets, max_num_segments, only_expunge_deletes, flush)?;
        let counts = crate::cluster_view::ClusterView::of(&eng)
            .health(Some(&targets))
            .counts;
        let (total, ok) = if primary_only {
            (counts.active_primary, counts.active_primary)
        } else {
            (
                counts.active + counts.initializing + counts.unassigned,
                counts.active,
            )
        };
        Ok(serde_json::json!({"_shards": {"total": total, "successful": ok, "failed": 0}}))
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

async fn op_clear_cache(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let eng = Arc::clone(engine);
    let total = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        eng.clear_cache(&targets)
    })
    .await?;
    let mut out = Vec::with_capacity(64);
    out.push(b'{');
    write_shards_header(&mut out, total, total);
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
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
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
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
        let primary_node = index
            .allocation
            .primary
            .as_ref()
            .and_then(|id| view.node(id));
        let mut first = true;
        let mut body = Vec::new();
        for routing in &index.routing {
            let Some(target) = routing.node_id.as_ref().and_then(|id| view.node(id)) else {
                continue;
            };
            let done = routing.state == quorix_common::ShardState::Started;
            if active_only && done {
                continue;
            }
            if !first {
                body.push(b',');
            }
            first = false;
            let peer = !routing.primary && primary_node.is_some();
            let restored = if routing.primary {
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
            match (&restored, primary_node.filter(|_| peer)) {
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
        let targets = eng
            .resolve_search_targets(expr.as_deref(), ignore_unavailable, allow_no_indices)?
            .indices;
        none_matched(&targets, expr.as_deref(), allow_no_indices)?;
        eng.segments_info(&targets)
    })
    .await?;
    let total = infos.len() as u64;
    let view = crate::cluster_view::ClusterView::of(engine);
    let local_id = view.local.id.clone();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_shards_header(&mut out, total, total);
    out.extend_from_slice(b",\"indices\":{");
    for (i, idx) in infos.iter().enumerate() {
        let is_primary = view
            .index(&idx.index)
            .is_none_or(|index| index.allocation.primary.as_ref() == Some(&local_id));
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, &idx.index);
        out.extend_from_slice(
            b"{\"shards\":{\"0\":[{\"routing\":{\"state\":\"STARTED\",\"primary\":",
        );
        write_bool(&mut out, is_primary);
        out.extend_from_slice(b",\"node\":");
        write_json_str(&mut out, local_id.as_str());
        out.extend_from_slice(b"},\"num_committed_segments\":");
        write_u64(&mut out, idx.segments.len() as u64);
        out.extend_from_slice(b",\"num_search_segments\":");
        write_u64(&mut out, idx.segments.len() as u64);
        out.extend_from_slice(b",\"segments\":{");
        for (si, seg) in idx.segments.iter().enumerate() {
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
        out.extend_from_slice(b"}}]}}");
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
    let eng = Arc::clone(engine);
    let names = blocking(move || {
        let targets = eng
            .resolve_search_targets(expr.as_deref(), ignore_unavailable, allow_no_indices)?
            .indices;
        none_matched(&targets, expr.as_deref(), allow_no_indices)?;
        Ok(targets)
    })
    .await?;
    let view = crate::cluster_view::ClusterView::of(engine);
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"indices\":{");
    let mut first_index = true;
    for index in view.select(Some(&names)) {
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
            let mut first = true;
            for node_id in &index.allocation.in_sync {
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
                let kind = if index.allocation.primary.as_ref() == Some(node_id) {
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
    let eng = Arc::clone(engine);
    let info = blocking(move || Ok(eng.resolve_index_info(&name, &opts))).await?;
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
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_get_field_mapping(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let fields_raw = required_param(ctx, "fields")?;
    let include_defaults = param_bool(&ctx.query.extra, "include_defaults", false)?;
    let patterns = split_csv(Some(&fields_raw));
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let result = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        eng.field_mappings(&targets, &patterns, &sec)
    })
    .await?;
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    for (i, (index_name, fields)) in result.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, index_name);
        out.extend_from_slice(b"{\"mappings\":{");
        for (fi, (path, fm)) in fields.iter().enumerate() {
            if fi > 0 {
                out.push(b',');
            }
            write_key(&mut out, path);
            out.extend_from_slice(b"{\"full_name\":");
            write_json_str(&mut out, path);
            out.extend_from_slice(b",\"mapping\":{");
            write_key(&mut out, &fm.name);
            let mut single = quorix_common::IndexMapping::new();
            single.fields.insert(fm.name.clone(), fm.clone());
            // Extract inner property mapping via render_mapping_json.
            let rendered = render_mapping_json(&single)?;
            if let Some(start) = rendered.find("\"properties\":{\"")
                && let Some(val_start) = rendered[start + 13..].find(':')
            {
                let inner = &rendered[start + 13 + val_start + 1..];
                let inner = inner.strip_suffix("}}").unwrap_or(inner);
                match serde_json::from_str::<serde_json::Value>(inner) {
                    Ok(serde_json::Value::Object(mut object)) if include_defaults => {
                        crate::field_defaults::with_defaults(&mut object);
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
        }
        out.extend_from_slice(b"}}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_field_caps(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let mut patterns = split_csv(ctx.query.extra.get("fields").map(String::as_str));
    if patterns.is_empty() && !ctx.effective_body.iter().all(u8::is_ascii_whitespace) {
        let mut arena = DocArenaPool::new();
        if let Ok(parsed) = parse_document_dedup(&ctx.effective_body, &mut arena)
            && let Some(val) = parsed.root.get("fields")
        {
            match val {
                ArenaValue::Array(items) => {
                    for item in items.iter() {
                        if let ArenaValue::Str(s) = item {
                            patterns.push((*s).to_owned());
                        }
                    }
                }
                ArenaValue::Str(s) => patterns.extend(split_csv(Some(s))),
                _ => {}
            }
        }
    }
    for key in ctx.query.extra.keys() {
        if !matches!(
            key.as_str(),
            "fields"
                | "include_unmapped"
                | "allow_no_indices"
                | "expand_wildcards"
                | "ignore_unavailable"
                | "index_filter"
                | "pretty"
                | "human"
                | "filter_path"
                | "error_trace"
                | "format"
                | "source"
                | "source_content_type"
        ) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("request [/_field_caps] contains unrecognized parameter: [{key}]"),
            });
        }
    }
    if patterns.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "Required [fields]".to_owned(),
        });
    }
    let include_unmapped = param_bool(&ctx.query.extra, "include_unmapped", false)?;
    let index_filter = index_filter_from_body(&ctx.effective_body)?;
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let (indices, mut caps) = blocking(move || {
        let mut targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        if let Some(query) = index_filter {
            // An index stays when the filter matches at least one of its documents.
            let mut kept = Vec::with_capacity(targets.len());
            for target in targets {
                let request = quorix_search::CountRequest::new(query.clone());
                let hits =
                    eng.count_with_security(std::slice::from_ref(&target), &request, &sec)?;
                if hits.response.count > 0 {
                    kept.push(target);
                }
            }
            targets = kept;
        }
        eng.field_caps(&targets, &patterns, &sec)
    })
    .await?;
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
    Ok(ok_json(StatusCode::OK, out))
}

/// The query of the `index_filter` of a field caps body.
fn index_filter_from_body(body: &[u8]) -> QuorixResult<Option<quorix_query::Query>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let mut arena = DocArenaPool::new();
    let Ok(parsed) = parse_document_dedup(body, &mut arena) else {
        return Ok(None);
    };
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
                    metadata_field: false,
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
    if entry.metadata_field {
        out.extend_from_slice(b",\"metadata_field\":true");
    }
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
    crate::validate_query::require_query(ctx)?;
    let query_dsl = crate::validate_query::read_query(ctx);
    let eng = Arc::clone(engine);
    let res = blocking(move || {
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
        Ok(eng.validate_query(&targets, &query_dsl, explain, rewrite, all_shards))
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
    let wants_get = extra.contains_key("_source")
        || extra.contains_key("_source_includes")
        || extra.contains_key("_source_excludes")
        || extra.contains_key("stored_fields");
    if wants_get {
        let filter =
            crate::search_dsl::source_filter_from_params(extra, quorix_search::SourceFilter::None);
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
            let projected =
                quorix_search::project_source(&doc.source, &filter, &ctx.security_context)?;
            if let Some(source) = projected {
                out.extend_from_slice(b",\"_source\":");
                out.extend_from_slice(&source);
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
        let targets = quorix_index::resolve_indices_with(&state, expr.as_deref(), &opts)?;
        let infos = eng.upgrade_info(&targets)?;
        let counts = crate::cluster_view::ClusterView::of(&eng)
            .health(Some(&targets))
            .counts;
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
        let targets = eng.resolve_indices(expr.as_deref(), false, true)?;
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

async fn op_termvectors(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let id = ctx.matched.param("id").map(str::to_owned);
    let positions = param_bool(&ctx.query.extra, "positions", true)?;
    let offsets = param_bool(&ctx.query.extra, "offsets", true)?;
    let payloads = param_bool(&ctx.query.extra, "payloads", true)?;
    let field_statistics = param_bool(&ctx.query.extra, "field_statistics", true)?;
    let term_statistics = param_bool(&ctx.query.extra, "term_statistics", false)?;
    let realtime = param_bool(&ctx.query.extra, "realtime", true)?;
    let query_fields = ctx.query.extra.get("fields").map(|s| split_csv(Some(s)));
    let (inline_doc, body_fields) = extract_inline_doc_and_fields(&ctx.effective_body)?;
    let req = TermVectorsRequest {
        index,
        id,
        routing: ctx.query.extra.get("routing").cloned(),
        inline_doc,
        fields: body_fields.or(query_fields),
        positions,
        offsets,
        payloads,
        field_statistics,
        term_statistics,
        realtime,
    };
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let res = blocking(move || eng.term_vectors(&req, &sec)).await?;
    let mut out = Vec::with_capacity(256);
    write_term_vectors_result(&mut out, &res);
    Ok(ok_json(StatusCode::OK, out))
}

async fn op_mtermvectors(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let default_index = ctx.matched.param("index").map(str::to_owned);
    let positions = param_bool(&ctx.query.extra, "positions", true)?;
    let offsets = param_bool(&ctx.query.extra, "offsets", true)?;
    let field_statistics = param_bool(&ctx.query.extra, "field_statistics", true)?;
    let term_statistics = param_bool(&ctx.query.extra, "term_statistics", false)?;
    let realtime = param_bool(&ctx.query.extra, "realtime", true)?;
    let ids_body;
    let body: &[u8] = match ctx.query.extra.get("ids") {
        Some(ids) if ctx.effective_body.iter().all(u8::is_ascii_whitespace) => {
            let list: Vec<&str> = ids.split(',').map(str::trim).collect();
            ids_body = serde_json::json!({ "ids": list }).to_string();
            ids_body.as_bytes()
        }
        _ => &ctx.effective_body,
    };
    let reqs = parse_mtermvectors_requests(
        default_index.as_deref(),
        body,
        positions,
        offsets,
        field_statistics,
        term_statistics,
        realtime,
        ctx.query.extra.get("routing").map(String::as_str),
    )?;
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let results = blocking(move || {
        let mut list = Vec::with_capacity(reqs.len());
        for req in &reqs {
            crate::access::check_expression(
                &eng,
                &sec,
                &req.index,
                &["indices:data/read/mtv[shard]"],
            )?;
            list.push(match eng.term_vectors(req, &sec) {
                Ok(done) => Ok(done),
                // An unknown index fails that document only.
                Err(
                    err @ (QuorixError::IndexNotFound { .. } | QuorixError::RoutingMissing { .. }),
                ) => Err((req.index.clone(), req.id.clone(), err)),
                Err(err) => return Err(err),
            });
        }
        Ok(list)
    })
    .await?;
    let error_trace = ctx.query.error_trace;
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"docs\":[");
    for (i, res) in results.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        match res {
            Ok(res) => write_term_vectors_result(&mut out, res),
            Err((index, id, err)) => {
                out.extend_from_slice(b"{\"_index\":");
                write_json_str(&mut out, index);
                if let Some(id) = id {
                    out.extend_from_slice(b",\"_id\":");
                    write_json_str(&mut out, id);
                }
                out.extend_from_slice(b",\"error\":");
                out.extend_from_slice(&crate::doc_reads::item_error_json(
                    err,
                    index,
                    error_trace,
                    false,
                    true,
                ));
                out.push(b'}');
            }
        }
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}
