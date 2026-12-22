//! HTTP handlers and dispatch for all 24 `_cat/*` (36 ops) and 3 `_list/*` (5 ops)
//! OpenAPI operation groups.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::CountRequest;

use crate::cat_list::{
    CAT_HELP_PATHS, COLS_CAT_ALIASES, COLS_CAT_ALLOCATION, COLS_CAT_CLUSTER_MANAGER,
    COLS_CAT_COUNT, COLS_CAT_FIELDDATA, COLS_CAT_HEALTH, COLS_CAT_HELP, COLS_CAT_INDICES,
    COLS_CAT_NODEATTRS, COLS_CAT_NODES, COLS_CAT_PENDING_TASKS, COLS_CAT_PIT_SEGMENTS,
    COLS_CAT_PLUGINS, COLS_CAT_RECOVERY, COLS_CAT_REPOSITORIES, COLS_CAT_SEGMENT_REPLICATION,
    COLS_CAT_SEGMENTS, COLS_CAT_SHARDS, COLS_CAT_SNAPSHOTS, COLS_CAT_TASKS, COLS_CAT_TEMPLATES,
    COLS_CAT_THREAD_POOL, LIST_HELP_PATHS, RenderedTable, TabularOptions, format_bytes,
    format_time_ms, matches_any_pattern, paginate_cursor_rows, render_list_page, render_table,
};
use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::server::{FullBytesBody, HttpRequestContext};

const DEFAULT_NODE_ID: &str = "quorix-node-1";
const DEFAULT_NODE_IP: &str = "127.0.0.1";
const DEFAULT_HOST: &str = "127.0.0.1";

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

fn now_epoch_millis() -> u64 {
    #[cfg(not(miri))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
    #[cfg(miri)]
    {
        1_700_000_000_000
    }
}

fn format_hms_utc(epoch_secs: u64) -> String {
    let secs_in_day = epoch_secs % 86_400;
    let h = secs_in_day / 3600;
    let m = (secs_in_day % 3600) / 60;
    let s = secs_in_day % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn to_response(rendered: RenderedTable) -> Resp {
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(rendered.body)));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(CONTENT_TYPE, rendered.content_type);
    resp
}

/// Dispatches any of the 24 `cat.*` or 3 `list.*` operation groups with the context of the
/// request. Returns `None` for all other operation groups.
pub async fn dispatch_cat_or_list(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    // The permissions for the listed indices are checked already; a table shows no documents.
    let sec = if ctx.security_context.access.is_some() {
        ctx.security_context.without_rules()
    } else {
        ctx.security_context.clone()
    };
    dispatch_cat_or_list_with_security(engine, info, ctx, &sec).await
}

/// Dispatches any of the 24 `cat.*` or 3 `list.*` operation groups enforcing fail-closed
/// `&SecurityContext` filtering at the engine/formatter boundary.
pub async fn dispatch_cat_or_list_with_security(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    sec: &SecurityContext,
) -> Option<QuorixResult<Resp>> {
    let group = ctx.matched.route.operation_group;
    if !group.starts_with("cat.") && !group.starts_with("list.") {
        return None;
    }

    let opts =
        match TabularOptions::parse(ctx.query.format.as_deref(), &ctx.query.extra, &ctx.headers) {
            Ok(o) => o,
            Err(err) => return Some(Err(err)),
        };

    let res = match group {
        "cat.help" => op_cat_help(&opts),
        "cat.aliases" => op_cat_aliases(engine, ctx, &opts, sec).await,
        "cat.allocation" => op_cat_allocation(engine, info, ctx, &opts, sec).await,
        "cat.cluster_manager" | "cat.master" => op_cat_cluster_manager(info, &opts, sec),
        "cat.count" => op_cat_count(engine, ctx, &opts, sec).await,
        "cat.fielddata" => op_cat_fielddata(engine, info, ctx, &opts, sec).await,
        "cat.health" => op_cat_health(engine, info, &opts, sec).await,
        "cat.indices" => op_cat_indices(engine, ctx, &opts, sec).await,
        "cat.nodeattrs" => op_cat_nodeattrs(info, &opts, sec),
        "cat.nodes" => op_cat_nodes(engine, info, &opts, sec).await,
        "cat.pending_tasks" => render_table(COLS_CAT_PENDING_TASKS, Vec::new(), &opts, sec, None),
        "cat.pit_segments" | "cat.all_pit_segments" => {
            render_table(COLS_CAT_PIT_SEGMENTS, Vec::new(), &opts, sec, Some("index"))
        }
        "cat.plugins" => op_cat_plugins(engine, info, &opts, sec),
        "cat.recovery" => op_cat_recovery(engine, info, ctx, &opts, sec).await,
        "cat.repositories" => render_table(COLS_CAT_REPOSITORIES, Vec::new(), &opts, sec, None),
        "cat.segment_replication" => {
            op_cat_segment_replication(engine, info, ctx, &opts, sec).await
        }
        "cat.segments" => op_cat_segments(engine, ctx, &opts, sec).await,
        "cat.shards" => op_cat_shards(engine, info, ctx, &opts, sec).await,
        "cat.snapshots" => render_table(COLS_CAT_SNAPSHOTS, Vec::new(), &opts, sec, None),
        "cat.tasks" => render_table(COLS_CAT_TASKS, Vec::new(), &opts, sec, None),
        "cat.templates" => op_cat_templates(engine, ctx, &opts, sec).await,
        "cat.thread_pool" => op_cat_thread_pool(engine, info, ctx, &opts, sec).await,
        "list.help" => op_list_help(&opts),
        "list.indices" => op_list_indices(engine, ctx, &opts, sec).await,
        "list.shards" => op_list_shards(engine, info, ctx, &opts, sec).await,
        _ => return None,
    };

    Some(res.map(to_response))
}

fn op_cat_plugins(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let rows = engine
        .plugin_registry()
        .list_plugins()
        .into_iter()
        .map(|plugin| {
            vec![
                info.name.clone(),
                plugin.component,
                plugin.version,
                plugin.description,
            ]
        })
        .collect();
    render_table(COLS_CAT_PLUGINS, rows, opts, sec, None)
}

fn op_cat_help(opts: &TabularOptions) -> QuorixResult<RenderedTable> {
    let rows = CAT_HELP_PATHS
        .iter()
        .map(|p| vec![(*p).to_owned()])
        .collect();
    render_table(
        COLS_CAT_HELP,
        rows,
        opts,
        &SecurityContext::unrestricted(),
        None,
    )
}

fn op_list_help(opts: &TabularOptions) -> QuorixResult<RenderedTable> {
    let rows = LIST_HELP_PATHS
        .iter()
        .map(|p| vec![(*p).to_owned()])
        .collect();
    render_table(
        COLS_CAT_HELP,
        rows,
        opts,
        &SecurityContext::unrestricted(),
        None,
    )
}

async fn op_cat_aliases(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let indices = ctx.matched.param("index").map(str::to_owned);
    let engine = Arc::clone(engine);
    let rows = blocking(move || {
        let state = engine.metadata_store().current_state();
        let indices = match indices {
            Some(expression) => Some(engine.resolve_indices(Some(&expression), true, true)?),
            None => None,
        };
        let mut out = Vec::new();
        for (alias_name, targets) in state.aliases.iter() {
            if !matches_any_pattern(alias_name, filter.as_deref()) {
                continue;
            }
            for (index_name, def) in targets.iter() {
                if indices
                    .as_ref()
                    .is_some_and(|all| !all.contains(index_name))
                {
                    continue;
                }
                let has_filter = if def.filter.is_some() { "*" } else { "-" };
                let ri = def.index_routing.as_deref().unwrap_or("-");
                let rs = def.search_routing.as_deref().unwrap_or("-");
                let iwi = match def.is_write_index {
                    Some(true) => "true",
                    Some(false) => "false",
                    None => "-",
                };
                out.push(vec![
                    alias_name.clone(),
                    index_name.clone(),
                    has_filter.to_owned(),
                    ri.to_owned(),
                    rs.to_owned(),
                    iwi.to_owned(),
                ]);
            }
        }
        out.sort_by(|a, b| a[1].cmp(&b[1]).then_with(|| a[0].cmp(&b[0])));
        Ok(out)
    })
    .await?;
    render_table(COLS_CAT_ALIASES, rows, opts, sec, Some("index"))
}

async fn op_cat_allocation(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let node_filter = ctx.matched.param("node_id").map(str::to_owned);
    let node_name = info.name.clone();
    let matches_node = matches_any_pattern(DEFAULT_NODE_ID, node_filter.as_deref())
        || matches_any_pattern(&node_name, node_filter.as_deref());
    let rows = if matches_node {
        let engine = Arc::clone(engine);
        let (shards, bytes) = blocking(move || {
            let ns = engine.node_stats();
            let count = engine.list_indices().len() as u64;
            Ok((count, ns.store_size_bytes))
        })
        .await?;
        let used = format_bytes(bytes, opts.bytes);
        vec![vec![
            shards.to_string(),
            used.clone(),
            used,
            format_bytes(0, opts.bytes),
            format_bytes(0, opts.bytes),
            "0".to_owned(),
            DEFAULT_HOST.to_owned(),
            DEFAULT_NODE_IP.to_owned(),
            node_name,
        ]]
    } else {
        Vec::new()
    };
    render_table(COLS_CAT_ALLOCATION, rows, opts, sec, None)
}

fn op_cat_cluster_manager(
    info: &NodeHandshakeInfo,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let row = vec![
        DEFAULT_NODE_ID.to_owned(),
        DEFAULT_HOST.to_owned(),
        DEFAULT_NODE_IP.to_owned(),
        info.name.clone(),
    ];
    render_table(COLS_CAT_CLUSTER_MANAGER, vec![row], opts, sec, None)
}

async fn op_cat_count(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    // The number of documents depends on the rules of the user, other than the rest of the tables.
    let user = ctx.security_context.clone();
    let listed = sec.clone();
    let engine = Arc::clone(engine);
    let total_docs = blocking(move || {
        let mut targets = engine.resolve_search_targets(expr.as_deref(), false, true)?;
        targets
            .indices
            .retain(|name| crate::cat_list::is_index_allowed(&listed, name));
        let scope = Arc::new(engine.open_search_scope(targets)?);
        let (scope, user) = engine.scope_for_user(scope, &user)?;
        let all = CountRequest::new(Query::MatchAll(MatchAllQuery { boost: 1.0 }));
        Ok(engine.count_scope(&scope, &all, &user)?.response.count)
    })
    .await?;
    let epoch_secs = now_epoch_millis() / 1_000;
    let row = vec![
        epoch_secs.to_string(),
        format_hms_utc(epoch_secs),
        total_docs.to_string(),
    ];
    render_table(COLS_CAT_COUNT, vec![row], opts, sec, None)
}

async fn op_cat_fielddata(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let fields_filter = ctx.matched.param("fields").map(str::to_owned);
    let node_name = info.name.clone();
    let byte_unit = opts.bytes;
    let user = ctx.security_context.clone();
    let engine = Arc::clone(engine);
    let rows = blocking(move || {
        let targets = engine.resolve_indices(None, false, true)?;
        let mut seen = std::collections::BTreeSet::new();
        for name in targets {
            if !engine.may_search(&user, &name) {
                continue;
            }
            let meta = engine.get_index_metadata(&name)?;
            for field_name in engine.visible_mapping(&user, &meta).fields.keys() {
                if matches_any_pattern(field_name, fields_filter.as_deref()) {
                    seen.insert(field_name.clone());
                }
            }
        }
        Ok(seen
            .into_iter()
            .map(|field| {
                vec![
                    DEFAULT_NODE_ID.to_owned(),
                    DEFAULT_HOST.to_owned(),
                    DEFAULT_NODE_IP.to_owned(),
                    node_name.clone(),
                    field.to_owned(),
                    format_bytes(0, byte_unit),
                ]
            })
            .collect())
    })
    .await?;
    render_table(COLS_CAT_FIELDDATA, rows, opts, sec, None)
}

async fn op_cat_health(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let engine = Arc::clone(engine);
    let pri_shards = blocking(move || Ok(engine.list_indices().len() as u64)).await?;
    let epoch_secs = now_epoch_millis() / 1_000;
    let row = vec![
        epoch_secs.to_string(),
        format_hms_utc(epoch_secs),
        info.cluster_name.clone(),
        "green".to_owned(),
        "1".to_owned(),
        "1".to_owned(),
        "true".to_owned(),
        pri_shards.to_string(),
        pri_shards.to_string(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "-".to_owned(),
        "100.0%".to_owned(),
    ];
    render_table(COLS_CAT_HEALTH, vec![row], opts, sec, None)
}

async fn fetch_index_rows(
    engine: &Arc<SingleNodeEngine>,
    expr: Option<String>,
    opts: &TabularOptions,
) -> QuorixResult<Vec<Vec<String>>> {
    let byte_unit = opts.bytes;
    let engine = Arc::clone(engine);
    let items = blocking(move || {
        let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let meta = engine.get_index_metadata(&name)?;
            let stats = engine.index_stats(&name)?;
            out.push((
                name,
                meta.uuid.to_hyphenated_string(),
                meta.settings.number_of_shards,
                meta.settings.number_of_replicas,
                stats,
            ));
        }
        Ok(out)
    })
    .await?;

    Ok(items
        .into_iter()
        .map(|(name, uuid, pri, rep, stats)| {
            let size = format_bytes(stats.store_size_bytes, byte_unit);
            vec![
                "green".to_owned(),
                "open".to_owned(),
                name,
                uuid,
                pri.to_string(),
                rep.to_string(),
                stats.docs_count.to_string(),
                stats.docs_deleted.to_string(),
                size.clone(),
                size,
            ]
        })
        .collect())
}

async fn op_cat_indices(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let rows = fetch_index_rows(engine, expr, opts).await?;
    render_table(COLS_CAT_INDICES, rows, opts, sec, Some("index"))
}

fn op_cat_nodeattrs(
    info: &NodeHandshakeInfo,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let row = vec![
        info.name.clone(),
        DEFAULT_HOST.to_owned(),
        DEFAULT_NODE_IP.to_owned(),
        "xpack.installed".to_owned(),
        "false".to_owned(),
    ];
    render_table(COLS_CAT_NODEATTRS, vec![row], opts, sec, None)
}

async fn op_cat_nodes(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let _ = engine;
    let row = vec![
        DEFAULT_NODE_IP.to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0.00".to_owned(),
        "0.00".to_owned(),
        "0.00".to_owned(),
        "dim".to_owned(),
        "*".to_owned(),
        info.name.clone(),
    ];
    render_table(COLS_CAT_NODES, vec![row], opts, sec, None)
}

async fn op_cat_recovery(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let node_name = info.name.clone();
    let byte_unit = opts.bytes;
    let time_unit = opts.time;
    let engine = Arc::clone(engine);
    let items = blocking(move || {
        let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let stats = engine.index_stats(&name)?;
            out.push((name, stats.store_size_bytes));
        }
        Ok(out)
    })
    .await?;

    let rows = items
        .into_iter()
        .map(|(name, bytes)| {
            let bstr = format_bytes(bytes, byte_unit);
            vec![
                name,
                "0".to_owned(),
                format_time_ms(0, time_unit),
                "existing_store".to_owned(),
                "done".to_owned(),
                "n/a".to_owned(),
                "n/a".to_owned(),
                DEFAULT_HOST.to_owned(),
                node_name.clone(),
                "n/a".to_owned(),
                "n/a".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "100.0%".to_owned(),
                "0".to_owned(),
                bstr.clone(),
                bstr.clone(),
                "100.0%".to_owned(),
                bstr,
                "0".to_owned(),
                "0".to_owned(),
                "100.0%".to_owned(),
            ]
        })
        .collect();
    render_table(COLS_CAT_RECOVERY, rows, opts, sec, Some("index"))
}

async fn op_cat_segment_replication(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let node_name = info.name.clone();
    let byte_unit = opts.bytes;
    let time_unit = opts.time;
    let engine = Arc::clone(engine);
    let targets = blocking(move || engine.resolve_indices(expr.as_deref(), false, true)).await?;
    let rows = targets
        .into_iter()
        .map(|name| {
            vec![
                "0".to_owned(),
                name,
                node_name.clone(),
                DEFAULT_HOST.to_owned(),
                "0".to_owned(),
                format_bytes(0, byte_unit),
                format_time_ms(0, time_unit),
                format_time_ms(0, time_unit),
                "0".to_owned(),
            ]
        })
        .collect();
    render_table(COLS_CAT_SEGMENT_REPLICATION, rows, opts, sec, Some("index"))
}

async fn op_cat_segments(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let byte_unit = opts.bytes;
    let engine = Arc::clone(engine);
    let items = blocking(move || {
        let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
        let mut out = Vec::new();
        for name in targets {
            for seg in engine.segment_rows(&name)? {
                out.push((name.clone(), seg));
            }
        }
        Ok(out)
    })
    .await?;

    let rows = items
        .into_iter()
        .map(|(name, seg)| {
            vec![
                name,
                "0".to_owned(),
                "p".to_owned(),
                DEFAULT_NODE_IP.to_owned(),
                format!("_{}", seg.generation),
                "0".to_owned(),
                seg.docs_count.to_string(),
                seg.docs_deleted.to_string(),
                format_bytes(seg.size_bytes, byte_unit),
                format_bytes(0, byte_unit),
                seg.compound.to_string(),
                seg.search.to_string(),
                "10.6.0".to_owned(),
                "true".to_owned(),
            ]
        })
        .collect();
    render_table(COLS_CAT_SEGMENTS, rows, opts, sec, Some("index"))
}

async fn fetch_shard_rows(
    engine: &Arc<SingleNodeEngine>,
    node_name: &str,
    expr: Option<String>,
    opts: &TabularOptions,
) -> QuorixResult<Vec<Vec<String>>> {
    let byte_unit = opts.bytes;
    let engine = Arc::clone(engine);
    let items = blocking(move || {
        let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let stats = engine.index_stats(&name)?;
            out.push((name, stats));
        }
        Ok(out)
    })
    .await?;

    Ok(items
        .into_iter()
        .map(|(name, stats)| {
            vec![
                name,
                "0".to_owned(),
                "p".to_owned(),
                "STARTED".to_owned(),
                stats.docs_count.to_string(),
                format_bytes(stats.store_size_bytes, byte_unit),
                DEFAULT_NODE_IP.to_owned(),
                node_name.to_owned(),
            ]
        })
        .collect())
}

async fn op_cat_shards(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let rows = fetch_shard_rows(engine, &info.name, expr, opts).await?;
    render_table(COLS_CAT_SHARDS, rows, opts, sec, Some("index"))
}

async fn op_cat_templates(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let engine = Arc::clone(engine);
    let rows = blocking(move || {
        let state = engine.metadata_store().current_state();
        let mut out = Vec::new();
        for (name, tpl) in state.index_templates.iter() {
            if !matches_any_pattern(name, filter.as_deref()) {
                continue;
            }
            out.push(vec![
                name.clone(),
                format!("[{}]", tpl.index_patterns.join(", ")),
                tpl.priority.to_string(),
                tpl.version.map_or_else(String::new, |v| v.to_string()),
                format!("[{}]", tpl.composed_of.join(", ")),
            ]);
        }
        for (name, tpl) in state.legacy_templates.iter() {
            if !matches_any_pattern(name, filter.as_deref()) {
                continue;
            }
            out.push(vec![
                name.clone(),
                format!("[{}]", tpl.index_patterns.join(", ")),
                tpl.order.to_string(),
                tpl.version.map_or_else(String::new, |v| v.to_string()),
                "[]".to_owned(),
            ]);
        }
        out.sort_by(|a, b| a[0].cmp(&b[0]));
        Ok(out)
    })
    .await?;
    render_table(COLS_CAT_TEMPLATES, rows, opts, sec, None)
}

async fn op_cat_thread_pool(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let filter = ctx.matched.param("thread_pool_patterns").map(str::to_owned);
    let node_name = info.name.clone();
    let engine = Arc::clone(engine);
    let pools = blocking(move || Ok(engine.node_stats().thread_pools)).await?;
    let rows = pools
        .into_iter()
        .filter(|p| matches_any_pattern(&p.name, filter.as_deref()))
        .map(|p| {
            vec![
                node_name.clone(),
                p.name,
                p.active.to_string(),
                p.queue.to_string(),
                p.rejected.to_string(),
                p.completed.to_string(),
                p.threads.to_string(),
                "fixed".to_owned(),
            ]
        })
        .collect();
    render_table(COLS_CAT_THREAD_POOL, rows, opts, sec, None)
}

async fn op_list_indices(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let mut rows = fetch_index_rows(engine, expr, opts).await?;
    crate::cat_list::filter_rows_by_security(sec, COLS_CAT_INDICES, &mut rows, Some("index"));

    let keyed: Vec<(String, Vec<String>)> = rows
        .into_iter()
        .map(|row| {
            let key = row.get(2).cloned().unwrap_or_default();
            (key, row)
        })
        .collect();
    let (page, next_token) =
        paginate_cursor_rows(keyed, opts.max_results, opts.next_token.as_deref())?;
    render_list_page(
        "indices",
        COLS_CAT_INDICES,
        page,
        next_token.as_deref(),
        opts,
        sec,
        Some("index"),
    )
}

async fn op_list_shards(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let mut rows = fetch_shard_rows(engine, &info.name, expr, opts).await?;
    crate::cat_list::filter_rows_by_security(sec, COLS_CAT_SHARDS, &mut rows, Some("index"));

    let keyed: Vec<(String, Vec<String>)> = rows
        .into_iter()
        .map(|row| {
            let key = format!(
                "{}\0{}\0{}",
                row.first().map_or("", String::as_str),
                row.get(1).map_or("", String::as_str),
                row.get(2).map_or("", String::as_str),
            );
            (key, row)
        })
        .collect();
    let (page, next_token) =
        paginate_cursor_rows(keyed, opts.max_results, opts.next_token.as_deref())?;
    render_list_page(
        "shards",
        COLS_CAT_SHARDS,
        page,
        next_token.as_deref(),
        opts,
        sec,
        Some("index"),
    )
}
