//! HTTP handlers and dispatch for all 24 `_cat/*` (36 ops) and 3 `_list/*` (5 ops)
//! OpenAPI operation groups.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::CountRequest;

use crate::cat_cluster;
use crate::cat_list::{
    CAT_HELP_PATHS, CAT_HELP_TITLE, COLS_CAT_ALIASES, COLS_CAT_COUNT, COLS_CAT_FIELDDATA,
    COLS_CAT_INDICES, COLS_CAT_PIT_SEGMENTS, COLS_CAT_REPOSITORIES, COLS_CAT_SEGMENT_REPLICATION,
    COLS_CAT_SEGMENTS, COLS_CAT_SHARDS, COLS_CAT_SNAPSHOTS, COLS_CAT_TASKS, COLS_CAT_TEMPLATES,
    ColumnDef, LIST_HELP_PATHS, LIST_HELP_TITLE, RenderedTable, TEXT_PLAIN_CONTENT_TYPE,
    TabularOptions, format_bytes, format_time_ms, matches_any_pattern, paginate_cursor_rows,
    render_list_page, render_table, row_of,
};
use crate::cluster_service::NodeHttpRequest;
use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::server::{FullBytesBody, HttpRequestContext};
use crate::snapshot_handler::snap_err_resp;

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
        crate::field_rules::without_rules(&ctx.security_context)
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
        "cat.help" => Ok(help_page(CAT_HELP_TITLE, CAT_HELP_PATHS)),
        "cat.aliases" => op_cat_aliases(engine, ctx, &opts, sec).await,
        "cat.allocation" => cat_cluster::cat_allocation(engine, ctx, &opts, sec).await,
        "cat.cluster_manager" | "cat.master" => {
            cat_cluster::cat_cluster_manager(engine, &opts, sec)
        }
        "cat.count" => op_cat_count(engine, ctx, &opts, sec).await,
        "cat.fielddata" => op_cat_fielddata(engine, ctx, &opts, sec).await,
        "cat.health" => cat_cluster::cat_health(engine, &info.cluster_name, &opts, sec),
        "cat.indices" => op_cat_indices(engine, ctx, &opts, sec).await,
        "cat.nodeattrs" => cat_cluster::cat_nodeattrs(engine, &opts, sec),
        "cat.nodes" => cat_cluster::cat_nodes(engine, &opts, sec),
        "cat.pending_tasks" => cat_cluster::cat_pending_tasks(&opts, sec),
        "cat.pit_segments" | "cat.all_pit_segments" => op_cat_pit_segments(engine, ctx, &opts, sec),
        "cat.plugins" => cat_cluster::cat_plugins(engine, &opts, sec),
        "cat.recovery" => cat_cluster::cat_recovery(engine, ctx, &opts, sec).await,
        "cat.repositories" => {
            let rows = engine
                .snapshot_engine()
                .repositories()
                .list()
                .into_iter()
                .map(|repo| {
                    row_of(
                        COLS_CAT_REPOSITORIES,
                        vec![
                            ("id", repo.name.clone()),
                            ("type", repo.repo_type.as_str().to_owned()),
                        ],
                    )
                })
                .collect();
            render_table(COLS_CAT_REPOSITORIES, rows, &opts, sec, None)
        }
        "cat.segment_replication" => op_cat_segment_replication(engine, ctx, &opts, sec).await,
        "cat.segments" => op_cat_segments(engine, ctx, &opts, sec).await,
        "cat.shards" => op_cat_shards(engine, ctx, &opts, sec).await,
        "cat.snapshots" => return Some(op_cat_snapshots(engine, ctx, &opts, sec).await),
        "cat.tasks" => op_cat_tasks(engine, ctx, &opts, sec),
        "cat.templates" => op_cat_templates(engine, ctx, &opts, sec).await,
        "cat.thread_pool" => cat_cluster::cat_thread_pool(engine, ctx, &opts, sec).await,
        "list.help" => Ok(help_page(LIST_HELP_TITLE, LIST_HELP_PATHS)),
        "list.indices" => op_list_indices(engine, ctx, &opts, sec).await,
        "list.shards" => op_list_shards(engine, ctx, &opts, sec).await,
        _ => return None,
    };

    Some(res.map(to_response))
}

/// `GET /_cat` and `GET /_list`: a list of paths, always plain text whatever `format` says.
fn help_page(title: &str, paths: &[&str]) -> RenderedTable {
    let mut body = format!("{title}\n");
    for path in paths {
        body.push_str(path);
        body.push('\n');
    }
    RenderedTable {
        content_type: HeaderValue::from_static(TEXT_PLAIN_CONTENT_TYPE),
        body: body.into_bytes(),
    }
}

async fn op_cat_aliases(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let indices = ctx.matched.param("index").map(str::to_owned);
    let wildcards = crate::index_expr::options_of(
        ctx,
        quorix_index::IndicesOptions {
            expand_closed: true,
            expand_hidden: true,
            ..quorix_index::IndicesOptions::strict_expand_open()
        },
    )?;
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
                let hidden_index = state.index_by_name(index_name).is_some_and(|meta| {
                    meta.settings
                        .extra
                        .get("index.hidden")
                        .is_some_and(|value| value == "true")
                });
                let named = filter
                    .as_deref()
                    .is_some_and(|f| f.split(',').any(|part| part.trim() == alias_name));
                if (hidden_index || def.is_hidden == Some(true))
                    && !wildcards.expand_hidden
                    && !named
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

/// The rows of a `_cat` table that another node sent as JSON.
fn rows_of(body: &[u8]) -> QuorixResult<Vec<serde_json::Map<String, serde_json::Value>>> {
    serde_json::from_slice(body).map_err(|err| QuorixError::Internal {
        reason: format!("cannot read the table of another node: {err}"),
        caused_by: None,
    })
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
    let node = Arc::clone(engine);
    let headers = ctx.headers.clone();
    let total_docs = blocking(move || {
        let engine = node;
        let is_node_call = engine.cluster().is_node_call(
            headers
                .get(crate::cluster_service::NODE_CALL_HEADER)
                .and_then(|v| v.to_str().ok()),
        );
        let mut targets = engine.resolve_search_targets(expr.as_deref(), false, true)?;
        targets
            .indices
            .retain(|name| crate::cat_list::is_index_allowed(&listed, name));
        let view = crate::cluster_view::ClusterView::of(&engine);
        let clustered = engine.cluster().is_clustered();
        let needs_routed = |name: &str| {
            !view.holds_copy(name)
                || (clustered
                    && view
                        .index(name)
                        .is_some_and(crate::cluster_view::IndexView::is_split))
        };
        // A filtered alias cannot be asked for by the names of its indices: when one has no copy
        // here or is split across nodes, count the whole expression through `_count`.
        if let Some(expr) = expr.as_deref()
            && !targets.index_filters.is_empty()
            && !is_node_call
            && targets.indices.iter().any(|name| needs_routed(name))
        {
            return count_routed(&engine, expr, &headers);
        }
        // Unsplit indices without a local copy and split indices in a cluster go through `_count`,
        // which queries each shard once without double-counting or dropping remote shards.
        let mut elsewhere = Vec::new();
        if targets.index_filters.is_empty() && !is_node_call {
            targets.indices.retain(|name| {
                let remote = needs_routed(name);
                if remote {
                    elsewhere.push(name.clone());
                }
                !remote
            });
        }
        let local_count = if targets.indices.is_empty() {
            0
        } else {
            let scope = Arc::new(engine.open_search_scope(targets)?);
            let (scope, user) = engine.scope_for_user(scope, &user)?;
            let all = CountRequest::new(Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            engine.count_scope(&scope, &all, &user)?.response.count
        };
        let remote_count = if elsewhere.is_empty() {
            0
        } else {
            count_routed(&engine, &elsewhere.join(","), &headers)?
        };
        Ok(local_count.saturating_add(remote_count))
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

/// The count of `expr` as `_count` gives it, wherever the indices are.
fn count_routed(
    engine: &SingleNodeEngine,
    expr: &str,
    headers: &hyper::HeaderMap,
) -> QuorixResult<u64> {
    let names: Vec<String> = expr
        .split(',')
        .map(crate::cluster_report::percent_encode)
        .collect();
    let headers: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "content-type"
                    | "content-length"
                    | "content-encoding"
                    | "accept"
                    | "accept-encoding"
            )
        })
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect();
    let request = NodeHttpRequest {
        method: "GET".to_owned(),
        path: format!("/{}/_count", names.join(",")),
        node_identity: NodeHttpRequest::identity_of(&headers),
        headers,
        body: hyper::body::Bytes::new(),
        timeout: std::time::Duration::from_secs(30),
    };
    let answer = engine.cluster().job_http(None, request)?;
    serde_json::from_slice::<serde_json::Value>(&answer.body)
        .ok()
        .filter(|_| answer.status == 200)
        .and_then(|value| value.get("count")?.as_u64())
        .ok_or_else(|| QuorixError::ServiceUnavailable {
            reason: format!("the documents of [{expr}] could not be counted"),
        })
}

async fn op_cat_fielddata(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let fields_filter = ctx.matched.param("fields").map(str::to_owned);
    let local = engine.local_node();
    let node_name = local.name.clone();
    let node_id = local.id.as_str().to_owned();
    let node_host = crate::cluster_view::host_of(&local.data_addr).to_owned();
    let byte_unit = opts.bytes;
    let user = ctx.security_context.clone();
    let engine = Arc::clone(engine);
    let rows = blocking(move || {
        let targets = engine.resolve_indices(None, false, true)?;
        // Only fields a sort, aggregation or script loaded into field data are listed.
        let mut loaded: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        for name in targets {
            if !engine.may_search(&user, &name) {
                continue;
            }
            let Ok(data) = engine.stats_data(&name, true) else {
                continue;
            };
            for (field, bytes) in data.fielddata {
                if matches_any_pattern(&field, fields_filter.as_deref()) {
                    *loaded.entry(field).or_default() += bytes;
                }
            }
        }
        Ok(loaded
            .into_iter()
            .map(|(field, bytes)| {
                vec![
                    node_id.clone(),
                    node_host.clone(),
                    node_host.clone(),
                    node_name.clone(),
                    field,
                    format_bytes(bytes, byte_unit),
                ]
            })
            .collect())
    })
    .await?;
    render_table(COLS_CAT_FIELDDATA, rows, opts, sec, None)
}

async fn op_cat_segment_replication(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let local = engine.local_node();
    let node_name = local.name.clone();
    let node_host = crate::cluster_view::host_of(&local.data_addr).to_owned();
    let byte_unit = opts.bytes;
    let time_unit = opts.time;
    let engine = Arc::clone(engine);
    let detailed = ctx
        .query
        .extra
        .get("detailed")
        .is_some_and(|v| v.is_empty() || v == "true");
    let columns = if detailed {
        COLS_CAT_SEGMENT_REPLICATION
    } else {
        &COLS_CAT_SEGMENT_REPLICATION[..8]
    };
    // Only indices that replicate by segments have a lag to report.
    let targets = blocking(move || {
        let names = engine.resolve_indices(expr.as_deref(), false, true)?;
        let state = engine.metadata_store().current_state();
        Ok(names
            .into_iter()
            .filter(|name| {
                state.index_by_name(name).is_some_and(|meta| {
                    meta.settings
                        .extra
                        .get("index.replication.type")
                        .is_some_and(|v| v.eq_ignore_ascii_case("segment"))
                })
            })
            .collect::<Vec<_>>())
    })
    .await?;
    let rows = targets
        .into_iter()
        .map(|name| {
            row_of(
                columns,
                vec![
                    ("shardId", format!("[{name}][0]")),
                    ("target_node", node_name.clone()),
                    ("target_host", node_host.clone()),
                    ("checkpoints_behind", "0".to_owned()),
                    ("bytes_behind", format_bytes(0, byte_unit)),
                    ("current_lag", format_time_ms(0, time_unit)),
                    ("last_completed_lag", format_time_ms(0, time_unit)),
                    ("rejected_requests", "0".to_owned()),
                ],
            )
        })
        .collect();
    render_table(columns, rows, opts, sec, Some("index"))
}

async fn op_cat_segments(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let byte_unit = opts.bytes;
    let local_only = cat_cluster::is_local_only(engine, ctx);
    let node = Arc::clone(engine);
    let (items, elsewhere) = blocking(move || {
        let engine = node;
        let targets = match expr.as_deref() {
            Some(_) => {
                engine
                    .resolve_search_targets(expr.as_deref(), false, true)?
                    .indices
            }
            None => engine
                .resolve_indices(None, false, true)?
                .into_iter()
                .filter(|name| {
                    engine
                        .metadata_store()
                        .current_state()
                        .index_by_name(name)
                        .is_none_or(|m| !crate::indices_ops::is_index_closed(m))
                })
                .collect(),
        };
        let view = crate::cluster_view::ClusterView::of(&engine);
        let mut out = Vec::new();
        let mut elsewhere = Vec::new();
        for name in targets {
            if !local_only && engine.cluster().is_clustered() {
                elsewhere.push(name.clone());
            }
            if !view.holds_copy(&name) {
                continue;
            }
            for seg in engine.segment_rows(&name)? {
                out.push((name.clone(), seg));
            }
        }
        Ok((out, elsewhere))
    })
    .await?;
    let mut rows = segment_cells(engine, COLS_CAT_SEGMENTS, items, opts);
    let columns: Vec<&str> = COLS_CAT_SEGMENTS.iter().map(|c| c.name).collect();
    let query = format!("?format=json&bytes=b&h={}", columns.join(","));
    for body in crate::cluster_report::get_from_other_holders(
        engine,
        &elsewhere,
        "_cat/segments",
        &query,
        &ctx.headers,
    )
    .await?
    {
        for remote in rows_of(&body)? {
            let cells = columns.iter().map(|column| {
                let text = remote
                    .get(*column)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                // The other node gives bytes; the unit of this request is applied here.
                let value = match text.parse::<u64>() {
                    Ok(bytes) if *column == "size" => format_bytes(bytes, byte_unit),
                    _ => text.to_owned(),
                };
                (*column, value)
            });
            rows.push(row_of(COLS_CAT_SEGMENTS, cells.collect()));
        }
    }
    render_table(COLS_CAT_SEGMENTS, rows, opts, sec, Some("index"))
}

/// `_cat/pit_segments`: the segments that points in time keep.
fn op_cat_pit_segments(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let ids: Vec<String> = if ctx.matched.route.operation_group == "cat.all_pit_segments" {
        let all = engine.list_pit_snapshots();
        all.into_iter().map(|pit| pit.pit_id).collect()
    } else {
        crate::core_extra_handler::pit_ids_of(ctx)?
    };
    if ids.is_empty() && !opts.help && ctx.matched.route.operation_group == "cat.pit_segments" {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: no pit ids specified;".to_owned(),
        });
    }
    let items = ids
        .iter()
        .flat_map(|id| engine.pit_segment_rows(id))
        .collect();
    let rows = segment_cells(engine, COLS_CAT_PIT_SEGMENTS, items, opts);
    render_table(COLS_CAT_PIT_SEGMENTS, rows, opts, sec, Some("index"))
}

/// The rows of the segments of this node, with the index of each.
fn segment_cells(
    engine: &SingleNodeEngine,
    columns: &'static [ColumnDef],
    items: Vec<(String, crate::engine::SegmentRow)>,
    opts: &TabularOptions,
) -> Vec<Vec<String>> {
    let byte_unit = opts.bytes;
    let view = crate::cluster_view::ClusterView::of(engine);
    let local_ip = crate::cluster_view::host_of(&view.local.data_addr).to_owned();
    let local_id = view.local.id.as_str().to_owned();
    items
        .into_iter()
        .map(|(name, seg)| {
            let prirep = if view
                .index(&name)
                .is_none_or(|i| i.unit_allocation(0).primary.as_ref() == Some(&view.local.id))
            {
                "p"
            } else {
                "r"
            };
            row_of(
                columns,
                vec![
                    ("index", name),
                    ("shard", "0".to_owned()),
                    ("prirep", prirep.to_owned()),
                    ("ip", local_ip.clone()),
                    ("id", local_id.clone()),
                    ("segment", format!("_{}", seg.generation)),
                    ("generation", seg.generation.to_string()),
                    ("docs.count", seg.docs_count.to_string()),
                    ("docs.deleted", seg.docs_deleted.to_string()),
                    ("size", format_bytes(seg.size_bytes, byte_unit)),
                    ("size.memory", "0".to_owned()),
                    ("committed", seg.compound.to_string()),
                    ("searchable", seg.search.to_string()),
                    ("version", "10.6.0".to_owned()),
                    ("compound", "true".to_owned()),
                ],
            )
        })
        .collect()
}

fn op_cat_tasks(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let local = engine.local_node();
    let host = crate::cluster_view::host_of(&local.data_addr).to_owned();
    let port = match local.data_addr.rsplit(':').next() {
        Some(p) if !p.is_empty() => p.to_owned(),
        _ => "-".to_owned(),
    };
    let detailed = ctx
        .query
        .extra
        .get("detailed")
        .is_some_and(|v| v.is_empty() || v == "true");
    // The description and the resource statistics are columns of the detailed table only.
    let columns = if detailed {
        COLS_CAT_TASKS
    } else {
        &COLS_CAT_TASKS[..COLS_CAT_TASKS.len() - 2]
    };
    let rows = crate::tasks_api::current_tasks(ctx)?
        .into_iter()
        .map(|task| {
            let start = task.start_time_in_millis;
            row_of(
                columns,
                vec![
                    ("id", task.id.to_string()),
                    ("action", task.action.clone()),
                    ("task_id", task.task_id()),
                    (
                        "parent_task_id",
                        task.parent_task_id
                            .clone()
                            .unwrap_or_else(|| "-".to_owned()),
                    ),
                    ("type", task.task_type.clone()),
                    ("start_time", start.to_string()),
                    ("timestamp", format_hms_utc(start / 1_000)),
                    ("running_time_ns", task.running_time_in_nanos.to_string()),
                    (
                        "running_time",
                        crate::cat_list::format_time_nanos(task.running_time_in_nanos, opts.time),
                    ),
                    ("node_id", local.id.as_str().to_owned()),
                    ("ip", host.clone()),
                    ("port", port.clone()),
                    ("node", local.name.clone()),
                    ("version", local.version.clone()),
                    (
                        "x_opaque_id",
                        task.headers
                            .get("X-Opaque-Id")
                            .cloned()
                            .unwrap_or_else(|| "-".to_owned()),
                    ),
                    (
                        "description",
                        if detailed {
                            task.description.clone().unwrap_or_default()
                        } else {
                            String::new()
                        },
                    ),
                    ("resource_stats", String::new()),
                ],
            )
        })
        .collect();
    let mut opts = opts.clone();
    if detailed && opts.headers.is_none() {
        let mut names: Vec<String> = COLS_CAT_TASKS
            .iter()
            .filter(|c| c.default_visible)
            .map(|c| c.name.to_owned())
            .collect();
        names.push("description".to_owned());
        opts.headers = Some(names);
    }
    render_table(columns, rows, &opts, sec, None)
}

/// `_cat/snapshots/{repository}`: the snapshots of exactly one repository; `_all` and patterns
/// are names like any other.
async fn op_cat_snapshots(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<Resp> {
    if opts.help {
        return render_table(COLS_CAT_SNAPSHOTS, Vec::new(), opts, sec, None).map(to_response);
    }
    let Some(repo) = ctx.matched.param("repository") else {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: repository is missing;".to_owned(),
        });
    };
    let found = match engine.snapshot_engine().get_snapshots(repo, "_all").await {
        Ok(found) => found,
        Err(err) => return Ok(snap_err_resp(&err)),
    };
    let mut rows = Vec::new();
    for snap in found {
        let start = snap.start_time_in_millis / 1_000;
        let end = snap.end_time_in_millis / 1_000;
        let took = snap
            .end_time_in_millis
            .saturating_sub(snap.start_time_in_millis);
        rows.push(row_of(
            COLS_CAT_SNAPSHOTS,
            vec![
                ("id", snap.snapshot.clone()),
                ("status", snap.state.as_str().to_owned()),
                ("start_epoch", start.to_string()),
                ("start_time", format_hms_utc(start)),
                ("end_epoch", end.to_string()),
                ("end_time", format_hms_utc(end)),
                ("duration", crate::cat_list::format_time_ms(took, opts.time)),
                ("indices", snap.indices.len().to_string()),
                ("successful_shards", snap.successful_shards.to_string()),
                ("failed_shards", snap.failed_shards.to_string()),
                ("total_shards", snap.total_shards.to_string()),
                ("reason", snap.reason.clone().unwrap_or_default()),
            ],
        ));
    }
    render_table(COLS_CAT_SNAPSHOTS, rows, opts, sec, None).map(to_response)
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
                String::new(),
            ]);
        }
        out.sort_by(|a, b| a[0].cmp(&b[0]));
        Ok(out)
    })
    .await?;
    render_table(COLS_CAT_TEMPLATES, rows, opts, sec, None)
}

async fn op_cat_indices(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    if cat_cluster::is_local_only(engine, ctx) {
        return cat_cluster::local_index_sizes(engine, ctx, opts, sec).await;
    }
    let rows = cat_cluster::index_table_rows(engine, ctx, opts, sec).await?;
    render_table(COLS_CAT_INDICES, rows, opts, sec, Some("index"))
}

async fn op_cat_shards(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let rows = cat_cluster::shard_table_rows(engine, ctx, opts, sec).await?;
    render_table(COLS_CAT_SHARDS, rows, opts, sec, Some("index"))
}

async fn op_list_indices(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let mut rows = cat_cluster::index_table_rows(engine, ctx, opts, sec).await?;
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
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let mut rows = cat_cluster::shard_table_rows(engine, ctx, opts, sec).await?;
    crate::cat_list::filter_rows_by_security(sec, COLS_CAT_SHARDS, &mut rows, Some("index"));

    let keyed: Vec<(String, Vec<String>)> = rows
        .into_iter()
        .map(|row| {
            let key = format!(
                "{}\0{}\0{}\0{}",
                row.first().map_or("", String::as_str),
                row.get(1).map_or("", String::as_str),
                row.get(2).map_or("", String::as_str),
                row.get(7).map_or("", String::as_str),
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
