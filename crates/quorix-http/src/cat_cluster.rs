//! `_cat` tables that describe the cluster: health, nodes, shards, allocation, indices,
//! recovery, cluster manager, node attributes, thread pools and plugins. Everything is read from
//! the cluster state; sizes of copies on other nodes are asked from those nodes.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_common::{ClusterNode, QuorixError, QuorixResult, SecurityContext};

use crate::cat_list::{
    COLS_CAT_ALLOCATION, COLS_CAT_CLUSTER_MANAGER, COLS_CAT_HEALTH, COLS_CAT_INDICES,
    COLS_CAT_NODEATTRS, COLS_CAT_NODES, COLS_CAT_PENDING_TASKS, COLS_CAT_PLUGINS,
    COLS_CAT_RECOVERY, COLS_CAT_SHARDS, COLS_CAT_THREAD_POOL, RenderedTable, TabularOptions,
    format_bytes, format_time_ms, is_index_allowed, matches_any_pattern, render_table, row_of,
};
use crate::cat_stats::CellUnits;
use crate::cluster_health::Status;
use crate::cluster_report::{
    CopySizes, allocation_rows, gather_copy_sizes, gather_node_disks, index_rows, local_sizes,
    node_rows, percent_text, recovery_rows, shard_rows,
};
use crate::cluster_view::{ClusterView, IndexView, host_of};
use crate::engine::SingleNodeEngine;
use crate::server::HttpRequestContext;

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

fn epoch_secs() -> u64 {
    #[cfg(not(miri))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }
    #[cfg(miri)]
    {
        1_700_000_000
    }
}

fn hms(epoch_secs: u64) -> String {
    let day = epoch_secs % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60)
}

/// Names the path expression selects, limited to what the listing user may see.
async fn selected_names(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    sec: &SecurityContext,
) -> QuorixResult<Vec<String>> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let engine = Arc::clone(engine);
    let wants_hidden = ctx
        .query
        .extra
        .get("expand_wildcards")
        .is_some_and(|raw| raw.split(',').any(|t| matches!(t.trim(), "hidden" | "all")));
    let mut names = blocking(move || {
        let mut names = engine.resolve_indices(expr.as_deref(), false, true)?;
        if wants_hidden {
            let state = engine.metadata_store().current_state();
            for name in hidden_alias_indices(&state, expr.as_deref().unwrap_or(""), true) {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        Ok(names)
    })
    .await?;
    names.sort();
    Ok(names
        .into_iter()
        .filter(|name| is_index_allowed(sec, name))
        .collect())
}

fn views<'a>(view: &'a ClusterView, names: &[String]) -> Vec<&'a IndexView> {
    view.select(Some(names))
}

/// `_cat/health`.
pub(crate) fn cat_health(
    engine: &SingleNodeEngine,
    cluster_name: &str,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let health = ClusterView::of(engine).health(None);
    let now = epoch_secs();
    let c = &health.counts;
    let row = vec![
        now.to_string(),
        hms(now),
        cluster_name.to_owned(),
        health.status.as_str().to_owned(),
        health.number_of_nodes.to_string(),
        health.number_of_data_nodes.to_string(),
        health.manager_discovered.to_string(),
        c.active.to_string(),
        c.active_primary.to_string(),
        c.relocating.to_string(),
        c.initializing.to_string(),
        c.unassigned.to_string(),
        "0".to_owned(),
        "-".to_owned(),
        percent_text(c.active_percent()),
    ];
    render_table(COLS_CAT_HEALTH, vec![row], opts, sec, None)
}

/// `_cat/nodes`.
pub(crate) fn cat_nodes(
    engine: &SingleNodeEngine,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let view = ClusterView::of(engine);
    let full_id = opts.full_id;
    let unit = opts.bytes;
    let mut rows = node_rows(&view, view.nodes(), full_id, |b| format_bytes(b, unit));
    // Only this node knows its counters; the rows of other nodes keep those cells empty.
    let mut total = crate::stats_model::StatsData {
        max_seq_no: -1,
        local_checkpoint: -1,
        global_checkpoint: -1,
        ..crate::stats_model::StatsData::default()
    };
    for name in engine.list_index_names() {
        if let Ok(data) = engine.stats_data(&name, true) {
            total.add(&data);
        }
    }
    let uptime = engine.node_stats().uptime_ms;
    let local = engine.local_node().name.clone();
    if let Some(name_at) = COLS_CAT_NODES.iter().position(|c| c.name == "name") {
        let cell = |name: &str| COLS_CAT_NODES.iter().position(|c| c.name == name);
        for row in rows.iter_mut().filter(|row| row[name_at] == local) {
            crate::cat_stats::fill_row(COLS_CAT_NODES, row, &total, cell_units(opts));
            for (column, value) in [
                ("pid", std::process::id().to_string()),
                ("type", "tar".to_owned()),
                ("uptime", format_time_ms(uptime, opts.time)),
            ] {
                if let Some(at) = cell(column) {
                    row[at] = value;
                }
            }
        }
    }
    render_table(COLS_CAT_NODES, rows, opts, sec, None)
}

/// `_cat/cluster_manager` and `_cat/master`.
pub(crate) fn cat_cluster_manager(
    engine: &SingleNodeEngine,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let view = ClusterView::of(engine);
    let rows = view
        .manager_node()
        .map(|node| {
            vec![
                node.id.as_str().to_owned(),
                host_of(&node.data_addr).to_owned(),
                host_of(&node.data_addr).to_owned(),
                node.name.clone(),
            ]
        })
        .into_iter()
        .collect();
    render_table(COLS_CAT_CLUSTER_MANAGER, rows, opts, sec, None)
}

/// `_cat/nodeattrs`.
pub(crate) fn cat_nodeattrs(
    engine: &SingleNodeEngine,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let view = ClusterView::of(engine);
    let mut rows = Vec::new();
    for node in view.nodes() {
        let host = host_of(&node.data_addr).to_owned();
        let port = node.data_addr.rsplit(':').next().unwrap_or("").to_owned();
        for (key, value) in &node.attributes {
            rows.push(row_of(
                COLS_CAT_NODEATTRS,
                vec![
                    ("node", node.name.clone()),
                    ("id", node.id.as_str().chars().take(4).collect()),
                    ("pid", std::process::id().to_string()),
                    ("host", host.clone()),
                    ("ip", host.clone()),
                    ("port", port.clone()),
                    ("attr", key.clone()),
                    ("value", value.clone()),
                ],
            ));
        }
    }
    render_table(COLS_CAT_NODEATTRS, rows, opts, sec, None)
}

/// `_cat/plugins`: the plugins of this build, listed for every node.
pub(crate) fn cat_plugins(
    engine: &SingleNodeEngine,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let view = ClusterView::of(engine);
    let plugins = engine.plugin_registry().list_plugins();
    let mut rows = Vec::new();
    for node in view.nodes() {
        for plugin in &plugins {
            rows.push(row_of(
                COLS_CAT_PLUGINS,
                vec![
                    ("id", node.id.as_str().to_owned()),
                    ("name", node.name.clone()),
                    ("component", plugin.component.clone()),
                    ("version", plugin.version.clone()),
                    ("description", plugin.description.clone()),
                ],
            ));
        }
    }
    render_table(COLS_CAT_PLUGINS, rows, opts, sec, None)
}

/// `_cat/pending_tasks`: the cluster state changes are applied at once, nothing waits.
pub(crate) fn cat_pending_tasks(
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    render_table(COLS_CAT_PENDING_TASKS, Vec::new(), opts, sec, None)
}

/// `_cat/thread_pool`: the pools of this node, under the name of the node.
pub(crate) async fn cat_thread_pool(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let filter = ctx.matched.param("thread_pool_patterns").map(str::to_owned);
    let local = engine.local_node();
    let engine = Arc::clone(engine);
    let live = blocking(move || Ok(engine.node_stats().thread_pools)).await?;
    // (name, type, minimum, maximum, queue size) of the pools of an OpenSearch node.
    type PoolRow = (&'static str, &'static str, Option<u32>, Option<u32>, i64);
    const POOLS: &[PoolRow] = &[
        ("analyze", "fixed", Some(1), Some(1), 16),
        ("fetch_shard_started", "scaling", Some(1), Some(16), -1),
        ("fetch_shard_store", "scaling", Some(1), Some(16), -1),
        ("flush", "scaling", Some(1), Some(5), -1),
        ("force_merge", "fixed", Some(1), Some(1), -1),
        ("generic", "scaling", Some(4), Some(128), -1),
        ("get", "fixed", Some(10), Some(10), 1000),
        ("index_searcher", "fixed", Some(16), Some(16), -1),
        ("listener", "fixed", Some(5), Some(5), -1),
        ("management", "scaling", Some(1), Some(5), -1),
        ("refresh", "scaling", Some(1), Some(5), -1),
        ("search", "fixed", Some(16), Some(16), 1000),
        ("search_throttled", "fixed", Some(1), Some(1), 100),
        ("snapshot", "scaling", Some(1), Some(5), -1),
        ("warmer", "scaling", Some(1), Some(5), -1),
        ("write", "fixed", Some(10), Some(10), 10000),
    ];
    let pid = std::process::id().to_string();
    let host = host_of(&local.data_addr).to_owned();
    let port = match local.data_addr.rsplit(':').next() {
        Some(p) if !p.is_empty() => p.to_owned(),
        _ => "-".to_owned(),
    };
    let rows = POOLS
        .iter()
        .filter(|(name, ..)| matches_any_pattern(name, filter.as_deref()))
        .map(|(name, kind, min, max, queue_size)| {
            let seen = live.iter().find(|p| p.name == *name);
            let number = |v: Option<u32>| v.map_or_else(String::new, |v| v.to_string());
            let size = if *kind == "fixed" {
                number(*max)
            } else {
                String::new()
            };
            row_of(
                COLS_CAT_THREAD_POOL,
                vec![
                    ("node_name", local.name.clone()),
                    ("node_id", local.id.as_str().chars().take(4).collect()),
                    (
                        "ephemeral_node_id",
                        local.id.as_str().chars().take(4).collect(),
                    ),
                    ("pid", pid.clone()),
                    ("host", host.clone()),
                    ("ip", host.clone()),
                    ("port", port.clone()),
                    ("name", (*name).to_owned()),
                    ("type", (*kind).to_owned()),
                    ("active", seen.map_or(0, |p| p.active).to_string()),
                    ("pool_size", seen.map_or(0, |p| p.threads).to_string()),
                    ("queue", seen.map_or(0, |p| p.queue).to_string()),
                    ("queue_size", queue_size.to_string()),
                    ("rejected", seen.map_or(0, |p| p.rejected).to_string()),
                    ("largest", seen.map_or(0, |p| p.threads).to_string()),
                    ("completed", seen.map_or(0, |p| p.completed).to_string()),
                    (
                        "total_wait_time",
                        if name.starts_with("search") || *name == "index_searcher" {
                            format_time_ms(0, opts.time)
                        } else {
                            "-1".to_owned()
                        },
                    ),
                    (
                        "core",
                        if *kind == "scaling" {
                            number(*min)
                        } else {
                            String::new()
                        },
                    ),
                    (
                        "max",
                        if *kind == "scaling" {
                            number(*max)
                        } else {
                            String::new()
                        },
                    ),
                    ("size", size),
                    (
                        "keep_alive",
                        if *kind == "scaling" {
                            "5m".to_owned()
                        } else {
                            String::new()
                        },
                    ),
                ],
            )
        })
        .collect();
    render_table(COLS_CAT_THREAD_POOL, rows, opts, sec, None)
}

/// `_cat/allocation`, `_cat/allocation/{node_id}`.
pub(crate) async fn cat_allocation(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let view = ClusterView::of(engine);
    let filter = ctx.matched.param("node_id").map(str::to_owned);
    let nodes: Vec<Arc<ClusterNode>> = match &filter {
        None => view.nodes().to_vec(),
        Some(raw) => view.resolve_nodes(Some(raw)),
    };
    let all: Vec<&IndexView> = view.select(None);
    let visible: Vec<&IndexView> = all
        .into_iter()
        .filter(|index| is_index_allowed(sec, &index.name))
        .collect();
    let sizes = gather_copy_sizes(engine, &view, &visible, &ctx.headers).await;
    let disks = gather_node_disks(engine, &view, &nodes, &ctx.headers).await;
    let unit = opts.bytes;
    let rows = allocation_rows(
        &view,
        &nodes,
        &sizes,
        &disks,
        |bytes| format_bytes(bytes, unit),
        filter.is_none(),
    );
    render_table(COLS_CAT_ALLOCATION, rows, opts, sec, None)
}

/// `_cat/shards`, `_cat/shards/{index}` and the rows of `_list/shards`.
pub(crate) async fn shard_table_rows(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<Vec<Vec<String>>> {
    let names = selected_names(engine, ctx, sec).await?;
    let view = ClusterView::of(engine);
    let indices = views(&view, &names);
    let sizes = gather_copy_sizes(engine, &view, &indices, &ctx.headers).await;
    let unit = opts.bytes;
    let mut rows = shard_rows(&view, &indices, &sizes, |b| format_bytes(b, unit));
    fill_shard_stats(engine, &view, &mut rows, opts).await?;
    Ok(rows)
}

fn cell_units(opts: &TabularOptions) -> CellUnits {
    CellUnits {
        bytes: opts.bytes,
        time: opts.time,
    }
}

fn column_at(columns: &[crate::cat_list::ColumnDef], name: &str) -> Option<usize> {
    columns.iter().position(|c| c.name == name)
}

/// Adds the counters of the local copy to the rows of `_cat/indices`; closed indices keep their
/// cells empty.
async fn fill_index_stats(
    engine: &Arc<SingleNodeEngine>,
    view: &ClusterView,
    rows: &mut [Vec<String>],
    opts: &TabularOptions,
) -> QuorixResult<()> {
    let (Some(name_at), Some(status_at)) = (
        column_at(COLS_CAT_INDICES, "index"),
        column_at(COLS_CAT_INDICES, "status"),
    ) else {
        return Ok(());
    };
    let names: Vec<String> = rows
        .iter()
        .filter(|row| row[status_at] == "open")
        .map(|row| row[name_at].clone())
        .collect();
    let local = engine.local_node().id.clone();
    let primary_here: std::collections::BTreeSet<String> = names
        .iter()
        .filter(|name| {
            view.index(name).is_some_and(|index| {
                index
                    .routing
                    .iter()
                    .any(|r| r.primary && r.node_id.as_ref() == Some(&local))
            })
        })
        .cloned()
        .collect();
    let engine = Arc::clone(engine);
    let data = blocking(move || {
        Ok(names
            .into_iter()
            .filter_map(|name| engine.stats_data(&name, true).ok().map(|d| (name, d)))
            .collect::<BTreeMap<_, _>>())
    })
    .await?;
    let units = cell_units(opts);
    let none = crate::stats_model::StatsData::default();
    for row in rows.iter_mut() {
        let Some(total) = data.get(&row[name_at]) else {
            continue;
        };
        let primary = if primary_here.contains(&row[name_at]) {
            total
        } else {
            &none
        };
        crate::cat_stats::fill_index_row(COLS_CAT_INDICES, row, total, primary, units);
    }
    Ok(())
}

/// Adds the counters of the local copy to the rows of `_cat/shards`. The local engine keeps one
/// physical shard per index, so its numbers go to the first started copy on this node.
async fn fill_shard_stats(
    engine: &Arc<SingleNodeEngine>,
    _view: &ClusterView,
    rows: &mut [Vec<String>],
    opts: &TabularOptions,
) -> QuorixResult<()> {
    let (Some(index_at), Some(node_at), Some(state_at)) = (
        column_at(COLS_CAT_SHARDS, "index"),
        column_at(COLS_CAT_SHARDS, "id"),
        column_at(COLS_CAT_SHARDS, "state"),
    ) else {
        return Ok(());
    };
    let local = engine.local_node().id.to_string();
    let mut names: Vec<String> = rows
        .iter()
        .filter(|row| row[node_at] == local && row[state_at] == "STARTED")
        .map(|row| row[index_at].clone())
        .collect();
    names.dedup();
    let engine = Arc::clone(engine);
    let mut data = blocking(move || {
        Ok(names
            .into_iter()
            .filter_map(|name| engine.stats_data(&name, true).ok().map(|d| (name, d)))
            .collect::<BTreeMap<_, _>>())
    })
    .await?;
    let units = cell_units(opts);
    for row in rows.iter_mut() {
        if row[node_at] == local
            && row[state_at] == "STARTED"
            && let Some(d) = data.remove(&row[index_at])
        {
            crate::cat_stats::fill_row(COLS_CAT_SHARDS, row, &d, units);
        }
    }
    Ok(())
}

/// Indices of the aliases that a wildcard of `expr` reaches only through hidden aliases: those
/// matched by a dot-prefixed pattern, and with `hidden` those matched by any pattern.
fn hidden_alias_indices(
    state: &quorix_common::ClusterState,
    expr: &str,
    hidden: bool,
) -> std::collections::BTreeSet<String> {
    expr.split(',')
        .map(str::trim)
        .filter(|part| (hidden || part.starts_with('.')) && part.contains('*'))
        .flat_map(|part| {
            state
                .aliases
                .keys()
                .filter(move |alias| quorix_common::wildcard_match(part, alias))
                .filter_map(|alias| state.alias(alias))
                .flat_map(|bindings| bindings.keys().cloned())
                .collect::<Vec<_>>()
        })
        .filter(|name| state.indices_by_name.contains_key(name))
        .collect()
}

/// Applies `expand_wildcards` to the names a wildcard expression matched: closed and hidden
/// indices are listed only when asked for. Names written out in full are always kept.
fn expand_filter(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
    names: Vec<String>,
) -> Vec<String> {
    let expr = ctx.matched.param("index").unwrap_or("");
    let given = ctx.query.extra.get("expand_wildcards").map(String::as_str);
    let tokens: Vec<&str> = given
        .map(|raw| raw.split(',').map(str::trim).collect())
        .unwrap_or_else(|| vec!["open", "closed"]);
    let has = |t: &str| tokens.contains(&t) || tokens.contains(&"all");
    let system = ctx.query.extra.get("system").map(String::as_str) == Some("true");
    let (open, closed, hidden) = (
        has("open"),
        has("closed"),
        has("hidden") || (system && given.is_none()),
    );
    let state = engine.metadata_store().current_state();
    let literal: Vec<&str> = expr
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty() && !part.contains('*') && *part != "_all")
        .collect();
    // An alias written out in full brings all its indices, hidden or closed ones too.
    let by_name: std::collections::BTreeSet<String> = literal
        .iter()
        .filter_map(|part| engine.resolve_indices(Some(part), true, true).ok())
        .flatten()
        .collect();
    let dot_pattern = expr
        .split(',')
        .any(|part| part.trim().starts_with('.') && part.contains('*'));
    let by_hidden_alias = hidden_alias_indices(&state, expr, hidden);
    names
        .into_iter()
        .filter(|name| {
            if literal.contains(&name.as_str())
                || by_name.contains(name)
                || by_hidden_alias.contains(name)
            {
                return true;
            }
            let Some(meta) = state.index_by_name(name) else {
                return true;
            };
            let is_closed = crate::indices_ops::is_index_closed(meta);
            if is_closed && !closed || !is_closed && !open {
                return false;
            }
            let is_hidden = meta
                .settings
                .extra
                .get("index.hidden")
                .is_some_and(|v| v == "true");
            !is_hidden || hidden || (dot_pattern && name.starts_with('.'))
        })
        .collect()
}

/// `_cat/indices`, `_cat/indices/{index}` and the rows of `_list/indices`.
pub(crate) async fn index_table_rows(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<Vec<Vec<String>>> {
    let health_filter = match ctx.query.extra.get("health").map(String::as_str) {
        None => None,
        Some(h @ ("green" | "yellow" | "red")) => Some(h.to_owned()),
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("unknown cluster health status [{other}]"),
            });
        }
    };
    let names = expand_filter(engine, ctx, selected_names(engine, ctx, sec).await?);
    let view = ClusterView::of(engine);
    let indices = views(&view, &names);
    let sizes = gather_copy_sizes(engine, &view, &indices, &ctx.headers).await;
    let state = engine.metadata_store().current_state();
    let closed: std::collections::BTreeSet<String> = names
        .iter()
        .filter(|n| {
            state
                .index_by_name(n)
                .is_some_and(|m| crate::indices_ops::is_index_closed(m))
        })
        .cloned()
        .collect();
    let health: BTreeMap<String, Status> = view
        .health(Some(&names))
        .indices
        .into_iter()
        .map(|index| (index.name, index.status))
        .collect();
    let unit = opts.bytes;
    let mut rows = index_rows(&indices, &sizes, &health, &closed, |b| {
        format_bytes(b, unit)
    });
    if let Some(wanted) = health_filter {
        rows.retain(|row| row.first().is_some_and(|h| *h == wanted));
    }
    fill_index_stats(engine, &view, &mut rows, opts).await?;
    if let (Some(index_at), Some(date_at), Some(text_at)) = (
        column_at(COLS_CAT_INDICES, "index"),
        column_at(COLS_CAT_INDICES, "creation.date"),
        column_at(COLS_CAT_INDICES, "creation.date.string"),
    ) {
        for row in &mut rows {
            let created = state
                .index_by_name(&row[index_at])
                .and_then(|m| m.settings.extra.get("index.creation_date"))
                .and_then(|v| v.parse::<u64>().ok());
            if let Some(ms) = created {
                row[date_at] = ms.to_string();
                row[text_at] = crate::cluster_alloc_handler::iso_utc(ms);
            }
        }
    }
    let system_param = ctx
        .query
        .extra
        .get("system")
        .map(|v| v.is_empty() || v == "true");
    if let (Some(index_at), Some(system_at), Some(desc_at)) = (
        column_at(COLS_CAT_INDICES, "index"),
        column_at(COLS_CAT_INDICES, "system"),
        column_at(COLS_CAT_INDICES, "system.description"),
    ) {
        for row in &mut rows {
            let description = crate::cat_stats::system_description(&row[index_at]);
            row[system_at] = description.is_some().to_string();
            row[desc_at] = description.unwrap_or_default().to_owned();
        }
        if let Some(wanted) = system_param {
            rows.retain(|row| (row[system_at] == "true") == wanted);
        }
    }
    Ok(rows)
}

/// `_cat/indices` asked by another node: only the copies this node holds, in the columns
/// `index`, `docs.count`, `docs.deleted`, `store.size`.
pub(crate) async fn local_index_sizes(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let names: Vec<String> = ctx
        .matched
        .param("index")
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let engine = Arc::clone(engine);
    let found = blocking(move || Ok(local_sizes(&engine, &names))).await?;
    let unit = opts.bytes;
    let rows = found
        .into_iter()
        .map(|(name, size)| local_index_size_row(name, size, unit))
        .collect();
    render_table(COLS_CAT_INDICES, rows, opts, sec, Some("index"))
}

fn local_index_size_row(
    name: String,
    size: crate::cluster_report::CopySize,
    unit: Option<crate::cat_list::ByteUnit>,
) -> Vec<String> {
    row_of(
        COLS_CAT_INDICES,
        vec![
            ("health", "green".to_owned()),
            ("status", "open".to_owned()),
            ("index", name),
            ("docs.count", size.docs.to_string()),
            ("docs.deleted", size.deleted.to_string()),
            ("store.size", format_bytes(size.store, unit)),
            ("pri.store.size", format_bytes(size.store, unit)),
        ],
    )
}

/// Whether the request came from another node and wants local values only.
pub(crate) fn is_local_only(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> bool {
    engine.cluster().is_node_call(
        ctx.headers
            .get(crate::cluster_service::NODE_CALL_HEADER)
            .and_then(|v| v.to_str().ok()),
    )
}

/// `_cat/recovery`.
pub(crate) async fn cat_recovery(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let names = selected_names(engine, ctx, sec).await?;
    let active_only = ctx
        .query
        .extra
        .get("active_only")
        .is_some_and(|v| v.is_empty() || v == "true");
    let view = ClusterView::of(engine);
    let indices = views(&view, &names);
    let sizes: CopySizes = gather_copy_sizes(engine, &view, &indices, &ctx.headers).await;
    let unit = opts.bytes;
    let time = format_time_ms(0, opts.time);
    let state = engine.metadata_store().current_state();
    let closed: std::collections::BTreeSet<String> = names
        .iter()
        .filter(|n| {
            state
                .index_by_name(n)
                .is_some_and(|m| crate::indices_ops::is_index_closed(m))
        })
        .cloned()
        .collect();
    let rows = recovery_rows(
        &view,
        &indices,
        &sizes,
        active_only,
        &closed,
        |b| format_bytes(b, unit),
        &time,
    );
    render_table(COLS_CAT_RECOVERY, rows, opts, sec, Some("index"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_index_size_row_places_store_size_in_named_columns() {
        let row = local_index_size_row(
            "logs".to_owned(),
            crate::cluster_report::CopySize {
                docs: 7,
                deleted: 2,
                store: 40960,
            },
            Some(crate::cat_list::ByteUnit::Bytes),
        );
        let at = |name: &str| {
            COLS_CAT_INDICES
                .iter()
                .position(|c| c.name == name)
                .map(|i| row[i].as_str())
                .expect("column")
        };
        assert_eq!(at("index"), "logs");
        assert_eq!(at("docs.count"), "7");
        assert_eq!(at("docs.deleted"), "2");
        assert_eq!(at("creation.date"), "");
        assert_eq!(at("creation.date.string"), "");
        assert_eq!(at("store.size"), "40960");
        assert_eq!(at("pri.store.size"), "40960");
    }
}
