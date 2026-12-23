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
    COLS_CAT_RECOVERY, COLS_CAT_THREAD_POOL, RenderedTable, TabularOptions, format_bytes,
    format_time_ms, is_index_allowed, matches_any_pattern, render_table, row_of,
};
use crate::cluster_health::Status;
use crate::cluster_report::{
    CopySizes, allocation_rows, gather_copy_sizes, index_rows, local_sizes, node_rows,
    percent_text, recovery_rows, shard_rows,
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
    let names = blocking(move || engine.resolve_indices(expr.as_deref(), false, true)).await?;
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
    let rows = node_rows(&view, view.nodes(), full_id, |b| format_bytes(b, unit));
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
    let unit = opts.bytes;
    let rows = allocation_rows(
        &view,
        &nodes,
        &sizes,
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
    Ok(shard_rows(&view, &indices, &sizes, |b| {
        format_bytes(b, unit)
    }))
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
    let (open, closed, hidden) = (has("open"), has("closed"), has("hidden"));
    let state = engine.metadata_store().current_state();
    let literal: Vec<&str> = expr
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty() && !part.contains('*') && *part != "_all")
        .collect();
    let dot_pattern = expr
        .split(',')
        .any(|part| part.trim().starts_with('.') && part.contains('*'));
    names
        .into_iter()
        .filter(|name| {
            if literal.contains(&name.as_str()) {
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
                reason: format!(
                    "No enum constant org.opensearch.cluster.health.ClusterHealthStatus.{}",
                    other.to_uppercase()
                ),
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
        .map(|(name, size)| {
            vec![
                "green".to_owned(),
                "open".to_owned(),
                name,
                String::new(),
                String::new(),
                String::new(),
                size.docs.to_string(),
                size.deleted.to_string(),
                format_bytes(size.store, unit),
                format_bytes(size.store, unit),
            ]
        })
        .collect();
    render_table(COLS_CAT_INDICES, rows, opts, sec, Some("index"))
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
