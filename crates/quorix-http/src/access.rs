//! Permission checks of a request: which actions it needs and on which indices.
//!
//! [`authorize`] runs before any handler. It maps the operation of the route to the action names of
//! OpenSearch and compares them with the roles of the user. An operation without an entry needs a
//! permission that only wide roles have. Requests that name their indices in the body (`_bulk`,
//! `_mget`, `_msearch`, ...) are checked again item by item where they run.

use std::borrow::Cow;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use serde_json::Value;

use crate::engine::SingleNodeEngine;
use crate::server::HttpRequestContext;

/// Action of a search, needed for every index a search reads.
pub(crate) const SEARCH: &str = "indices:data/read/search";
const BULK_SHARD: &str = "indices:data/write/bulk[s]";
const INDEX: &str = "indices:data/write/index";
const DELETE: &str = "indices:data/write/delete";
const UPDATE: &str = "indices:data/write/update";
const CREATE_INDEX: &str = "indices:admin/create";
const DELETE_INDEX: &str = "indices:admin/delete";
const ALIASES: &str = "indices:admin/aliases";

/// Permissions an operation needs before its handler runs.
#[derive(Debug, PartialEq, Eq)]
enum Need {
    /// Any authenticated user may call it, or the operation checks its indices itself.
    Authenticated,
    /// A permission at cluster level.
    Cluster(Cow<'static, str>),
    /// Permissions on the indices named in the path (all indices without a name).
    Indices(&'static [&'static str]),
    /// Both.
    ClusterAndIndices(&'static str, &'static [&'static str]),
}

fn need(group: &str) -> Need {
    use Need::{Authenticated, ClusterAndIndices, Indices};
    let cluster = |action: &'static str| Need::Cluster(Cow::Borrowed(action));
    match group {
        // Documents and searches
        "index" | "create" => Indices(&[INDEX, BULK_SHARD]),
        "delete" => Indices(&[DELETE, BULK_SHARD]),
        "update" => Indices(&[UPDATE, BULK_SHARD]),
        "get" | "exists" | "get_source" | "exists_source" => Indices(&["indices:data/read/get"]),
        "bulk" | "bulk_stream" => cluster("indices:data/write/bulk"),
        "mget" => cluster("indices:data/read/mget"),
        "mtermvectors" => cluster("indices:data/read/mtv"),
        "msearch" => cluster("indices:data/read/msearch"),
        "msearch_template" => cluster("indices:data/read/msearch/template"),
        "render_search_template" => cluster("indices:data/read/search/template/render"),
        "search" | "count" | "cat.count" => Indices(&[SEARCH]),
        "search_template" => Indices(&["indices:data/read/search/template", SEARCH]),
        "rank_eval" => Indices(&["indices:data/read/rank_eval", SEARCH]),
        "search_shards" => Indices(&["indices:admin/shards/search_shards", SEARCH]),
        "explain" => Indices(&["indices:data/read/explain"]),
        "termvectors" => Indices(&["indices:data/read/tv"]),
        "field_caps" => Indices(&["indices:data/read/field_caps"]),
        "scroll" => cluster("indices:data/read/scroll"),
        "clear_scroll" => cluster("indices:data/read/scroll/clear"),
        "create_pit" => Indices(&["indices:data/read/point_in_time/create"]),
        // The permission for every point in time is checked with the body.
        "delete_pit" | "delete_all_pits" | "get_all_pits" => Authenticated,
        "cat.pit_segments" | "cat.all_pit_segments" => {
            Indices(&["indices:monitor/point_in_time/segments"])
        }
        "reindex" => cluster("indices:data/write/reindex"),
        "reindex_rethrottle" | "delete_by_query_rethrottle" | "update_by_query_rethrottle" => {
            cluster("cluster:admin/reindex/rethrottle")
        }
        "delete_by_query" => Indices(&[
            "indices:data/write/delete/byquery",
            SEARCH,
            DELETE,
            BULK_SHARD,
        ]),
        "update_by_query" => Indices(&[
            "indices:data/write/update/byquery",
            SEARCH,
            INDEX,
            BULK_SHARD,
        ]),
        "put_script" => cluster("cluster:admin/script/put"),
        "get_script" => cluster("cluster:admin/script/get"),
        "delete_script" => cluster("cluster:admin/script/delete"),
        "get_script_context" => cluster("cluster:admin/script_context/get"),
        "get_script_languages" => cluster("cluster:admin/script_language/get"),
        "scripts_painless_context" => cluster("cluster:admin/scripts/painless/context"),
        "scripts_painless_execute" => cluster("cluster:admin/scripts/painless/execute"),
        "asynchronous_search.search" => ClusterAndIndices(
            "cluster:admin/opendistro/asynchronous_search/submit",
            &[SEARCH],
        ),

        // Indices
        "indices.create" => Indices(&[CREATE_INDEX]),
        "indices.delete" => Indices(&[DELETE_INDEX]),
        "indices.get" | "indices.exists" => Indices(&["indices:admin/get"]),
        "indices.open" => Indices(&["indices:admin/open"]),
        "indices.close" => Indices(&["indices:admin/close"]),
        "indices.add_block" => Indices(&["indices:admin/block/add"]),
        "indices.get_mapping" => Indices(&["indices:admin/mappings/get"]),
        "indices.get_field_mapping" => Indices(&["indices:admin/mappings/fields/get"]),
        "indices.put_mapping" => Indices(&["indices:admin/mapping/put"]),
        "indices.get_settings" => Indices(&["indices:monitor/settings/get"]),
        "indices.put_settings" => Indices(&["indices:admin/settings/update"]),
        "indices.get_alias" | "indices.exists_alias" | "cat.aliases" => {
            Indices(&["indices:admin/aliases/get"])
        }
        "indices.delete_alias" => Indices(&[ALIASES]),
        // The body can name the indices.
        "indices.put_alias" | "indices.update_aliases" => Authenticated,
        "indices.refresh" => Indices(&["indices:admin/refresh"]),
        "indices.flush" => Indices(&["indices:admin/flush"]),
        "indices.forcemerge" => Indices(&["indices:admin/forcemerge"]),
        "indices.clear_cache" => Indices(&["indices:admin/cache/clear"]),
        "indices.upgrade" => Indices(&["indices:admin/upgrade"]),
        "indices.get_upgrade" => Indices(&["indices:monitor/upgrade"]),
        "indices.stats" => Indices(&["indices:monitor/stats"]),
        "indices.segments" | "cat.segments" => Indices(&["indices:monitor/segments"]),
        "indices.recovery" | "cat.recovery" => Indices(&["indices:monitor/recovery"]),
        "indices.shard_stores" => Indices(&["indices:monitor/shard_stores"]),
        "cat.segment_replication" => Indices(&["indices:monitor/segment_replication"]),
        "indices.validate_query" => Indices(&["indices:admin/validate/query"]),
        "indices.analyze" => Indices(&["indices:admin/analyze"]),
        "indices.resolve_index" => Indices(&["indices:admin/resolve/index"]),
        "indices.shrink" | "indices.split" | "indices.clone" | "indices.convert_shards" => {
            Indices(&["indices:admin/resize"])
        }
        "indices.rollover" => Indices(&["indices:admin/rollover"]),
        "indices.create_data_stream" => Indices(&["indices:admin/data_stream/create"]),
        "indices.delete_data_stream" => Indices(&["indices:admin/data_stream/delete"]),
        "indices.get_data_stream" => Indices(&["indices:admin/data_stream/get"]),
        "indices.data_streams_stats" => Indices(&["indices:monitor/data_stream/stats"]),
        "indices.get_template" | "indices.exists_template" | "cat.templates" => {
            cluster("indices:admin/template/get")
        }
        "indices.put_template" => cluster("indices:admin/template/put"),
        "indices.delete_template" => cluster("indices:admin/template/delete"),
        "indices.get_index_template" | "indices.exists_index_template" => {
            cluster("indices:admin/index_template/get")
        }
        "indices.put_index_template" => cluster("indices:admin/index_template/put"),
        "indices.delete_index_template" => cluster("indices:admin/index_template/delete"),
        "indices.simulate_template" => cluster("indices:admin/index_template/simulate"),
        "indices.simulate_index_template" => cluster("indices:admin/index_template/simulate_index"),
        "ingestion.pause" => Indices(&["indices:admin/ingestion/pause"]),
        "ingestion.resume" => Indices(&["indices:admin/ingestion/resume"]),
        "ingestion.get_state" => Indices(&["indices:monitor/ingestion/state"]),

        // Cluster, nodes and tasks
        "info" | "ping" => cluster("cluster:monitor/main"),
        "cat.help" | "list.help" => Authenticated,
        "cluster.health" | "cat.health" => cluster("cluster:monitor/health"),
        "cluster.state" | "cluster.get_settings" | "cat.master" | "cat.cluster_manager" => {
            cluster("cluster:monitor/state")
        }
        "cat.indices" | "cat.shards" | "list.indices" | "list.shards" => {
            ClusterAndIndices("cluster:monitor/state", &["indices:monitor/stats"])
        }
        "cluster.stats" => cluster("cluster:monitor/stats"),
        "cluster.pending_tasks" | "cat.pending_tasks" => cluster("cluster:monitor/task"),
        "cluster.allocation_explain" => cluster("cluster:monitor/allocation/explain"),
        "cluster.remote_info" => cluster("cluster:monitor/remote/info"),
        "cluster.put_settings" => cluster("cluster:admin/settings/update"),
        "cluster.reroute" => cluster("cluster:admin/reroute"),
        "cluster.get_component_template" | "cluster.exists_component_template" => {
            cluster("cluster:admin/component_template/get")
        }
        "cluster.put_component_template" => cluster("cluster:admin/component_template/put"),
        "cluster.delete_component_template" => cluster("cluster:admin/component_template/delete"),
        "nodes.info" | "cat.nodeattrs" | "cat.plugins" => cluster("cluster:monitor/nodes/info"),
        "nodes.stats" | "cat.nodes" | "cat.allocation" | "cat.fielddata" | "cat.thread_pool" => {
            cluster("cluster:monitor/nodes/stats")
        }
        "nodes.hot_threads" => cluster("cluster:monitor/nodes/hot_threads"),
        "nodes.usage" => cluster("cluster:monitor/nodes/usage"),
        "nodes.reload_secure_settings" => cluster("cluster:admin/nodes/reload_secure_settings"),
        "tasks.list" | "cat.tasks" => cluster("cluster:monitor/tasks/lists"),
        "tasks.get" => cluster("cluster:monitor/task/get"),
        "tasks.cancel" => cluster("cluster:admin/tasks/cancel"),
        "wlm.stats" | "wlm.list_stats" => cluster("cluster:monitor/wlm/stats"),
        "cluster.describe_settings" => cluster("cluster:monitor/state"),
        "observability.get_localstats" => cluster("cluster:monitor/observability/stats"),

        // Pipelines and snapshots
        "ingest.get_pipeline" => cluster("cluster:admin/ingest/pipeline/get"),
        "ingest.put_pipeline" => cluster("cluster:admin/ingest/pipeline/put"),
        "ingest.delete_pipeline" => cluster("cluster:admin/ingest/pipeline/delete"),
        "ingest.simulate" => cluster("cluster:admin/ingest/pipeline/simulate"),
        "ingest.processor_grok" => cluster("cluster:admin/ingest/processor/grok/get"),
        "search_pipeline.get" => cluster("cluster:admin/search/pipeline/get"),
        "search_pipeline.put" => cluster("cluster:admin/search/pipeline/put"),
        "search_pipeline.delete" => cluster("cluster:admin/search/pipeline/delete"),
        "snapshot.get_repository" | "cat.repositories" => cluster("cluster:admin/repository/get"),
        "snapshot.create_repository" => cluster("cluster:admin/repository/put"),
        "snapshot.delete_repository" => cluster("cluster:admin/repository/delete"),
        "snapshot.verify_repository" => cluster("cluster:admin/repository/verify"),
        "snapshot.cleanup_repository" => cluster("cluster:admin/repository/_cleanup"),
        "snapshot.get" | "cat.snapshots" => cluster("cluster:admin/snapshot/get"),
        "snapshot.create" => cluster("cluster:admin/snapshot/create"),
        "snapshot.delete" => cluster("cluster:admin/snapshot/delete"),
        "snapshot.clone" => cluster("cluster:admin/snapshot/clone"),
        "snapshot.status" => cluster("cluster:admin/snapshot/status"),
        "snapshot.restore" => cluster("cluster:admin/snapshot/restore"),
        "remote_store.restore" => cluster("cluster:admin/remotestore/restore"),

        // Plugins that name their permissions differently from their operations
        "sql.query" | "sql.explain" | "sql.close" => Authenticated,
        "ppl.query" | "ppl.explain" => cluster("cluster:admin/opensearch/ppl"),
        "knn.stats" => cluster("cluster:admin/knn_stats_action"),
        "knn.warmup" => ClusterAndIndices("cluster:admin/knn_warmup_action", &[SEARCH]),
        "knn.clear_cache" => cluster("cluster:admin/clear_cache_action"),
        "knn.train_model" => cluster("cluster:admin/knn_training_model_action"),
        "knn.get_model" => cluster("cluster:admin/knn_get_model_action"),
        "knn.search_models" => cluster("cluster:admin/knn_search_model_action"),
        "knn.delete_model" => cluster("cluster:admin/knn_delete_model_action"),
        "neural.stats" => cluster("cluster:admin/neural_stats_action"),
        "geospatial.geojson_upload_post" | "geospatial.geojson_upload_put" => {
            cluster("cluster:admin/upload_geojson_action")
        }
        _ if group.starts_with("ml.") => Need::Cluster(Cow::Borrowed(ml_action(group))),
        _ => Need::Cluster(Cow::Owned(plugin_action(group))),
    }
}

/// Maps `ml.*` operation groups to OpenSearch 3.10.1 `cluster:admin/opensearch/ml/*` permissions.
fn ml_action(group: &str) -> &'static str {
    match group {
        "ml.create_connector" => "cluster:admin/opensearch/ml/connectors/create",
        "ml.get_connector" => "cluster:admin/opensearch/ml/connectors/get",
        "ml.search_connectors" => "cluster:admin/opensearch/ml/connectors/search",
        "ml.update_connector" => "cluster:admin/opensearch/ml/connectors/update",
        "ml.delete_connector" => "cluster:admin/opensearch/ml/connectors/delete",
        "ml.register_model_group" => "cluster:admin/opensearch/ml/model_groups/register",
        "ml.get_model_group" => "cluster:admin/opensearch/ml/model_groups/get",
        "ml.search_model_group" => "cluster:admin/opensearch/ml/model_groups/search",
        "ml.update_model_group" => "cluster:admin/opensearch/ml/model_groups/update",
        "ml.delete_model_group" => "cluster:admin/opensearch/ml/model_groups/delete",
        "ml.register_model" | "ml.register_model_meta" | "ml.create_model_meta" => {
            "cluster:admin/opensearch/ml/models/register"
        }
        "ml.upload_model" | "ml.chunk_model" | "ml.upload_chunk" => {
            "cluster:admin/opensearch/ml/models/upload"
        }
        "ml.get_model" => "cluster:admin/opensearch/ml/models/get",
        "ml.search_models" => "cluster:admin/opensearch/ml/models/search",
        "ml.update_model" => "cluster:admin/opensearch/ml/models/update",
        "ml.delete_model" => "cluster:admin/opensearch/ml/models/delete",
        "ml.deploy_model" | "ml.load_model" => "cluster:admin/opensearch/ml/models/deploy",
        "ml.undeploy_model" | "ml.unload_model" => "cluster:admin/opensearch/ml/models/undeploy",
        "ml.predict" | "ml.predict_model" | "ml.predict_model_stream" => {
            "cluster:admin/opensearch/ml/predict"
        }
        "ml.execute_algorithm" => "cluster:admin/opensearch/ml/execute",
        "ml.train" => "cluster:admin/opensearch/ml/train",
        "ml.train_predict" => "cluster:admin/opensearch/ml/train_predict",
        "ml.create_controller" => "cluster:admin/opensearch/ml/controllers/create",
        "ml.get_controller" => "cluster:admin/opensearch/ml/controllers/get",
        "ml.update_controller" => "cluster:admin/opensearch/ml/controllers/update",
        "ml.delete_controller" => "cluster:admin/opensearch/ml/controllers/delete",
        "ml.get_task" => "cluster:admin/opensearch/ml/tasks/get",
        "ml.search_tasks" => "cluster:admin/opensearch/ml/tasks/search",
        "ml.delete_task" => "cluster:admin/opensearch/ml/tasks/delete",
        "ml.get_all_tools" | "ml.get_tool" => "cluster:admin/opensearch/ml/tools/get",
        "ml.execute_tool" => "cluster:admin/opensearch/ml/tools/execute",
        "ml.register_agents" => "cluster:admin/opensearch/ml/agents/register",
        "ml.get_agent" => "cluster:admin/opensearch/ml/agents/get",
        "ml.search_agents" => "cluster:admin/opensearch/ml/agents/search",
        "ml.delete_agent" => "cluster:admin/opensearch/ml/agents/delete",
        "ml.execute_agent" | "ml.execute_agent_stream" => {
            "cluster:admin/opensearch/ml/agents/execute"
        }
        "ml.get_profile" | "ml.get_profile_models" | "ml.get_profile_tasks" => {
            "cluster:admin/opensearch/ml/profile"
        }
        "ml.get_stats" => "cluster:admin/opensearch/ml/stats",
        "ml.create_memory" | "ml.create_message" => "cluster:admin/opensearch/ml/memory/create",
        "ml.get_all_memories"
        | "ml.get_memory"
        | "ml.search_memory"
        | "ml.get_all_messages"
        | "ml.get_message"
        | "ml.search_message"
        | "ml.get_message_traces" => "cluster:admin/opensearch/ml/memory/get",
        "ml.update_memory" | "ml.update_message" => "cluster:admin/opensearch/ml/memory/update",
        "ml.delete_memory" => "cluster:admin/opensearch/ml/memory/delete",
        "ml.create_memory_container"
        | "ml.create_memory_container_session"
        | "ml.add_agentic_memory" => "cluster:admin/opensearch/ml/memory_containers/create",
        "ml.get_memory_container"
        | "ml.search_memory_container"
        | "ml.get_agentic_memory"
        | "ml.search_agentic_memory" => "cluster:admin/opensearch/ml/memory_containers/get",
        "ml.update_memory_container" | "ml.update_agentic_memory" => {
            "cluster:admin/opensearch/ml/memory_containers/update"
        }
        "ml.delete_memory_container"
        | "ml.delete_agentic_memory"
        | "ml.delete_agentic_memory_query" => {
            "cluster:admin/opensearch/ml/memory_containers/delete"
        }
        _ => "cluster:admin/opensearch/ml/execute",
    }
}

/// Action name of an operation without an entry of its own: `<prefix of the plugin>/<operation>`.
fn plugin_action(group: &str) -> String {
    let (namespace, operation) = group.split_once('.').unwrap_or(("quorix", group));
    let prefix = match namespace {
        "ism" => "cluster:admin/opendistro/ism",
        "rollups" => "cluster:admin/opendistro/rollup",
        "transforms" => "cluster:admin/opendistro/transform",
        "asynchronous_search" => "cluster:admin/opendistro/asynchronous_search",
        "sm" => "cluster:admin/opensearch/snapshot_management/policy",
        "query" => "cluster:admin/opensearch/ql/datasources",
        "wlm" => "cluster:admin/opensearch/wlm",
        "security_analytics" => "cluster:admin/opensearch/securityanalytics",
        "ltr" => "cluster:admin/ltr",
        "replication" => "cluster:admin/plugins/replication",
        "cluster" | "indices" | "nodes" | "dangling_indices" => {
            return format!("cluster:admin/{namespace}/{operation}");
        }
        other => return format!("cluster:admin/opensearch/{other}/{operation}"),
    };
    format!("{prefix}/{operation}")
}

/// Action name for a path that a plugin router serves: `cluster:admin/opendistro/alerting/monitor/get`.
fn dispatch_action(path: &str, method: &hyper::Method) -> String {
    let mut parts = path
        .split('/')
        .filter(|part| !part.is_empty() && *part != "_plugins" && *part != "_opendistro");
    let plugin = parts.next().unwrap_or("quorix").trim_start_matches('_');
    let rest: Vec<&str> = parts.collect();
    let prefix = match plugin {
        "alerting" => "cluster:admin/opendistro/alerting".to_owned(),
        "anomaly_detection" => "cluster:admin/opendistro/ad".to_owned(),
        "ism" => "cluster:admin/opendistro/ism".to_owned(),
        "rollup" => "cluster:admin/opendistro/rollup".to_owned(),
        "transform" => "cluster:admin/opendistro/transform".to_owned(),
        other => format!("cluster:admin/opensearch/{other}"),
    };
    let resource = rest.first().map_or("", |part| part.trim_end_matches('s'));
    let verb = match rest.iter().skip(1).rev().find(|part| part.starts_with('_')) {
        Some(verb) => verb.trim_start_matches('_'),
        None if *method == hyper::Method::GET || *method == hyper::Method::HEAD => "get",
        None if *method == hyper::Method::DELETE => "delete",
        None => "write",
    };
    format!("{prefix}/{resource}/{verb}")
}

/// Read actions that may silently skip indices the user has no permission for when
/// `do_not_fail_on_forbidden` is on.
fn may_skip_forbidden(action: &str) -> bool {
    action.starts_with("indices:data/read/")
        || matches!(
            action,
            "indices:admin/mappings/fields/get"
                | "indices:admin/shards/search_shards"
                | "indices:admin/resolve/index"
                | "indices:monitor/settings/get"
                | "indices:monitor/stats"
                | "indices:admin/aliases/get"
        )
}

/// Checks the permissions of the request and fails with `403` when one is missing.
pub(crate) fn authorize(
    engine: &SingleNodeEngine,
    ctx: &mut HttpRequestContext,
) -> QuorixResult<()> {
    if ctx.security_context.access.is_none() {
        return Ok(());
    }
    let group = ctx.matched.route.operation_group;
    if group.starts_with("security.") {
        return crate::security_gate::authorize_security_api(group, &ctx.security_context);
    }
    if group == "plugins.dispatch" {
        ctx.security_context
            .check_cluster(&dispatch_action(ctx.uri.path(), &ctx.method))?;
        return authorize_job(engine, ctx);
    }
    match need(group) {
        Need::Authenticated => {}
        Need::Cluster(action) => ctx.security_context.check_cluster(&action)?,
        Need::Indices(actions) => authorize_path(engine, ctx, actions)?,
        Need::ClusterAndIndices(action, actions) => {
            ctx.security_context.check_cluster(action)?;
            authorize_path(engine, ctx, actions)?;
        }
    }
    authorize_body(engine, ctx, group)
}

/// Name of the path parameter that holds the indices of the operation.
fn index_parameter(ctx: &HttpRequestContext) -> Option<&'static str> {
    let group = ctx.matched.route.operation_group;
    let names: &[&str] = match group {
        // `name` is an alias or a setting here; `index` limits it to some indices.
        "indices.get_alias"
        | "indices.exists_alias"
        | "indices.delete_alias"
        | "cat.aliases"
        | "indices.get_settings" => &["index"],
        "indices.rollover" => &["alias"],
        _ => &["index", "target", "name"],
    };
    ctx.matched
        .params
        .iter()
        .find(|param| names.contains(&param.name))
        .map(|param| param.name)
}

fn authorize_path(
    engine: &SingleNodeEngine,
    ctx: &mut HttpRequestContext,
    actions: &[&str],
) -> QuorixResult<()> {
    let group = ctx.matched.route.operation_group;
    let parameter = index_parameter(ctx);
    let expression = parameter
        .and_then(|name| ctx.matched.param(name))
        .or_else(|| {
            // An asynchronous search names its indices in the query string.
            (group == "asynchronous_search.search")
                .then(|| ctx.query.extra.get("index").map(String::as_str))
                .flatten()
        });
    // A search in a point in time names no indices; they are checked when it is opened.
    if group == "search" && expression.is_none() && names_pit(ctx) {
        return Ok(());
    }
    let targets = engine.access_targets(expression)?;
    let sec = &ctx.security_context;
    let missing = |names: &[String]| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        actions
            .iter()
            .copied()
            .find(|action| !sec.allows_index(action, &names))
    };
    let Some(action) = targets.iter().find_map(|names| missing(names)) else {
        return Ok(());
    };
    let allowed: Vec<&str> = targets
        .iter()
        .filter(|names| missing(names).is_none())
        .filter_map(|names| names.first().map(String::as_str))
        .collect();
    let denied = sec.missing_permission(action);
    if allowed.is_empty()
        || !engine.skips_forbidden_indices()
        || !actions.iter().all(|action| may_skip_forbidden(action))
        || engine.has_alias_filter(expression)?
    {
        return Err(denied);
    }
    let allowed = allowed.join(",");
    match parameter {
        Some(name) => {
            for param in &mut ctx.matched.params {
                if param.name == name {
                    param.value.clone_from(&allowed);
                }
            }
        }
        // Only operations that read the index parameter on every path.
        None if matches!(
            group,
            "search"
                | "count"
                | "field_caps"
                | "search_shards"
                | "search_template"
                | "rank_eval"
                | "cat.count"
                | "cat.aliases"
                | "cat.indices"
                | "cat.shards"
                | "list.indices"
                | "list.shards"
                | "indices.get_alias"
                | "indices.exists_alias"
                | "indices.get_field_mapping"
                | "indices.get_settings"
                | "indices.stats"
        ) =>
        {
            ctx.matched.params.push(crate::server::OwnedPathParam {
                name: "index",
                value: allowed,
            });
        }
        // The indices of an asynchronous search come from the query string.
        None if group == "asynchronous_search.search" => {
            ctx.query.extra.insert("index".to_owned(), allowed);
        }
        None => return Err(denied),
    }
    Ok(())
}

fn names_pit(ctx: &HttpRequestContext) -> bool {
    serde_json::from_slice::<Value>(&ctx.effective_body)
        .is_ok_and(|body| body.get("pit").is_some_and(Value::is_object))
}

/// Strings below `value`: a string, or the strings of an array.
fn strings(value: Option<&Value>) -> Vec<&str> {
    match value {
        Some(Value::String(text)) => text.split(',').map(str::trim).collect(),
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// The body of the request. A body that cannot be read names unknown indices and is rejected.
fn json_body(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    if ctx.effective_body.trim_ascii().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(&ctx.effective_body).map_err(|err| QuorixError::Parsing {
        reason: format!("Failed to parse request body: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })
}

/// Checks that the user may write `index`, and create it when it does not exist yet.
pub(crate) fn check_write_index(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    index: &str,
) -> QuorixResult<()> {
    check_expression(engine, sec, index, &[INDEX, BULK_SHARD])?;
    if !engine.target_exists(index) {
        sec.check_index(CREATE_INDEX, &[index])?;
    }
    Ok(())
}

/// Checks the indices that some operations name in the body.
fn authorize_body(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
    group: &str,
) -> QuorixResult<()> {
    let sec = &ctx.security_context;
    let body = || json_body(ctx);
    match group {
        "index" | "create" | "update" => {
            let index = ctx.matched.param("index").unwrap_or_default();
            if !engine.target_exists(index) {
                sec.check_index(CREATE_INDEX, &[index])?;
            }
            if group == "update" {
                engine.check_no_index_rules(sec, index, "Update")?;
            }
            Ok(())
        }
        "reindex" => {
            let body = body()?;
            let source = strings(body.pointer("/source/index")).join(",");
            check_expression(engine, sec, &source, &[SEARCH])?;
            let dest = strings(body.pointer("/dest/index")).join(",");
            check_expression(engine, sec, &dest, &[INDEX, BULK_SHARD])?;
            if !engine.target_exists(&dest) {
                sec.check_index(CREATE_INDEX, &[dest.as_str()])?;
            }
            Ok(())
        }
        "indices.create" => {
            let index = ctx.matched.param("index").unwrap_or_default();
            if body()?.get("aliases").is_some_and(|aliases| {
                aliases
                    .as_object()
                    .is_some_and(|aliases| !aliases.is_empty())
            }) {
                sec.check_index(ALIASES, &[index])?;
            }
            Ok(())
        }
        "indices.shrink" | "indices.split" | "indices.clone" => {
            let index = ctx.matched.param("index").unwrap_or_default();
            engine.check_no_index_rules(sec, index, "Resize")?;
            let target = ctx.matched.param("target").unwrap_or_default();
            engine.check_no_index_rules(sec, target, "Resize")?;
            sec.check_index(CREATE_INDEX, &[target])
        }
        "indices.convert_shards" => {
            let index = ctx.matched.param("index").unwrap_or_default();
            engine.check_no_index_rules(sec, index, "Resize")
        }
        "indices.rollover" => {
            let alias = ctx.matched.param("alias").unwrap_or_default();
            let new_index = ctx.matched.param("new_index").unwrap_or(alias);
            if sec.allows_index(CREATE_INDEX, &[new_index]) {
                Ok(())
            } else {
                sec.check_index(CREATE_INDEX, &[alias])
            }
        }
        "indices.analyze" => {
            for index in strings(body()?.get("index")) {
                check_expression(engine, sec, index, &["indices:admin/analyze"])?;
            }
            Ok(())
        }
        "indices.update_aliases" => {
            let body = body()?;
            let actions = body.get("actions").and_then(Value::as_array);
            for action in actions.into_iter().flatten().filter_map(Value::as_object) {
                for (kind, action) in action {
                    let needed: &[&str] = if kind == "remove_index" {
                        &[ALIASES, DELETE_INDEX]
                    } else {
                        &[ALIASES]
                    };
                    let mut indices = strings(action.get("index"));
                    indices.extend(strings(action.get("indices")));
                    if indices.is_empty() {
                        return Err(sec.missing_permission(ALIASES));
                    }
                    check_expression(engine, sec, &indices.join(","), needed)?;
                    // The alias name itself also has to be covered by a role.
                    let mut aliases = strings(action.get("alias"));
                    aliases.extend(strings(action.get("aliases")));
                    for alias in aliases.into_iter().filter(|alias| !alias.contains('*')) {
                        sec.check_index(ALIASES, &[alias])?;
                    }
                }
            }
            Ok(())
        }
        "indices.put_alias" => {
            let target = crate::templates_handler::AliasTarget::of(ctx)?;
            check_expression(engine, sec, &target.indices, &[ALIASES])?;
            sec.check_index(ALIASES, &[target.alias.as_str()])
        }
        "indices.delete_alias" => {
            let names = ctx.matched.param("name").unwrap_or_default();
            for alias in names.split(',').filter(|name| !name.contains('*')) {
                sec.check_index(ALIASES, &[alias.trim()])?;
            }
            Ok(())
        }
        "delete_pit" => {
            let body = body()?;
            for id in strings(body.get("pit_id")) {
                let remote_targets = crate::remote_clusters::pit_remote_access_targets(engine, id);
                if !remote_targets.is_empty() {
                    let names: Vec<&str> = remote_targets.iter().map(String::as_str).collect();
                    sec.check_index("indices:data/read/point_in_time/delete", &names)?;
                }
                for names in engine.pit_access_targets(id) {
                    let names: Vec<&str> = names.iter().map(String::as_str).collect();
                    sec.check_index("indices:data/read/point_in_time/delete", &names)?;
                }
            }
            Ok(())
        }
        "delete_all_pits" => sec.check_index("indices:data/read/point_in_time/delete", &["*"]),
        "get_all_pits" => sec.check_index("indices:data/read/point_in_time/readall", &["*"]),
        // The names of the restored indices are only known later: the role must cover all.
        "snapshot.restore" => {
            sec.check_index(CREATE_INDEX, &["*"])?;
            sec.check_index(INDEX, &["*"])
        }
        "geospatial.geojson_upload_post" | "geospatial.geojson_upload_put" => {
            let body = body()?;
            let index = body.get("index").and_then(Value::as_str).unwrap_or("*");
            check_expression(engine, sec, index, &[INDEX, BULK_SHARD])?;
            if engine.target_exists(index) {
                Ok(())
            } else {
                sec.check_index(CREATE_INDEX, &[index])
            }
        }
        // Parts of a model file.
        "ml.upload_chunk" => Ok(()),
        _ if [
            "rollups.",
            "transforms.",
            "ml.",
            "security_analytics.",
            "search_relevance.",
        ]
        .iter()
        .any(|namespace| group.starts_with(namespace)) =>
        {
            authorize_job(engine, ctx)
        }
        _ => Ok(()),
    }
}

/// Jobs of plugins read and write indices later, without the user. Whoever defines one needs access
/// to all of its indices, unlimited by document or field rules.
fn authorize_job(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<()> {
    fn collect<'a>(value: &'a Value, sources: &mut Vec<&'a str>, targets: &mut Vec<&'a str>) {
        match value {
            Value::Object(members) => {
                for (key, member) in members {
                    match key.as_str() {
                        "index" | "indices" | "source_index" | "input_index" => {
                            sources.extend(strings(Some(member)));
                        }
                        "target_index" | "result_index" | "output_index" => {
                            targets.extend(strings(Some(member)));
                        }
                        // Members of a query are field names.
                        "query"
                        | "input_query"
                        | "data_selection_query"
                        | "aggs"
                        | "aggregations" => continue,
                        _ => {}
                    }
                    collect(member, sources, targets);
                }
            }
            Value::Array(items) => {
                for item in items {
                    collect(item, sources, targets);
                }
            }
            _ => {}
        }
    }
    let body = json_body(ctx)?;
    let (mut sources, mut targets) = (Vec::new(), Vec::new());
    collect(&body, &mut sources, &mut targets);
    let sec = &ctx.security_context;
    for source in sources {
        check_expression(engine, sec, source, &[SEARCH])?;
        engine.check_no_index_rules(sec, source, "This operation")?;
    }
    for target in targets {
        check_expression(engine, sec, target, &[INDEX, BULK_SHARD])?;
    }
    Ok(())
}

/// Checks `SEARCH` permission for a single search target expression (such as one rendered item of
/// `_msearch/template`), applying `do_not_fail_on_forbidden` narrowing when enabled.
pub(crate) fn authorize_search_target(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    expression: Option<&str>,
) -> QuorixResult<Option<String>> {
    if sec.access.is_none() {
        return Ok(expression.map(str::to_owned));
    }
    let targets = engine.access_targets(expression)?;
    let allows = |names: &[String]| {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.allows_index(SEARCH, &refs)
    };
    if targets.iter().all(|names| allows(names)) {
        return Ok(expression.map(str::to_owned));
    }
    let allowed: Vec<&str> = targets
        .iter()
        .filter(|names| allows(names))
        .filter_map(|names| names.first().map(String::as_str))
        .collect();
    let denied = sec.missing_permission(SEARCH);
    if allowed.is_empty()
        || !engine.skips_forbidden_indices()
        || engine.has_alias_filter(expression)?
    {
        return Err(denied);
    }
    Ok(Some(allowed.join(",")))
}

/// Fails with `403` unless the user has all `actions` on every index of `expression`.
pub(crate) fn check_expression(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    expression: &str,
    actions: &[&str],
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    for names in engine.access_targets(Some(expression))? {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        for action in actions {
            sec.check_index(action, &names)?;
        }
    }
    Ok(())
}

/// Permission check of one `_bulk` item.
pub(crate) fn check_bulk_item(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    index: &str,
    operation: crate::sax::BulkOp,
) -> QuorixResult<()> {
    use crate::sax::BulkOp;
    if sec.access.is_none() {
        return Ok(());
    }
    let action = match operation {
        BulkOp::Index | BulkOp::Create => INDEX,
        BulkOp::Delete => DELETE,
        BulkOp::Update => UPDATE,
    };
    check_expression(engine, sec, index, &[BULK_SHARD, action])?;
    if !engine.target_exists(index) {
        sec.check_index(CREATE_INDEX, &[index])?;
    }
    if operation == BulkOp::Update {
        engine.check_no_index_rules(sec, index, "Update")?;
    }
    Ok(())
}

impl SingleNodeEngine {
    /// Names under which roles may refer to `index`: its own name, aliases and data stream.
    pub(crate) fn access_names(&self, index: &str) -> Vec<String> {
        let state = self.metadata_store().current_state();
        let mut names = vec![index.to_owned()];
        names.extend(
            state
                .aliases
                .iter()
                .filter(|(_, bindings)| bindings.contains_key(index))
                .map(|(alias, _)| alias.to_string()),
        );
        names.extend(
            state
                .data_streams
                .iter()
                .filter(|(_, stream)| stream.backing_indices.iter().any(|b| b == index))
                .map(|(name, _)| name.to_string()),
        );
        names[1..].sort_unstable();
        names
    }

    /// The names of every index that `expression` covers. Names of missing indices are kept, so
    /// that the answer does not depend on whether they exist. Remote targets keep their
    /// `alias:pattern` prefix (with wildcard aliases expanded) so local permissions never grant
    /// access to remote indices.
    pub(crate) fn access_targets(
        &self,
        expression: Option<&str>,
    ) -> QuorixResult<Vec<Vec<String>>> {
        let mut local_parts: Vec<&str> = Vec::new();
        let mut targets: Vec<Vec<String>> = Vec::new();
        if let Some(expression) = expression {
            // Track remote aliases with left-to-right exclusion semantics (`-alias:*`).
            let mut remote_map: std::collections::BTreeMap<String, Vec<String>> =
                std::collections::BTreeMap::new();
            for part in expression
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                let bare = part.strip_prefix('-').unwrap_or(part);
                if !bare.starts_with('<')
                    && let Some((alias_pat, idx_pat)) = bare.split_once(':')
                {
                    let matched = self.remote_clusters.resolve_aliases(alias_pat);
                    if part.starts_with('-') {
                        if idx_pat == "*" {
                            for alias in matched {
                                remote_map.remove(&alias);
                            }
                        }
                        continue;
                    }
                    if matched.is_empty() {
                        targets.push(vec![part.to_owned()]);
                    } else {
                        for alias in matched {
                            remote_map
                                .entry(alias)
                                .or_default()
                                .push(idx_pat.to_owned());
                        }
                    }
                } else {
                    local_parts.push(part);
                }
            }
            for (alias, patterns) in remote_map {
                for pattern in patterns {
                    targets.push(vec![format!("{alias}:{pattern}")]);
                }
            }
        }
        let local = if expression.is_none() {
            None
        } else if local_parts.is_empty() {
            Some(String::new())
        } else {
            Some(local_parts.join(","))
        };
        if local.as_deref() != Some("") {
            targets.extend(
                self.resolve_indices(local.as_deref(), true, true)?
                    .iter()
                    .map(|index| self.access_names(index)),
            );
            for part in local_parts {
                if !part.is_empty()
                    && !part.contains('*')
                    && !part.starts_with('-')
                    && !matches!(part, "_all" | "_none")
                    && !self.target_exists(part)
                {
                    targets.push(vec![part.to_owned()]);
                }
            }
        }
        Ok(targets)
    }

    /// Whether `name` is an index, an alias or a data stream.
    pub(crate) fn target_exists(&self, name: &str) -> bool {
        let state = self.metadata_store().current_state();
        state.index_by_name(name).is_some()
            || state.alias(name).is_some()
            || state.data_stream(name).is_some()
    }

    fn has_alias_filter(&self, expression: Option<&str>) -> QuorixResult<bool> {
        let local = match expression {
            None => None,
            Some(expr) => {
                let parts: Vec<&str> = expr
                    .split(',')
                    .map(str::trim)
                    .filter(|p| {
                        let bare = p.strip_prefix('-').unwrap_or(p);
                        !p.is_empty() && (bare.starts_with('<') || !bare.contains(':'))
                    })
                    .collect();
                if parts.is_empty() {
                    return Ok(false);
                }
                Some(parts.join(","))
            }
        };
        Ok(self
            .resolve_search_targets(local.as_deref(), true, true)?
            .has_any_filter())
    }

    /// Names of the indices of an open point in time.
    fn pit_access_targets(&self, id: &str) -> Vec<Vec<String>> {
        self.search_contexts()
            .pit_attachment(id)
            .and_then(|attachment| attachment.downcast::<crate::engine::SearchScope>().ok())
            .map(|scope| scope.indices.iter().map(|i| self.access_names(i)).collect())
            .unwrap_or_default()
    }

    pub(crate) fn skips_forbidden_indices(&self) -> bool {
        let config = self.security_config_store().get_raw("securityconfig");
        ["/dynamic", "/config/dynamic"].iter().any(|prefix| {
            config
                .pointer(&format!("{prefix}/do_not_fail_on_forbidden"))
                .and_then(Value::as_bool)
                == Some(true)
        })
    }

    /// The context of `sec` for work on `index`: only the documents and fields that the roles of
    /// the user show there.
    pub(crate) fn index_security<'a>(
        &self,
        sec: &'a SecurityContext,
        index: &str,
    ) -> Cow<'a, SecurityContext> {
        if sec.access.is_none() && !sec.has_fls() {
            return Cow::Borrowed(sec);
        }
        let resolved = if sec.access.is_some() {
            let names = self.access_names(index);
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            sec.for_index(&names)
        } else {
            Cow::Borrowed(sec)
        };
        if resolved.has_fls()
            && let Ok(meta) = self.index_metadata_from_state(index)
            && let Some(extra_fls) = crate::semantic::semantic_fls_policy(&meta.mapping, &resolved)
        {
            let mut combined = resolved.into_owned();
            combined.fls = combined.fls.and(&extra_fls);
            return Cow::Owned(combined);
        }
        resolved
    }

    /// Fails when document, field or masking rules apply to an index of `expression`.
    pub(crate) fn check_no_index_rules(
        &self,
        sec: &SecurityContext,
        expression: &str,
        operation: &str,
    ) -> QuorixResult<()> {
        if sec.access.is_none() {
            return Ok(());
        }
        for names in self.access_targets(Some(expression))? {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            if !sec.for_index(&names).hides_nothing() {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "{operation} is not supported when FLS or DLS or Fieldmasking is activated"
                    ),
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod resize_access_tests {
    use std::sync::Arc;

    use super::*;
    use quorix_common::{AccessPolicy, DlsFilter, FlsPolicy, IndexRules};

    #[derive(Debug)]
    struct TestPolicy {
        target_fls: bool,
    }

    impl AccessPolicy for TestPolicy {
        fn allows_cluster(&self, _action: &str) -> bool {
            false
        }

        fn allows_index(&self, action: &str, names: &[&str]) -> bool {
            (action == "indices:admin/resize" && names.contains(&"src"))
                || (action == CREATE_INDEX && names.contains(&"dst"))
        }

        fn index_rules(&self, names: &[&str]) -> IndexRules {
            if self.target_fls && names.contains(&"dst") {
                IndexRules {
                    dls: DlsFilter::Unrestricted,
                    fls: FlsPolicy::Include(vec!["title".to_owned()]),
                    masking: Vec::new(),
                }
            } else {
                IndexRules::default()
            }
        }

        fn has_rules(&self) -> bool {
            self.target_fls
        }
    }

    fn split_ctx(target_fls: bool) -> HttpRequestContext {
        let matched = crate::server::MatchedRoute::from_route_match(
            crate::router::PriorityDfaRouter::new()
                .match_route(crate::router::HttpMethod::Post, "/src/_split/dst")
                .expect("split route"),
        );
        let mut ctx =
            crate::server::test_request_context(hyper::Method::POST, "/src/_split/dst", matched);
        ctx.security_context =
            SecurityContext::unrestricted().with_access(Arc::new(TestPolicy { target_fls }));
        ctx
    }

    #[test]
    fn resize_refuses_target_with_dls_fls_and_allows_without_bulk() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "src",
                br#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
            )
            .expect("src");

        let mut allowed = split_ctx(false);
        authorize(&engine, &mut allowed).expect("resize without bulk right should be authorized");

        let mut target_fls = split_ctx(true);
        let err = authorize(&engine, &mut target_fls).expect_err("target FLS must be refused");
        assert!(
            err.to_string()
                .contains("Resize is not supported when FLS or DLS or Fieldmasking is activated"),
            "{err}"
        );
    }
}
