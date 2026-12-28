//! `GET /_tasks`, `GET /_tasks/{id}`, `POST /_tasks/_cancel` and the `_rethrottle` operations of
//! `_reindex`, `_update_by_query` and `_delete_by_query`.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_search::{CancelTasksRequest, ListTasksRequest, TaskGroupBy, TaskInfo};
use serde_json::{Map, Value, json};

use crate::by_query::{
    finished_task, live_task, node_id, node_json, registry, rethrottle_rate, task_info_json,
};
use crate::server::HttpRequestContext;

/// Time `wait_for_completion` waits for a task when the request names no `timeout`.
const DEFAULT_WAIT: Duration = Duration::from_secs(30);

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn not_found(task_id: &str, reason: String) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: String::new(),
        resource_id: task_id.to_owned(),
        reason,
    }
}

fn param_bool(params: &BTreeMap<String, String>, name: &str, default: bool) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
        ))),
    }
}

fn csv(params: &BTreeMap<String, String>, name: &str) -> Vec<String> {
    params
        .get(name)
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Checks the shape of a task id (`node:number`) and returns its node.
fn parse_task_id(raw: &str) -> QuorixResult<&str> {
    let mut parts = raw.split(':');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(node), Some(number), None) if number.parse::<i64>().is_ok() => Ok(node),
        _ => Err(illegal(format!("malformed task id {raw}"))),
    }
}

fn parse_time(raw: &str) -> QuorixResult<Duration> {
    let split = raw.find(|c: char| !c.is_ascii_digit()).unwrap_or(raw.len());
    let (number, unit) = raw.split_at(split);
    let number: u64 = number.parse().map_err(|_| {
        illegal(format!(
            "failed to parse [{raw}] as a time value: unit is missing or unrecognized"
        ))
    })?;
    match unit {
        "ms" => Ok(Duration::from_millis(number)),
        "s" => Ok(Duration::from_secs(number)),
        "m" => Ok(Duration::from_secs(number * 60)),
        "h" => Ok(Duration::from_secs(number * 3600)),
        "d" => Ok(Duration::from_secs(number * 86_400)),
        _ => Err(illegal(format!(
            "failed to parse [{raw}] as a time value: unit is missing or unrecognized"
        ))),
    }
}

fn group_by(params: &BTreeMap<String, String>) -> QuorixResult<TaskGroupBy> {
    match params.get("group_by").map(String::as_str) {
        None | Some("nodes") => Ok(TaskGroupBy::Nodes),
        Some("parents") => Ok(TaskGroupBy::Parents),
        Some("none") => Ok(TaskGroupBy::None),
        Some(other) => Err(illegal(format!(
            "[group_by] must be one of [nodes], [parents] or [none] but was [{other}]"
        ))),
    }
}

fn node_block(tasks: Map<String, Value>) -> Value {
    let mut block = node_json();
    if let Value::Object(map) = &mut block {
        map.insert("tasks".to_owned(), Value::Object(tasks));
    }
    block
}

/// Lists `infos` the way `group_by` asks for.
fn render(infos: &[TaskInfo], group: TaskGroupBy) -> Value {
    render_with_status(infos, group, true)
}

fn task_json(info: &TaskInfo, include_status: bool) -> Value {
    if include_status {
        return task_info_json(info);
    }
    let mut value = serde_json::to_value(info).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        map.insert("status".to_owned(), Value::Null);
    }
    value
}

fn render_with_status(infos: &[TaskInfo], group: TaskGroupBy, include_status: bool) -> Value {
    match group {
        TaskGroupBy::Nodes => {
            let tasks: Map<String, Value> = infos
                .iter()
                .map(|info| (info.task_id(), task_json(info, include_status)))
                .collect();
            let mut nodes = Map::new();
            if !tasks.is_empty() {
                nodes.insert(node_id().to_owned(), node_block(tasks));
            }
            json!({ "nodes": nodes })
        }
        TaskGroupBy::None => {
            json!({
                "tasks": infos
                    .iter()
                    .map(|info| task_json(info, include_status))
                    .collect::<Vec<_>>()
            })
        }
        TaskGroupBy::Parents => {
            let ids: HashMap<String, usize> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| (info.task_id(), i))
                .collect();
            let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut roots = Vec::new();
            for (i, info) in infos.iter().enumerate() {
                match info.parent_task_id.as_ref().and_then(|p| ids.get(p)) {
                    Some(parent) => children.entry(*parent).or_default().push(i),
                    None => roots.push(i),
                }
            }
            fn group_json(
                i: usize,
                infos: &[TaskInfo],
                children: &HashMap<usize, Vec<usize>>,
                include_status: bool,
            ) -> Value {
                let mut value = task_json(&infos[i], include_status);
                if let (Value::Object(map), Some(kids)) = (&mut value, children.get(&i)) {
                    map.insert(
                        "children".to_owned(),
                        Value::Array(
                            kids.iter()
                                .map(|k| group_json(*k, infos, children, include_status))
                                .collect(),
                        ),
                    );
                }
                value
            }
            let tasks: Map<String, Value> = roots
                .into_iter()
                .map(|i| {
                    (
                        infos[i].task_id(),
                        group_json(i, infos, &children, include_status),
                    )
                })
                .collect();
            json!({ "tasks": tasks })
        }
    }
}

/// Ids of the requests that list tasks; they show up in their own listing while they run.
static LISTING_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 40);

/// The task a listing request is itself.
fn listing_task(ctx: &HttpRequestContext, detailed: bool) -> TaskInfo {
    let mut headers = BTreeMap::new();
    if let Some(opaque) = ctx.headers.get("x-opaque-id").and_then(|v| v.to_str().ok()) {
        headers.insert("X-Opaque-Id".to_owned(), opaque.to_owned());
    }
    TaskInfo {
        node: node_id().to_owned(),
        id: LISTING_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        task_type: "transport".to_owned(),
        action: "cluster:monitor/tasks/lists".to_owned(),
        description: detailed.then(String::new),
        start_time_in_millis: crate::cluster_report::now_millis(),
        running_time_in_nanos: 1_000,
        cancellable: false,
        cancelled: false,
        parent_task_id: None,
        headers,
        status: None,
        children: Vec::new(),
    }
}

/// The running tasks the request may see, including the listing request itself.
pub(crate) fn current_tasks(ctx: &HttpRequestContext) -> QuorixResult<Vec<TaskInfo>> {
    let params = &ctx.query.extra;
    let request = ListTasksRequest {
        nodes: csv(params, "nodes"),
        actions: csv(params, "actions"),
        parent_task_id: params
            .get("parent_task_id")
            .filter(|s| !s.is_empty())
            .cloned(),
        detailed: param_bool(params, "detailed", false)?,
        group_by: TaskGroupBy::None,
    };
    let listing = registry().list_tasks(&request, &ctx.security_context)?;
    let mut infos: Vec<TaskInfo> = listing
        .tasks
        .map(|tasks| tasks.into_values().collect())
        .unwrap_or_default();
    let me = listing_task(ctx, request.detailed);
    let wanted = request.actions.is_empty()
        || request
            .actions
            .iter()
            .any(|pattern| quorix_common::wildcard_match(pattern, &me.action));
    if wanted && request.parent_task_id.is_none() {
        infos.push(me);
    }
    Ok(infos)
}

/// `GET /_tasks`.
pub(crate) fn list(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    let params = &ctx.query.extra;
    let group = group_by(params)?;
    let detailed = param_bool(params, "detailed", false)?;
    let infos = current_tasks(ctx)?;
    let mut value = render(&infos, group);
    if detailed {
        add_resource_stats(&mut value);
    }
    Ok(value)
}

/// Adds `resource_stats` to every task object of a listing.
fn add_resource_stats(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if map.contains_key("action") && map.contains_key("running_time_in_nanos") {
                map.insert(
                    "resource_stats".to_owned(),
                    json!({
                        "total": { "cpu_time_in_nanos": 0, "memory_in_bytes": 0 },
                        "thread_info": { "thread_executions": 1, "active_threads": 1 }
                    }),
                );
            }
            for child in map.values_mut() {
                add_resource_stats(child);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(add_resource_stats),
        _ => {}
    }
}

fn finished_json(task: &crate::by_query::FinishedTask) -> Value {
    let mut map = Map::new();
    map.insert("completed".to_owned(), json!(true));
    map.insert("task".to_owned(), task.task.clone());
    if let Some(error) = &task.error {
        map.insert("error".to_owned(), error.clone());
    }
    if let Some(response) = &task.response {
        map.insert("response".to_owned(), response.clone());
    }
    Value::Object(map)
}

/// `GET /_tasks/{task_id}`.
pub(crate) async fn get(
    engine: &crate::engine::SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Value> {
    let params = &ctx.query.extra;
    let raw = ctx.matched.param("task_id").unwrap_or_default().to_owned();
    let node = parse_task_id(&raw)?.to_owned();
    let wait = param_bool(params, "wait_for_completion", false)?;
    let timeout = match params.get("timeout") {
        Some(raw) => parse_time(raw)?,
        None => DEFAULT_WAIT,
    };
    let sec = &ctx.security_context;
    if node != node_id() {
        return Err(not_found(
            &raw,
            format!(
                "task [{raw}] belongs to the node [{node}] which isn't part of the cluster and there is no record of the task"
            ),
        ));
    }
    let kept = |sec: &quorix_common::SecurityContext| -> QuorixResult<Option<Value>> {
        let Some(task) = finished_task(&raw).or_else(|| crate::tasks_index::load(engine, &raw))
        else {
            return Ok(None);
        };
        if !task.owner.can_view(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] is not authorized to view task [{raw}]",
                    sec.principal.username
                ),
            });
        }
        Ok(Some(finished_json(&task)))
    };
    if let Some(value) = kept(sec)? {
        return Ok(value);
    }
    let current_task = || -> QuorixResult<Option<quorix_search::GetTaskResponse>> {
        match registry().get_task(&raw, true, sec) {
            Ok(info) => Ok(Some(info)),
            Err(QuorixError::ResourceNotFound { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    };
    if let Some(live) = live_task(&raw) {
        let Some(info) = current_task()? else {
            return match kept(sec)? {
                Some(value) => Ok(value),
                None => Err(not_found(
                    &raw,
                    format!("task [{raw}] isn't running and hasn't stored its results"),
                )),
            };
        };
        if !wait {
            return Ok(json!({ "completed": false, "task": task_info_json(&info.task) }));
        }
        let mut done = live.subscribe();
        let _ = tokio::time::timeout(timeout, done.wait_for(|finished| *finished)).await;
        if let Some(value) = kept(sec)? {
            return Ok(value);
        }
        return Ok(json!({ "completed": true, "task": task_info_json(&info.task) }));
    }
    if let Some(mut signal) = crate::admin_task::finished_signal(&raw) {
        let Some(info) = current_task()? else {
            return match kept(sec)? {
                Some(value) => Ok(value),
                None => Err(not_found(
                    &raw,
                    format!("task [{raw}] isn't running and hasn't stored its results"),
                )),
            };
        };
        if wait {
            let _ = tokio::time::timeout(timeout, signal.wait_for(|finished| *finished)).await;
            if let Some(value) = kept(sec)? {
                return Ok(value);
            }
        }
        return Ok(json!({ "completed": false, "task": task_info_json(&info.task) }));
    }
    // The task may have finished between the first look and the signal.
    if let Some(value) = kept(sec)? {
        return Ok(value);
    }
    Err(not_found(
        &raw,
        format!("task [{raw}] isn't running and hasn't stored its results"),
    ))
}

/// The answer of a cancel or rethrottle that names a node of no cluster member.
fn unknown_node(node: &str) -> Value {
    json!({
        "node_failures": [{
            "type": "failed_node_exception",
            "reason": format!("Failed node [{node}]"),
            "node_id": node,
            "caused_by": {
                "type": "no_such_node_exception",
                "reason": format!("No such node [{node}]"),
                "node_id": node
            }
        }],
        "nodes": {}
    })
}

/// The answer of a cancel that failed on one node (missing task or non-cancellable task).
fn task_failure(node: &str, error_type: &str, reason: String) -> Value {
    json!({
        "node_failures": [{
            "type": "failed_node_exception",
            "reason": format!("Failed node [{node}]"),
            "node_id": node,
            "caused_by": {
                "type": error_type,
                "reason": reason
            }
        }],
        "nodes": {}
    })
}

/// `POST /_tasks/_cancel` and `POST /_tasks/{task_id}/_cancel`.
pub(crate) fn cancel(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    let params = &ctx.query.extra;
    let group = group_by(params)?;
    let sec = &ctx.security_context;
    let response = match ctx.matched.param("task_id") {
        Some(raw) => {
            let node = parse_task_id(raw)?;
            if node != node_id() {
                return Ok(unknown_node(node));
            }
            if finished_task(raw).is_some() {
                return Ok(task_failure(
                    node,
                    "resource_not_found_exception",
                    format!("task [{raw}] is not found"),
                ));
            }
            match registry().cancel_task(raw, sec) {
                Ok(response) => response,
                Err(QuorixError::ResourceNotFound { .. }) => {
                    return Ok(task_failure(
                        node,
                        "resource_not_found_exception",
                        format!("task [{raw}] is not found"),
                    ));
                }
                Err(QuorixError::IllegalArgument { .. }) => {
                    return Ok(task_failure(
                        node,
                        "illegal_argument_exception",
                        format!("task [{raw}] doesn't support cancellation"),
                    ));
                }
                Err(other) => return Err(other),
            }
        }
        None => registry().cancel_tasks(
            &CancelTasksRequest {
                nodes: csv(params, "nodes"),
                actions: csv(params, "actions"),
                parent_task_id: params
                    .get("parent_task_id")
                    .filter(|s| !s.is_empty())
                    .cloned(),
            },
            sec,
        )?,
    };
    let infos: Vec<TaskInfo> = response
        .nodes
        .into_values()
        .flat_map(|node| node.tasks.into_values())
        .collect();
    // OpenSearch returns `"status": null` on `_cancel` replies.
    Ok(render_with_status(&infos, group, false))
}

/// `POST /_reindex/{task_id}/_rethrottle` and the same for the other two operations.
pub(crate) fn rethrottle(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    let params = &ctx.query.extra;
    let raw = ctx.matched.param("task_id").unwrap_or_default();
    let node = parse_task_id(raw)?;
    let rate = rethrottle_rate(params)?;
    let group = group_by(params)?;
    if node != node_id() {
        return Ok(unknown_node(node));
    }
    let info = registry()
        .get_task(raw, true, &ctx.security_context)
        .map_err(|err| match err {
            QuorixError::ResourceNotFound { .. } => {
                not_found(raw, format!("task [{raw}] is missing"))
            }
            other => other,
        })?;
    let Some(live) = live_task(raw) else {
        return Err(not_found(
            raw,
            format!("task [{raw}] doesn't support this operation"),
        ));
    };
    live.rethrottle(rate);
    Ok(render(std::slice::from_ref(&info.task), group))
}
