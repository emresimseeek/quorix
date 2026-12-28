//! Index administration that runs as a task (`wait_for_completion=false`): the request answers
//! with the task id, the work goes on in the background and `GET _tasks/<id>` shows the result.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_search::{TASK_TYPE_TRANSPORT, TaskOwner, TaskSpec};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::by_query::{FinishedTask, registry, store_finished};

fn running() -> &'static Mutex<HashMap<String, watch::Receiver<bool>>> {
    static RUNNING: OnceLock<Mutex<HashMap<String, watch::Receiver<bool>>>> = OnceLock::new();
    RUNNING.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A signal that turns `true` when the background task `id` has finished, if it still runs.
pub(crate) fn finished_signal(id: &str) -> Option<watch::Receiver<bool>> {
    running()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(id)
        .cloned()
}

/// OpenSearch task `error` objects omit `root_cause`.
fn task_error(err: &QuorixError) -> Option<Value> {
    let envelope = crate::server::err_to_http_envelope(err);
    let mut value = serde_json::to_value(&envelope.error).ok()?;
    if let Value::Object(map) = &mut value {
        map.remove("root_cause");
    }
    Some(value)
}

/// Starts `work` as a task and returns the id of the task. The result of `work` is kept for
/// `GET _tasks/<id>`.
pub(crate) fn start(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
    work: impl FnOnce() -> QuorixResult<Value> + Send + 'static,
) -> String {
    start_with_cancellable(sec, action, description, targets, true, work)
}

pub(crate) fn start_with_cancellable(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
    cancellable: bool,
    work: impl FnOnce() -> QuorixResult<Value> + Send + 'static,
) -> String {
    let spec = TaskSpec::new(action)
        .with_type(TASK_TYPE_TRANSPORT)
        .with_description(description)
        .with_cancellable(cancellable)
        .with_target_indices(targets.clone());
    let guard = registry().register(spec, sec);
    let id = guard.task_id().to_owned();
    let (done, signal) = watch::channel(false);
    running()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id.clone(), signal);
    let sec = sec.clone();
    let task_id = id.clone();
    tokio::spawn(async move {
        let result = tokio::task::spawn_blocking(work)
            .await
            .unwrap_or_else(|err| {
                Err(QuorixError::Internal {
                    reason: format!("engine task failed: {err}"),
                    caused_by: None,
                })
            });
        let task = registry()
            .get_task(&task_id, true, &sec)
            .ok()
            .and_then(|info| serde_json::to_value(&info.task).ok())
            .unwrap_or(Value::Null);
        let (response, error) = match result {
            Ok(body) => (Some(body), None),
            Err(err) => (None, task_error(&err)),
        };
        store_finished(
            &task_id,
            FinishedTask {
                owner: TaskOwner::from_security(&sec, targets),
                task,
                response,
                error,
            },
        );
        running()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&task_id);
        drop(guard);
        let _ = done.send(true);
    });
    id
}

/// Starts an async task with live [`TaskStatus`](quorix_search::TaskStatus) progress reporting
/// and returns its task id. The result of `work` is kept for `GET _tasks/<id>`.
pub fn start_async_with_progress<F, Fut>(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
    work: F,
) -> String
where
    F: FnOnce(crate::cluster_service::ConvertProgress) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = QuorixResult<Value>> + Send + 'static,
{
    start_async_with_status(sec, action, description, targets, true, move |guard| {
        let progress: crate::cluster_service::ConvertProgress =
            Arc::new(move |stage: &str, done_units: u32, total_units: u32| {
                guard.update_status(quorix_search::TaskStatus {
                    total: u64::from(total_units),
                    batches: u64::from(done_units),
                    requests_per_second: -1.0,
                    message: Some(stage.to_owned()),
                    ..quorix_search::TaskStatus::default()
                });
            });
        work(progress)
    })
}

/// Starts an async task passing its [`quorix_search::TaskGuard`] so callers can populate exact
/// status fields. Set `cancellable = false` for non-cancellable admin operations such as resize.
pub fn start_async_with_status<F, Fut>(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
    cancellable: bool,
    work: F,
) -> String
where
    F: FnOnce(Arc<quorix_search::TaskGuard>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = QuorixResult<Value>> + Send + 'static,
{
    let spec = TaskSpec::new(action)
        .with_type(TASK_TYPE_TRANSPORT)
        .with_description(description)
        .with_cancellable(cancellable)
        .with_target_indices(targets.clone());
    let guard = Arc::new(registry().register(spec, sec));
    let id = guard.task_id().to_owned();
    let (done, signal) = watch::channel(false);
    running()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id.clone(), signal);
    let work_guard = Arc::clone(&guard);
    let sec = sec.clone();
    let task_id = id.clone();
    tokio::spawn(async move {
        let result = work(work_guard).await;
        let task = registry()
            .get_task(&task_id, true, &sec)
            .ok()
            .and_then(|info| serde_json::to_value(&info.task).ok())
            .unwrap_or(Value::Null);
        let (response, error) = match result {
            Ok(body) => (Some(body), None),
            Err(err) => (None, task_error(&err)),
        };
        store_finished(
            &task_id,
            FinishedTask {
                owner: TaskOwner::from_security(&sec, targets),
                task,
                response,
                error,
            },
        );
        running()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&task_id);
        drop(guard);
        let _ = done.send(true);
    });
    id
}

/// Registers a live task guard with a progress callback for synchronous requests that still want
/// progress visible under `GET /_tasks`.
pub(crate) fn register_progress_guard(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
) -> (
    Arc<quorix_search::TaskGuard>,
    crate::cluster_service::ConvertProgress,
) {
    let spec = TaskSpec::new(action)
        .with_type(TASK_TYPE_TRANSPORT)
        .with_description(description)
        .with_target_indices(targets);
    let guard = Arc::new(registry().register(spec, sec));
    let progress_guard = Arc::clone(&guard);
    let progress: crate::cluster_service::ConvertProgress =
        Arc::new(move |stage: &str, done_units: u32, total_units: u32| {
            progress_guard.update_status(quorix_search::TaskStatus {
                total: u64::from(total_units),
                batches: u64::from(done_units),
                requests_per_second: -1.0,
                message: Some(stage.to_owned()),
                ..quorix_search::TaskStatus::default()
            });
        });
    (guard, progress)
}

/// The answer of a request that started a task.
pub fn started(id: &str) -> Value {
    json!({ "task": id })
}
