//! Index administration that runs as a task (`wait_for_completion=false`): the request answers
//! with the task id, the work goes on in the background and `GET _tasks/<id>` shows the result.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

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

/// Starts `work` as a task and returns the id of the task. The result of `work` is kept for
/// `GET _tasks/<id>`.
pub(crate) fn start(
    sec: &SecurityContext,
    action: &str,
    description: String,
    targets: Vec<String>,
    work: impl FnOnce() -> QuorixResult<Value> + Send + 'static,
) -> String {
    let spec = TaskSpec::new(action)
        .with_type(TASK_TYPE_TRANSPORT)
        .with_description(description)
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
            Err(err) => {
                let envelope = crate::server::err_to_http_envelope(&err);
                (None, serde_json::to_value(&envelope.error).ok())
            }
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
        let _ = done.send(true);
        drop(guard);
    });
    id
}

/// The answer of a request that started a task.
pub(crate) fn started(id: &str) -> Value {
    json!({ "task": id })
}
