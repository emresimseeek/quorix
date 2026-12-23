//! The index `.tasks`, where the result of a task that ran with `wait_for_completion=false` is
//! kept, so that `GET _tasks/<id>` finds it after the task is gone.

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_search::TaskOwner;
use serde_json::{Map, Value, json};

use crate::by_query::FinishedTask;
use crate::engine::{SingleNodeEngine, WriteOptions};

/// Name of the index.
pub(crate) const TASK_INDEX: &str = ".tasks";

/// Fields of a task that the mapping of the index knows (`dynamic` is `strict`).
const TASK_FIELDS: [&str; 14] = [
    "action",
    "cancellable",
    "cancelled",
    "id",
    "parent_task_id",
    "node",
    "running_time_in_nanos",
    "start_time_in_millis",
    "cancellation_time_millis",
    "type",
    "status",
    "description",
    "headers",
    "resource_stats",
];

fn creation_body(single_node: bool) -> Value {
    json!({
        "settings": {
            "index": {
                "number_of_shards": 1,
                // `0-1` expands to the nodes there are; this node has no other copy.
                "number_of_replicas": u32::from(!single_node),
                "auto_expand_replicas": "0-1",
                "priority": i32::MAX
            }
        },
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "completed": { "type": "boolean" },
                "task": {
                    "properties": {
                        "action": { "type": "keyword" },
                        "cancellable": { "type": "boolean" },
                        "cancelled": { "type": "boolean" },
                        "id": { "type": "long" },
                        "parent_task_id": { "type": "keyword" },
                        "node": { "type": "keyword" },
                        "running_time_in_nanos": { "type": "long" },
                        "start_time_in_millis": { "type": "long" },
                        "cancellation_time_millis": { "type": "long" },
                        "type": { "type": "keyword" },
                        "status": { "type": "object", "enabled": false },
                        "description": { "type": "text" },
                        "headers": { "type": "object", "enabled": false },
                        "resource_stats": { "type": "object", "enabled": false }
                    }
                },
                "response": { "type": "object", "enabled": false },
                "error": { "type": "object", "enabled": false }
            }
        }
    })
}

fn ensure_index(engine: &SingleNodeEngine) -> QuorixResult<()> {
    if engine.exists_index(TASK_INDEX) {
        return Ok(());
    }
    let body = serde_json::to_vec(&creation_body(engine.replication_hook.get().is_none()))
        .map_err(|e| QuorixError::Internal {
            reason: format!("failed to write the mapping of [{TASK_INDEX}]: {e}"),
            caused_by: None,
        })?;
    match engine.create_index(TASK_INDEX, &body) {
        Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => Ok(()),
        Err(err) => Err(err),
    }
}

/// Writes the result of the finished task `id` to the index, which is created on the first use.
pub(crate) fn store(engine: &SingleNodeEngine, id: &str, task: &FinishedTask) -> QuorixResult<()> {
    ensure_index(engine)?;
    let mut shown = Map::new();
    if let Value::Object(map) = &task.task {
        for key in TASK_FIELDS {
            if let Some(value) = map.get(key) {
                shown.insert(key.to_owned(), value.clone());
            }
        }
    }
    let mut doc = Map::new();
    doc.insert("completed".to_owned(), json!(true));
    doc.insert("task".to_owned(), Value::Object(shown));
    if let Some(error) = &task.error {
        doc.insert("error".to_owned(), error.clone());
    }
    if let Some(response) = &task.response {
        doc.insert("response".to_owned(), response.clone());
    }
    let bytes = serde_json::to_vec(&Value::Object(doc)).map_err(|e| QuorixError::Internal {
        reason: format!("failed to write the result of task [{id}]: {e}"),
        caused_by: None,
    })?;
    engine.index_doc(TASK_INDEX, Some(id), &bytes, &WriteOptions::default())?;
    Ok(())
}

/// Removes the stored result of task `id`.
pub(crate) fn remove(engine: &SingleNodeEngine, id: &str) {
    let _ = engine.delete_doc(TASK_INDEX, id, &WriteOptions::default());
}

/// The stored result of task `id`. Only an administrator of tasks may read it, because the
/// document does not say who started the task.
pub(crate) fn load(engine: &SingleNodeEngine, id: &str) -> Option<FinishedTask> {
    if !engine.exists_index(TASK_INDEX) {
        return None;
    }
    let doc = engine.get_doc(TASK_INDEX, id, true, false).ok()??;
    let Value::Object(mut map) = serde_json::from_slice(&doc.source).ok()? else {
        return None;
    };
    let mut owner = TaskOwner::from_security(&SecurityContext::unrestricted(), Vec::new());
    owner.principal_username = "\u{0}".to_owned();
    Some(FinishedTask {
        owner,
        task: map.remove("task")?,
        response: map.remove("response"),
        error: map.remove("error"),
    })
}
