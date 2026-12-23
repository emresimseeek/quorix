//! Durable form of the alerting definitions: monitors, workflows, destinations and email lists.

use super::{
    ActionExecutionResult, Alert, AlertState, AlertingEngine, Finding, ResourceKind, RunInfo,
    StoredResource,
};
use crate::alerting::json::{JsonValue, parse_json};
use crate::alerting::monitor::{Monitor, Workflow};
use crate::alerting::real::DocQuery;
use crate::creator_state::{creator_from_text, creator_to_text};

fn resource_json(resource: &StoredResource) -> JsonValue {
    let mut obj = JsonValue::object();
    obj.insert("id", JsonValue::string(&resource.id));
    obj.insert("body", resource.body.clone());
    obj.insert("seq_no", JsonValue::u64(resource.seq_no));
    obj.insert("primary_term", JsonValue::u64(resource.primary_term));
    obj.insert(
        "last_updated_time_ms",
        JsonValue::u64(resource.last_updated_time_ms),
    );
    obj
}

fn resource_from_json(entry: &JsonValue) -> Result<StoredResource, String> {
    Ok(StoredResource {
        id: entry
            .get_str("id")
            .ok_or("resource without [id]")?
            .to_owned(),
        body: entry
            .get("body")
            .cloned()
            .ok_or("resource without [body]")?,
        seq_no: entry.get_u64("seq_no").unwrap_or(0),
        primary_term: entry.get_u64("primary_term").unwrap_or(1),
        last_updated_time_ms: entry.get_u64("last_updated_time_ms").unwrap_or(0),
    })
}

fn opt_u64(value: Option<u64>) -> JsonValue {
    value.map_or(JsonValue::Null, JsonValue::u64)
}

fn strings(values: &[String]) -> JsonValue {
    JsonValue::Array(values.iter().map(JsonValue::string).collect())
}

fn string_list(value: Option<&JsonValue>) -> Vec<String> {
    value
        .and_then(JsonValue::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn result_json(result: &ActionExecutionResult) -> JsonValue {
    let mut obj = result.to_json();
    obj.insert("throttled_count", JsonValue::u64(result.throttled_count));
    obj
}

fn result_from_json(entry: &JsonValue) -> ActionExecutionResult {
    ActionExecutionResult {
        action_id: entry.get_str("action_id").unwrap_or_default().to_owned(),
        action_name: entry.get_str("action_name").unwrap_or_default().to_owned(),
        destination_id: entry
            .get_str("destination_id")
            .unwrap_or_default()
            .to_owned(),
        idempotency_key: entry.get_str("idempotency_key").map(str::to_owned),
        throttled: entry.get_bool("throttled").unwrap_or(false),
        success: entry.get_bool("success").unwrap_or(false),
        error: entry.get_str("error").map(str::to_owned),
        executed_at_ms: entry.get_u64("executed_at_ms").unwrap_or(0),
        throttled_count: entry.get_u64("throttled_count").unwrap_or(0),
    }
}

fn alert_json(alert: &Alert) -> JsonValue {
    let mut obj = alert.to_json();
    obj.insert(
        "action_execution_results",
        JsonValue::Array(
            alert
                .action_execution_results
                .iter()
                .map(result_json)
                .collect(),
        ),
    );
    obj.insert("real", JsonValue::Bool(alert.real));
    obj.insert("monitor_version", JsonValue::u64(alert.monitor_version));
    obj.insert("related_doc_ids", strings(&alert.related_doc_ids));
    if let Some(content) = &alert.agg_content {
        obj.insert("agg_content", content.clone());
    }
    obj
}

fn alert_from_json(entry: &JsonValue) -> Result<Alert, String> {
    let text = |key: &str| -> Result<String, String> {
        entry
            .get_str(key)
            .map(str::to_owned)
            .ok_or_else(|| format!("alert without [{key}]"))
    };
    Ok(Alert {
        id: text("id")?,
        monitor_id: text("monitor_id")?,
        monitor_name: text("monitor_name")?,
        workflow_id: entry.get_str("workflow_id").map(str::to_owned),
        workflow_name: entry.get_str("workflow_name").map(str::to_owned),
        trigger_id: text("trigger_id")?,
        trigger_name: text("trigger_name")?,
        bucket_key: entry.get_str("bucket_key").map(str::to_owned),
        state: entry
            .get_str("state")
            .and_then(AlertState::parse)
            .ok_or("alert without a valid [state]")?,
        severity: entry.get_u64("severity").unwrap_or(1) as u8,
        start_time: entry.get_u64("start_time").unwrap_or(0),
        last_notification_time: entry.get_u64("last_notification_time"),
        acknowledged_time: entry.get_u64("acknowledged_time"),
        end_time: entry.get_u64("end_time"),
        error: entry.get_str("error").map(str::to_owned),
        action_execution_results: entry
            .get("action_execution_results")
            .and_then(JsonValue::as_array)
            .map(|items| items.iter().map(result_from_json).collect())
            .unwrap_or_default(),
        creator_username: entry.get_str("creator").map(str::to_owned),
        finding_ids: string_list(entry.get("finding_ids")),
        real: entry.get_bool("real").unwrap_or(false),
        monitor_version: entry.get_u64("monitor_version").unwrap_or(1),
        related_doc_ids: string_list(entry.get("related_doc_ids")),
        agg_content: entry.get("agg_content").cloned(),
    })
}

fn finding_json(finding: &Finding) -> JsonValue {
    let mut obj = finding.to_json();
    let queries = finding
        .queries
        .iter()
        .map(|query| {
            let mut entry = JsonValue::object();
            entry.insert("id", JsonValue::string(&query.id));
            entry.insert("name", JsonValue::string(&query.name));
            entry.insert("query", JsonValue::string(&query.query));
            entry.insert("tags", strings(&query.tags));
            entry
        })
        .collect();
    obj.insert("queries", JsonValue::Array(queries));
    obj
}

fn finding_from_json(entry: &JsonValue) -> Result<Finding, String> {
    let text = |key: &str| -> Result<String, String> {
        entry
            .get_str(key)
            .map(str::to_owned)
            .ok_or_else(|| format!("finding without [{key}]"))
    };
    Ok(Finding {
        id: text("id")?,
        monitor_id: text("monitor_id")?,
        monitor_name: text("monitor_name")?,
        index: text("index")?,
        doc_id: text("doc_id")?,
        document: entry
            .get("document")
            .cloned()
            .unwrap_or_else(JsonValue::object),
        timestamp_ms: entry.get_u64("timestamp").unwrap_or(0),
        queries: entry
            .get("queries")
            .and_then(JsonValue::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|query| DocQuery {
                        id: query.get_str("id").unwrap_or_default().to_owned(),
                        name: query.get_str("name").unwrap_or_default().to_owned(),
                        query: query.get_str("query").unwrap_or_default().to_owned(),
                        tags: string_list(query.get("tags")),
                    })
                    .collect()
            })
            .unwrap_or_default(),
    })
}

fn run_json(id: &str, run: &RunInfo) -> JsonValue {
    let mut obj = JsonValue::object();
    obj.insert("id", JsonValue::string(id));
    obj.insert("last_slot_ms", opt_u64(run.last_slot_ms));
    obj.insert("last_run_ms", JsonValue::u64(run.last_run_ms));
    if let Some(error) = &run.last_error {
        obj.insert("last_error", JsonValue::string(error));
    }
    let mut checkpoints = JsonValue::object();
    for (index, seq_no) in &run.checkpoints {
        checkpoints.insert(index.clone(), JsonValue::u64(*seq_no));
    }
    obj.insert("checkpoints", checkpoints);
    obj
}

fn run_from_json(entry: &JsonValue) -> Option<(String, RunInfo)> {
    let id = entry.get_str("id")?.to_owned();
    let checkpoints = entry
        .get("checkpoints")
        .and_then(JsonValue::as_object)
        .map(|map| {
            map.iter()
                .filter_map(|(index, value)| Some((index.clone(), value.as_u64()?)))
                .collect()
        })
        .unwrap_or_default();
    Some((
        id,
        RunInfo {
            last_slot_ms: entry.get_u64("last_slot_ms"),
            last_run_ms: entry.get_u64("last_run_ms").unwrap_or(0),
            last_error: entry.get_str("last_error").map(str::to_owned),
            checkpoints,
        },
    ))
}

impl AlertingEngine {
    /// Serializes monitors, workflows, destinations and email lists as JSON text for durable
    /// storage. Alerts and findings are history and are not part of it.
    #[must_use]
    pub fn export_state(&self) -> String {
        let state = self.lock_state();
        let mut monitors = Vec::with_capacity(state.monitors.len());
        for monitor in state.monitors.values() {
            let mut entry = JsonValue::object();
            entry.insert("monitor", monitor.to_json());
            entry.insert("id", JsonValue::string(&monitor.id));
            entry.insert("seq_no", JsonValue::u64(monitor.seq_no));
            entry.insert("primary_term", JsonValue::u64(monitor.primary_term));
            entry.insert(
                "last_updated_time_ms",
                JsonValue::u64(monitor.last_updated_time_ms),
            );
            if let Some(real) = &monitor.real {
                entry.insert("enabled_time_ms", JsonValue::u64(real.enabled_time_ms));
            }
            entry.insert(
                "creator",
                JsonValue::string(creator_to_text(&monitor.creator)),
            );
            monitors.push(entry);
        }
        let mut workflows = Vec::with_capacity(state.workflows.len());
        for workflow in state.workflows.values() {
            let mut entry = JsonValue::object();
            entry.insert("workflow", workflow.to_json());
            entry.insert("id", JsonValue::string(&workflow.id));
            entry.insert("seq_no", JsonValue::u64(workflow.seq_no));
            entry.insert("primary_term", JsonValue::u64(workflow.primary_term));
            entry.insert(
                "last_updated_time_ms",
                JsonValue::u64(workflow.last_updated_time_ms),
            );
            entry.insert("enabled_time_ms", JsonValue::u64(workflow.enabled_time_ms));
            entry.insert(
                "creator",
                JsonValue::string(creator_to_text(&workflow.creator)),
            );
            workflows.push(entry);
        }
        let mut root = JsonValue::object();
        root.insert("next_id", JsonValue::u64(state.next_id));
        root.insert("next_alert_seq", JsonValue::u64(state.next_alert_seq));
        root.insert(
            "alerts",
            JsonValue::Array(state.alerts.iter().map(alert_json).collect()),
        );
        root.insert(
            "findings",
            JsonValue::Array(state.findings.iter().map(finding_json).collect()),
        );
        root.insert(
            "runs",
            JsonValue::Array(
                state
                    .runs
                    .iter()
                    .map(|(id, run)| run_json(id, run))
                    .collect(),
            ),
        );
        let throttles = state
            .action_last_notification
            .iter()
            .map(|((alert, action), at)| {
                JsonValue::Array(vec![
                    JsonValue::string(alert),
                    JsonValue::string(action),
                    JsonValue::u64(*at),
                ])
            })
            .collect();
        root.insert("throttles", JsonValue::Array(throttles));
        root.insert("monitors", JsonValue::Array(monitors));
        root.insert("workflows", JsonValue::Array(workflows));
        for (key, kind) in [
            ("destinations", ResourceKind::Destination),
            ("email_accounts", ResourceKind::EmailAccount),
            ("email_groups", ResourceKind::EmailGroup),
        ] {
            let items = state.resources(kind).values().map(resource_json).collect();
            root.insert(key, JsonValue::Array(items));
        }
        root.to_json_string()
    }

    /// Replaces all definitions with state produced by [`Self::export_state`]. Nothing is
    /// changed when the input is invalid.
    ///
    /// # Errors
    ///
    /// Returns a description of the first invalid entry.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root = parse_json(raw)?;
        let list = |key: &str| -> Result<&[JsonValue], String> {
            root.get(key)
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("missing [{key}]"))
        };
        let mut monitors = std::collections::BTreeMap::new();
        for entry in list("monitors")? {
            let creator = creator_from_text(entry.get_str("creator").unwrap_or_default())?;
            let source = entry
                .get("monitor")
                .ok_or("monitor entry without [monitor]")?;
            let id = entry.get_str("id").or_else(|| source.get_str("id"));
            let updated = entry
                .get_u64("last_updated_time_ms")
                .or_else(|| source.get_u64("last_updated_time_ms"))
                .unwrap_or(0);
            let mut monitor = Monitor::from_request(id, source, &creator, updated)?;
            monitor.seq_no = entry
                .get_u64("seq_no")
                .or_else(|| source.get_u64("seq_no"))
                .unwrap_or(0);
            monitor.primary_term = entry
                .get_u64("primary_term")
                .or_else(|| source.get_u64("primary_term"))
                .unwrap_or(1);
            if let (Some(real), Some(enabled)) =
                (monitor.real.as_mut(), entry.get_u64("enabled_time_ms"))
            {
                real.enabled_time_ms = enabled;
            }
            monitors.insert(monitor.id.clone(), monitor);
        }
        let mut workflows = std::collections::BTreeMap::new();
        for entry in list("workflows")? {
            let creator = creator_from_text(entry.get_str("creator").unwrap_or_default())?;
            let source = entry
                .get("workflow")
                .ok_or("workflow entry without [workflow]")?;
            let id = entry.get_str("id").or_else(|| source.get_str("id"));
            let updated = entry
                .get_u64("last_updated_time_ms")
                .or_else(|| source.get_u64("last_updated_time_ms"))
                .unwrap_or(0);
            let mut workflow = Workflow::from_request(id, source, &creator, updated)?;
            workflow.seq_no = entry
                .get_u64("seq_no")
                .or_else(|| source.get_u64("seq_no"))
                .unwrap_or(0);
            workflow.primary_term = entry
                .get_u64("primary_term")
                .or_else(|| source.get_u64("primary_term"))
                .unwrap_or(1);
            if workflow.real_body.is_some()
                && let Some(enabled) = entry.get_u64("enabled_time_ms")
            {
                workflow.enabled_time_ms = enabled;
            }
            workflows.insert(workflow.id.clone(), workflow);
        }
        let mut resources = Vec::new();
        for (key, kind) in [
            ("destinations", ResourceKind::Destination),
            ("email_accounts", ResourceKind::EmailAccount),
            ("email_groups", ResourceKind::EmailGroup),
        ] {
            let mut map = std::collections::BTreeMap::new();
            for entry in list(key)? {
                let resource = resource_from_json(entry)?;
                map.insert(resource.id.clone(), resource);
            }
            resources.push((kind, map));
        }
        let optional = |key: &str| root.get(key).and_then(JsonValue::as_array).unwrap_or(&[]);
        let alerts = optional("alerts")
            .iter()
            .map(alert_from_json)
            .collect::<Result<Vec<_>, _>>()?;
        let findings = optional("findings")
            .iter()
            .map(finding_from_json)
            .collect::<Result<Vec<_>, _>>()?;
        let runs = optional("runs")
            .iter()
            .filter_map(run_from_json)
            .collect::<std::collections::BTreeMap<_, _>>();
        let throttles = optional("throttles")
            .iter()
            .filter_map(|item| {
                let parts = item.as_array()?;
                Some((
                    (
                        parts.first()?.as_str()?.to_owned(),
                        parts.get(1)?.as_str()?.to_owned(),
                    ),
                    parts.get(2)?.as_u64()?,
                ))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut state = self.lock_state();
        state.alerts = alerts;
        state.findings = findings;
        state.runs = runs;
        state.action_last_notification = throttles;
        state.next_alert_seq = state
            .next_alert_seq
            .max(root.get_u64("next_alert_seq").unwrap_or(0));
        state.monitors = monitors;
        state.workflows = workflows;
        for (kind, map) in resources {
            *state.resources_mut(kind) = map;
        }
        state.next_id = state.next_id.max(root.get_u64("next_id").unwrap_or(0));
        Ok(())
    }
}
