//! Durable form of the alerting definitions: monitors, workflows, destinations and email lists.

use super::{AlertingEngine, ResourceKind, StoredResource};
use crate::alerting::json::{JsonValue, parse_json};
use crate::alerting::monitor::{Monitor, Workflow};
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
            entry.insert(
                "creator",
                JsonValue::string(creator_to_text(&workflow.creator)),
            );
            workflows.push(entry);
        }
        let mut root = JsonValue::object();
        root.insert("next_id", JsonValue::u64(state.next_id));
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
            let mut monitor = Monitor::from_request(
                source.get_str("id"),
                source,
                &creator,
                source.get_u64("last_updated_time_ms").unwrap_or(0),
            )?;
            monitor.seq_no = source.get_u64("seq_no").unwrap_or(0);
            monitor.primary_term = source.get_u64("primary_term").unwrap_or(1);
            monitors.insert(monitor.id.clone(), monitor);
        }
        let mut workflows = std::collections::BTreeMap::new();
        for entry in list("workflows")? {
            let creator = creator_from_text(entry.get_str("creator").unwrap_or_default())?;
            let source = entry
                .get("workflow")
                .ok_or("workflow entry without [workflow]")?;
            let mut workflow = Workflow::from_request(
                source.get_str("id"),
                source,
                &creator,
                source.get_u64("last_updated_time_ms").unwrap_or(0),
            )?;
            workflow.seq_no = source.get_u64("seq_no").unwrap_or(0);
            workflow.primary_term = source.get_u64("primary_term").unwrap_or(1);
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
        let mut state = self.lock_state();
        state.monitors = monitors;
        state.workflows = workflows;
        for (kind, map) in resources {
            *state.resources_mut(kind) = map;
        }
        state.next_id = state.next_id.max(root.get_u64("next_id").unwrap_or(0));
        Ok(())
    }
}
