//! Roles, action groups and tenants every node serves, whatever is stored.
//!
//! They are never persisted and never change through the API. A stored entry with the same
//! name is shadowed by the static one.

use std::sync::OnceLock;

use serde_json::{Map, Value};

use crate::config_store::canonical_resource_kind;

fn parse(text: &str) -> Map<String, Value> {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// Static entries of a resource kind; empty for kinds that have none.
pub(crate) fn static_entries(kind: &str) -> &'static Map<String, Value> {
    static ROLES: OnceLock<Map<String, Value>> = OnceLock::new();
    static ACTION_GROUPS: OnceLock<Map<String, Value>> = OnceLock::new();
    static TENANTS: OnceLock<Map<String, Value>> = OnceLock::new();
    static NONE: OnceLock<Map<String, Value>> = OnceLock::new();
    match canonical_resource_kind(kind) {
        "roles" => ROLES.get_or_init(|| parse(include_str!("static_config/roles.json"))),
        "actiongroups" => {
            ACTION_GROUPS.get_or_init(|| parse(include_str!("static_config/actiongroups.json")))
        }
        "tenants" => TENANTS.get_or_init(|| parse(include_str!("static_config/tenants.json"))),
        _ => NONE.get_or_init(Map::new),
    }
}

/// Puts the static entries of `kind` into `collection`, replacing stored ones of the same name.
pub(crate) fn overlay_static(kind: &str, collection: &mut Value) {
    let statics = static_entries(kind);
    if statics.is_empty() {
        return;
    }
    if let Some(map) = collection.as_object_mut() {
        for (name, value) in statics {
            map.insert(name.clone(), value.clone());
        }
    }
}

/// Undoes [`overlay_static`]: puts back what `stored` holds under the names of static entries.
pub(crate) fn remove_static(kind: &str, stored: &Value, collection: &mut Value) {
    if let Some(map) = collection.as_object_mut() {
        for name in static_entries(kind).keys() {
            match stored.get(name) {
                Some(value) => map.insert(name.clone(), value.clone()),
                None => map.remove(name),
            };
        }
    }
}

/// Why `id` of `kind` may not be changed or deleted, given the stored collection.
pub(crate) fn immutable_reason(kind: &str, stored: &Value, id: &str) -> Option<String> {
    if static_entries(kind).contains_key(id) {
        return Some(format!("Resource '{id}' is static."));
    }
    let protected = matches!(
        canonical_resource_kind(kind),
        "roles" | "rolesmapping" | "actiongroups" | "tenants"
    );
    let reserved = protected
        && stored
            .get(id)
            .and_then(|entry| entry.get("reserved"))
            .and_then(Value::as_bool)
            == Some(true);
    reserved.then(|| format!("Resource '{id}' is reserved."))
}

/// First name whose entry differs between `before` and `after` and may not change.
pub(crate) fn first_immutable_change(kind: &str, before: &Value, after: &Value) -> Option<String> {
    let (before_map, after_map) = (before.as_object()?, after.as_object());
    let names = before_map
        .keys()
        .chain(after_map.into_iter().flat_map(Map::keys))
        .chain(static_entries(kind).keys());
    for name in names {
        let changed = before_map.get(name) != after_map.and_then(|map| map.get(name));
        if changed && let Some(reason) = immutable_reason(kind, before, name) {
            return Some(reason);
        }
    }
    None
}
