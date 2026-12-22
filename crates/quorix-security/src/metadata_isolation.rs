//! Metadata API isolation filters for FLS and cross-tenant/principal boundaries.
//!
//! Ensures unauthorized principals can never infer hidden field names/types from `_mapping` or
//! `_field_caps`, and never observe other tenants' active queries or unauthorized indices in
//! `_tasks`, `_cat/*`, `_stats`, or `_aliases`.

use std::collections::BTreeMap;

use quorix_common::{FlsPolicy, SecurityContext, Tenant};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::rbac::security_wildcard_match;

/// Metadata snapshot of an active cluster or node task returned by `GET /_tasks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskMetadataEntry {
    /// Unique task identifier (`node_id:task_number`).
    pub task_id: String,
    /// Node hosting the task.
    pub node_id: String,
    /// OpenSearch action name (e.g. `indices:data/read/search`).
    pub action: String,
    /// Username of the principal that initiated the task.
    pub principal: String,
    /// Multi-tenancy scope under which the task executes.
    pub tenant: Tenant,
    /// Target index names referenced by the task.
    pub target_indices: Vec<String>,
    /// Detailed task description (may contain query text).
    pub description: String,
}

/// Index metadata entry returned by `GET /_cat/indices` and related `_cat/*` APIs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatIndexEntry {
    /// Concrete index name.
    pub index: String,
    /// Multi-tenancy scope owning the index metadata.
    pub tenant: Tenant,
    /// Optional owning principal name for private/scoped resources.
    pub principal: Option<String>,
    /// Health indicator (`green`, `yellow`, `red`).
    pub health: String,
    /// Primary shard document count.
    pub docs_count: u64,
    /// Total store size in bytes.
    pub store_size_bytes: u64,
}

/// Returns `true` if `index` matches at least one authorized index glob pattern.
#[must_use]
pub fn is_index_authorized(index: &str, authorized_indices: &[String]) -> bool {
    authorized_indices
        .iter()
        .any(|pat| security_wildcard_match(pat, index))
}

/// Evaluates whether a dotted field path (e.g. `user.ssn`) is visible under `security.fls`.
///
/// Handles both plain and `~`-prefixed exclude patterns consistently with
/// [`crate::StreamingSourceProjector`].
#[must_use]
pub fn is_fls_field_visible(field_path: &str, security: &SecurityContext) -> bool {
    match &security.fls {
        FlsPolicy::Include(patterns) if patterns.iter().any(|p| p.starts_with('~')) => {
            let (excluded, included): (Vec<_>, Vec<_>) =
                patterns.iter().cloned().partition(|p| p.starts_with('~'));
            let excluded = excluded.iter().map(|p| p[1..].to_owned()).collect();
            FlsPolicy::Exclude(excluded).is_field_allowed(field_path)
                && FlsPolicy::Include(included).is_field_allowed(field_path)
        }
        FlsPolicy::Exclude(patterns) => FlsPolicy::Exclude(
            patterns
                .iter()
                .map(|p| p.strip_prefix('~').unwrap_or(p.as_str()).to_owned())
                .collect(),
        )
        .is_field_allowed(field_path),
        policy => policy.is_field_allowed(field_path),
    }
}

/// Strips FLS-excluded fields and nested `properties` entries from a `_mapping` or
/// `_mapping/field/*` JSON payload so unauthorized users cannot infer hidden field names or types.
///
/// Accepts either:
/// - A `properties` object directly (`{ "user": { "properties": { "ssn": { "type": "keyword" } } } }`), or
/// - A full mapping envelope containing `"mappings": { "properties": { ... } }` or per-index
///   wrappers (`{ "my-index": { "mappings": { "properties": { ... } } } }`).
#[must_use]
pub fn filter_mapping_fields(mapping: &Value, security: &SecurityContext) -> Value {
    if security.fls.is_unrestricted() {
        return mapping.clone();
    }

    let Some(obj) = mapping.as_object() else {
        return mapping.clone();
    };

    // Case 1: full mapping envelope with top-level "mappings"
    if let Some(mappings_val) = obj.get("mappings") {
        let mut out = obj.clone();
        out.insert(
            "mappings".to_owned(),
            filter_mappings_section(mappings_val, security),
        );
        return Value::Object(out);
    }

    // Case 2: direct mapping body with top-level "properties"
    if obj.contains_key("properties") {
        return filter_mappings_section(mapping, security);
    }

    // Case 3: per-index map `{ "<index>": { "mappings": { ... } } }`
    let is_per_index_map = !obj.is_empty()
        && obj
            .values()
            .all(|v| v.as_object().is_some_and(|m| m.contains_key("mappings")));
    if is_per_index_map {
        let mut out = Map::with_capacity(obj.len());
        for (idx, val) in obj {
            out.insert(idx.clone(), filter_mapping_fields(val, security));
        }
        return Value::Object(out);
    }

    // Case 4: raw properties map `{ "field": { "type": ... }, ... }`
    filter_properties_map(obj, "", security)
}

fn filter_mappings_section(section: &Value, security: &SecurityContext) -> Value {
    let Some(obj) = section.as_object() else {
        return section.clone();
    };
    let mut out = obj.clone();
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        out.insert(
            "properties".to_owned(),
            filter_properties_map(props, "", security),
        );
    }
    Value::Object(out)
}

fn filter_properties_map(
    props: &Map<String, Value>,
    prefix: &str,
    security: &SecurityContext,
) -> Value {
    let mut out = Map::new();
    for (field, def) in props {
        let full_path = if prefix.is_empty() {
            field.clone()
        } else {
            format!("{prefix}.{field}")
        };

        if let Some(def_obj) = def.as_object() {
            // If this field has nested properties, recurse first so Include("user.name") keeps
            // the enclosing "user" object while hiding "user.ssn".
            if let Some(nested_props) = def_obj.get("properties").and_then(Value::as_object) {
                let filtered_nested = filter_properties_map(nested_props, &full_path, security);
                let nested_non_empty = filtered_nested
                    .as_object()
                    .is_some_and(|map| !map.is_empty());

                if nested_non_empty {
                    let mut new_def = def_obj.clone();
                    new_def.insert("properties".to_owned(), filtered_nested);
                    out.insert(field.clone(), Value::Object(new_def));
                } else if is_fls_field_visible(&full_path, security) {
                    let mut new_def = def_obj.clone();
                    new_def.remove("properties");
                    if !new_def.is_empty() {
                        out.insert(field.clone(), Value::Object(new_def));
                    }
                }
                continue;
            }

            // Handle multi-fields (`fields`: { "keyword": { ... } }).
            if !is_fls_field_visible(&full_path, security) {
                continue;
            }
            if let Some(sub_fields) = def_obj.get("fields").and_then(Value::as_object) {
                let filtered_sub = filter_properties_map(sub_fields, &full_path, security);
                let mut new_def = def_obj.clone();
                if filtered_sub.as_object().is_some_and(|m| !m.is_empty()) {
                    new_def.insert("fields".to_owned(), filtered_sub);
                } else {
                    new_def.remove("fields");
                }
                out.insert(field.clone(), Value::Object(new_def));
                continue;
            }
        }

        if is_fls_field_visible(&full_path, security) {
            out.insert(field.clone(), def.clone());
        }
    }
    Value::Object(out)
}

/// Strips FLS-excluded field entries from a `_field_caps` JSON response so unauthorized users
/// cannot infer hidden field names, types, or capabilities.
///
/// Accepts either a full `_field_caps` response (`{ "indices": [...], "fields": { ... } }`) or a
/// raw `fields` map (`{ "user.ssn": { "keyword": { ... } } }`).
#[must_use]
pub fn filter_field_caps(field_caps: &Value, security: &SecurityContext) -> Value {
    if security.fls.is_unrestricted() {
        return field_caps.clone();
    }

    let Some(obj) = field_caps.as_object() else {
        return field_caps.clone();
    };

    if let Some(fields_obj) = obj.get("fields").and_then(Value::as_object) {
        let mut out = obj.clone();
        let mut filtered = Map::new();
        for (field, caps) in fields_obj {
            if is_fls_field_visible(field, security) {
                filtered.insert(field.clone(), caps.clone());
            }
        }
        out.insert("fields".to_owned(), Value::Object(filtered));
        return Value::Object(out);
    }

    let mut filtered = Map::new();
    for (field, caps) in obj {
        if is_fls_field_visible(field, security) {
            filtered.insert(field.clone(), caps.clone());
        }
    }
    Value::Object(filtered)
}

/// Filters `GET /_tasks` (including `?detailed`) entries for the calling principal and tenant.
///
/// Administrators (`is_admin == true`) observe all tasks. Non-administrators only observe tasks
/// initiated by their own `(principal, tenant)`.
#[must_use]
pub fn filter_tasks_for_principal<'a>(
    tasks: &'a [TaskMetadataEntry],
    security: &SecurityContext,
    is_admin: bool,
) -> Vec<&'a TaskMetadataEntry> {
    if is_admin {
        return tasks.iter().collect();
    }
    tasks
        .iter()
        .filter(|task| {
            task.principal == security.principal.username && task.tenant == security.tenant
        })
        .collect()
}

/// Filters `GET /_tasks` entries by `(principal, tenant)` AND authorized target index patterns.
#[must_use]
pub fn filter_tasks_for_principal_with_indices<'a>(
    tasks: &'a [TaskMetadataEntry],
    security: &SecurityContext,
    is_admin: bool,
    authorized_indices: &[String],
) -> Vec<&'a TaskMetadataEntry> {
    if is_admin {
        return tasks.iter().collect();
    }
    tasks
        .iter()
        .filter(|task| {
            task.principal == security.principal.username
                && task.tenant == security.tenant
                && task
                    .target_indices
                    .iter()
                    .all(|idx| is_index_authorized(idx, authorized_indices))
        })
        .collect()
}

/// Filters `_cat/indices` (and related `_cat/*`) entries strictly by `(principal, tenant,
/// authorized_indices)`.
#[must_use]
pub fn filter_cat_indices<'a>(
    entries: &'a [CatIndexEntry],
    security: &SecurityContext,
    is_admin: bool,
    authorized_indices: &[String],
) -> Vec<&'a CatIndexEntry> {
    if is_admin {
        return entries.iter().collect();
    }
    entries
        .iter()
        .filter(|entry| {
            let tenant_ok = entry.tenant == security.tenant;
            let principal_ok = match &entry.principal {
                Some(owner) => owner == &security.principal.username,
                None => true,
            };
            tenant_ok && principal_ok && is_index_authorized(&entry.index, authorized_indices)
        })
        .collect()
}

/// Filters `_stats` index entries by authorized index patterns (admins see all indices).
#[must_use]
pub fn filter_stats_indices<V: Clone>(
    indices: &BTreeMap<String, V>,
    security: &SecurityContext,
    is_admin: bool,
    authorized_indices: &[String],
) -> BTreeMap<String, V> {
    if is_admin {
        return indices.clone();
    }
    if security.principal.username.is_empty() && authorized_indices.is_empty() {
        return BTreeMap::new();
    }
    indices
        .iter()
        .filter(|(name, _)| is_index_authorized(name, authorized_indices))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Filters `_aliases` index entries by authorized index patterns (admins see all indices).
#[must_use]
pub fn filter_aliases<V: Clone>(
    aliases: &BTreeMap<String, V>,
    security: &SecurityContext,
    is_admin: bool,
    authorized_indices: &[String],
) -> BTreeMap<String, V> {
    if is_admin {
        return aliases.clone();
    }
    if security.principal.username.is_empty() && authorized_indices.is_empty() {
        return BTreeMap::new();
    }
    aliases
        .iter()
        .filter(|(name, _)| is_index_authorized(name, authorized_indices))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}
