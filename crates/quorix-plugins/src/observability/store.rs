//! In-memory store for OpenSearch 3.10.1 Observability saved objects.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::json::ObsJson;

/// Canonical saved object types supported by the Observability plugin.
pub const OBSERVABILITY_OBJECT_TYPES: &[&str] = &[
    "operationalPanel",
    "savedVisualization",
    "savedQuery",
    "savedMetric",
    "notebook",
    "timestamp",
    "application",
];

/// Returns `true` if `object_type` is one of the 7 supported Observability object types.
#[must_use]
pub fn is_valid_object_type(object_type: &str) -> bool {
    OBSERVABILITY_OBJECT_TYPES.contains(&object_type)
}

/// Stored Observability saved object record.
#[derive(Debug, Clone)]
pub struct ObservabilityObject {
    pub object_id: String,
    pub object_type: String,
    pub name: String,
    pub created_time_ms: u64,
    pub last_updated_time_ms: u64,
    pub tenant: String,
    pub payload: ObsJson,
}

impl ObservabilityObject {
    #[must_use]
    pub fn to_json(&self) -> ObsJson {
        let mut obj = ObsJson::object();
        obj.insert("objectId", ObsJson::string(self.object_id.as_str()));
        obj.insert("lastUpdatedTimeMs", ObsJson::u64(self.last_updated_time_ms));
        obj.insert("createdTimeMs", ObsJson::u64(self.created_time_ms));
        obj.insert("tenant", ObsJson::string(self.tenant.as_str()));
        obj.insert(self.object_type.clone(), self.payload.clone());
        obj
    }
}

/// Query filter for listing Observability saved objects.
#[derive(Debug, Clone, Default)]
pub struct ListObjectsFilter {
    pub object_type: Option<String>,
    pub name: Option<String>,
    pub from_index: usize,
    pub max_items: usize,
}

/// Local request counters exposed via `GET /_plugins/_observability/_local/stats`.
#[derive(Debug, Clone, Default)]
pub struct ObservabilityStats {
    pub object_count: u64,
    pub create_requests: u64,
    pub get_requests: u64,
    pub update_requests: u64,
    pub delete_requests: u64,
    pub list_requests: u64,
}

impl ObservabilityStats {
    #[must_use]
    pub fn to_json(&self) -> ObsJson {
        let mut obj = ObsJson::object();
        obj.insert("objectCount", ObsJson::u64(self.object_count));
        obj.insert("createRequests", ObsJson::u64(self.create_requests));
        obj.insert("getRequests", ObsJson::u64(self.get_requests));
        obj.insert("updateRequests", ObsJson::u64(self.update_requests));
        obj.insert("deleteRequests", ObsJson::u64(self.delete_requests));
        obj.insert("listRequests", ObsJson::u64(self.list_requests));
        obj
    }
}

#[derive(Default)]
struct StoreState {
    objects: BTreeMap<String, ObservabilityObject>,
    stats: ObservabilityStats,
}

/// Thread-safe in-memory engine backing Observability saved objects and local stats.
#[derive(Default)]
pub struct ObservabilityEngine {
    state: RwLock<StoreState>,
    next_id: AtomicU64,
}

impl ObservabilityEngine {
    /// Creates an empty [`ObservabilityEngine`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new saved object from a JSON payload containing one of the 7 object type keys.
    pub fn create_object(
        &self,
        body: &ObsJson,
        tenant: &str,
    ) -> Result<ObservabilityObject, String> {
        let (object_type, payload) = extract_object_type_and_payload(body)?;
        let object_id = match body.get_str("objectId") {
            Some(id) if !id.trim().is_empty() => id.to_owned(),
            _ => {
                let seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                format!("obs-{seq:08}")
            }
        };
        let name = extract_object_name(&payload);
        let now = now_ms();
        let record = ObservabilityObject {
            object_id: object_id.clone(),
            object_type,
            name,
            created_time_ms: now,
            last_updated_time_ms: now,
            tenant: tenant.to_owned(),
            payload,
        };
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.create_requests += 1;
        state.objects.insert(object_id, record.clone());
        state.stats.object_count = state.objects.len() as u64;
        Ok(record)
    }

    /// Returns a saved object by `object_id`.
    #[must_use]
    pub fn get_object(&self, object_id: &str) -> Option<ObservabilityObject> {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.get_requests += 1;
        state.objects.get(object_id).cloned()
    }

    /// Updates an existing saved object by `object_id`.
    pub fn update_object(
        &self,
        object_id: &str,
        body: &ObsJson,
    ) -> Result<ObservabilityObject, String> {
        let (object_type, payload) = extract_object_type_and_payload(body)?;
        let name = extract_object_name(&payload);
        let now = now_ms();
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.update_requests += 1;
        let Some(existing) = state.objects.get_mut(object_id) else {
            return Err(format!("Observability object [{object_id}] not found"));
        };
        existing.object_type = object_type;
        existing.name = name;
        existing.payload = payload;
        existing.last_updated_time_ms = now;
        Ok(existing.clone())
    }

    /// Deletes a single saved object by `object_id`. Returns `true` if deleted.
    pub fn delete_object(&self, object_id: &str) -> bool {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.delete_requests += 1;
        let removed = state.objects.remove(object_id).is_some();
        state.stats.object_count = state.objects.len() as u64;
        removed
    }

    /// Deletes multiple saved objects by ID. Returns a map of `id -> "OK" | "NOT_FOUND"`.
    pub fn delete_objects(&self, ids: &[String]) -> BTreeMap<String, &'static str> {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.delete_requests += 1;
        let mut status = BTreeMap::new();
        for id in ids {
            if state.objects.remove(id).is_some() {
                status.insert(id.clone(), "OK");
            } else {
                status.insert(id.clone(), "NOT_FOUND");
            }
        }
        state.stats.object_count = state.objects.len() as u64;
        status
    }

    /// Lists saved objects matching `filter`, returning `(total_hits, page_items)`.
    #[must_use]
    pub fn list_objects(&self, filter: &ListObjectsFilter) -> (usize, Vec<ObservabilityObject>) {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.list_requests += 1;
        let name_needle = filter.name.as_deref().map(str::to_ascii_lowercase);
        let matched: Vec<ObservabilityObject> = state
            .objects
            .values()
            .filter(|obj| {
                if let Some(ref ty) = filter.object_type
                    && obj.object_type != *ty
                {
                    return false;
                }
                if let Some(ref needle) = name_needle
                    && !obj.name.to_ascii_lowercase().contains(needle)
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect();
        let total = matched.len();
        let max_items = if filter.max_items == 0 {
            1000
        } else {
            filter.max_items
        };
        let page = matched
            .into_iter()
            .skip(filter.from_index)
            .take(max_items)
            .collect();
        (total, page)
    }

    /// Returns a snapshot of local stats.
    #[must_use]
    pub fn local_stats(&self) -> ObservabilityStats {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.clone()
    }
}

fn extract_object_type_and_payload(body: &ObsJson) -> Result<(String, ObsJson), String> {
    let Some(map) = body.as_object() else {
        return Err("observability object body must be a JSON object".to_owned());
    };
    for &ty in OBSERVABILITY_OBJECT_TYPES {
        if let Some(payload) = map.get(ty) {
            return Ok((ty.to_owned(), payload.clone()));
        }
    }
    Err(format!(
        "observability object must contain one of {OBSERVABILITY_OBJECT_TYPES:?}"
    ))
}

fn extract_object_name(payload: &ObsJson) -> String {
    payload
        .get_str("name")
        .or_else(|| payload.get_str("title"))
        .unwrap_or("")
        .to_owned()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
