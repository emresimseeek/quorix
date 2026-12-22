//! User Behavior Insights (UBI) store initialization and `query_id` request/response tagging.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::json::RelJson;

/// Canonical UBI queries index/store name.
pub const UBI_QUERIES_INDEX: &str = "ubi_queries";

/// Canonical UBI events index/store name.
pub const UBI_EVENTS_INDEX: &str = "ubi_events";

/// Descriptor for a provisioned UBI store (`ubi_queries` or `ubi_events`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbiStoreDescriptor {
    /// Store index name (`ubi_queries` or `ubi_events`).
    pub index_name: String,
    /// Schema version string.
    pub schema_version: String,
    /// Creation timestamp (epoch milliseconds).
    pub created_at_ms: u64,
    /// Indexed field names mapped to OpenSearch field types.
    pub fields: BTreeMap<String, String>,
}

/// Recorded UBI query telemetry entry produced by the `ubi_request` / `ubi_response` helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbiQueryEvent {
    /// Correlation ID propagated via `ext.ubi.query_id`.
    pub query_id: String,
    /// User query text or serialized DSL summary.
    pub query: String,
    /// Optional client identifier.
    pub client_id: Option<String>,
    /// Optional application name.
    pub application: Option<String>,
    /// Epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Total hits returned by the query.
    pub hit_count: u64,
    /// Arbitrary caller-supplied attributes.
    pub query_attributes: BTreeMap<String, String>,
}

/// Outcome of `POST /_plugins/ubi/initialize`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbiInitResult {
    /// Whether `ubi_queries` and `ubi_events` were newly created (`false` when already initialized).
    pub created: bool,
    /// Provisioned `ubi_queries` descriptor.
    pub queries_store: UbiStoreDescriptor,
    /// Provisioned `ubi_events` descriptor.
    pub events_store: UbiStoreDescriptor,
}

#[derive(Debug, Default)]
struct UbiStoreInner {
    queries_store: Option<UbiStoreDescriptor>,
    events_store: Option<UbiStoreDescriptor>,
    recorded_queries: Vec<UbiQueryEvent>,
}

/// Thread-safe in-memory UBI store backing `POST /_plugins/ubi/initialize` and
/// search-pipeline `ubi_request` / `ubi_response` tagging helpers.
#[derive(Debug)]
pub struct UbiStore {
    inner: RwLock<UbiStoreInner>,
    seq: AtomicU64,
    max_recorded_queries: usize,
}

impl Default for UbiStore {
    fn default() -> Self {
        Self::new(10_000)
    }
}

impl UbiStore {
    /// Creates a new [`UbiStore`] retaining up to `max_recorded_queries` telemetry entries.
    #[must_use]
    pub fn new(max_recorded_queries: usize) -> Self {
        Self {
            inner: RwLock::new(UbiStoreInner::default()),
            seq: AtomicU64::new(1),
            max_recorded_queries: max_recorded_queries.max(1),
        }
    }

    /// Idempotently provisions `ubi_queries` and `ubi_events` store descriptors.
    #[must_use]
    pub fn initialize(&self) -> UbiInitResult {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = now_epoch_ms();
        let mut created = false;
        let queries_store = inner
            .queries_store
            .get_or_insert_with(|| {
                created = true;
                build_queries_descriptor(now)
            })
            .clone();
        let events_store = inner
            .events_store
            .get_or_insert_with(|| {
                created = true;
                build_events_descriptor(now)
            })
            .clone();
        UbiInitResult {
            created,
            queries_store,
            events_store,
        }
    }

    /// Returns `true` if both `ubi_queries` and `ubi_events` have been initialized.
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.queries_store.is_some() && inner.events_store.is_some()
    }

    /// Tags an incoming search request with a deterministic or caller-supplied `query_id`.
    #[must_use]
    pub fn ubi_request(
        &self,
        supplied_query_id: Option<&str>,
        query_text: &str,
        client_id: Option<&str>,
        application: Option<&str>,
        query_attributes: BTreeMap<String, String>,
    ) -> UbiQueryEvent {
        let query_id = ubi_request_tag(supplied_query_id, query_text, self.next_seq());
        UbiQueryEvent {
            query_id,
            query: query_text.to_owned(),
            client_id: client_id.map(str::to_owned),
            application: application.map(str::to_owned),
            timestamp_ms: now_epoch_ms(),
            hit_count: 0,
            query_attributes,
        }
    }

    /// Finalizes a UBI-tagged query response by recording `hit_count` and returning the
    /// `ext.ubi` JSON payload (`{ "ubi": { "query_id": "..." } }`).
    pub fn ubi_response(&self, mut event: UbiQueryEvent, hit_count: u64) -> RelJson {
        event.hit_count = hit_count;
        let query_id = event.query_id.clone();
        self.record_query(event);
        ubi_response_ext(&query_id)
    }

    /// Records a [`UbiQueryEvent`] in the bounded telemetry buffer.
    pub fn record_query(&self, event: UbiQueryEvent) {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.recorded_queries.len() >= self.max_recorded_queries {
            inner.recorded_queries.remove(0);
        }
        inner.recorded_queries.push(event);
    }

    /// Returns a snapshot of recorded UBI query telemetry entries.
    #[must_use]
    pub fn recorded_queries(&self) -> Vec<UbiQueryEvent> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.recorded_queries.clone()
    }

    /// Returns the number of recorded UBI query telemetry entries.
    #[must_use]
    pub fn recorded_query_count(&self) -> usize {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.recorded_queries.len()
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }
}

/// Returns the trimmed caller-supplied `query_id`, or generates a deterministic 16-hex-char ID
/// derived from `query_text` and `sequence` using FNV-1a 64-bit hashing.
#[must_use]
pub fn ubi_request_tag(supplied_query_id: Option<&str>, query_text: &str, sequence: u64) -> String {
    if let Some(id) = supplied_query_id.map(str::trim).filter(|s| !s.is_empty()) {
        return id.to_owned();
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in query_text.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for b in sequence.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("ubi-{hash:016x}")
}

/// Builds the OpenSearch `ext` JSON object carrying `ext.ubi.query_id`.
#[must_use]
pub fn ubi_response_ext(query_id: &str) -> RelJson {
    let mut ubi = RelJson::object();
    ubi.insert("query_id", RelJson::string(query_id));
    let mut ext = RelJson::object();
    ext.insert("ubi", ubi);
    ext
}

/// Converts a [`UbiInitResult`] into the OpenSearch 3.10.1 JSON response payload.
#[must_use]
pub fn ubi_init_to_json(result: &UbiInitResult) -> RelJson {
    let mut obj = RelJson::object();
    obj.insert("acknowledged", RelJson::Bool(true));
    obj.insert("created", RelJson::Bool(result.created));
    obj.insert(
        "indices",
        RelJson::Array(vec![
            descriptor_to_json(&result.queries_store),
            descriptor_to_json(&result.events_store),
        ]),
    );
    obj
}

fn descriptor_to_json(desc: &UbiStoreDescriptor) -> RelJson {
    let mut properties = RelJson::object();
    for (name, ty) in &desc.fields {
        let mut field = RelJson::object();
        field.insert("type", RelJson::string(ty));
        properties.insert(name, field);
    }
    let mut mappings = RelJson::object();
    mappings.insert("properties", properties);
    let mut obj = RelJson::object();
    obj.insert("index", RelJson::string(&desc.index_name));
    obj.insert("schema_version", RelJson::string(&desc.schema_version));
    obj.insert("created_at_ms", RelJson::u64(desc.created_at_ms));
    obj.insert("mappings", mappings);
    obj
}

fn build_queries_descriptor(created_at_ms: u64) -> UbiStoreDescriptor {
    let mut fields = BTreeMap::new();
    fields.insert("query_id".to_owned(), "keyword".to_owned());
    fields.insert("query".to_owned(), "text".to_owned());
    fields.insert("client_id".to_owned(), "keyword".to_owned());
    fields.insert("application".to_owned(), "keyword".to_owned());
    fields.insert("timestamp".to_owned(), "date".to_owned());
    fields.insert("query_attributes".to_owned(), "object".to_owned());
    fields.insert("query_response_id".to_owned(), "keyword".to_owned());
    fields.insert("query_response_hit_ids".to_owned(), "keyword".to_owned());
    UbiStoreDescriptor {
        index_name: UBI_QUERIES_INDEX.to_owned(),
        schema_version: "1.0.0".to_owned(),
        created_at_ms,
        fields,
    }
}

fn build_events_descriptor(created_at_ms: u64) -> UbiStoreDescriptor {
    let mut fields = BTreeMap::new();
    fields.insert("action_name".to_owned(), "keyword".to_owned());
    fields.insert("user_id".to_owned(), "keyword".to_owned());
    fields.insert("query_id".to_owned(), "keyword".to_owned());
    fields.insert("session_id".to_owned(), "keyword".to_owned());
    fields.insert("timestamp".to_owned(), "date".to_owned());
    fields.insert("message_type".to_owned(), "keyword".to_owned());
    fields.insert("message".to_owned(), "text".to_owned());
    fields.insert("event_attributes".to_owned(), "object".to_owned());
    UbiStoreDescriptor {
        index_name: UBI_EVENTS_INDEX.to_owned(),
        schema_version: "1.0.0".to_owned(),
        created_at_ms,
        fields,
    }
}

pub(crate) fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
