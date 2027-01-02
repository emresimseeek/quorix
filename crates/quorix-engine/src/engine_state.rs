//! Plain node-level state types and narrow upward hook traits held by [`SingleNodeEngine`].
//!
//! Types here carry zero HTTP handler code so the engine can move below handler crates without
//! cycles or untyped `dyn Any` bags.

#![deny(unsafe_code)]

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use quorix_common::{OsRng, QuorixError, QuorixResult, QuorixRng, Tenant};
use quorix_search::SortValue;
use serde::{Deserialize, Serialize};

/// Registered k-NN model metadata returned by `_plugins/_knn/models/*` endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnnModelRecord {
    /// Unique model identifier.
    pub model_id: String,
    /// Model lifecycle state (`"created"`, `"training"`, `"failed"`).
    pub state: String,
    /// Optional human-readable description.
    pub description: String,
    /// Distance space type (`"l2"`, `"cosinesimil"`, `"innerproduct"`, etc.).
    pub space_type: String,
    /// Vector dimension.
    pub dimension: u32,
    /// Method / encoder algorithm (`"ivf"`, `"pq"`, `"rabitq"`, `"hnsw"`).
    pub method_name: String,
    /// Underlying engine (`"quorix"`, `"faiss"`, `"lucene"`, `"nmslib"`).
    pub engine: String,
    /// Training index name.
    pub training_index: String,
    /// Training vector field name.
    pub training_field: String,
    /// Creation timestamp (epoch milliseconds).
    pub timestamp_ms: u64,
    /// Optional serialized model size in bytes.
    pub model_blob_size_in_bytes: u64,
}

/// Stored script record held by [`SingleNodeEngine`](crate::engine::SingleNodeEngine).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredScriptRecord {
    /// Stored script identifier.
    pub id: String,
    /// Script language (`"painless"`).
    pub lang: String,
    /// Painless source text.
    pub source: String,
    /// Optional context bound at storage time (`PUT /_scripts/{id}/{context}`).
    pub context: Option<quorix_search::quorix_painless::ScriptContext>,
    /// Compiler options (`content_type` of a search template).
    pub options: std::collections::BTreeMap<String, String>,
}

/// Atomic node-level counters backing `GET /_plugins/_neural/stats`.
#[derive(Debug, Default)]
pub struct NeuralStats {
    /// Number of searches containing at least one `neural` query clause.
    pub neural_query_requests: std::sync::atomic::AtomicU64,
    /// Number of searches containing at least one `neural_sparse` query clause.
    pub neural_sparse_query_requests: std::sync::atomic::AtomicU64,
    /// Number of searches containing at least one `hybrid` query clause.
    pub hybrid_query_requests: std::sync::atomic::AtomicU64,
    /// Number of `normalization-processor` executions in search pipelines.
    pub normalization_processor_executions: std::sync::atomic::AtomicU64,
    /// Number of `score-ranker-processor` executions in search pipelines.
    pub score_ranker_processor_executions: std::sync::atomic::AtomicU64,
    /// Number of text-only embedding invocations emitted by `neural` rewrites.
    pub text_embedding_requests: std::sync::atomic::AtomicU64,
    /// Number of image-only embedding invocations emitted by `neural` rewrites.
    pub image_embedding_requests: std::sync::atomic::AtomicU64,
    /// Number of multimodal embedding invocations emitted by `neural` rewrites.
    pub multimodal_embedding_requests: std::sync::atomic::AtomicU64,
}

/// Consistent point-in-time snapshot of [`NeuralStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NeuralStatsSnapshot {
    /// Number of searches containing at least one `neural` query clause.
    pub neural_query_requests: u64,
    /// Number of searches containing at least one `neural_sparse` query clause.
    pub neural_sparse_query_requests: u64,
    /// Number of searches containing at least one `hybrid` query clause.
    pub hybrid_query_requests: u64,
    /// Number of `normalization-processor` executions in search pipelines.
    pub normalization_processor_executions: u64,
    /// Number of `score-ranker-processor` executions in search pipelines.
    pub score_ranker_processor_executions: u64,
    /// Number of text-only embedding invocations emitted by `neural` rewrites.
    pub text_embedding_requests: u64,
    /// Number of image-only embedding invocations emitted by `neural` rewrites.
    pub image_embedding_requests: u64,
    /// Number of multimodal embedding invocations emitted by `neural` rewrites.
    pub multimodal_embedding_requests: u64,
}

impl NeuralStats {
    /// Returns a relaxed snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> NeuralStatsSnapshot {
        use std::sync::atomic::Ordering;
        NeuralStatsSnapshot {
            neural_query_requests: self.neural_query_requests.load(Ordering::Relaxed),
            neural_sparse_query_requests: self.neural_sparse_query_requests.load(Ordering::Relaxed),
            hybrid_query_requests: self.hybrid_query_requests.load(Ordering::Relaxed),
            normalization_processor_executions: self
                .normalization_processor_executions
                .load(Ordering::Relaxed),
            score_ranker_processor_executions: self
                .score_ranker_processor_executions
                .load(Ordering::Relaxed),
            text_embedding_requests: self.text_embedding_requests.load(Ordering::Relaxed),
            image_embedding_requests: self.image_embedding_requests.load(Ordering::Relaxed),
            multimodal_embedding_requests: self
                .multimodal_embedding_requests
                .load(Ordering::Relaxed),
        }
    }

    /// Records embedding call counts from a [`quorix_query::NeuralRewriteStats`] pass.
    pub fn record_rewrite(&self, stats: quorix_query::NeuralRewriteStats) {
        use std::sync::atomic::Ordering;
        if stats.text_embeddings > 0 {
            self.text_embedding_requests
                .fetch_add(stats.text_embeddings as u64, Ordering::Relaxed);
        }
        if stats.image_embeddings > 0 {
            self.image_embedding_requests
                .fetch_add(stats.image_embeddings as u64, Ordering::Relaxed);
        }
        if stats.multimodal_embeddings > 0 {
            self.multimodal_embedding_requests
                .fetch_add(stats.multimodal_embeddings as u64, Ordering::Relaxed);
        }
    }

    /// Scans `query` and increments `neural_query_requests`, `neural_sparse_query_requests`,
    /// and `hybrid_query_requests` when the corresponding query nodes are present.
    pub fn record_query_presence(&self, query: &quorix_query::Query) {
        use std::sync::atomic::Ordering;
        let mut flags = NeuralQueryFlags::default();
        collect_query_flags(query, &mut flags);
        if flags.has_neural {
            self.neural_query_requests.fetch_add(1, Ordering::Relaxed);
        }
        if flags.has_neural_sparse {
            self.neural_sparse_query_requests
                .fetch_add(1, Ordering::Relaxed);
        }
        if flags.has_hybrid {
            self.hybrid_query_requests.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Increments `normalization_processor_executions`.
    pub fn record_normalization_processor(&self) {
        self.normalization_processor_executions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Increments `score_ranker_processor_executions`.
    pub fn record_score_ranker_processor(&self) {
        self.score_ranker_processor_executions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl NeuralStatsSnapshot {
    /// Looks up a counter snapshot by canonical stat name.
    #[must_use]
    pub fn value_for(&self, stat: &str) -> Option<u64> {
        match stat {
            "neural_query_requests" => Some(self.neural_query_requests),
            "neural_sparse_query_requests" => Some(self.neural_sparse_query_requests),
            "hybrid_query_requests" => Some(self.hybrid_query_requests),
            "normalization_processor_executions" => Some(self.normalization_processor_executions),
            "score_ranker_processor_executions" => Some(self.score_ranker_processor_executions),
            "text_embedding_requests" => Some(self.text_embedding_requests),
            "image_embedding_requests" => Some(self.image_embedding_requests),
            "multimodal_embedding_requests" => Some(self.multimodal_embedding_requests),
            _ => None,
        }
    }
}

#[derive(Default)]
struct NeuralQueryFlags {
    has_neural: bool,
    has_neural_sparse: bool,
    has_hybrid: bool,
}

fn collect_query_flags(query: &quorix_query::Query, flags: &mut NeuralQueryFlags) {
    use quorix_query::Query;
    match query {
        Query::Neural(q) => {
            flags.has_neural = true;
            if let Some(f) = q.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        Query::NeuralSparse(_) => {
            flags.has_neural_sparse = true;
        }
        Query::Hybrid(q) => {
            flags.has_hybrid = true;
            for sub in &q.queries {
                collect_query_flags(sub, flags);
            }
            if let Some(f) = q.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        Query::Bool(b) => {
            for c in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                collect_query_flags(c, flags);
            }
        }
        Query::ConstantScore(cs) => collect_query_flags(&cs.filter, flags),
        Query::Boosting(b) => {
            collect_query_flags(&b.positive, flags);
            collect_query_flags(&b.negative, flags);
        }
        Query::DisMax(dm) => {
            for c in &dm.queries {
                collect_query_flags(c, flags);
            }
        }
        Query::FunctionScore(fs) => {
            collect_query_flags(&fs.query, flags);
            for func in &fs.functions {
                if let Some(ref f) = func.filter {
                    collect_query_flags(f, flags);
                }
            }
        }
        Query::Pinned(p) => collect_query_flags(&p.organic, flags),
        Query::Nested(n) => collect_query_flags(&n.query, flags),
        Query::HasChild(hc) => collect_query_flags(&hc.query, flags),
        Query::HasParent(hp) => collect_query_flags(&hp.query, flags),
        Query::Knn(k) => {
            if let Some(f) = k.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        _ => {}
    }
}

/// Result of a decommission awareness status query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecommissionAwarenessStatus {
    /// Awareness attribute name.
    pub attribute_name: String,
    /// Decommissioned values for this attribute.
    pub decommissioned_values: Vec<String>,
    /// `"COMPLETED"` when values are decommissioned, otherwise `"NOT_STARTED"`.
    pub status: &'static str,
}

/// Thread-safe auxiliary cluster admin state shared by the HTTP handlers.
#[derive(Debug, Default)]
pub struct ClusterAdminState {
    decommission:
        std::sync::RwLock<std::collections::BTreeMap<String, std::collections::BTreeSet<String>>>,
    weighted_routing: std::sync::RwLock<
        std::collections::BTreeMap<String, std::collections::BTreeMap<String, f64>>,
    >,
}

impl ClusterAdminState {
    /// Creates empty auxiliary cluster admin state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks an awareness attribute value as decommissioned.
    pub fn decommission_awareness_attribute(
        &self,
        attribute: &str,
        value: &str,
    ) -> quorix_common::QuorixResult<()> {
        if attribute.trim().is_empty() || value.trim().is_empty() {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason:
                    "[awareness_attribute_name] and [awareness_attribute_value] must not be empty"
                        .to_owned(),
            });
        }
        let mut guard = self.decommission.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(attribute.to_owned())
            .or_default()
            .insert(value.to_owned());
        Ok(())
    }

    /// Returns decommission awareness status for `attribute`.
    #[must_use]
    pub fn decommission_status(&self, attribute: &str) -> DecommissionAwarenessStatus {
        let guard = self.decommission.read().unwrap_or_else(|e| e.into_inner());
        let values: Vec<String> = guard
            .get(attribute)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();
        let status = if values.is_empty() {
            "NOT_STARTED"
        } else {
            "COMPLETED"
        };
        DecommissionAwarenessStatus {
            attribute_name: attribute.to_owned(),
            decommissioned_values: values,
            status,
        }
    }

    /// Clears decommission awareness state for one attribute (or all when `None`).
    pub fn clear_decommission_awareness(&self, attribute: Option<&str>) -> usize {
        let mut guard = self.decommission.write().unwrap_or_else(|e| e.into_inner());
        if let Some(attr) = attribute {
            return guard.remove(attr).map_or(0, |set| set.len());
        }
        let count = guard.len();
        guard.clear();
        count
    }

    /// Stores weighted routing weights for an awareness attribute.
    pub fn set_weighted_routing(
        &self,
        attribute: &str,
        weights: std::collections::BTreeMap<String, f64>,
    ) {
        let mut guard = self
            .weighted_routing
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(attribute.to_owned(), weights);
    }

    /// Returns weighted routing weights for an awareness attribute.
    #[must_use]
    pub fn weighted_routing(&self, attribute: &str) -> std::collections::BTreeMap<String, f64> {
        self.weighted_routing
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(attribute)
            .cloned()
            .unwrap_or_default()
    }

    /// Clears weighted routing weights for one attribute or all attributes.
    pub fn clear_weighted_routing(&self, attribute: Option<&str>) -> usize {
        let mut guard = self
            .weighted_routing
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(attr) = attribute {
            return usize::from(guard.remove(attr).is_some());
        }
        let count = guard.len();
        guard.clear();
        count
    }
}

/// Adjustable clock used by the live ISM engine so tests can deterministically advance time.
#[derive(Debug)]
pub struct SingleNodeIsmClock {
    base: quorix_common::SystemClock,
    offset_ms: std::sync::atomic::AtomicU64,
}

impl SingleNodeIsmClock {
    /// Creates a real-time clock with zero simulated offset.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base: quorix_common::SystemClock::new(),
            offset_ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Advances the simulated clock by `delta_ms` milliseconds.
    pub fn advance_ms(&self, delta_ms: u64) {
        let _ = self.offset_ms.try_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |current| Some(current.saturating_add(delta_ms)),
        );
    }
}

impl Default for SingleNodeIsmClock {
    fn default() -> Self {
        Self::new()
    }
}

impl quorix_common::QuorixClock for SingleNodeIsmClock {
    fn now_unix_ms(&self) -> u64 {
        self.base
            .now_unix_ms()
            .saturating_add(self.offset_ms.load(std::sync::atomic::Ordering::SeqCst))
    }

    fn now_unix_nanos(&self) -> u128 {
        u128::from(self.now_unix_ms()).saturating_mul(1_000_000)
    }

    fn monotonic_nanos(&self) -> u64 {
        self.base.monotonic_nanos().saturating_add(
            self.offset_ms
                .load(std::sync::atomic::Ordering::SeqCst)
                .saturating_mul(1_000_000),
        )
    }
}

/// Contexts that a node holds at the same time. Each one keeps segments alive.
pub const MAX_CONTEXTS: usize = 1024;

/// Contexts of query steps that wait for their fetch step.
///
/// A context belongs to the user and the node that opened it. It is gone after the fetch, or
/// after its time, so that a node that dies leaves no segments held.
#[derive(Debug)]
pub struct Contexts<T> {
    held: Mutex<hashbrown::HashMap<u128, Held<T>>>,
}

#[derive(Debug)]
struct Held<T> {
    user: String,
    tenant: Tenant,
    security_epoch: u64,
    node: String,
    expires: Instant,
    value: T,
}

impl<T> Default for Contexts<T> {
    fn default() -> Self {
        Self {
            held: Mutex::new(hashbrown::HashMap::new()),
        }
    }
}

/// Identity and cluster scope that owns a held search context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOwner<'a> {
    /// Authenticated username.
    pub user: &'a str,
    /// Multi-tenancy scope.
    pub tenant: &'a Tenant,
    /// Security epoch at query time.
    pub security_epoch: u64,
    /// Peer node id that opened the context.
    pub node: &'a str,
}

impl<T> Contexts<T> {
    fn lock(&self) -> MutexGuard<'_, hashbrown::HashMap<u128, Held<T>>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Holds `value` until it is taken or `keep` has passed. Returns its id.
    ///
    /// # Errors
    ///
    /// The node holds as many contexts as it may.
    pub fn open(
        &self,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
        value: T,
    ) -> QuorixResult<String> {
        let mut bytes = [0u8; 16];
        OsRng::new().fill_bytes(&mut bytes);
        let id = u128::from_le_bytes(bytes);
        let expired;
        {
            let mut held = self.lock();
            expired = take_expired(&mut held, now);
            if held.len() >= MAX_CONTEXTS {
                return Err(QuorixError::RejectedExecution {
                    reason: format!(
                        "too many open search contexts on this node, the limit is [{MAX_CONTEXTS}]"
                    ),
                });
            }
            held.insert(
                id,
                Held {
                    user: owner.user.to_owned(),
                    tenant: owner.tenant.clone(),
                    security_epoch: owner.security_epoch,
                    node: owner.node.to_owned(),
                    expires: now + keep,
                    value,
                },
            );
        }
        // Segments are let go outside the lock.
        drop(expired);
        Ok(format!("{id:032x}"))
    }

    /// Takes the context `id` of `owner` out.
    ///
    /// # Errors
    ///
    /// There is no such context; the answer is the same when it belongs to somebody else or the
    /// security epoch or tenant changed.
    pub fn take(&self, id: &str, owner: ContextOwner<'_>, now: Instant) -> QuorixResult<T> {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            reason: format!("No search context found for id [{id}]"),
            resource_id: id.to_owned(),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let owned = held.get(&number).is_some_and(|h| {
            h.user == owner.user
                && h.tenant == *owner.tenant
                && h.security_epoch == owner.security_epoch
                && h.node == owner.node
                && h.expires > now
        });
        if !owned {
            return Err(missing());
        }
        held.remove(&number).map(|h| h.value).ok_or_else(missing)
    }

    /// Returns a clone of context `id` owned by `owner` and extends its expiry by `keep`.
    pub fn get_checked(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
    ) -> QuorixResult<T>
    where
        T: Clone,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            reason: format!("No search context found for id [{id}]"),
            resource_id: id.to_owned(),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
            || entry.expires <= now
        {
            return Err(missing());
        }
        entry.expires = now + keep;
        Ok(entry.value.clone())
    }

    /// Holds `value` until it is taken or `keep` has passed, enforcing `max_open` against
    /// `already_open + self.len()`. Returns its unguessable 128-bit hex key.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::RejectedExecution`] if the combined count reaches `max_open`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_limit(
        &self,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
        already_open: usize,
        max_open: usize,
        limit_msg: impl FnOnce(usize) -> String,
        value: T,
    ) -> QuorixResult<String> {
        let mut bytes = [0u8; 16];
        OsRng::new().fill_bytes(&mut bytes);
        let id = u128::from_le_bytes(bytes);
        let expired;
        {
            let mut held = self.lock();
            expired = take_expired(&mut held, now);
            if already_open.saturating_add(held.len()) >= max_open {
                drop(held);
                drop(expired);
                return Err(QuorixError::RejectedExecution {
                    reason: limit_msg(max_open),
                });
            }
            held.insert(
                id,
                Held {
                    user: owner.user.to_owned(),
                    tenant: owner.tenant.clone(),
                    security_epoch: owner.security_epoch,
                    node: owner.node.to_owned(),
                    expires: now + keep,
                    value,
                },
            );
        }
        drop(expired);
        Ok(format!("{id:032x}"))
    }

    /// Returns a clone of context `id` after verifying `owner`, optionally extending its expiry.
    /// Missing or expired IDs return `404 ResourceNotFound`; owner mismatches return `403 Forbidden`
    /// without removing or extending the context.
    pub fn get_checked_auth(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        keep: Option<Duration>,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<T>
    where
        T: Clone,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        if let Some(dur) = keep {
            entry.expires = now + dur;
        }
        Ok(entry.value.clone())
    }

    /// Extends the expiry of context `id` (and updates `value` via `update`) after verifying
    /// `owner`. Missing/expired IDs return `404`; owner mismatches return `403`.
    pub fn update_checked_auth<F>(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        now: Instant,
        resource: &str,
        update: F,
    ) -> QuorixResult<()>
    where
        F: FnOnce(&mut T) -> Option<Duration>,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        if let Some(dur) = update(&mut entry.value) {
            entry.expires = now + dur;
        }
        Ok(())
    }

    /// Removes and returns context `id` after verifying `owner`. Missing/expired IDs return
    /// `404 ResourceNotFound`; owner mismatches return `403 Forbidden` without removing it.
    pub fn take_checked_auth(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<T> {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let Some(entry) = held.get(&number) else {
            return Err(missing());
        };
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        held.remove(&number).map(|h| h.value).ok_or_else(missing)
    }

    /// Sweeps expired contexts and drains all remaining ones if `allow_all` is `true` or every
    /// active entry matches `owner`. Otherwise returns `403 Forbidden` without removing anything.
    pub fn take_all_authorized(
        &self,
        owner: ContextOwner<'_>,
        allow_all: bool,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<Vec<T>> {
        self.take_all_matching_authorized(owner, allow_all, now, resource, |_| true)
    }

    /// Sweeps expired contexts and drains entries matching `pred` if `allow_all` is `true` or
    /// every matching entry belongs to `owner`. Returns `403 Forbidden` without removing anything
    /// if a matching entry belongs to another owner.
    pub fn take_all_matching_authorized<F>(
        &self,
        owner: ContextOwner<'_>,
        allow_all: bool,
        now: Instant,
        resource: &str,
        mut pred: F,
    ) -> QuorixResult<Vec<T>>
    where
        F: FnMut(&T) -> bool,
    {
        let mut held = self.lock();
        let expired = take_expired(&mut held, now);
        if !allow_all
            && let Some((&id, _)) = held.iter().find(|(_, entry)| {
                pred(&entry.value)
                    && (entry.user != owner.user
                        || entry.tenant != *owner.tenant
                        || entry.security_epoch != owner.security_epoch
                        || entry.node != owner.node)
            })
        {
            drop(held);
            drop(expired);
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete {resource} [{id:032x}]",
                    owner.user, owner.tenant
                ),
            });
        }
        let out = held
            .extract_if(|_, entry| pred(&entry.value))
            .map(|(_, h)| h.value)
            .collect();
        drop(held);
        drop(expired);
        Ok(out)
    }

    /// Frees the contexts whose time has passed.
    pub fn sweep(&self, now: Instant) {
        let expired = take_expired(&mut self.lock(), now);
        drop(expired);
    }

    /// Removes and returns all currently held contexts.
    pub fn take_all(&self) -> Vec<T> {
        let mut held = self.lock();
        held.drain().map(|(_, h)| h.value).collect()
    }

    /// Contexts held now.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether none is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn take_expired<T>(held: &mut hashbrown::HashMap<u128, Held<T>>, now: Instant) -> Vec<Held<T>> {
    held.extract_if(|_, h| h.expires <= now)
        .map(|(_, h)| h)
        .collect()
}

/// Narrow upward hook invoked by [`SingleNodeEngine::run_scheduled_jobs`](crate::engine::SingleNodeEngine::run_scheduled_jobs)
/// to execute scheduled alerting, workflow, and anomaly-detector rounds.
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub trait ScheduledJobsHook: Send + Sync {
    /// Executes all scheduled jobs due at `now_ms`.
    fn run_due(&self, engine: &std::sync::Arc<crate::engine::SingleNodeEngine>, now_ms: u64);
}

/// Fields and terms whose statistics must be aggregated across nodes for `dfs_query_then_fetch`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DfsNeeds {
    /// Field names whose collection statistics are needed.
    #[serde(default)]
    pub fields: Vec<String>,
    /// `(field, raw_term_bytes)` pairs whose document/term frequencies are needed.
    #[serde(default)]
    pub terms: Vec<(String, Vec<u8>)>,
}

/// A sort value with every bit kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WireValue {
    /// Score, as bits.
    S(u32),
    /// Document number.
    D(u32),
    /// Cross-shard document ordinal (`_shard_doc`).
    SD(i64),
    /// Signed integer.
    I(i64),
    /// Unsigned integer.
    U(u64),
    /// Float, as bits.
    F(u64),
    /// Boolean.
    B(bool),
    /// Keyword.
    K(String),
    /// No value.
    M,
}

impl From<&SortValue> for WireValue {
    fn from(value: &SortValue) -> Self {
        match value {
            SortValue::Score(v) => Self::S(v.to_bits()),
            SortValue::Doc(v) => Self::D(*v),
            SortValue::ShardDoc(v) => Self::SD(*v),
            SortValue::I64(v) => Self::I(*v),
            SortValue::U64(v) => Self::U(*v),
            SortValue::F64(v) => Self::F(v.to_bits()),
            SortValue::Bool(v) => Self::B(*v),
            SortValue::Keyword(v) => Self::K(v.clone()),
            SortValue::Missing => Self::M,
        }
    }
}

impl From<WireValue> for SortValue {
    fn from(value: WireValue) -> Self {
        match value {
            WireValue::S(v) => Self::Score(f32::from_bits(v)),
            WireValue::D(v) => Self::Doc(v),
            WireValue::SD(v) => Self::ShardDoc(v),
            WireValue::I(v) => Self::I64(v),
            WireValue::U(v) => Self::U64(v),
            WireValue::F(v) => Self::F64(f64::from_bits(v)),
            WireValue::B(v) => Self::Bool(v),
            WireValue::K(v) => Self::Keyword(v),
            WireValue::M => Self::Missing,
        }
    }
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

/// One hit of the query step.
#[derive(Debug, Serialize, Deserialize)]
pub struct WireHit {
    /// Index of the hit.
    pub index: String,
    /// Physical shard unit of the hit (omitted when `0` for whole indices).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub shard: u32,
    /// Score, as bits.
    pub score: u32,
    /// Sort values.
    pub sort: Vec<WireValue>,
    /// Group of a collapsed search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Vec<u8>>,
}

/// Suggestions produced by one node during a query step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuggestStepReply {
    /// Suggestions keyed by suggester name.
    pub suggest: std::collections::BTreeMap<String, Vec<quorix_search::SuggestResultEntry>>,
    /// Phrase suggester cutoffs keyed by suggester name.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub cutoffs: std::collections::BTreeMap<String, f64>,
    /// Pre-projected `_source` JSON objects for completion hits, keyed by `index\0id`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub sources: std::collections::BTreeMap<String, String>,
}

/// Raw hit from one sub-query of a `hybrid` search, returned before global normalization and
/// fusion on the coordinating node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSubHit {
    /// Index name of the hit.
    pub index: String,
    /// Physical shard unit of the hit (omitted when `0` for whole indices).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub shard: u32,
    /// Raw sub-query score, as `f64` bits.
    pub score: u64,
    /// Slot in the data node's held candidates list (deduplication key within the node).
    pub candidate: u32,
    /// Sort values aligned with the request sort (populated once per candidate when sorting).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<WireValue>,
    /// Collapse group key bytes (populated once per candidate when collapsing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Vec<u8>>,
}

/// Error returned while fetching primary shard stats across the cluster.
#[derive(Debug)]
pub enum PrimaryStatsError {
    /// At least one expected primary shard is missing or not yet opened.
    MissingPrimary(QuorixError),
    /// Another transport, timeout, or stats failure occurred.
    Other(QuorixError),
}

impl PrimaryStatsError {
    /// Extracts the underlying [`QuorixError`].
    #[must_use]
    pub fn into_error(self) -> QuorixError {
        match self {
            Self::MissingPrimary(err) | Self::Other(err) => err,
        }
    }
}

/// One entry of `action.auto_create_index`: the pattern and whether it allows the creation.
type AutoCreateRule = (String, bool);

/// The value of `action.auto_create_index`.
pub enum AutoCreate {
    /// Boolean enable/disable value.
    Enabled(bool),
    /// Ordered `(pattern, allow)` rules.
    Patterns(Vec<AutoCreateRule>),
}

/// Validates a raw `action.auto_create_index` setting value (`true`, `false`, or pattern list).
pub fn parse_auto_create_value(value: &str) -> QuorixResult<()> {
    parse_auto_create(value).map(|_| ())
}

/// Parses `action.auto_create_index` into [`AutoCreate`].
pub fn parse_auto_create(value: &str) -> QuorixResult<AutoCreate> {
    match value {
        "true" => return Ok(AutoCreate::Enabled(true)),
        "false" => return Ok(AutoCreate::Enabled(false)),
        _ => {}
    }
    let mut pieces: Vec<&str> = value.split(',').collect();
    if value.is_empty() {
        pieces.clear();
    }
    let mut rules = Vec::new();
    for piece in pieces {
        let pattern = piece.trim();
        if pattern.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Can't parse [{value}] for setting [action.auto_create_index] must be either \
                     [true, false, or a comma separated list of index patterns]"
                ),
            });
        }
        let rule = match pattern.as_bytes()[0] {
            sign @ (b'-' | b'+') => {
                if pattern.len() == 1 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Can't parse [{value}] for setting [action.auto_create_index] must \
                             contain an index name after [{}]",
                            char::from(sign)
                        ),
                    });
                }
                (pattern[1..].to_owned(), sign == b'+')
            }
            _ => (pattern.to_owned(), true),
        };
        rules.push(rule);
    }
    Ok(AutoCreate::Patterns(rules))
}

/// One entry of the `fields` array: a field name or pattern and an optional format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldAndFormat {
    pub field: String,
    pub format: Option<String>,
}

static NEXT_ENGINE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Monotonic identifier for a [`SingleNodeEngine`](crate::engine::SingleNodeEngine) instance.
///
/// Upper-layer modules store handler-typed per-engine state keyed by [`Self::id`] without
/// erasing types behind `dyn Any`. Dropping the instance invokes the optional release callback
/// registered at startup so multi-engine tests never retain stale entries.
pub struct EngineInstance {
    id: u64,
    on_release: std::sync::OnceLock<fn(u64)>,
}

impl Default for EngineInstance {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineInstance {
    /// Allocates a fresh unique engine instance identifier.
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: NEXT_ENGINE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            on_release: std::sync::OnceLock::new(),
        }
    }

    /// Returns this engine's unique instance identifier.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Registers the cleanup callback invoked once when the owning engine is dropped.
    pub fn set_on_release(&self, release: fn(u64)) {
        let _ = self.on_release.set(release);
    }
}

impl std::fmt::Debug for EngineInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineInstance")
            .field("id", &self.id)
            .finish()
    }
}

impl Drop for EngineInstance {
    fn drop(&mut self) {
        if let Some(release) = self.on_release.get() {
            release(self.id);
        }
    }
}
