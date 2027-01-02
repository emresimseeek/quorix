//! Live wiring of Alerting, Notifications and Anomaly Detection on a node, and the runner of
//! scheduled monitors and workflows.
//!
//! The plugins keep their state themselves; this module gives them what only the node has: the
//! real indices to search, the real clock, the channels to send to, Painless and Mustache.
//! [`run_due`] is called by the background task of the node; it does nothing on a node that has
//! no monitors and nothing on a node that is not the cluster leader.

#![cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use quorix_common::{NodeId, QuorixClock, SecurityContext, SystemClock};
use quorix_plugins::PluginRegistry;

use crate::engine::SingleNodeEngine;

/// Most jobs started by one round.
const MAX_JOBS_PER_ROUND: usize = 64;
/// Most jobs that run at the same time.
const MAX_IN_FLIGHT: usize = 8;
/// Time a round waits for its jobs; slower jobs go on in the background and are not started twice.
const ROUND_BUDGET: Duration = Duration::from_secs(30);
/// Longest stretch of missed cron minutes that is looked at.
const CRON_LOOKBACK_MS: u64 = 7 * 24 * 60 * 60 * 1000;
/// Slots that the lock store keeps for manual executions.
const MAX_LOCK_SLOTS: usize = 256;

/// What a job needs from the node; shared by the alerting and the detector jobs.
pub(crate) struct JobHooks {
    engine: OnceLock<Weak<SingleNodeEngine>>,
    /// The handler of the node, for requests that a job makes to its own node.
    handler: OnceLock<Weak<crate::admin_handler::UnifiedHttpHandler>>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    alerting: OnceLock<Arc<quorix_plugins::AlertingEngine>>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
    ad: OnceLock<Arc<quorix_plugins::AdEngine>>,
    in_flight: Arc<Mutex<BTreeSet<String>>>,
    /// When result indices were last cleaned of old results.
    pub(crate) last_purge_ms: AtomicU64,
    /// When orphan checkpoints were last swept.
    pub(crate) last_sweep_ms: AtomicU64,
    /// AD-only oldest-served order (never shared with alerting or other runners).
    pub(crate) ad_last_served_ms: Mutex<BTreeMap<String, u64>>,
    cron_scanned: Mutex<BTreeMap<String, u64>>,
}

impl JobHooks {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            engine: OnceLock::new(),
            handler: OnceLock::new(),
            #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
            alerting: OnceLock::new(),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
            ad: OnceLock::new(),
            in_flight: Arc::new(Mutex::new(BTreeSet::new())),
            last_purge_ms: AtomicU64::new(0),
            last_sweep_ms: AtomicU64::new(0),
            ad_last_served_ms: Mutex::new(BTreeMap::new()),
            cron_scanned: Mutex::new(BTreeMap::new()),
        })
    }

    /// Connects the hooks to the live engine without a reference cycle.
    pub(crate) fn bind(&self, engine: &Arc<SingleNodeEngine>) {
        let _ = self.engine.set(Arc::downgrade(engine));
    }

    pub(crate) fn engine(&self) -> Option<Arc<SingleNodeEngine>> {
        self.engine.get().and_then(Weak::upgrade)
    }

    pub(crate) fn bind_handler(&self, handler: Weak<crate::admin_handler::UnifiedHttpHandler>) {
        let _ = self.handler.set(handler);
    }

    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    pub(crate) fn handler(&self) -> Option<Arc<crate::admin_handler::UnifiedHttpHandler>> {
        self.handler.get().and_then(Weak::upgrade)
    }

    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    pub(crate) fn alerting(&self) -> Option<&Arc<quorix_plugins::AlertingEngine>> {
        self.alerting.get()
    }

    #[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
    pub(crate) fn ad(&self) -> Option<&Arc<quorix_plugins::AdEngine>> {
        self.ad.get()
    }

    /// Creates the plugins on top of this node and registers their routers. The monitors send
    /// through the notification channels of `node`, the same ones that index management uses.
    pub(crate) fn register(
        self: &Arc<Self>,
        registry: &PluginRegistry,
        node: &crate::ism_live_backend::SingleNodeIsmBackend,
    ) {
        #[cfg(any(
            feature = "all-plugins",
            feature = "plugin-alerting",
            feature = "plugin-ad"
        ))]
        struct WeakJobGate(Weak<JobHooks>, &'static str);
        #[cfg(any(
            feature = "all-plugins",
            feature = "plugin-alerting",
            feature = "plugin-ad"
        ))]
        impl quorix_plugins::CommitGate for WeakJobGate {
            fn read_under_gate(
                &self,
                f: Box<dyn FnOnce() + '_>,
            ) -> Result<(), quorix_common::QuorixError> {
                match self.0.upgrade().and_then(|h| h.engine()) {
                    Some(eng) => eng.plugin_registry().commit_gate(self.1).read_under_gate(f),
                    None => {
                        f();
                        Ok(())
                    }
                }
            }
            fn commit(
                &self,
                f: Box<dyn FnOnce() -> bool + '_>,
            ) -> Result<bool, quorix_common::QuorixError> {
                match self.0.upgrade().and_then(|h| h.engine()) {
                    Some(eng) => eng.plugin_registry().commit_gate(self.1).commit(f),
                    None => Ok(f()),
                }
            }
        }
        #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
        {
            use quorix_plugins::{AlertingEngine, AlertingPluginRouter};
            let Some(jobs) = node.jobs() else {
                return;
            };
            let store = jobs.notifications.store();
            let dispatcher = jobs.notifications.dispatcher();
            let backend = Arc::new(LiveBackend {
                hooks: Arc::downgrade(self),
            });
            let sink = Arc::new(ChannelSink { store, dispatcher });
            let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
            let node = NodeId::new("local-node").expect("static node id is valid");
            let engine = Arc::new(AlertingEngine::new(
                backend,
                Arc::new(BoundedLockStore::new(Arc::clone(&clock))),
                node,
                clock,
                sink,
            ));
            engine.set_script_hooks(Arc::new(LiveScripts {
                hooks: Arc::downgrade(self),
            }));
            let _ = self.alerting.set(Arc::clone(&engine));
            let router = Arc::new(AlertingPluginRouter::new(engine));
            router.set_commit_gate(Arc::new(WeakJobGate(Arc::downgrade(self), "alerting")));
            registry.register(router);
        }
        #[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
        {
            let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
            let engine = Arc::new(quorix_plugins::AdEngine::new_in_memory().with_clock(clock));
            engine.set_result_store(Arc::new(crate::detector_jobs::IndexResultStore::new(
                Arc::downgrade(self),
            )));
            engine.set_checkpoint_store(Arc::new(crate::detector_jobs::IndexCheckpointStore::new(
                Arc::downgrade(self),
            )));
            let _ = self.ad.set(Arc::clone(&engine));
            let router = Arc::new(quorix_plugins::AdPluginRouter::new(engine));
            router.set_commit_gate(Arc::new(WeakJobGate(
                Arc::downgrade(self),
                "anomaly-detection",
            )));
            registry.register(router);
        }
        #[cfg(not(any(
            feature = "all-plugins",
            feature = "plugin-alerting",
            feature = "plugin-ad"
        )))]
        let _ = (registry, node);
    }
}

/// Whether this node is the one that runs scheduled jobs.
pub(crate) fn is_leader(engine: &SingleNodeEngine) -> bool {
    let cluster = engine.cluster();
    cluster
        .cluster_manager()
        .is_some_and(|manager| manager == cluster.local_node_id())
}

/// Permissions used when a stored detector has no creator recorded.
pub(crate) fn missing_creator_security(engine: &SingleNodeEngine) -> SecurityContext {
    crate::job_user::missing_creator_security(engine)
}

/// The permissions a job runs with: resolved from the current security configuration using the
/// creator's identity, backend roles, and attributes.
pub(crate) fn job_security(
    engine: &SingleNodeEngine,
    creator: &SecurityContext,
) -> SecurityContext {
    crate::job_user::resolve_security(engine, creator)
}

/// Runs a search for a job and returns the response: in process when this node holds the
/// index, through the cluster otherwise.
pub(crate) fn search_value(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &str,
    sec: &SecurityContext,
) -> Result<serde_json::Value, String> {
    crate::job_access::search(engine, expression, body, sec)
}

/// Starts the jobs, each on its own thread, and waits for them for a bounded time. A job that is
/// still running from an earlier round is not started again. Returns whether a job finished.
pub(crate) fn run_bounded(
    hooks: &JobHooks,
    jobs: Vec<(String, Box<dyn FnOnce() + Send + 'static>)>,
) -> bool {
    let (tx, rx) = mpsc::channel::<()>();
    let mut started = 0_usize;
    for (key, job) in jobs.into_iter().take(MAX_JOBS_PER_ROUND) {
        {
            let mut running = hooks
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if running.contains(&key) || running.len() >= MAX_IN_FLIGHT {
                continue;
            }
            running.insert(key.clone());
        }
        let done = tx.clone();
        let set = Arc::clone(&hooks.in_flight);
        let release = key.clone();
        let spawned = std::thread::Builder::new()
            .name("quorix-job".to_owned())
            .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
            .spawn(move || {
                let _ = std::panic::catch_unwind(AssertUnwindSafe(job));
                set.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&release);
                let _ = done.send(());
            });
        if spawned.is_ok() {
            started += 1;
        } else {
            hooks
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&key);
        }
    }
    drop(tx);
    let deadline = Instant::now() + ROUND_BUDGET;
    let mut finished = 0_usize;
    while finished < started {
        let left = deadline.saturating_duration_since(Instant::now());
        if rx.recv_timeout(left).is_err() {
            break;
        }
        finished += 1;
    }
    finished > 0
}

// ---------------------------------------------------------------------------------------------
// Alerting
// ---------------------------------------------------------------------------------------------

/// Runs the monitors and workflows whose schedule is due at `now_ms`.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(hooks) = job_hooks(engine) else {
        return;
    };
    let Some(alerting) = hooks.alerting() else {
        return;
    };
    if !alerting.has_jobs() || !is_leader(engine) {
        return;
    }
    let entries = alerting.schedule_entries();
    {
        let ids: BTreeSet<&String> = entries.iter().map(|entry| &entry.id).collect();
        hooks
            .cron_scanned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|id, _| ids.contains(id));
    }
    let mut due: Vec<(u64, quorix_plugins::ScheduleEntry)> = entries
        .into_iter()
        .filter_map(|entry| due_slot(&hooks, &entry, now_ms).map(|slot| (slot, entry)))
        .collect();
    if due.is_empty() {
        return;
    }
    due.sort_by_key(|(slot, _)| *slot);
    let jobs: Vec<(String, Box<dyn FnOnce() + Send>)> = due
        .into_iter()
        .map(|(slot, entry)| {
            let alerting = Arc::clone(alerting);
            let registry = Arc::clone(engine.plugin_registry());
            let id = entry.id.clone();
            let key = format!("alerting:{id}");
            let job: Box<dyn FnOnce() + Send> = Box::new(move || {
                let commit = registry.commit_gate("alerting");
                if entry.workflow {
                    let _ = alerting.run_scheduled_workflow_with_commit(&id, slot, &commit);
                } else {
                    let _ = alerting.run_scheduled_monitor_with_commit(&id, slot, &commit);
                }
            });
            (key, job)
        })
        .collect();
    run_bounded(&hooks, jobs);
}

#[cfg(not(any(feature = "all-plugins", feature = "plugin-alerting")))]
pub(crate) fn run_due(_engine: &Arc<SingleNodeEngine>, _now_ms: u64) {}

/// The slot of the schedule that is due and has not run yet, if any.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn due_slot(hooks: &JobHooks, entry: &quorix_plugins::ScheduleEntry, now_ms: u64) -> Option<u64> {
    use quorix_plugins::Schedule;
    match &entry.schedule {
        Schedule::Period { .. } => {
            let interval = entry.schedule.interval_ms().max(1000);
            if now_ms < entry.anchor_ms {
                return None;
            }
            let periods = (now_ms - entry.anchor_ms) / interval;
            if periods == 0 {
                return None;
            }
            let slot = entry.anchor_ms + periods * interval;
            entry
                .last_slot_ms
                .is_none_or(|last| slot > last)
                .then_some(slot)
        }
        Schedule::Cron {
            expression,
            timezone,
        } => {
            let zone = jiff::tz::TimeZone::get(timezone).unwrap_or(jiff::tz::TimeZone::UTC);
            let minute = 60_000_u64;
            let mut scanned = hooks
                .cron_scanned
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let from = entry
                .last_slot_ms
                .unwrap_or(entry.anchor_ms)
                .max(entry.anchor_ms)
                .max(now_ms.saturating_sub(CRON_LOOKBACK_MS))
                .max(scanned.get(&entry.id).copied().unwrap_or(0));
            let end = now_ms / minute * minute;
            let mut at = from / minute * minute + minute;
            let mut latest = None;
            while at <= end {
                if cron_matches_in(expression, &zone, at) {
                    latest = Some(at);
                }
                at += minute;
            }
            if latest.is_none() {
                scanned.insert(entry.id.clone(), end);
            }
            latest
        }
    }
}

/// Whether the cron expression matches the minute `epoch_ms` as seen in `zone`.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn cron_matches_in(expression: &str, zone: &jiff::tz::TimeZone, epoch_ms: u64) -> bool {
    let Ok(millis) = i64::try_from(epoch_ms) else {
        return false;
    };
    let Ok(stamp) = jiff::Timestamp::from_millisecond(millis) else {
        return false;
    };
    let local = zone.to_datetime(stamp);
    let Ok(as_utc) = jiff::tz::TimeZone::UTC.to_timestamp(local) else {
        return false;
    };
    let Ok(local_ms) = u64::try_from(as_utc.as_millisecond()) else {
        return false;
    };
    quorix_plugins::cron_matches_utc(expression, local_ms).unwrap_or(false)
}

/// Lock store that keeps only the latest slots, so manual executions never grow it without bound.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
struct BoundedLockStore {
    clock: Arc<dyn QuorixClock>,
    slots: Mutex<VecDeque<(String, u64, quorix_plugins::SlotLockRecord)>>,
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl BoundedLockStore {
    fn new(clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            clock,
            slots: Mutex::new(VecDeque::new()),
        }
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl quorix_plugins::JobLockStore for BoundedLockStore {
    fn try_acquire_slot(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        owner_node_id: &NodeId,
        bucket_epoch: u64,
    ) -> Result<quorix_plugins::SlotFenceGuard, quorix_plugins::FenceRejected> {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, _, existing)) = slots
            .iter()
            .find(|(job, slot, _)| job == job_id && *slot == scheduled_slot_ms)
        {
            return Err(quorix_plugins::FenceRejected::AlreadyExecuted {
                job_id: job_id.to_owned(),
                scheduled_slot_ms,
                existing_owner_node_id: existing.owner_node_id.clone(),
                existing_bucket_epoch: existing.bucket_epoch,
            });
        }
        let seq_no = slots
            .iter()
            .filter(|(job, _, _)| job == job_id)
            .map(|(_, _, record)| record.seq_no)
            .max()
            .unwrap_or(0)
            + 1;
        let executed_at_ms = self.clock.now_unix_ms();
        let record = quorix_plugins::SlotLockRecord {
            owner_node_id: owner_node_id.clone(),
            bucket_epoch,
            seq_no,
            executed_at_ms,
        };
        if slots.len() >= MAX_LOCK_SLOTS {
            slots.pop_front();
        }
        slots.push_back((job_id.to_owned(), scheduled_slot_ms, record));
        Ok(quorix_plugins::SlotFenceGuard {
            job_id: job_id.to_owned(),
            scheduled_slot_ms,
            owner_node_id: owner_node_id.clone(),
            bucket_epoch,
            seq_no,
            executed_at_ms,
        })
    }

    fn get_slot(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
    ) -> Option<quorix_plugins::SlotLockRecord> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|(job, slot, _)| job == job_id && *slot == scheduled_slot_ms)
            .map(|(_, _, record)| record.clone())
    }

    fn max_epoch_for_job(&self, job_id: &str) -> Option<u64> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(job, _, _)| job == job_id)
            .map(|(_, _, record)| record.bucket_epoch)
            .max()
    }

    fn recorded_slots(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Sends the messages of actions through the notification channels of the node.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
struct ChannelSink {
    store: Arc<quorix_plugins::NotificationConfigStore>,
    dispatcher: Arc<quorix_plugins::NotificationDispatcher>,
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl quorix_plugins::NotificationSink for ChannelSink {
    fn send(&self, payload: quorix_plugins::NotificationPayload) -> Result<(), String> {
        use quorix_plugins::{DeliveryOutcome, NotificationMessage};
        if payload.destination_id.is_empty() {
            return Err("the action has no destination".to_owned());
        }
        match self.store.get(&payload.destination_id) {
            None => {
                return Err(format!(
                    "Unable to find a Notification Channel or Destination config with id [{}]",
                    payload.destination_id
                ));
            }
            Some(config) if !config.is_enabled => {
                return Err(format!(
                    "notification channel [{}] is muted",
                    payload.destination_id
                ));
            }
            Some(_) => {}
        }
        let message = NotificationMessage::new(payload.subject, payload.message)
            .with_idempotency_key(payload.idempotency_key);
        match self
            .dispatcher
            .deliver_now(&payload.destination_id, &message)
        {
            DeliveryOutcome::Delivered { .. } => Ok(()),
            DeliveryOutcome::DeadLettered(entry) => Err(entry.last_error),
        }
    }
}

/// Searches the real indices of the node for monitors.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
struct LiveBackend {
    hooks: Weak<JobHooks>,
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl LiveBackend {
    fn engine(&self) -> Result<Arc<SingleNodeEngine>, String> {
        self.hooks
            .upgrade()
            .and_then(|hooks| hooks.engine())
            .ok_or_else(|| "the node is shutting down".to_owned())
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn to_alert_json(value: &serde_json::Value) -> quorix_plugins::alerting::json::JsonValue {
    quorix_plugins::alerting::json::parse_json(&value.to_string())
        .unwrap_or(quorix_plugins::alerting::json::JsonValue::Null)
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl quorix_plugins::AlertingSearchBackend for LiveBackend {
    fn search(
        &self,
        request: &quorix_plugins::SearchRequest,
        sec: &SecurityContext,
    ) -> quorix_plugins::SearchResult {
        match self.search_raw(request, sec) {
            Ok(response) => {
                let mut result = quorix_plugins::SearchResult::default();
                if let Some(hits) = response
                    .get("hits")
                    .and_then(|hits| hits.get("hits"))
                    .and_then(|hits| hits.as_array())
                {
                    for hit in hits {
                        result.hits.push(quorix_plugins::SearchHit {
                            index: hit.get_str("_index").unwrap_or_default().to_owned(),
                            id: hit.get_str("_id").unwrap_or_default().to_owned(),
                            score: hit.get("_score").and_then(|s| s.as_f64()).unwrap_or(0.0),
                            source: hit
                                .get("_source")
                                .cloned()
                                .unwrap_or(quorix_plugins::alerting::json::JsonValue::Null),
                        });
                    }
                }
                result.total_hits = hits_total(&response);
                result
            }
            Err(error) => quorix_plugins::SearchResult {
                error: Some(error),
                ..Default::default()
            },
        }
    }

    fn search_raw(
        &self,
        request: &quorix_plugins::SearchRequest,
        sec: &SecurityContext,
    ) -> Result<quorix_plugins::alerting::json::JsonValue, String> {
        let engine = self.engine()?;
        let sec = job_security(&engine, sec);
        let mut body = request.query.clone();
        if body.get("query").is_none() && body.get("aggs").is_none() && body.get("size").is_none() {
            let mut wrapped = quorix_plugins::alerting::json::JsonValue::object();
            wrapped.insert("query", body);
            wrapped.insert(
                "size",
                quorix_plugins::alerting::json::JsonValue::u64(request.size as u64),
            );
            body = wrapped;
        }
        let expression = request.indices.join(",");
        let response = search_value(&engine, &expression, &body.to_json_string(), &sec)?;
        Ok(to_alert_json(&response))
    }

    fn cluster_metrics(
        &self,
        input: &quorix_plugins::MonitorInput,
        sec: &SecurityContext,
    ) -> Result<quorix_plugins::alerting::json::JsonValue, String> {
        let quorix_plugins::MonitorInput::ClusterMetrics {
            api_type,
            path_params,
            ..
        } = input
        else {
            return Err("not a cluster metrics input".to_owned());
        };
        let engine = self.engine()?;
        let handler = self
            .hooks
            .upgrade()
            .and_then(|hooks| hooks.handler())
            .ok_or_else(|| "the node is shutting down".to_owned())?;
        let sec = job_security(&engine, sec);
        let text = crate::cluster_metrics::run(&handler, api_type, path_params, sec)?;
        quorix_plugins::alerting::json::parse_json(&text)
    }

    fn doc_level(
        &self,
        indices: &[String],
        queries: &[quorix_plugins::DocQuery],
        checkpoints: &BTreeMap<String, u64>,
        sec: &SecurityContext,
    ) -> Result<quorix_plugins::DocLevelRun, String> {
        const PAGE: usize = 1000;
        const MAX_INDICES: usize = 100;
        let engine = self.engine()?;
        let sec = job_security(&engine, sec);
        let resolved = engine
            .resolve_search_targets(Some(&indices.join(",")), false, true)
            .map_err(|err| err.to_string())?;
        let names = &resolved.indices;
        let mut run = quorix_plugins::DocLevelRun {
            matches: Vec::new(),
            checkpoints: BTreeMap::new(),
            truncated: names.len() > MAX_INDICES,
        };
        let mut by_doc: BTreeMap<(String, String), usize> = BTreeMap::new();
        for index in names.iter().take(MAX_INDICES) {
            let alias_filters = resolved.filters_for(index);
            let top_query = crate::engine::wrap_json_query_with_alias_filters(
                serde_json::json!({"match_all": {}}),
                alias_filters,
            )
            .map_err(|err| err.to_string())?;
            let top_body = serde_json::json!({
                "size": 1,
                "seq_no_primary_term": true,
                "_source": false,
                "sort": [{"_seq_no": "desc"}],
                "query": top_query,
            });
            let top = search_value(&engine, index, &top_body.to_string(), &sec)?;
            let upper = top
                .pointer("/hits/hits/0/_seq_no")
                .and_then(serde_json::Value::as_u64);
            let Some(next) = checkpoints.get(index).copied() else {
                // First run: documents that exist now are not reported.
                run.checkpoints
                    .insert(index.clone(), upper.map_or(0, |u| u + 1));
                continue;
            };
            let Some(upper) = upper.filter(|upper| *upper >= next) else {
                run.checkpoints.insert(index.clone(), next);
                continue;
            };
            let mut reached = upper + 1;
            for query in queries {
                let doc_query = crate::engine::wrap_json_query_with_alias_filters(
                    serde_json::json!({"bool": {
                        "filter": [{"range": {"_seq_no": {"gte": next, "lte": upper}}}],
                        "must": [{"query_string": {"query": query.query, "lenient": true}}],
                    }}),
                    alias_filters,
                )
                .map_err(|err| err.to_string())?;
                let body = serde_json::json!({
                    "size": PAGE,
                    "seq_no_primary_term": true,
                    "sort": [{"_seq_no": "asc"}],
                    "query": doc_query,
                });
                let found = search_value(&engine, index, &body.to_string(), &sec)?;
                let hits = found
                    .pointer("/hits/hits")
                    .and_then(serde_json::Value::as_array)
                    .map_or(&[][..], Vec::as_slice);
                if hits.len() >= PAGE {
                    run.truncated = true;
                    let last = hits
                        .last()
                        .and_then(|hit| hit.get("_seq_no"))
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(upper);
                    reached = reached.min(last + 1);
                }
                for hit in hits {
                    let id = hit
                        .get("_id")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let key = (index.clone(), id.clone());
                    if let Some(&position) = by_doc.get(&key) {
                        run.matches[position].query_ids.push(query.id.clone());
                        continue;
                    }
                    by_doc.insert(key, run.matches.len());
                    run.matches.push(quorix_plugins::DocMatch {
                        index: index.clone(),
                        id,
                        source: hit.get("_source").map_or(
                            quorix_plugins::alerting::json::JsonValue::Null,
                            to_alert_json,
                        ),
                        query_ids: vec![query.id.clone()],
                    });
                }
            }
            run.checkpoints.insert(index.clone(), reached);
        }
        Ok(run)
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn hits_total(response: &quorix_plugins::alerting::json::JsonValue) -> u64 {
    response
        .get("hits")
        .and_then(|hits| hits.get("total"))
        .and_then(|total| total.get("value").or(Some(total)))
        .and_then(quorix_plugins::alerting::json::JsonValue::as_u64)
        .unwrap_or(0)
}

/// Painless conditions and Mustache templates of monitors.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
struct LiveScripts {
    hooks: Weak<JobHooks>,
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
impl quorix_plugins::AlertingScriptHooks for LiveScripts {
    fn condition(
        &self,
        source: &str,
        ctx: &quorix_plugins::alerting::json::JsonValue,
        params: Option<&quorix_plugins::alerting::json::JsonValue>,
    ) -> Result<bool, String> {
        use quorix_search::quorix_painless::{ScriptArena, ScriptContext, Tier0Inputs};
        let engine = self
            .hooks
            .upgrade()
            .and_then(|hooks| hooks.engine())
            .ok_or_else(|| "the node is shutting down".to_owned())?;
        let mut all = serde_json::Map::new();
        if let Some(object) = ctx.as_object() {
            for (key, value) in object {
                all.insert(key.clone(), parse_serde(value));
            }
        }
        if let Some(object) = params.and_then(|p| p.as_object()) {
            for (key, value) in object {
                all.insert(key.clone(), parse_serde(value));
            }
        }
        let schema: String = all
            .keys()
            .map(|key| format!("{key}:object"))
            .collect::<Vec<_>>()
            .join(",");
        let trimmed = source.trim().trim_end_matches(';').trim();
        let body = if trimmed.contains("return ") || trimmed.contains(';') || trimmed.contains('\n')
        {
            source.to_owned()
        } else {
            format!("return ({trimmed});")
        };
        let program = format!("def ctx = params.ctx;\n{body}");
        let cache = engine.script_cache();
        let lookup = cache
            .get_or_compile(&program, ScriptContext::Field, &schema)
            .map_err(|err| format!("{err:?}"))?;
        let mut arena = ScriptArena::with_default_limits();
        let params_def = json_to_def(&mut arena, &serde_json::Value::Object(all), 0)?;
        let mut inputs = Tier0Inputs::new();
        inputs.params = Some(params_def);
        let output = lookup
            .script
            .execute(cache.slab_engine(), &mut arena, &inputs)
            .map_err(|err| format!("{err:?}"))?;
        output
            .value
            .as_bool()
            .ok_or_else(|| "the condition script did not return a boolean".to_owned())
    }

    fn render(
        &self,
        template: &str,
        ctx: &quorix_plugins::alerting::json::JsonValue,
    ) -> Result<String, String> {
        let compiled = crate::mustache::compile(template)?;
        let serde_json::Value::Object(map) = parse_serde(ctx) else {
            return compiled.render(&serde_json::Map::new(), crate::mustache::Encoder::Plain);
        };
        compiled.render(&map, crate::mustache::Encoder::Plain)
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn parse_serde(value: &quorix_plugins::alerting::json::JsonValue) -> serde_json::Value {
    serde_json::from_str(&value.to_json_string()).unwrap_or(serde_json::Value::Null)
}

/// Depth of a document that is handed to a script.
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
const MAX_SCRIPT_DEPTH: usize = 32;

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
fn json_to_def(
    arena: &mut quorix_search::quorix_painless::ScriptArena,
    value: &serde_json::Value,
    depth: usize,
) -> Result<quorix_search::quorix_painless::DefValue, String> {
    use quorix_search::quorix_painless::DefValue;
    if depth > MAX_SCRIPT_DEPTH {
        return Err("the document is nested too deep for a script".to_owned());
    }
    let failed = |err: quorix_search::quorix_painless::ScriptError| format!("{err:?}");
    match value {
        serde_json::Value::Null => Ok(DefValue::null()),
        serde_json::Value::Bool(flag) => Ok(DefValue::from_bool(*flag)),
        serde_json::Value::Number(number) => Ok(number.as_i64().map_or_else(
            || DefValue::from_f64(number.as_f64().unwrap_or(0.0)),
            DefValue::from_i64,
        )),
        serde_json::Value::String(text) => arena.alloc_str(text).map_err(failed),
        serde_json::Value::Array(items) => {
            let list = arena.alloc_list().map_err(failed)?;
            let handle = list
                .as_chunk_ref()
                .ok_or_else(|| "script arena is full".to_owned())?;
            for item in items {
                let converted = json_to_def(arena, item, depth + 1)?;
                arena.list_push(handle, converted).map_err(failed)?;
            }
            Ok(list)
        }
        serde_json::Value::Object(map) => {
            let target = arena.alloc_map().map_err(failed)?;
            let handle = target
                .as_chunk_ref()
                .ok_or_else(|| "script arena is full".to_owned())?;
            for (key, item) in map {
                let key_def = arena.alloc_str(key).map_err(failed)?;
                let converted = json_to_def(arena, item, depth + 1)?;
                arena
                    .map_insert(handle, key_def, converted)
                    .map_err(failed)?;
            }
            Ok(target)
        }
    }
}

static JOB_HOOKS: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, Arc<JobHooks>>>> =
    std::sync::LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

pub(crate) fn set_job_hooks(engine_id: u64, hooks: Arc<JobHooks>) {
    JOB_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(engine_id, hooks);
}

pub(crate) fn job_hooks(engine: &SingleNodeEngine) -> Option<Arc<JobHooks>> {
    JOB_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine.instance_id())
        .cloned()
}

pub(crate) fn release_job_hooks(engine_id: u64) {
    JOB_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
}

/// Default [`crate::engine_state::ScheduledJobsHook`] running alerting and detector jobs.
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub(crate) struct DefaultScheduledJobsHook;

#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
impl crate::engine_state::ScheduledJobsHook for DefaultScheduledJobsHook {
    fn run_due(&self, engine: &Arc<SingleNodeEngine>, now_ms: u64) {
        run_due(engine, now_ms);
        crate::detector_jobs::run_due(engine, now_ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{Principal, Tenant};
    use serde_json::json;

    #[test]
    fn job_security_resolves_current_identity() {
        let engine = crate::new_engine().expect("engine");
        let store = engine.security_config_store();
        store
            .upsert_resource(
                "roles",
                "team_reader",
                json!({
                    "cluster_permissions": [],
                    "index_permissions": [{
                        "index_patterns": ["logs-*"],
                        "allowed_actions": ["indices:data/read/*"],
                        "dls": "{\"term\":{\"dept\":\"${attr.dept}\"}}",
                    }],
                }),
                "system",
            )
            .expect("role");
        store
            .upsert_resource(
                "rolesmapping",
                "team_reader",
                json!({"backend_roles": ["team_a"]}),
                "system",
            )
            .expect("mapping");
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({
                    "password": "Pass-word-123!",
                    "backend_roles": ["team_a"],
                    "attributes": {"dept": "sales"},
                }),
                "system",
            )
            .expect("user");

        // Stored creator with only username resolves current backend roles and attributes.
        let stored = SecurityContext::new(Principal::new("alice"), Tenant::Global, 1);
        let resolved = job_security(&engine, &stored);
        assert_eq!(resolved.principal.roles, vec!["team_reader"]);
        assert_eq!(resolved.principal.backend_roles, vec!["team_a"]);
        assert_eq!(
            resolved
                .principal
                .attributes
                .get("dept")
                .map(String::as_str),
            Some("sales")
        );
        let narrowed = crate::field_rules::effective_rules(&resolved, &["logs-1"]);
        let dls = format!("{:?}", narrowed.dls);
        assert!(dls.contains("sales"), "dls={dls}");

        // Stored record without username does not gain access when users exist.
        let empty = SecurityContext::new(Principal::anonymous(), Tenant::Global, 0);
        let denied_empty = job_security(&engine, &empty);
        assert!(denied_empty.principal.roles.is_empty());
        assert!(!denied_empty.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(
            !missing_creator_security(&engine)
                .allows_index("indices:data/read/search", &["logs-1"])
        );

        // Removing the backend role drops access even when the stored context had the role.
        let with_old_role = SecurityContext::new(
            Principal::new("alice").with_roles(vec!["team_reader".to_owned()]),
            Tenant::Global,
            1,
        );
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "Pass-word-123!", "backend_roles": []}),
                "system",
            )
            .expect("update user");
        let updated = job_security(&engine, &with_old_role);
        assert!(updated.principal.roles.is_empty());
        assert!(!updated.allows_index("indices:data/read/search", &["logs-1"]));

        // Removing the user drops access.
        store
            .delete_resource("internalusers", "alice", "system")
            .expect("delete user");
        let deleted = job_security(&engine, &with_old_role);
        assert!(deleted.principal.roles.is_empty());
        assert!(!deleted.allows_index("indices:data/read/search", &["logs-1"]));
    }
}
