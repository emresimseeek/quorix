//! Object-safe [`PluginRouter`] dispatch trait, [`PluginRegistry`], and compile-time
//! feature-gated plugin scaffolds.

#![deny(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, LeaderStamp, QuorixError, SecurityContext};

thread_local! {
    /// Plugin gates held by the current OS thread inside synchronous job steps or shutdown flush,
    /// so re-entrant `apply_cluster_state` calls skip that plugin instead of deadlocking.
    static HELD_PLUGIN_GATES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

struct HeldGateGuard(String);

impl HeldGateGuard {
    fn push(name: &str) -> Self {
        HELD_PLUGIN_GATES.with(|held| held.borrow_mut().push(name.to_owned()));
        Self(name.to_owned())
    }
}

impl Drop for HeldGateGuard {
    fn drop(&mut self) {
        HELD_PLUGIN_GATES.with(|held| {
            let mut list = held.borrow_mut();
            if let Some(pos) = list.iter().rposition(|item| item == &self.0) {
                list.remove(pos);
            }
        });
    }
}

fn current_thread_holds_gate(name: &str) -> bool {
    HELD_PLUGIN_GATES.with(|held| held.borrow().iter().any(|item| item == name))
}

/// Returns `true` when the current OS thread already holds any plugin writer gate.
///
/// Re-entrant custom-state followers check this before taking `custom_follow_lock` so a thread
/// holding a plugin gate cannot deadlock with a follower waiting for that same gate.
#[must_use]
pub fn current_thread_holds_any_gate() -> bool {
    HELD_PLUGIN_GATES.with(|held| !held.borrow().is_empty())
}

struct GateLockGuard {
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    gate: Arc<PluginGate>,
}

impl Drop for GateLockGuard {
    fn drop(&mut self) {
        drop(self.guard.take());
        if self.gate.waiter_count.load(Ordering::SeqCst) > 0 {
            let _waiters = self
                .gate
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.gate.waiter_cv.notify_all();
        }
    }
}

struct WaiterRegistration<'a> {
    gate: &'a PluginGate,
}

impl Drop for WaiterRegistration<'_> {
    fn drop(&mut self) {
        {
            let mut waiters = self
                .gate
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *waiters = waiters.saturating_sub(1);
        }
        self.gate.waiter_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct HeldStampGuard<'a>(&'a Mutex<Option<LeaderStamp>>);

impl Drop for HeldStampGuard<'_> {
    fn drop(&mut self) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

async fn lock_gate_async(gate: &Arc<PluginGate>) -> GateLockGuard {
    if let Ok(guard) = Arc::clone(&gate.lock).try_lock_owned() {
        return GateLockGuard {
            guard: Some(guard),
            gate: Arc::clone(gate),
        };
    }
    gate.waiter_count.fetch_add(1, Ordering::SeqCst);
    {
        let mut waiters = gate
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *waiters += 1;
        gate.waiter_cv.notify_all();
    }
    let _reg = WaiterRegistration { gate };
    let guard = Arc::clone(&gate.lock).lock_owned().await;
    GateLockGuard {
        guard: Some(guard),
        gate: Arc::clone(gate),
    }
}

fn lock_gate_blocking(gate: &Arc<PluginGate>) -> GateLockGuard {
    if let Ok(guard) = Arc::clone(&gate.lock).try_lock_owned() {
        return GateLockGuard {
            guard: Some(guard),
            gate: Arc::clone(gate),
        };
    }
    gate.waiter_count.fetch_add(1, Ordering::SeqCst);
    {
        let mut waiters = gate
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *waiters += 1;
        gate.waiter_cv.notify_all();
    }
    let _reg = WaiterRegistration { gate };
    let guard = match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| Arc::clone(&gate.lock).blocking_lock_owned())
        }
        _ => Arc::clone(&gate.lock).blocking_lock_owned(),
    };
    GateLockGuard {
        guard: Some(guard),
        gate: Arc::clone(gate),
    }
}

fn lock_gate_with_timeout(gate: &Arc<PluginGate>, timeout: Duration) -> Option<GateLockGuard> {
    if let Ok(guard) = Arc::clone(&gate.lock).try_lock_owned() {
        return Some(GateLockGuard {
            guard: Some(guard),
            gate: Arc::clone(gate),
        });
    }
    let deadline = Instant::now() + timeout;
    gate.waiter_count.fetch_add(1, Ordering::SeqCst);
    let mut waiters = gate
        .waiters
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *waiters += 1;
    gate.waiter_cv.notify_all();
    let guard = loop {
        if let Ok(guard) = Arc::clone(&gate.lock).try_lock_owned() {
            break Some(guard);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break None;
        }
        let (next, _) = gate
            .waiter_cv
            .wait_timeout(waiters, remaining)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        waiters = next;
    };
    *waiters = waiters.saturating_sub(1);
    drop(waiters);
    gate.waiter_count.fetch_sub(1, Ordering::SeqCst);
    guard.map(|guard| GateLockGuard {
        guard: Some(guard),
        gate: Arc::clone(gate),
    })
}

fn is_unknown_commit_error(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Timeout { .. }
            | QuorixError::ServiceUnavailable { .. }
            | QuorixError::Io { .. }
    )
}

fn normalize_unknown_commit_error(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::Timeout { reason } | QuorixError::Io { reason, .. } => {
            QuorixError::ServiceUnavailable { reason }
        }
        other => other,
    }
}

/// OpenSearch compatibility version reported by compiled-in plugin metadata.
pub const OPENSEARCH_COMPAT_VERSION: &str = "3.10.1";

/// Quorix crate version used for plugin metadata defaults.
pub const QUORIX_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Total number of official optional plugins gated by Cargo feature flags.
pub const OFFICIAL_PLUGIN_COUNT: usize = 12;

/// Execution/packaging kind for a registered plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PluginKind {
    /// Compiled directly into the Quorix binary behind a Cargo feature flag.
    CompiledIn,
    /// Dynamically registered WebAssembly plugin descriptor.
    Wasm,
}

/// Descriptive metadata exposed via `/_cat/plugins` and `/_nodes/plugins`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMetadata {
    /// Short plugin identifier (e.g., `"ism"`).
    pub name: String,
    /// OpenSearch 3.10.1 component name (e.g., `"opensearch-index-management"`).
    pub component: String,
    /// Plugin version string (e.g., `"3.10.1"`).
    pub version: String,
    /// Human-readable summary of the plugin's responsibilities.
    pub description: String,
    /// Compiled-in or WASM runtime plugin kind.
    pub kind: PluginKind,
    /// Optional Cargo feature flag controlling compilation (e.g., `Some("plugin-ism")`).
    pub feature_flag: Option<String>,
    /// URL path namespaces owned by this plugin (e.g., `["/_plugins/_ism"]`).
    pub namespaces: Vec<String>,
    /// OpenSearch-compatible plugin classname reported by `/_nodes/plugins`.
    pub classname: String,
    /// Extended plugin component names reported by `/_nodes/plugins`.
    pub extended_plugins: Vec<String>,
    /// Whether the plugin ships a native controller (always `false` for pure-Rust/WASM plugins).
    pub has_native_controller: bool,
}

/// Route definition registered by a [`PluginRouter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRoute {
    /// Uppercase HTTP method (`"GET"`, `"POST"`, etc.) or `"*"` to match any method.
    pub method: String,
    /// Exact, parameterized (`{param}`), or trailing-wildcard (`/*`) path pattern.
    pub path_pattern: String,
    /// Stable operation identifier for routing telemetry and diagnostics.
    pub operation_id: String,
}

impl PluginRoute {
    /// Creates a new [`PluginRoute`].
    #[must_use]
    pub fn new(
        method: impl Into<String>,
        path_pattern: impl Into<String>,
        operation_id: impl Into<String>,
    ) -> Self {
        Self {
            method: method.into().to_ascii_uppercase(),
            path_pattern: path_pattern.into(),
            operation_id: operation_id.into(),
        }
    }
}

/// Incoming HTTP-agnostic request passed to [`PluginRouter::handle`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginRequest {
    /// Uppercase HTTP method.
    pub method: String,
    /// Normalized request path (e.g., `"/_plugins/_ism/policies/hot-warm"`).
    pub path: String,
    /// Parsed query-string parameters.
    pub query: BTreeMap<String, String>,
    /// Lowercase request header map.
    pub headers: BTreeMap<String, String>,
    /// Raw request body bytes.
    pub body: Vec<u8>,
    /// Path parameters extracted from `{param}` segments in the matched [`PluginRoute`].
    pub path_params: BTreeMap<String, String>,
}

/// Response returned by [`PluginRouter::handle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginResponse {
    /// HTTP status code (e.g., `200`, `404`, `501`).
    pub status: u16,
    /// `Content-Type` header value.
    pub content_type: String,
    /// Additional response headers.
    pub headers: BTreeMap<String, String>,
    /// Raw response body bytes.
    pub body: Vec<u8>,
}

impl PluginResponse {
    /// Constructs a JSON [`PluginResponse`] with `application/json; charset=UTF-8`.
    #[must_use]
    pub fn json(status: u16, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type: "application/json; charset=UTF-8".to_owned(),
            headers: BTreeMap::new(),
            body,
        }
    }

    /// Constructs a plain-text [`PluginResponse`] with `text/plain; charset=UTF-8`.
    #[must_use]
    pub fn text(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=UTF-8".to_owned(),
            headers: BTreeMap::new(),
            body: body.into_bytes(),
        }
    }
}

/// Object-safe dispatch trait implemented by compiled-in and WASM plugins.
///
/// Every request handler receives a fail-closed [`SecurityContext`] reference enforced at the
/// dispatch boundary.
pub trait PluginRouter: Send + Sync {
    /// Returns descriptive metadata for `/_cat/plugins` and `/_nodes/plugins`.
    fn metadata(&self) -> PluginMetadata;

    /// Returns the routes owned by this plugin.
    fn routes(&self) -> Vec<PluginRoute>;

    /// Handles a matched request under the caller's [`SecurityContext`].
    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>>;

    /// Returns `false` when `req` only reads, simulates, or manages its own writer gate around
    /// brief commits so [`PluginRegistry::dispatch`] does not hold the gate across the handler.
    fn mutates_request(&self, req: &PluginRequest) -> bool {
        !matches!(req.method.as_str(), "GET" | "HEAD" | "OPTIONS")
    }

    /// Serializes the plugin's durable configuration (policies, monitors, jobs, ...) as JSON text,
    /// or `None` when the plugin keeps no durable state.
    fn export_state(&self) -> Option<String> {
        None
    }

    /// Replaces the plugin's durable configuration from text produced by
    /// [`PluginRouter::export_state`].
    fn import_state(&self, _state: &str) -> Result<(), QuorixError> {
        Ok(())
    }

    /// Lifecycle hook invoked when the node starts plugins.
    fn on_start(&self) -> BoxFuture<'_, Result<(), QuorixError>> {
        Box::pin(async { Ok(()) })
    }

    /// Lifecycle hook invoked during graceful node shutdown.
    fn on_shutdown(&self) -> BoxFuture<'_, Result<(), QuorixError>> {
        Box::pin(async { Ok(()) })
    }

    /// Hook invoked after an index is restored from snapshot/remote store.
    fn post_restore_hook<'a>(
        &'a self,
        _index_name: &'a str,
    ) -> BoxFuture<'a, Result<(), QuorixError>> {
        Box::pin(async { Ok(()) })
    }
}

struct RegisteredRoute {
    route: PluginRoute,
    plugin: Arc<dyn PluginRouter>,
}

#[derive(Default)]
struct PluginRegistryInner {
    plugins: Vec<Arc<dyn PluginRouter>>,
    routes: Vec<RegisteredRoute>,
}

/// Thread-safe registry of compiled-in and dynamically registered WASM plugins.
#[derive(Default)]
pub struct PluginRegistry {
    inner: RwLock<PluginRegistryInner>,
    /// Durable state sink, cloned briefly and never held across commits.
    sink: RwLock<Option<Arc<dyn PluginStateSink>>>,
    /// Per-plugin durable snapshot and version metadata (never held across I/O or commits).
    meta: std::sync::Mutex<BTreeMap<String, PluginMeta>>,
    /// One async writer gate per plugin name; slow commits never block other plugins or reads.
    gates: std::sync::Mutex<BTreeMap<String, Arc<PluginGate>>>,
}

/// Runs a read/decision closure or a state-mutating closure once under the plugin's writer gate.
/// `read_under_gate` syncs committed state and never exports or persists; `commit` persists only
/// when the closure returns `true`. `Ok(false)` means the record changed (nothing mutated); `Err`
/// means leadership or persistence failed and local state was reloaded.
pub trait CommitGate: Send + Sync {
    /// Syncs committed state and runs `f` under the gate without exporting or persisting.
    fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError>;
    /// Commits `f` under the gate, persisting only when it returns `true`.
    fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError>;
}

/// In-process [`CommitGate`] without a cluster state sink (used by standalone engine tests).
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectCommit;

impl CommitGate for DirectCommit {
    fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError> {
        f();
        Ok(())
    }

    fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError> {
        Ok(f())
    }
}

/// [`CommitGate`] backed by [`PluginRegistry`].
pub struct RegistryCommit<'a> {
    registry: &'a PluginRegistry,
    plugin: &'a str,
}

impl CommitGate for RegistryCommit<'_> {
    fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError> {
        self.registry
            .with_plugin_job_gate(self.plugin, false, || {
                f();
                false
            })
            .map(|_| ())
    }

    fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError> {
        self.registry.with_plugin_job_gate(self.plugin, true, f)
    }
}

/// Durable sink that stores one plugin's exported state before a mutation is acknowledged.
pub trait PluginStateSink: Send + Sync {
    /// Durably stores `state` for `plugin`.
    fn persist(&self, plugin: &str, state: &str) -> Result<(), QuorixError>;

    /// Durably stores `state` for `plugin`, returning the monotonic cluster state version assigned
    /// to the commit when the store provides one.
    fn persist_versioned(&self, plugin: &str, state: &str) -> Result<Option<u64>, QuorixError> {
        self.persist(plugin, state).map(|()| None)
    }

    /// Like [`Self::persist_versioned`], refusing before append if the committed leader no longer
    /// matches `expected_leader`.
    fn persist_versioned_with_leader(
        &self,
        plugin: &str,
        state: &str,
        _expected_leader: Option<LeaderStamp>,
    ) -> Result<Option<u64>, QuorixError> {
        self.persist_versioned(plugin, state)
    }

    /// Like [`Self::persist_versioned_with_leader`], capping the wait to `deadline` when provided.
    fn persist_versioned_with_leader_until(
        &self,
        plugin: &str,
        state: &str,
        expected_leader: Option<LeaderStamp>,
        _deadline: Option<Instant>,
    ) -> Result<Option<u64>, QuorixError> {
        self.persist_versioned_with_leader(plugin, state, expected_leader)
    }

    /// Waits until this leader has applied every entry committed by prior terms.
    fn wait_caught_up(&self) -> Result<(), QuorixError> {
        Ok(())
    }

    /// Like [`Self::wait_caught_up`], returning the committed leader stamp when known.
    fn wait_caught_up_stamp(&self) -> Result<Option<LeaderStamp>, QuorixError> {
        self.wait_caught_up().map(|()| None)
    }

    /// Like [`Self::wait_caught_up_stamp`], capping the wait to `deadline` when provided.
    fn wait_caught_up_stamp_until(
        &self,
        _deadline: Option<Instant>,
    ) -> Result<Option<LeaderStamp>, QuorixError> {
        self.wait_caught_up_stamp()
    }

    /// Commits a leader-only barrier entry after an unknown commit outcome.
    fn leader_fence(&self) -> Result<(), QuorixError> {
        Ok(())
    }

    /// Like [`Self::leader_fence`], capping the wait to `deadline` when provided.
    fn leader_fence_until(&self, _deadline: Option<Instant>) -> Result<(), QuorixError> {
        self.leader_fence()
    }

    /// Returns the committed `(state_version, value)` for `plugin` currently applied locally.
    fn committed_snapshot(&self, _plugin: &str) -> Option<(u64, Option<String>)> {
        None
    }
}

#[derive(Default)]
struct PluginGate {
    lock: Arc<tokio::sync::Mutex<()>>,
    needs_fence: AtomicBool,
    held_stamp: Mutex<Option<LeaderStamp>>,
    waiter_count: AtomicUsize,
    waiters: Mutex<usize>,
    waiter_cv: Condvar,
}

#[derive(Default)]
struct PluginMeta {
    persisted: Option<String>,
    version: Option<u64>,
}

impl std::fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.plugin_count();
        f.debug_struct("PluginRegistry")
            .field("plugin_count", &count)
            .finish()
    }
}

impl PluginRegistry {
    /// Creates an empty [`PluginRegistry`] with no plugins registered.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`PluginRegistry`] populated with all compiled-in plugins enabled via
    /// Cargo feature flags.
    #[must_use]
    pub fn with_compiled_plugins() -> Self {
        let registry = Self::new();
        register_compiled_plugins(&registry);
        registry
    }

    /// Registers a [`PluginRouter`] instance and indexes its routes.
    pub fn register(&self, plugin: Arc<dyn PluginRouter>) {
        let routes = plugin.routes();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.plugins.push(Arc::clone(&plugin));
        for route in routes {
            inner.routes.push(RegisteredRoute {
                route,
                plugin: Arc::clone(&plugin),
            });
        }
    }

    /// Registers a dynamically described WASM plugin descriptor whose routes return
    /// `501 not_implemented_exception` until backed by a runtime host handler.
    pub fn register_wasm_descriptor(&self, mut metadata: PluginMetadata, routes: Vec<PluginRoute>) {
        metadata.kind = PluginKind::Wasm;
        if metadata.feature_flag.is_none() {
            metadata.feature_flag = Some("plugin-wasm".to_owned());
        }
        self.register(Arc::new(ScaffoldPlugin { metadata, routes }));
    }

    /// Returns the number of registered plugins.
    #[must_use]
    pub fn plugin_count(&self) -> usize {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .plugins
            .len()
    }

    /// Returns metadata for all registered plugins sorted deterministically by `name`.
    #[must_use]
    pub fn list_plugins(&self) -> Vec<PluginMetadata> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut list: Vec<PluginMetadata> = inner.plugins.iter().map(|p| p.metadata()).collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    /// Returns all registered routes.
    #[must_use]
    pub fn list_routes(&self) -> Vec<PluginRoute> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.routes.iter().map(|r| r.route.clone()).collect()
    }

    /// Checks whether any registered plugin route matches `(method, path)`.
    #[must_use]
    pub fn matches_route(&self, method: &str, path: &str) -> bool {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        find_best_match(&inner.routes, method, path).is_some()
    }

    fn gate_for(&self, name: &str) -> Arc<PluginGate> {
        let mut gates = self
            .gates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            gates
                .entry(name.to_owned())
                .or_insert_with(|| Arc::new(PluginGate::default())),
        )
    }

    fn current_sink(&self) -> Option<Arc<dyn PluginStateSink>> {
        self.sink
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn find_plugin(&self, name: &str) -> Option<Arc<dyn PluginRouter>> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner
            .plugins
            .iter()
            .find(|p| p.metadata().name == name)
            .map(Arc::clone)
    }

    /// Dispatches `req` to the highest-priority matching [`PluginRouter`] under `sec`.
    /// Returns `None` if no registered plugin route matches.
    pub async fn dispatch(
        &self,
        mut req: PluginRequest,
        sec: &SecurityContext,
    ) -> Option<Result<PluginResponse, QuorixError>> {
        let (plugin, params) = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            find_best_match(&inner.routes, &req.method, &req.path)?
        };
        req.path_params = params;
        if !plugin.mutates_request(&req) {
            return Some(plugin.handle(req, sec).await);
        }
        let name = plugin.metadata().name;
        let gate = self.gate_for(&name);
        let _writer = lock_gate_async(&gate).await;
        let sink = self.current_sink();
        let stamp =
            match self.prepare_gate_and_sync_until(&name, &plugin, &gate, sink.as_ref(), None) {
                Ok(stamp) => stamp,
                Err(err) => return Some(Err(err)),
            };
        let result = plugin.handle(req, sec).await;
        if let Err(err) =
            self.persist_under_gate_until(&name, &plugin, &gate, sink.as_ref(), stamp, None)
        {
            return Some(Err(err));
        }
        Some(result)
    }

    /// Runs a synchronous background job closure under `name`'s writer gate, syncing committed
    /// state beforehand. When `persist_on_true` is `false`, state is never exported or persisted;
    /// when `true`, state is persisted only if `f()` returns `true`.
    pub fn with_plugin_job_gate(
        &self,
        name: &str,
        persist_on_true: bool,
        f: impl FnOnce() -> bool,
    ) -> Result<bool, QuorixError> {
        let Some(plugin) = self.find_plugin(name) else {
            return Ok(f());
        };
        let gate = self.gate_for(name);
        let _writer = lock_gate_blocking(&gate);
        let _held = HeldGateGuard::push(name);
        let sink = self.current_sink();
        let stamp = self.prepare_gate_and_sync_until(name, &plugin, &gate, sink.as_ref(), None)?;
        *gate
            .held_stamp
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = stamp;
        let _stamp_guard = HeldStampGuard(&gate.held_stamp);
        let mutated = f();
        if persist_on_true && mutated {
            self.persist_under_gate_until(name, &plugin, &gate, sink.as_ref(), stamp, None)?;
        }
        Ok(mutated)
    }

    /// Runs a synchronous background job mutation for `name` under the plugin's writer gate,
    /// syncing committed state beforehand and persisting any state change before releasing the
    /// gate. Re-entrant `apply_cluster_state` calls on this OS thread defer `name` cleanly.
    pub fn run_plugin_job_step<T>(
        &self,
        name: &str,
        f: impl FnOnce() -> T,
    ) -> Result<T, QuorixError> {
        let mut out = None;
        self.with_plugin_job_gate(name, true, || {
            out = Some(f());
            true
        })?;
        Ok(out.expect("job closure runs once"))
    }

    /// Persists `name`'s state while the current OS thread already holds `name`'s writer gate
    /// (used for incremental checkpoints inside a job step).
    pub fn persist_held_plugin_state(&self, name: &str) -> Result<(), QuorixError> {
        if !current_thread_holds_gate(name) {
            return Ok(());
        }
        let Some(plugin) = self.find_plugin(name) else {
            return Ok(());
        };
        let gate = self.gate_for(name);
        let stamp = *gate
            .held_stamp
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sink = self.current_sink();
        self.persist_under_gate_until(name, &plugin, &gate, sink.as_ref(), stamp, None)
    }

    /// Returns a [`CommitGate`] that runs each state-mutating closure once under `name`'s writer
    /// gate and persists when it returns `true`.
    #[must_use]
    pub fn commit_gate<'a>(&'a self, name: &'a str) -> RegistryCommit<'a> {
        RegistryCommit {
            registry: self,
            plugin: name,
        }
    }

    /// Returns plugin names whose recorded durable state version exceeds `min_version`.
    #[must_use]
    pub fn plugins_recorded_above(&self, min_version: u64) -> Vec<String> {
        let meta = self
            .meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        meta.iter()
            .filter(|(_, m)| m.version.is_some_and(|v| v > min_version))
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// Blocks until at least `count` callers are waiting on `name`'s writer gate or `timeout`
    /// elapses.
    #[doc(hidden)]
    #[must_use]
    pub fn wait_for_gate_waiter(&self, name: &str, count: usize, timeout: Duration) -> bool {
        let gate = self.gate_for(name);
        let deadline = Instant::now() + timeout;
        let mut waiters = gate
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *waiters < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, _) = gate
                .waiter_cv
                .wait_timeout(waiters, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            waiters = next;
        }
        true
    }

    /// Installs the durable sink used to persist plugin state after mutating requests.
    ///
    /// Plugins without previously restored state record their current (default) state as the
    /// rollback baseline.
    pub fn set_state_sink(&self, sink: Arc<dyn PluginStateSink>) {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().map(Arc::clone).collect()
        };
        let baselines: Vec<(String, String)> = plugins
            .into_iter()
            .filter_map(|plugin| {
                plugin
                    .export_state()
                    .map(|state| (plugin.metadata().name, state))
            })
            .collect();
        {
            let mut meta = self
                .meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (name, state) in baselines {
                meta.entry(name).or_default().persisted.get_or_insert(state);
            }
        }
        *self
            .sink
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sink);
    }

    /// Restores one plugin's durable state unconditionally (before any request is served, or in
    /// tests without cluster state versions).
    pub fn restore_plugin_state(&self, name: &str, state: &str) -> Result<(), QuorixError> {
        self.restore_plugin_state_at(name, state, None)
    }

    /// Restores one plugin's durable state tagged with its cluster state `version`.
    pub fn restore_plugin_state_at(
        &self,
        name: &str,
        state: &str,
        version: Option<u64>,
    ) -> Result<(), QuorixError> {
        let _ = self.restore_plugin_state_at_or_defer(name, state, version)?;
        Ok(())
    }

    /// Like [`Self::restore_plugin_state_at`], returning `Ok(false)` instead of blocking when
    /// the current OS thread already holds `name`'s writer gate.
    pub fn restore_plugin_state_at_or_defer(
        &self,
        name: &str,
        state: &str,
        version: Option<u64>,
    ) -> Result<bool, QuorixError> {
        let Some(plugin) = self.find_plugin(name) else {
            eprintln!(
                "quorix: warning: persisted state for unknown plugin [{name}] was kept raw and ignored"
            );
            return Ok(true);
        };
        if current_thread_holds_gate(name) {
            return Ok(false);
        }
        let gate = self.gate_for(name);
        let _writer = lock_gate_blocking(&gate);
        self.apply_committed_under_gate(name, &plugin, version, Some(state), false)?;
        Ok(true)
    }

    /// Persists every plugin's state that differs from what is already durable (used on
    /// graceful shutdown), waiting at most 5 seconds for held gates.
    pub fn persist_all_plugin_state(&self) -> Result<(), QuorixError> {
        self.persist_all_plugin_state_with_timeout(Duration::from_secs(5))
    }

    /// Like [`Self::persist_all_plugin_state`], bounding gate waits to `timeout` and running
    /// Persists one plugin's state under its writer gate within `timeout` without touching others.
    pub fn persist_plugin_state_with_timeout(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<(), QuorixError> {
        let Some(plugin) = self.find_plugin(name) else {
            return Ok(());
        };
        let Some(sink) = self.current_sink() else {
            return Ok(());
        };
        self.persist_plugin_until(&plugin, &sink, Instant::now() + timeout)
    }

    fn persist_plugin_until(
        &self,
        plugin: &Arc<dyn PluginRouter>,
        sink: &Arc<dyn PluginStateSink>,
        deadline: Instant,
    ) -> Result<(), QuorixError> {
        let name = plugin.metadata().name;
        let gate = self.gate_for(&name);
        let remaining = deadline.saturating_duration_since(Instant::now());
        let Some(_writer) = lock_gate_with_timeout(&gate, remaining) else {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "timed out waiting for plugin [{name}] gate during bounded state persist"
                ),
            });
        };
        let _held = HeldGateGuard::push(&name);
        let stamp =
            self.prepare_gate_and_sync_until(&name, plugin, &gate, Some(sink), Some(deadline))?;
        self.persist_under_gate_until(&name, plugin, &gate, Some(sink), stamp, Some(deadline))
    }

    /// fence/catch-up/reload under each acquired gate before persisting.
    pub fn persist_all_plugin_state_with_timeout(
        &self,
        timeout: Duration,
    ) -> Result<(), QuorixError> {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().map(Arc::clone).collect()
        };
        let Some(sink) = self.current_sink() else {
            return Ok(());
        };
        let deadline = Instant::now() + timeout;
        for plugin in plugins {
            self.persist_plugin_until(&plugin, &sink, deadline)?;
        }
        Ok(())
    }

    fn prepare_gate_and_sync_until(
        &self,
        name: &str,
        plugin: &Arc<dyn PluginRouter>,
        gate: &PluginGate,
        sink: Option<&Arc<dyn PluginStateSink>>,
        deadline: Option<Instant>,
    ) -> Result<Option<LeaderStamp>, QuorixError> {
        let Some(sink) = sink else {
            return Ok(None);
        };
        let mut force_reload = false;
        if gate.needs_fence.load(Ordering::Acquire) {
            sink.leader_fence_until(deadline)
                .map_err(normalize_unknown_commit_error)?;
            gate.needs_fence.store(false, Ordering::Release);
            force_reload = true;
        }
        let stamp = sink
            .wait_caught_up_stamp_until(deadline)
            .map_err(normalize_unknown_commit_error)?;
        if let Some((ver, val)) = sink.committed_snapshot(name) {
            self.apply_committed_under_gate(name, plugin, Some(ver), val.as_deref(), force_reload)?;
        }
        Ok(stamp)
    }

    fn apply_committed_under_gate(
        &self,
        name: &str,
        plugin: &Arc<dyn PluginRouter>,
        version: Option<u64>,
        state: Option<&str>,
        force_reload: bool,
    ) -> Result<(), QuorixError> {
        let Some(state) = state else {
            return Ok(());
        };
        if !force_reload && let Some(ver) = version {
            let mut meta = self
                .meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(m) = meta.get_mut(name) {
                if m.version.is_some_and(|cur| ver <= cur) {
                    return Ok(());
                }
                if m.persisted.as_deref() == Some(state) {
                    // Advance the seen version even when the payload matches so an older snapshot
                    // arriving later is rejected.
                    m.version = Some(ver);
                    return Ok(());
                }
            }
        }
        plugin
            .import_state(state)
            .map_err(|err| QuorixError::StorageCorruption {
                reason: format!("persisted state of plugin [{name}] is invalid: {err}"),
                caused_by: None,
            })?;
        let mut meta = self
            .meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = meta.entry(name.to_owned()).or_default();
        entry.persisted = Some(state.to_owned());
        match version {
            Some(ver) => {
                entry.version = Some(entry.version.map_or(ver, |cur| cur.max(ver)));
            }
            None => entry.version = None,
        }
        Ok(())
    }

    fn persist_under_gate_until(
        &self,
        name: &str,
        plugin: &Arc<dyn PluginRouter>,
        gate: &PluginGate,
        sink: Option<&Arc<dyn PluginStateSink>>,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> Result<(), QuorixError> {
        let Some(sink) = sink else {
            return Ok(());
        };
        let Some(state) = plugin.export_state() else {
            return Ok(());
        };
        let unchanged = {
            let meta = self
                .meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            meta.get(name)
                .and_then(|m| m.persisted.as_deref())
                .is_some_and(|old| old == state)
        };
        if unchanged {
            return Ok(());
        }
        let version =
            match sink.persist_versioned_with_leader_until(name, &state, expected_leader, deadline)
            {
                Ok(version) => version,
                Err(err) => {
                    if is_unknown_commit_error(&err) {
                        gate.needs_fence.store(true, Ordering::Release);
                    }
                    self.reload_after_failure(name, plugin, sink);
                    return Err(normalize_unknown_commit_error(err));
                }
            };
        let mut meta = self
            .meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = meta.entry(name.to_owned()).or_default();
        entry.persisted = Some(state);
        if let Some(ver) = version {
            entry.version = Some(entry.version.map_or(ver, |cur| cur.max(ver)));
        }
        Ok(())
    }

    fn reload_after_failure(
        &self,
        name: &str,
        plugin: &Arc<dyn PluginRouter>,
        sink: &Arc<dyn PluginStateSink>,
    ) {
        if let Some((ver, Some(committed))) = sink.committed_snapshot(name) {
            if plugin.import_state(&committed).is_ok() {
                let mut meta = self
                    .meta
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let entry = meta.entry(name.to_owned()).or_default();
                entry.persisted = Some(committed);
                entry.version = Some(entry.version.map_or(ver, |cur| cur.max(ver)));
            }
            return;
        }
        let fallback = {
            let meta = self
                .meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            meta.get(name).and_then(|m| m.persisted.clone())
        };
        if let Some(old) = fallback {
            let _ = plugin.import_state(&old);
        }
    }

    /// Invokes [`PluginRouter::on_start`] on every registered plugin.
    pub async fn start_all(&self) -> Result<(), QuorixError> {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().map(Arc::clone).collect()
        };
        for plugin in plugins {
            plugin.on_start().await?;
        }
        Ok(())
    }

    /// Invokes [`PluginRouter::on_shutdown`] on every registered plugin in reverse order.
    pub async fn shutdown_all(&self) -> Result<(), QuorixError> {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().rev().map(Arc::clone).collect()
        };
        for plugin in plugins {
            plugin.on_shutdown().await?;
        }
        Ok(())
    }

    /// Invokes [`PluginRouter::post_restore_hook`] on every registered plugin for `index_name`.
    pub async fn run_post_restore_hooks(&self, index_name: &str) -> Result<(), QuorixError> {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().map(Arc::clone).collect()
        };
        for plugin in plugins {
            plugin.post_restore_hook(index_name).await?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MatchPriority {
    exact_method: u8,
    exact_segments: usize,
    param_segments: usize,
    non_wildcard: u8,
    pattern_len: usize,
}

fn split_segments(path: &str) -> Vec<&str> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        Vec::new()
    } else {
        trimmed.split('/').collect()
    }
}

fn match_pattern(
    route: &PluginRoute,
    method: &str,
    path: &str,
) -> Option<(MatchPriority, BTreeMap<String, String>)> {
    let exact_method = if route.method == "*" {
        0
    } else if route.method.eq_ignore_ascii_case(method) {
        1
    } else {
        return None;
    };

    let pat_segs = split_segments(&route.path_pattern);
    let path_segs = split_segments(path);
    let mut params = BTreeMap::new();
    let mut exact_segments = 0usize;
    let mut param_segments = 0usize;
    let mut non_wildcard = 1u8;

    let mut pi = 0usize;
    let mut si = 0usize;
    while pi < pat_segs.len() {
        let pat = pat_segs[pi];
        if pat == "*" && pi + 1 == pat_segs.len() {
            non_wildcard = 0;
            // Trailing wildcard matches zero or more remaining path segments.
            si = path_segs.len();
            break;
        }
        if si >= path_segs.len() {
            return None;
        }
        let seg = path_segs[si];
        if let Some(name) = pat.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            if !name.is_empty() {
                params.insert(name.to_owned(), seg.to_owned());
            }
            param_segments += 1;
        } else if pat == seg {
            exact_segments += 1;
        } else {
            return None;
        }
        pi += 1;
        si += 1;
    }

    if si != path_segs.len() {
        return None;
    }

    let priority = MatchPriority {
        exact_method,
        exact_segments,
        param_segments,
        non_wildcard,
        pattern_len: pat_segs.len(),
    };
    Some((priority, params))
}

fn find_best_match(
    routes: &[RegisteredRoute],
    method: &str,
    path: &str,
) -> Option<(Arc<dyn PluginRouter>, BTreeMap<String, String>)> {
    struct BestMatch<'a> {
        priority: MatchPriority,
        entry: &'a RegisteredRoute,
        params: BTreeMap<String, String>,
    }

    let mut best: Option<BestMatch<'_>> = None;
    for entry in routes {
        if let Some((priority, params)) = match_pattern(&entry.route, method, path) {
            let replace = match &best {
                None => true,
                Some(curr) => match priority.cmp(&curr.priority) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => {
                        (
                            entry.route.path_pattern.as_str(),
                            entry.route.operation_id.as_str(),
                        ) < (
                            curr.entry.route.path_pattern.as_str(),
                            curr.entry.route.operation_id.as_str(),
                        )
                    }
                },
            };
            if replace {
                best = Some(BestMatch {
                    priority,
                    entry,
                    params,
                });
            }
        }
    }
    best.map(|m| (Arc::clone(&m.entry.plugin), m.params))
}

struct ScaffoldPlugin {
    metadata: PluginMetadata,
    routes: Vec<PluginRoute>,
}

impl PluginRouter for ScaffoldPlugin {
    fn metadata(&self) -> PluginMetadata {
        self.metadata.clone()
    }

    fn routes(&self) -> Vec<PluginRoute> {
        self.routes.clone()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        let component = self.metadata.component.clone();
        let path = req.path;
        Box::pin(async move {
            let reason = format!(
                "plugin `{component}` route `{path}` is registered as a scaffold and not yet implemented"
            );
            let escaped = escape_json_str(&reason);
            let body = format!(
                "{{\"error\":{{\"root_cause\":[{{\"type\":\"not_implemented_exception\",\"reason\":\"{escaped}\"}}],\"type\":\"not_implemented_exception\",\"reason\":\"{escaped}\"}},\"status\":501}}"
            );
            Ok(PluginResponse::json(501, body.into_bytes()))
        })
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn register_compiled_plugins(registry: &PluginRegistry) {
    #[cfg(feature = "plugin-ism")]
    registry.register(Arc::new(crate::ism::IsmPluginRouter::new(
        crate::ism::IsmEngine::in_memory_default(),
    )));

    #[cfg(feature = "plugin-alerting")]
    registry.register(Arc::new(
        crate::notifications::NotificationsPluginRouter::default(),
    ));

    #[cfg(feature = "plugin-alerting")]
    registry.register(Arc::new(crate::alerting::AlertingPluginRouter::new(
        crate::alerting::AlertingEngine::in_memory_default(),
    )));

    #[cfg(feature = "plugin-ad")]
    registry.register(Arc::new(crate::ad::AdPluginRouter::default()));

    #[cfg(feature = "plugin-rollups")]
    registry.register(Arc::new(
        crate::rollups::RollupsTransformsPluginRouter::in_memory_default(),
    ));

    #[cfg(feature = "plugin-ltr")]
    registry.register(Arc::new(crate::ltr::LtrPluginRouter::default()));

    #[cfg(feature = "plugin-relevance")]
    registry.register(Arc::new(crate::relevance::RelevancePluginRouter::default()));

    #[cfg(feature = "plugin-flow")]
    registry.register(Arc::new(
        crate::flow::FlowFrameworkPluginRouter::in_memory_default(),
    ));

    #[cfg(feature = "plugin-geo")]
    registry.register(Arc::new(
        crate::geospatial::GeospatialPluginRouter::default(),
    ));

    #[cfg(feature = "plugin-obs")]
    registry.register(Arc::new(
        crate::observability::ObservabilityPluginRouter::default(),
    ));

    #[cfg(feature = "plugin-secana")]
    registry.register(Arc::new(
        crate::security_analytics::SecurityAnalyticsPluginRouter::default(),
    ));

    #[cfg(feature = "plugin-wasm")]
    registry.register(Arc::new(crate::wasm::WasmHostPluginRouter::new()));

    let _ = registry;
}
