//! Object-safe [`PluginRouter`] dispatch trait, [`PluginRegistry`], and compile-time
//! feature-gated plugin scaffolds.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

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
    durable: std::sync::Mutex<DurablePluginState>,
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
}

#[derive(Default)]
struct DurablePluginState {
    sink: Option<Arc<dyn PluginStateSink>>,
    /// Last state known to be durable, per plugin name.
    persisted: BTreeMap<String, String>,
    /// Cluster state version of the last persisted or restored state, per plugin name.
    versions: BTreeMap<String, u64>,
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
        let mutating = !matches!(req.method.as_str(), "GET" | "HEAD" | "OPTIONS");
        let result = plugin.handle(req, sec).await;
        if mutating && let Err(err) = self.persist_plugin_state(&plugin) {
            return Some(Err(err));
        }
        Some(result)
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
        let mut durable = self
            .durable
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for plugin in plugins {
            if let Some(state) = plugin.export_state() {
                durable
                    .persisted
                    .entry(plugin.metadata().name)
                    .or_insert(state);
            }
        }
        durable.sink = Some(sink);
    }

    /// Restores one plugin's durable state unconditionally (before any request is served, or in
    /// tests without cluster state versions).
    pub fn restore_plugin_state(&self, name: &str, state: &str) -> Result<(), QuorixError> {
        self.restore_plugin_state_at(name, state, None)
    }

    /// Restores one plugin's durable state tagged with its cluster state `version`.
    ///
    /// When `version` is `Some(v)` and a state at version `>= v` was already persisted or restored
    /// for `name`, the older snapshot is ignored so delayed state-follower deliveries cannot
    /// revert newer local commits.
    pub fn restore_plugin_state_at(
        &self,
        name: &str,
        state: &str,
        version: Option<u64>,
    ) -> Result<(), QuorixError> {
        let plugin = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner
                .plugins
                .iter()
                .find(|p| p.metadata().name == name)
                .map(Arc::clone)
        };
        let Some(plugin) = plugin else {
            eprintln!(
                "quorix: warning: persisted state for unknown plugin [{name}] was kept raw and ignored"
            );
            return Ok(());
        };
        let mut durable = self
            .durable
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Unrelated metadata deltas advance `state.state_version` without changing this plugin's
        // document, so skip both stale versions and snapshots equal to what is already durable
        // (avoiding rollback of uncommitted in-memory job ticks).
        if let Some(ver) = version
            && (durable.versions.get(name).is_some_and(|&cur| ver <= cur)
                || durable.persisted.get(name).is_some_and(|old| old == state))
        {
            return Ok(());
        }
        plugin
            .import_state(state)
            .map_err(|err| QuorixError::StorageCorruption {
                reason: format!("persisted state of plugin [{name}] is invalid: {err}"),
                caused_by: None,
            })?;
        durable.persisted.insert(name.to_owned(), state.to_owned());
        match version {
            Some(ver) => {
                durable.versions.insert(name.to_owned(), ver);
            }
            None => {
                durable.versions.remove(name);
            }
        }
        Ok(())
    }

    /// Persists every plugin's state that differs from what is already durable (used on
    /// graceful shutdown to capture background progress).
    pub fn persist_all_plugin_state(&self) -> Result<(), QuorixError> {
        let plugins: Vec<Arc<dyn PluginRouter>> = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.plugins.iter().map(Arc::clone).collect()
        };
        for plugin in plugins {
            self.persist_plugin_state(&plugin)?;
        }
        Ok(())
    }

    /// Exports `plugin`'s state and, when it changed, writes it durably. If the write fails the
    /// plugin is rolled back to the last durable state and the error is returned.
    fn persist_plugin_state(&self, plugin: &Arc<dyn PluginRouter>) -> Result<(), QuorixError> {
        let mut durable = self
            .durable
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sink) = durable.sink.clone() else {
            return Ok(());
        };
        let Some(state) = plugin.export_state() else {
            return Ok(());
        };
        let name = plugin.metadata().name;
        if durable
            .persisted
            .get(&name)
            .is_some_and(|old| *old == state)
        {
            return Ok(());
        }
        let version = match sink.persist_versioned(&name, &state) {
            Ok(version) => version,
            Err(err) => {
                if let Some(old) = durable.persisted.get(&name) {
                    let _ = plugin.import_state(old);
                }
                return Err(err);
            }
        };
        durable.persisted.insert(name.clone(), state);
        if let Some(ver) = version {
            durable
                .versions
                .entry(name)
                .and_modify(|cur| *cur = (*cur).max(ver))
                .or_insert(ver);
        }
        Ok(())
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
