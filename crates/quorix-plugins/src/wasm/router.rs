//! OpenSearch-compatible `/_plugins/_wasm` plugin router backed by the hardened host.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

use super::config::WasmHostConfig;
use super::error::WasmHostError;
use super::host::{WasmExecutionOutput, WasmExecutionRequest, WasmHost, WasmModuleSummary};

/// Exact `(METHOD, PATH)` table of WASM host REST endpoints.
pub const WASM_HOST_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_wasm/modules"),
    ("PUT", "/_plugins/_wasm/modules/{module_id}"),
    ("GET", "/_plugins/_wasm/modules/{module_id}"),
    ("DELETE", "/_plugins/_wasm/modules/{module_id}"),
    ("POST", "/_plugins/_wasm/modules/{module_id}/_execute"),
];

const WASM_ADMIN_ROLES: &[&str] = &[
    "all_access",
    "admin",
    "security_manager",
    "cluster_manager",
    "wasm_admin",
    "wasm_host_admin",
    "manage_wasm",
];

const WASM_READ_ROLES: &[&str] = &[
    "read",
    "viewer",
    "readonly",
    "read_only",
    "wasm_read",
    "wasm_reader",
];

fn operation_id(method: &str, path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '{' | '}' => {}
            '/' => normalized.push('.'),
            other => normalized.push(other),
        }
    }
    format!(
        "wasm.{}.{}",
        method.to_ascii_lowercase(),
        normalized.trim_matches('.')
    )
}

/// Authorizes a WASM host operation under `sec`.
pub fn authorize_wasm(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if sec.is_unrestricted()
        && sec.principal.username.trim().is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
    {
        return Ok(());
    }
    let roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|role| role.to_ascii_lowercase())
        .collect();
    if roles
        .iter()
        .any(|role| WASM_ADMIN_ROLES.contains(&role.as_str()))
    {
        return Ok(());
    }
    if read_only
        && roles
            .iter()
            .any(|role| WASM_READ_ROLES.contains(&role.as_str()))
    {
        return Ok(());
    }
    Err(format!(
        "principal [{}] is not authorized for WASM host {} operations",
        sec.principal.username,
        if read_only { "read" } else { "write" }
    ))
}

/// Compiled-in WASM host [`PluginRouter`] implementation.
pub struct WasmHostPluginRouter {
    config: WasmHostConfig,
    host: RwLock<Option<Arc<WasmHost>>>,
}

impl std::fmt::Debug for WasmHostPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmHostPluginRouter")
            .field("config", &self.config)
            .field("host_initialized", &self.host_initialized())
            .finish()
    }
}

impl Default for WasmHostPluginRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmHostPluginRouter {
    /// Creates a lazy WASM host router using default hardened configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WasmHostConfig::default(),
            host: RwLock::new(None),
        }
    }

    /// Creates a lazy WASM host router with an explicit configuration.
    #[must_use]
    pub fn with_config(config: WasmHostConfig) -> Self {
        Self {
            config,
            host: RwLock::new(None),
        }
    }

    /// Creates a router backed by an already-constructed [`WasmHost`].
    #[must_use]
    pub fn with_host(host: Arc<WasmHost>) -> Self {
        let config = host.config().clone();
        Self {
            config,
            host: RwLock::new(Some(host)),
        }
    }

    fn host_initialized(&self) -> bool {
        self.host
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Returns the shared [`WasmHost`], initializing it lazily if needed.
    pub fn host(&self) -> Result<Arc<WasmHost>, WasmHostError> {
        {
            let guard = self
                .host
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(host) = guard.as_ref() {
                return Ok(Arc::clone(host));
            }
        }
        let mut guard = self
            .host
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(host) = guard.as_ref() {
            return Ok(Arc::clone(host));
        }
        let host = Arc::new(WasmHost::new(self.config.clone())?);
        *guard = Some(Arc::clone(&host));
        Ok(host)
    }

    async fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/').to_owned();
        let op = match parse_operation(&method, &path, &req.path_params) {
            Ok(op) => op,
            Err(response) => return response,
        };
        if let Err(reason) = authorize_wasm(sec, op.is_read_only()) {
            return error_response(403, "security_exception", &reason);
        }
        let host = match self.host() {
            Ok(host) => host,
            Err(err) => return wasm_error_response(&err),
        };
        match op {
            WasmOp::ListModules => {
                let modules = host.list_modules();
                let body = modules_list_json(&modules);
                PluginResponse::json(200, body.into_bytes())
            }
            WasmOp::Register(module_id) => {
                match host.register_module(module_id.clone(), req.body) {
                    Ok(summary) => {
                        let body = format!(
                            "{{\"acknowledged\":true,\"module_id\":\"{}\",\"raw_bytes\":{},\"wit_interface\":\"{}\",\"compiled_locally\":true}}",
                            escape_json(&summary.module_id),
                            summary.raw_bytes,
                            escape_json(summary.wit_interface)
                        );
                        PluginResponse::json(201, body.into_bytes())
                    }
                    Err(err) => wasm_error_response(&err),
                }
            }
            WasmOp::GetModule(module_id) => match host.get_module(&module_id) {
                Some(summary) => {
                    PluginResponse::json(200, module_summary_json(&summary).into_bytes())
                }
                None => wasm_error_response(&WasmHostError::ModuleNotFound(module_id)),
            },
            WasmOp::RemoveModule(module_id) => match host.remove_module(&module_id) {
                Some(summary) => {
                    let body = format!(
                        "{{\"acknowledged\":true,\"module_id\":\"{}\"}}",
                        escape_json(&summary.module_id)
                    );
                    PluginResponse::json(200, body.into_bytes())
                }
                None => wasm_error_response(&WasmHostError::ModuleNotFound(module_id)),
            },
            WasmOp::Execute(module_id) => {
                let request = WasmExecutionRequest {
                    doc: req.body,
                    fields: BTreeMap::new(),
                };
                let future = match host.execute_module_future(&module_id, request) {
                    Ok(future) => future,
                    Err(err) => return wasm_error_response(&err),
                };
                match future.await {
                    Ok(output) => {
                        PluginResponse::json(200, execution_output_json(&output).into_bytes())
                    }
                    Err(err) => wasm_error_response(&err),
                }
            }
        }
    }
}

impl PluginRouter for WasmHostPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "wasm-host".to_owned(),
            component: "quorix-wasm-host".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "Quorix hardened WebAssembly (wasmtime WIT) plugin host".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-wasm".to_owned()),
            namespaces: vec!["/_plugins/_wasm".to_owned()],
            classname: "io.quorix.plugins.wasm.WasmHostPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        WASM_HOST_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec).await) })
    }
}

enum WasmOp {
    ListModules,
    Register(String),
    GetModule(String),
    RemoveModule(String),
    Execute(String),
}

impl WasmOp {
    const fn is_read_only(&self) -> bool {
        matches!(self, Self::ListModules | Self::GetModule(_))
    }
}

fn parse_operation(
    method: &str,
    path: &str,
    _path_params: &BTreeMap<String, String>,
) -> Result<WasmOp, PluginResponse> {
    let Some(rest) = path.strip_prefix("/_plugins/_wasm/modules") else {
        return Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("WASM host route [{method} {path}] not found"),
        ));
    };
    let rest = rest.trim_matches('/');
    if rest.is_empty() {
        return match method {
            "GET" => Ok(WasmOp::ListModules),
            _ => Err(method_not_allowed(method, path)),
        };
    }
    let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
    match (method, parts.as_slice()) {
        ("PUT", [module_id]) => Ok(WasmOp::Register((*module_id).to_owned())),
        ("GET", [module_id]) => Ok(WasmOp::GetModule((*module_id).to_owned())),
        ("DELETE", [module_id]) => Ok(WasmOp::RemoveModule((*module_id).to_owned())),
        ("POST", [module_id, "_execute"]) => Ok(WasmOp::Execute((*module_id).to_owned())),
        _ => Err(method_not_allowed(method, path)),
    }
}

fn method_not_allowed(method: &str, path: &str) -> PluginResponse {
    error_response(
        405,
        "illegal_argument_exception",
        &format!("method [{method}] is not allowed for WASM host path [{path}]"),
    )
}

fn error_response(status: u16, kind: &str, reason: &str) -> PluginResponse {
    let escaped = escape_json(reason);
    let body = format!(
        "{{\"error\":{{\"root_cause\":[{{\"type\":\"{kind}\",\"reason\":\"{escaped}\"}}],\"type\":\"{kind}\",\"reason\":\"{escaped}\"}},\"status\":{status}}}"
    );
    PluginResponse::json(status, body.into_bytes())
}

fn wasm_error_response(err: &WasmHostError) -> PluginResponse {
    error_response(err.http_status(), err.error_type(), &err.to_string())
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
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

fn module_summary_json(summary: &WasmModuleSummary) -> String {
    format!(
        "{{\"module_id\":\"{}\",\"raw_bytes\":{},\"wit_interface\":\"{}\",\"compiled_locally\":{}}}",
        escape_json(&summary.module_id),
        summary.raw_bytes,
        escape_json(summary.wit_interface),
        summary.compiled_locally
    )
}

fn modules_list_json(modules: &[WasmModuleSummary]) -> String {
    let items: Vec<String> = modules.iter().map(module_summary_json).collect();
    format!("{{\"modules\":[{}]}}", items.join(","))
}

fn execution_output_json(output: &WasmExecutionOutput) -> String {
    let scores: Vec<String> = output
        .emitted_scores
        .iter()
        .map(|score| format!("{score:?}"))
        .collect();
    let logs: Vec<String> = output
        .logs
        .iter()
        .map(|entry| {
            format!(
                "{{\"level\":{},\"message\":\"{}\"}}",
                entry.level,
                escape_json(&entry.message)
            )
        })
        .collect();
    let transformed: Vec<String> = output
        .transformed_docs
        .iter()
        .map(|doc| format!("\"{}\"", escape_json(&String::from_utf8_lossy(doc))))
        .collect();
    format!(
        "{{\"module_id\":\"{}\",\"score\":{:?},\"emitted_scores\":[{}],\"logs\":[{}],\"transformed_docs\":[{}],\"resource_handles_used\":{},\"doc_bytes\":{},\"fuel_consumed\":{},\"fuel_remaining\":{}}}",
        escape_json(&output.module_id),
        output.score,
        scores.join(","),
        logs.join(","),
        transformed.join(","),
        output.resource_handles_used,
        output.doc_bytes,
        output.fuel_consumed,
        output.fuel_remaining,
    )
}
