//! `ObservabilityPluginRouter` implementing all 7 OpenSearch 3.10.1 Observability REST routes.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::json::{ObsJson, parse_json};
use super::store::{ListObjectsFilter, ObservabilityEngine};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// All 7 OpenSearch 3.10.1 Observability REST operations matching `routes_table.rs`.
pub const OBSERVABILITY_API_OPERATIONS: &[(&str, &str, &str)] = &[
    (
        "GET",
        "/_plugins/_observability/_local/stats",
        "observability.get_localstats.0",
    ),
    (
        "GET",
        "/_plugins/_observability/object",
        "observability.list_objects.0",
    ),
    (
        "POST",
        "/_plugins/_observability/object",
        "observability.create_object.0",
    ),
    (
        "DELETE",
        "/_plugins/_observability/object",
        "observability.delete_objects.0",
    ),
    (
        "GET",
        "/_plugins/_observability/object/{object_id}",
        "observability.get_object.0",
    ),
    (
        "PUT",
        "/_plugins/_observability/object/{object_id}",
        "observability.update_object.0",
    ),
    (
        "DELETE",
        "/_plugins/_observability/object/{object_id}",
        "observability.delete_object.0",
    ),
];

/// [`PluginRouter`] implementation for `opensearch-observability`.
pub struct ObservabilityPluginRouter {
    engine: Arc<ObservabilityEngine>,
}

impl Default for ObservabilityPluginRouter {
    fn default() -> Self {
        Self::new(Arc::new(ObservabilityEngine::new()))
    }
}

impl ObservabilityPluginRouter {
    /// Creates an [`ObservabilityPluginRouter`] backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<ObservabilityEngine>) -> Self {
        Self { engine }
    }

    /// Returns the underlying [`ObservabilityEngine`].
    #[must_use]
    pub fn engine(&self) -> &Arc<ObservabilityEngine> {
        &self.engine
    }

    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let is_read = req.method.eq_ignore_ascii_case("GET");
        if let Err(reason) = authorize(sec, is_read) {
            return error_response(403, "security_exception", &reason);
        }

        let path = req.path.trim_end_matches('/');
        let method = req.method.to_ascii_uppercase();

        match (method.as_str(), path) {
            ("GET", "/_plugins/_observability/_local/stats") => {
                let stats = self.engine.local_stats();
                PluginResponse::json(200, stats.to_json().to_json_bytes())
            }
            ("POST", "/_plugins/_observability/object") => self.handle_create(&req.body, sec),
            ("GET", "/_plugins/_observability/object") => self.handle_list(&req),
            ("DELETE", "/_plugins/_observability/object") => self.handle_delete_batch(&req),
            _ => {
                let Some(object_id) = req.path_params.get("object_id").cloned() else {
                    return error_response(
                        404,
                        "resource_not_found_exception",
                        &format!("No observability handler for {method} {path}"),
                    );
                };
                match method.as_str() {
                    "GET" => self.handle_get(&object_id),
                    "PUT" => self.handle_update(&object_id, &req.body),
                    "DELETE" => self.handle_delete(&object_id),
                    _ => error_response(
                        405,
                        "method_not_allowed",
                        &format!("Method {method} not allowed for {path}"),
                    ),
                }
            }
        }
    }

    fn handle_create(&self, body: &[u8], sec: &SecurityContext) -> PluginResponse {
        let json = match parse_json(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parse_exception", &e),
        };
        let tenant = match &sec.tenant {
            quorix_common::Tenant::Global => "__global__",
            quorix_common::Tenant::Private => "__user__",
            quorix_common::Tenant::Custom(name) => name.as_str(),
        };
        match self.engine.create_object(&json, tenant) {
            Ok(obj) => {
                let mut out = ObsJson::object();
                out.insert("objectId", ObsJson::string(obj.object_id));
                PluginResponse::json(200, out.to_json_bytes())
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_get(&self, object_id: &str) -> PluginResponse {
        match self.engine.get_object(object_id) {
            Some(obj) => {
                let mut out = ObsJson::object();
                out.insert("startIndex", ObsJson::u64(0));
                out.insert("totalHits", ObsJson::u64(1));
                out.insert("totalHitRelation", ObsJson::string("eq"));
                out.insert(
                    "observabilityObjectList",
                    ObsJson::Array(vec![obj.to_json()]),
                );
                PluginResponse::json(200, out.to_json_bytes())
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("Observability object [{object_id}] not found"),
            ),
        }
    }

    fn handle_update(&self, object_id: &str, body: &[u8]) -> PluginResponse {
        let json = match parse_json(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parse_exception", &e),
        };
        match self.engine.update_object(object_id, &json) {
            Ok(obj) => {
                let mut out = ObsJson::object();
                out.insert("objectId", ObsJson::string(obj.object_id));
                PluginResponse::json(200, out.to_json_bytes())
            }
            Err(msg) if msg.contains("not found") => {
                error_response(404, "resource_not_found_exception", &msg)
            }
            Err(msg) => error_response(400, "illegal_argument_exception", &msg),
        }
    }

    fn handle_delete(&self, object_id: &str) -> PluginResponse {
        if self.engine.delete_object(object_id) {
            let mut status = ObsJson::object();
            status.insert(object_id.to_owned(), ObsJson::string("OK"));
            let mut out = ObsJson::object();
            out.insert("deleteResponseList", status);
            PluginResponse::json(200, out.to_json_bytes())
        } else {
            error_response(
                404,
                "resource_not_found_exception",
                &format!("Observability object [{object_id}] not found"),
            )
        }
    }

    fn handle_delete_batch(&self, req: &PluginRequest) -> PluginResponse {
        let raw_list = req
            .query
            .get("objectIdList")
            .or_else(|| req.query.get("objectId"))
            .map(String::as_str)
            .unwrap_or("");
        let ids: Vec<String> = raw_list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if ids.is_empty() {
            return error_response(
                400,
                "illegal_argument_exception",
                "DELETE /_plugins/_observability/object requires [objectIdList] query parameter",
            );
        }
        let statuses = self.engine.delete_objects(&ids);
        let mut resp_map = ObsJson::object();
        for (id, st) in statuses {
            resp_map.insert(id, ObsJson::string(st));
        }
        let mut out = ObsJson::object();
        out.insert("deleteResponseList", resp_map);
        PluginResponse::json(200, out.to_json_bytes())
    }

    fn handle_list(&self, req: &PluginRequest) -> PluginResponse {
        let filter = ListObjectsFilter {
            object_type: req.query.get("objectType").cloned(),
            name: req.query.get("name").cloned(),
            from_index: req
                .query
                .get("fromIndex")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0),
            max_items: req
                .query
                .get("maxItems")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1000),
        };
        let (total, items) = self.engine.list_objects(&filter);
        let mut out = ObsJson::object();
        out.insert("startIndex", ObsJson::u64(filter.from_index as u64));
        out.insert("totalHits", ObsJson::u64(total as u64));
        out.insert("totalHitRelation", ObsJson::string("eq"));
        out.insert(
            "observabilityObjectList",
            ObsJson::Array(items.into_iter().map(|o| o.to_json()).collect()),
        );
        PluginResponse::json(200, out.to_json_bytes())
    }
}

impl PluginRouter for ObservabilityPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "observability".to_owned(),
            component: "opensearch-observability".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Observability saved objects and local stats plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-obs".to_owned()),
            namespaces: vec!["/_plugins/_observability".to_owned()],
            classname: "org.opensearch.observability.ObservabilityPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        OBSERVABILITY_API_OPERATIONS
            .iter()
            .map(|(method, path, op)| PluginRoute::new(*method, *path, *op))
            .collect()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        let resp = self.dispatch_request(req, sec);
        Box::pin(async move { Ok(resp) })
    }
}

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
        && sec.is_unrestricted()
    {
        return Ok(());
    }
    let roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|r| r.to_ascii_lowercase())
        .collect();
    let admin = [
        "all_access",
        "admin",
        "security_manager",
        "observability_full_access",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admin.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = [
            "read",
            "viewer",
            "observability_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    Err(format!(
        "principal [{}] is not authorized for Observability operations with roles {:?}",
        sec.principal.username, roles
    ))
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let mut rc_item = ObsJson::object();
    rc_item.insert("type", ObsJson::string(error_type));
    rc_item.insert("reason", ObsJson::string(reason));
    let mut err = ObsJson::object();
    err.insert("root_cause", ObsJson::Array(vec![rc_item]));
    err.insert("type", ObsJson::string(error_type));
    err.insert("reason", ObsJson::string(reason));
    let mut body = ObsJson::object();
    body.insert("error", err);
    body.insert("status", ObsJson::u64(u64::from(status)));
    PluginResponse::json(status, body.to_json_bytes())
}
