//! `SecurityAnalyticsPluginRouter` implementing all 3 OpenSearch 3.10.1 Security Analytics routes.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::json::SecAnaJson;
use super::sigma::SecurityAnalyticsEngine;
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// All 3 OpenSearch 3.10.1 Security Analytics REST operations matching `routes_table.rs`.
pub const SECURITY_ANALYTICS_API_OPERATIONS: &[(&str, &str, &str)] = &[
    (
        "GET",
        "/_plugins/_security_analytics/alerts",
        "security_analytics.get_alerts.0",
    ),
    (
        "GET",
        "/_plugins/_security_analytics/findings/_search",
        "security_analytics.get_findings.0",
    ),
    (
        "GET",
        "/_plugins/_security_analytics/findings/correlate",
        "security_analytics.search_finding_correlations.0",
    ),
];

/// [`PluginRouter`] implementation for `opensearch-security-analytics`.
pub struct SecurityAnalyticsPluginRouter {
    engine: Arc<SecurityAnalyticsEngine>,
}

impl Default for SecurityAnalyticsPluginRouter {
    fn default() -> Self {
        Self::new(Arc::new(SecurityAnalyticsEngine::new()))
    }
}

impl SecurityAnalyticsPluginRouter {
    /// Creates a [`SecurityAnalyticsPluginRouter`] backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<SecurityAnalyticsEngine>) -> Self {
        Self { engine }
    }

    /// Returns the underlying [`SecurityAnalyticsEngine`].
    #[must_use]
    pub fn engine(&self) -> &Arc<SecurityAnalyticsEngine> {
        &self.engine
    }

    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        if let Err(reason) = authorize(sec) {
            return error_response(403, "security_exception", &reason);
        }
        let path = req.path.trim_end_matches('/');
        let method = req.method.to_ascii_uppercase();
        let detector_id = req.query.get("detector_id").map(String::as_str);
        let severity = req.query.get("severityLevel").map(String::as_str);

        match (method.as_str(), path) {
            ("GET", "/_plugins/_security_analytics/alerts") => {
                let alerts = self.engine.list_alerts(detector_id, severity);
                let mut out = SecAnaJson::object();
                out.insert("total_alerts", SecAnaJson::u64(alerts.len() as u64));
                out.insert(
                    "alerts",
                    SecAnaJson::Array(alerts.into_iter().map(|a| a.to_json()).collect()),
                );
                PluginResponse::json(200, out.to_json_bytes())
            }
            ("GET", "/_plugins/_security_analytics/findings/_search") => {
                let findings = self.engine.list_findings(detector_id, severity);
                let mut out = SecAnaJson::object();
                out.insert("total_findings", SecAnaJson::u64(findings.len() as u64));
                out.insert(
                    "findings",
                    SecAnaJson::Array(findings.into_iter().map(|f| f.to_json()).collect()),
                );
                PluginResponse::json(200, out.to_json_bytes())
            }
            ("GET", "/_plugins/_security_analytics/findings/correlate") => {
                let target = req.query.get("finding").map(String::as_str);
                let correlations = self.engine.correlate_findings(target);
                let mut out = SecAnaJson::object();
                out.insert("findings", SecAnaJson::Array(correlations));
                PluginResponse::json(200, out.to_json_bytes())
            }
            _ => error_response(
                404,
                "resource_not_found_exception",
                &format!("No security_analytics handler for {method} {path}"),
            ),
        }
    }
}

impl PluginRouter for SecurityAnalyticsPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "security-analytics".to_owned(),
            component: "opensearch-security-analytics".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Security Analytics Sigma detection plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-secana".to_owned()),
            namespaces: vec!["/_plugins/_security_analytics".to_owned()],
            classname: "org.opensearch.securityanalytics.SecurityAnalyticsPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        SECURITY_ANALYTICS_API_OPERATIONS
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

fn authorize(sec: &SecurityContext) -> Result<(), String> {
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
    let allowed = [
        "all_access",
        "admin",
        "security_manager",
        "security_analytics_full_access",
        "security_analytics_read_access",
        "cluster_manager",
        "read",
        "viewer",
        "readonly",
        "read_only",
    ];
    if roles.iter().any(|r| allowed.contains(&r.as_str())) {
        return Ok(());
    }
    Err(format!(
        "principal [{}] is not authorized for Security Analytics operations with roles {:?}",
        sec.principal.username, roles
    ))
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let mut rc_item = SecAnaJson::object();
    rc_item.insert("type", SecAnaJson::string(error_type));
    rc_item.insert("reason", SecAnaJson::string(reason));
    let mut err = SecAnaJson::object();
    err.insert("root_cause", SecAnaJson::Array(vec![rc_item]));
    err.insert("type", SecAnaJson::string(error_type));
    err.insert("reason", SecAnaJson::string(reason));
    let mut body = SecAnaJson::object();
    body.insert("error", err);
    body.insert("status", SecAnaJson::u64(u64::from(status)));
    PluginResponse::json(status, body.to_json_bytes())
}
