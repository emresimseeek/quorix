//! Security SSL/TLS certificate inspection and hot-reload HTTP endpoints.
//!
//! * `GET /_plugins/_security/api/ssl/certs`
//! * `POST|PUT /_plugins/_security/api/ssl/http/reloadcerts`
//! * `POST|PUT /_plugins/_security/api/ssl/transport/reloadcerts`

use std::fmt;
use std::sync::Arc;

use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use quorix_security::{HotReloadCertResolver, ReloadCertsReport};
use serde_json::json;

use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::server::{HttpRequestContext, MatchedRoute, error_response, json_response};

/// Callback invoked by `POST|PUT /_plugins/_security/api/ssl/transport/reloadcerts`.
pub type TransportReloadCallback = Arc<dyn Fn() -> QuorixResult<ReloadCertsReport> + Send + Sync>;

/// Callback returning the active transport certificate metadata for `GET /ssl/certs`.
pub type TransportCertInfoCallback = Arc<dyn Fn() -> ReloadCertsReport + Send + Sync>;

/// Shared state driving `/_plugins/_security/api/ssl/*` endpoints.
#[derive(Default)]
pub struct SecuritySslState {
    http_resolver: Option<Arc<HotReloadCertResolver>>,
    transport_reload: Option<TransportReloadCallback>,
    transport_info: Option<TransportCertInfoCallback>,
}

impl fmt::Debug for SecuritySslState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecuritySslState")
            .field("has_http_resolver", &self.http_resolver.is_some())
            .field("has_transport_reload", &self.transport_reload.is_some())
            .field("has_transport_info", &self.transport_info.is_some())
            .finish()
    }
}

impl SecuritySslState {
    /// Creates an empty SSL endpoint state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches the HTTP TLS [`HotReloadCertResolver`].
    #[must_use]
    pub fn with_http_resolver(mut self, resolver: Arc<HotReloadCertResolver>) -> Self {
        self.http_resolver = Some(resolver);
        self
    }

    /// Attaches transport certificate reload and inspection callbacks.
    #[must_use]
    pub fn with_transport_callbacks(
        mut self,
        reload: TransportReloadCallback,
        info: Option<TransportCertInfoCallback>,
    ) -> Self {
        self.transport_reload = Some(reload);
        self.transport_info = info;
        self
    }

    /// Returns the attached HTTP certificate resolver, if TLS is configured.
    #[must_use]
    pub fn http_resolver(&self) -> Option<&Arc<HotReloadCertResolver>> {
        self.http_resolver.as_ref()
    }

    /// Reloads HTTP TLS certificates from the resolver's configured file paths.
    pub fn reload_http_certs(&self) -> QuorixResult<ReloadCertsReport> {
        let Some(resolver) = &self.http_resolver else {
            return Err(QuorixError::IllegalArgument {
                reason: "HTTP TLS hot-reload resolver is not configured".to_owned(),
            });
        };
        resolver.reload_from_configured_files()
    }

    /// Invokes the registered transport certificate reload callback.
    pub fn reload_transport_certs(&self) -> QuorixResult<ReloadCertsReport> {
        let Some(cb) = &self.transport_reload else {
            return Err(QuorixError::IllegalArgument {
                reason: "transport TLS reload callback is not configured".to_owned(),
            });
        };
        cb()
    }

    /// Returns JSON describing currently active HTTP and transport certificates.
    #[must_use]
    pub fn certs_info_json(&self) -> String {
        let http_info = self
            .http_resolver
            .as_ref()
            .map(|r| r.current_report("http"));
        let transport_info = self.transport_info.as_ref().map(|cb| cb());

        let http_val = match http_info {
            Some(r) => json!([{
                "issuer_dn": r.cert_subject,
                "subject_dn": r.cert_subject,
                "sha256_fingerprint": r.cert_sha256_fingerprint,
                "generation": r.generation,
                "reloaded_at_ms": r.reloaded_at_ms,
            }]),
            None => json!([]),
        };
        let transport_val = match transport_info {
            Some(r) => json!([{
                "issuer_dn": r.cert_subject,
                "subject_dn": r.cert_subject,
                "sha256_fingerprint": r.cert_sha256_fingerprint,
                "generation": r.generation,
                "reloaded_at_ms": r.reloaded_at_ms,
            }]),
            None => json!([]),
        };

        json!({
            "http_certificates_list": http_val,
            "transport_certificates_list": transport_val,
        })
        .to_string()
    }
}

static RELOAD_HTTP_CERTS_POST: RouteDef = RouteDef {
    id: 572,
    method: HttpMethod::Post,
    path_template: "/_plugins/_security/api/ssl/http/reloadcerts",
    namespace: "security",
    operation_id: "security.reload_http_certificates.post",
    operation_group: "security.reload_http_certificates",
    tier: 5,
    param_names: &[],
};

static RELOAD_TRANSPORT_CERTS_POST: RouteDef = RouteDef {
    id: 573,
    method: HttpMethod::Post,
    path_template: "/_plugins/_security/api/ssl/transport/reloadcerts",
    namespace: "security",
    operation_id: "security.reload_transport_certificates.post",
    operation_group: "security.reload_transport_certificates",
    tier: 5,
    param_names: &[],
};

/// Accepts `POST` (in addition to OpenAPI's `PUT`) for SSL reload endpoints.
#[must_use]
pub fn match_security_ssl_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if method != HttpMethod::Post {
        return None;
    }
    let route = match path {
        "/_plugins/_security/api/ssl/http/reloadcerts"
        | "/_opendistro/_security/api/ssl/http/reloadcerts" => &RELOAD_HTTP_CERTS_POST,
        "/_plugins/_security/api/ssl/transport/reloadcerts"
        | "/_opendistro/_security/api/ssl/transport/reloadcerts" => &RELOAD_TRANSPORT_CERTS_POST,
        _ => return None,
    };

    let allowed_methods = MethodMask::PUT.union(MethodMask::POST);

    Some(MatchedRoute {
        route,
        params: Vec::new(),
        allowed_methods,
        is_cors_preflight: false,
        is_implicit_head: false,
    })
}

/// Dispatches `/_plugins/_security/api/ssl/*` requests directly inside the HTTP server.
#[must_use]
pub fn handle_security_ssl_route(
    ctx: &HttpRequestContext,
    ssl_state: &SecuritySslState,
) -> Option<Response<crate::server::FullBytesBody>> {
    if ctx.security_mode == crate::security_gate::HttpSecurityMode::Enforced
        && matches!(
            ctx.matched.route.operation_group,
            "security.get_certificates"
                | "security.reload_http_certificates"
                | "security.reload_transport_certificates"
        )
        && !crate::security_gate::is_cluster_admin(&ctx.security_context)
    {
        let mut resp = error_response(&QuorixError::Forbidden {
            reason: format!(
                "no permissions for [cluster:admin/security/ssl/reload] and User [name={}]",
                ctx.security_context.principal.username
            ),
        });
        *resp.status_mut() = StatusCode::FORBIDDEN;
        return Some(resp);
    }
    match ctx.matched.route.operation_group {
        "security.get_certificates" => {
            Some(json_response(StatusCode::OK, ssl_state.certs_info_json()))
        }
        "security.reload_http_certificates" => match ssl_state.reload_http_certs() {
            Ok(report) => {
                let body = json!({
                    "status": "OK",
                    "message": "updated http certs",
                    "reload_type": report.reload_type,
                    "reloaded_at_ms": report.reloaded_at_ms,
                    "cert_subject": report.cert_subject,
                    "cert_sha256_fingerprint": report.cert_sha256_fingerprint,
                    "generation": report.generation,
                })
                .to_string();
                Some(json_response(StatusCode::OK, body))
            }
            Err(err) => {
                let mut resp = error_response(&err);
                if resp.status().is_server_error() {
                    *resp.status_mut() = StatusCode::BAD_REQUEST;
                }
                Some(resp)
            }
        },
        "security.reload_transport_certificates" => match ssl_state.reload_transport_certs() {
            Ok(report) => {
                let body = json!({
                    "status": "OK",
                    "message": "updated transport certs",
                    "reload_type": report.reload_type,
                    "reloaded_at_ms": report.reloaded_at_ms,
                    "cert_subject": report.cert_subject,
                    "cert_sha256_fingerprint": report.cert_sha256_fingerprint,
                    "generation": report.generation,
                })
                .to_string();
                Some(json_response(StatusCode::OK, body))
            }
            Err(err) => {
                let mut resp = error_response(&err);
                if resp.status().is_server_error() {
                    *resp.status_mut() = StatusCode::BAD_REQUEST;
                }
                Some(resp)
            }
        },
        _ => None,
    }
}
