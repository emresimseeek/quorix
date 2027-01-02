//! Fallback matcher chain for routes not present in the pinned OpenAPI DFA table.

use crate::router::HttpMethod;
use crate::server::MatchedRoute;

/// Matches extension and plugin routes that are outside the static OpenAPI DFA table.
#[must_use]
pub(crate) fn match_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    crate::knn_handler::match_knn_extra_route(method, path)
        .or_else(|| crate::tls_handler::match_security_ssl_extra_route(method, path))
        .or_else(|| crate::security_api_handler::match_security_api_extra_route(method, path))
        .or_else(|| crate::cluster_extra_handler::match_cluster_extra_route(method, path))
        .or_else(|| crate::sql_ppl_handler::match_sql_ppl_extra_route(method, path))
        .or_else(|| crate::metrics_handler::match_prometheus_route(method, path))
        .or_else(|| crate::pprof_handler::match_pprof_route(method, path))
        .or_else(|| crate::admin_handler::match_plugin_extra_route(path))
}
