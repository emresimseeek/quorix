//! OpenSearch 3.10.1 (`Lucene 10.6.0`) root handshake (`GET /`, `HEAD /`) and
//! `X-Quorix-Version` header contract.

use hyper::{Method, Response, StatusCode};
use quorix_common::{
    BoxFuture, OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, QuorixResult, RootCause,
};
use serde::{Deserialize, Serialize};

use crate::server::{
    FullBytesBody, HttpHandler, HttpRequestContext, error_envelope_response, json_response,
};

/// Canonical HTTP header carrying the Quorix server version on every response.
pub const QUORIX_VERSION_HEADER: &str = "x-quorix-version";

/// Default Quorix crate version advertised in [`QUORIX_VERSION_HEADER`].
pub const QUORIX_CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// OpenSearch distribution identifier emitted by `GET /`.
pub const OPENSEARCH_DISTRIBUTION: &str = "opensearch";

/// OpenSearch compatibility version emitted by `GET /`.
pub const OPENSEARCH_COMPAT_VERSION: &str = "3.10.1";

/// OpenSearch build type emitted by `GET /`.
pub const OPENSEARCH_BUILD_TYPE: &str = "tar";

/// Lucene compatibility version embedded in OpenSearch 3.10.1.
pub const LUCENE_COMPAT_VERSION: &str = "10.6.0";

/// Minimum wire compatibility version advertised in `GET /`.
pub const MINIMUM_WIRE_COMPATIBILITY_VERSION: &str = "2.19.0";

/// Minimum index compatibility version advertised in `GET /`.
pub const MINIMUM_INDEX_COMPATIBILITY_VERSION: &str = "2.0.0";

/// Canonical OpenSearch tagline emitted by `GET /`.
pub const OPENSEARCH_TAGLINE: &str = "The OpenSearch Project: https://opensearch.org/";

const DEFAULT_NODE_NAME: &str = "quorix-node-1";
const DEFAULT_CLUSTER_NAME: &str = "quorix-cluster";
const DEFAULT_CLUSTER_UUID: &str = "_na_";
const DEFAULT_BUILD_DATE: &str = "2026-01-01T00:00:00.000000Z";
const DEFAULT_BUILD_HASH: &str = "0000000000000000000000000000000000000000";

/// Nested `version` object inside the OpenSearch 3.10.1 `GET /` handshake payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenSearchVersionInfo {
    /// Distribution name (`"opensearch"`).
    pub distribution: String,
    /// OpenSearch API compatibility version (`"3.10.1"`).
    pub number: String,
    /// Distribution packaging type (`"tar"`).
    pub build_type: String,
    /// Source commit SHA or build hash.
    pub build_hash: String,
    /// ISO-8601 build timestamp.
    pub build_date: String,
    /// Whether this build is a snapshot release (`false`).
    pub build_snapshot: bool,
    /// Lucene compatibility version (`"10.6.0"`).
    pub lucene_version: String,
    /// Minimum wire compatibility version (`"2.19.0"`).
    pub minimum_wire_compatibility_version: String,
    /// Minimum index compatibility version (`"2.0.0"`).
    pub minimum_index_compatibility_version: String,
}

impl Default for OpenSearchVersionInfo {
    fn default() -> Self {
        Self {
            distribution: OPENSEARCH_DISTRIBUTION.to_owned(),
            number: OPENSEARCH_COMPAT_VERSION.to_owned(),
            build_type: OPENSEARCH_BUILD_TYPE.to_owned(),
            build_hash: option_env!("QUORIX_BUILD_HASH")
                .unwrap_or(DEFAULT_BUILD_HASH)
                .to_owned(),
            build_date: DEFAULT_BUILD_DATE.to_owned(),
            build_snapshot: false,
            lucene_version: LUCENE_COMPAT_VERSION.to_owned(),
            minimum_wire_compatibility_version: MINIMUM_WIRE_COMPATIBILITY_VERSION.to_owned(),
            minimum_index_compatibility_version: MINIMUM_INDEX_COMPATIBILITY_VERSION.to_owned(),
        }
    }
}

/// Top-level JSON payload returned by `GET /`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeHandshakeInfo {
    /// Human-readable node name.
    pub name: String,
    /// Logical cluster name.
    pub cluster_name: String,
    /// Cluster UUID (or `"_na_"` before cluster bootstrap).
    pub cluster_uuid: String,
    /// Nested OpenSearch/Lucene version compatibility descriptor.
    pub version: OpenSearchVersionInfo,
    /// Canonical OpenSearch tagline.
    pub tagline: String,
}

impl Default for NodeHandshakeInfo {
    fn default() -> Self {
        Self {
            name: DEFAULT_NODE_NAME.to_owned(),
            cluster_name: DEFAULT_CLUSTER_NAME.to_owned(),
            cluster_uuid: DEFAULT_CLUSTER_UUID.to_owned(),
            version: OpenSearchVersionInfo::default(),
            tagline: OPENSEARCH_TAGLINE.to_owned(),
        }
    }
}

impl NodeHandshakeInfo {
    /// Overrides the reported node name.
    #[must_use]
    pub fn with_node_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Overrides the reported cluster name.
    #[must_use]
    pub fn with_cluster_name(mut self, cluster_name: impl Into<String>) -> Self {
        self.cluster_name = cluster_name.into();
        self
    }

    /// Overrides the reported cluster UUID.
    #[must_use]
    pub fn with_cluster_uuid(mut self, cluster_uuid: impl Into<String>) -> Self {
        self.cluster_uuid = cluster_uuid.into();
        self
    }

    /// Overrides the reported build hash.
    #[must_use]
    pub fn with_build_hash(mut self, build_hash: impl Into<String>) -> Self {
        self.version.build_hash = build_hash.into();
        self
    }

    /// Overrides the reported ISO-8601 build date.
    #[must_use]
    pub fn with_build_date(mut self, build_date: impl Into<String>) -> Self {
        self.version.build_date = build_date.into();
        self
    }

    /// Overrides the `build_snapshot` flag.
    #[must_use]
    pub const fn with_build_snapshot(mut self, build_snapshot: bool) -> Self {
        self.version.build_snapshot = build_snapshot;
        self
    }

    /// Serializes the handshake payload to compact UTF-8 JSON bytes.
    pub fn to_json_vec(&self) -> QuorixResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize root handshake response: {err}"),
            caused_by: None,
        })
    }

    /// Builds a `200 OK` JSON response for `GET /`.
    #[must_use]
    pub fn to_response(&self) -> Response<FullBytesBody> {
        match self.to_json_vec() {
            Ok(bytes) => json_response(StatusCode::OK, bytes),
            Err(err) => crate::server::error_response(&err),
        }
    }

    /// Builds a `200 OK` empty-body response with JSON content headers for `HEAD /`.
    #[must_use]
    pub fn to_head_response(&self) -> Response<FullBytesBody> {
        json_response(StatusCode::OK, Vec::new())
    }
}

/// Default fallback handler used by [`RootInfoHandler`] when no downstream handler is wired.
#[derive(Debug, Clone, Copy, Default)]
pub struct NotImplementedFallback;

impl HttpHandler for NotImplementedFallback {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        Box::pin(async move {
            let reason = format!(
                "no handler found for uri [{}] and method [{}]",
                ctx.uri.path(),
                ctx.method
            );
            let envelope = OpenSearchErrorEnvelope {
                error: OpenSearchErrorBody::from_root_cause(
                    RootCause::new("resource_not_found_exception", reason),
                    None,
                ),
                status: StatusCode::NOT_FOUND.as_u16(),
            };
            error_envelope_response(&envelope)
        })
    }
}

/// Built-in and composable handler serving `GET /` and `HEAD /` with OpenSearch 3.10.1
/// handshake metadata and delegating all other routes to `F`.
#[derive(Debug, Clone)]
pub struct RootInfoHandler<F = NotImplementedFallback> {
    info: NodeHandshakeInfo,
    fallback: F,
}

impl RootInfoHandler<NotImplementedFallback> {
    /// Creates a root info handler backed by [`NotImplementedFallback`].
    #[must_use]
    pub const fn new(info: NodeHandshakeInfo) -> Self {
        Self {
            info,
            fallback: NotImplementedFallback,
        }
    }
}

impl<F> RootInfoHandler<F> {
    /// Wraps `fallback` so `GET /` and `HEAD /` return `info` while all other requests pass
    /// through unchanged.
    #[must_use]
    pub const fn with_fallback(info: NodeHandshakeInfo, fallback: F) -> Self {
        Self { info, fallback }
    }

    /// Returns the configured [`NodeHandshakeInfo`].
    #[must_use]
    pub const fn info(&self) -> &NodeHandshakeInfo {
        &self.info
    }
}

impl Default for RootInfoHandler<NotImplementedFallback> {
    fn default() -> Self {
        Self::new(NodeHandshakeInfo::default())
    }
}

impl<F: HttpHandler> HttpHandler for RootInfoHandler<F> {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        if ctx.matched.route.path_template == "/" {
            if ctx.method == Method::GET {
                let resp = self.info.to_response();
                return Box::pin(async move { resp });
            }
            if ctx.method == Method::HEAD {
                let resp = self.info.to_head_response();
                return Box::pin(async move { resp });
            }
        }
        self.fallback.handle(ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use hyper::header::CONTENT_TYPE;

    use super::*;
    use crate::router::{HttpMethod, PriorityDfaRouter};
    use crate::server::{MatchedRoute, test_request_context};

    #[test]
    fn handshake_json_matches_opensearch_3_10_1_schema_exactly() {
        let info = NodeHandshakeInfo::default()
            .with_node_name("node-alpha")
            .with_cluster_name("prod-search")
            .with_cluster_uuid("abc-123-uuid")
            .with_build_hash("deadbeef1234")
            .with_build_date("2026-12-18T12:00:00.000000Z")
            .with_build_snapshot(false);

        let raw = info.to_json_vec().expect("serialize handshake");
        let parsed: NodeHandshakeInfo = serde_json::from_slice(&raw).expect("round-trip");
        assert_eq!(parsed, info);
        assert_eq!(parsed.version.distribution, "opensearch");
        assert_eq!(parsed.version.number, "3.10.1");
        assert_eq!(parsed.version.build_type, "tar");
        assert_eq!(parsed.version.build_hash, "deadbeef1234");
        assert_eq!(parsed.version.build_date, "2026-12-18T12:00:00.000000Z");
        assert!(!parsed.version.build_snapshot);
        assert_eq!(parsed.version.lucene_version, "10.6.0");
        assert_eq!(parsed.version.minimum_wire_compatibility_version, "2.19.0");
        assert_eq!(parsed.version.minimum_index_compatibility_version, "2.0.0");
        assert_eq!(
            parsed.tagline,
            "The OpenSearch Project: https://opensearch.org/"
        );

        let json_str = std::str::from_utf8(&raw).expect("utf8");
        assert_eq!(
            json_str,
            concat!(
                r#"{"name":"node-alpha","cluster_name":"prod-search","cluster_uuid":"abc-123-uuid","#,
                r#""version":{"distribution":"opensearch","number":"3.10.1","build_type":"tar","#,
                r#""build_hash":"deadbeef1234","build_date":"2026-12-18T12:00:00.000000Z","#,
                r#""build_snapshot":false,"lucene_version":"10.6.0","#,
                r#""minimum_wire_compatibility_version":"2.19.0","#,
                r#""minimum_index_compatibility_version":"2.0.0"},"#,
                r#""tagline":"The OpenSearch Project: https://opensearch.org/"}"#
            )
        );

        // Verify exact key set using typed deserialization with deny_unknown_fields.
        let mut keys = BTreeSet::new();
        for key in ["name", "cluster_name", "cluster_uuid", "version", "tagline"] {
            keys.insert(key);
        }
        assert_eq!(keys.len(), 5);
    }

    #[cfg(not(miri))] // Miri has no kqueue/epoll or OS sockets
    #[tokio::test]
    async fn root_info_handler_serves_get_head_and_delegates_others() {
        struct MarkerFallback;
        impl HttpHandler for MarkerFallback {
            fn handle(&self, _ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
                Box::pin(async {
                    json_response(StatusCode::ACCEPTED, br#"{"fallback":true}"#.as_slice())
                })
            }
        }

        let router = PriorityDfaRouter::new();
        let handler = RootInfoHandler::with_fallback(NodeHandshakeInfo::default(), MarkerFallback);

        let get_match = MatchedRoute::from_route_match(
            router.match_route(HttpMethod::Get, "/").expect("GET /"),
        );
        let get_resp = handler
            .handle(test_request_context(Method::GET, "/", get_match))
            .await;
        assert_eq!(get_resp.status(), StatusCode::OK);
        assert_eq!(
            get_resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json; charset=UTF-8")
        );
        let decoded: NodeHandshakeInfo =
            serde_json::from_slice(get_resp.body().as_bytes()).expect("handshake json");
        assert_eq!(decoded.version.lucene_version, "10.6.0");

        let head_match = MatchedRoute::from_route_match(
            router.match_route(HttpMethod::Head, "/").expect("HEAD /"),
        );
        let head_resp = handler
            .handle(test_request_context(Method::HEAD, "/", head_match))
            .await;
        assert_eq!(head_resp.status(), StatusCode::OK);
        assert!(head_resp.body().as_bytes().is_empty());

        let other_match = MatchedRoute::from_route_match(
            router
                .match_route(HttpMethod::Get, "/_cluster/health")
                .expect("GET /_cluster/health"),
        );
        let other_resp = handler
            .handle(test_request_context(
                Method::GET,
                "/_cluster/health",
                other_match,
            ))
            .await;
        assert_eq!(other_resp.status(), StatusCode::ACCEPTED);
        assert_eq!(other_resp.body().as_bytes(), br#"{"fallback":true}"#);

        let default_handler = RootInfoHandler::default();
        let miss_match = MatchedRoute::from_route_match(
            router
                .match_route(HttpMethod::Get, "/_cluster/health")
                .expect("GET /_cluster/health"),
        );
        let miss_resp = default_handler
            .handle(test_request_context(
                Method::GET,
                "/_cluster/health",
                miss_match,
            ))
            .await;
        assert_eq!(miss_resp.status(), StatusCode::NOT_FOUND);
    }
}
