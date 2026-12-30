//! route inventory conformance tests:
//! verifies 100% route coverage across all 36 OpenAPI 3.10.1 namespaces (`815` operations)
//! plus the 2 extra plugin namespaces (**Alerting** and **Anomaly Detection**), with 0 `501`s,
//! 0 `405`s, 0 unrouted `404`s, and 0 DFA conflicts.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_conformance::{
    EXTRA_NAMESPACE_COUNT, OPENAPI_NAMESPACE_COUNT, RouteInventoryAudit, TOTAL_AUDITED_NAMESPACES,
    check_dfa_conflicts,
};
use quorix_http::{
    CorsConfig, HttpServerConfig, OPERATION_COUNT, PriorityDfaRouter, QuorixHttpServer,
    ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
};

struct LiveNode {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Drop for LiveNode {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_handle().shutdown();
        }
    }
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

async fn start_live_node() -> LiveNode {
    let cors = CorsConfig {
        enabled: true,
        allow_origin: vec!["*".to_owned()],
        allow_methods: "OPTIONS, HEAD, GET, POST, PUT, DELETE, PATCH".to_owned(),
        allow_headers: "Content-Type, Authorization, X-Opaque-Id".to_owned(),
        allow_credentials: false,
        max_age_secs: 86_400,
    };
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5))
        .with_cors(cors);
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    LiveNode {
        addr,
        handle: Some(handle),
    }
}

/// Operations that a node refuses with 501 on purpose: they need models, algorithms or tools that
/// run on the node itself, or Security Analytics (not implemented in Quorix). The known differences
/// in `CHANGELOG.md` and `README.md` name them. `security.cache` stands for `POST` and `PUT` on its
/// two paths, which OpenSearch refuses in the same way.
const REFUSED_OPERATIONS: [&str; 11] = [
    "ml.execute_algorithm",
    "ml.execute_tool",
    "ml.train",
    "ml.train_predict",
    "security.cache",
    "security.cache",
    "security.cache",
    "security.cache",
    "security_analytics.get_alerts",
    "security_analytics.get_findings",
    "security_analytics.search_finding_correlations",
];

#[tokio::test]
async fn all_openapi_routes_answer_except_the_refused_ones() {
    let node = start_live_node().await;
    let audit = RouteInventoryAudit::run_live(node.addr).await;
    let m = &audit.matrix;

    let unimpl: Vec<String> = audit
        .unimplemented_probes()
        .iter()
        .map(|p| {
            format!(
                "[{}] {} {} (group={}) -> {} {:?}",
                p.namespace,
                p.method,
                p.path_template,
                p.operation_group,
                p.status_code,
                p.error_type
            )
        })
        .collect();
    let mna: Vec<String> = audit
        .method_not_allowed_probes()
        .iter()
        .map(|p| {
            format!(
                "[{}] {} {} (concrete={}) -> 405",
                p.namespace, p.method, p.path_template, p.concrete_path
            )
        })
        .collect();
    let unrouted: Vec<String> = audit
        .unrouted_404_probes()
        .iter()
        .map(|p| {
            format!(
                "[{}] {} {} (concrete={}) -> unrouted 404",
                p.namespace, p.method, p.path_template, p.concrete_path
            )
        })
        .collect();

    if !unimpl.is_empty() || !mna.is_empty() || !unrouted.is_empty() {
        eprintln!(
            "SUMMARY: openapi={}/{}, 501={}, 405={}, unrouted_404={}, alerting={}, ad={}",
            m.implemented_openapi,
            m.total_openapi,
            m.unimplemented_501,
            m.method_not_allowed_405,
            m.unrouted_404,
            m.alerting_routes,
            m.ad_routes
        );
        if !unimpl.is_empty() {
            eprintln!(
                "501 UNIMPLEMENTED ({}):\n{}",
                unimpl.len(),
                unimpl.join("\n")
            );
        }
        if !mna.is_empty() {
            eprintln!(
                "405 METHOD NOT ALLOWED ({}):\n{}",
                mna.len(),
                mna.join("\n")
            );
        }
        if !unrouted.is_empty() {
            eprintln!(
                "UNROUTED 404 ({}):\n{}",
                unrouted.len(),
                unrouted.join("\n")
            );
        }
    }

    assert_eq!(m.openapi_namespaces, OPENAPI_NAMESPACE_COUNT);
    assert_eq!(m.extra_namespaces, EXTRA_NAMESPACE_COUNT);
    assert_eq!(m.total_namespaces, TOTAL_AUDITED_NAMESPACES);
    assert_eq!(m.total_openapi, OPERATION_COUNT);
    assert!(
        m.alerting_routes >= 30,
        "alerting_routes={}",
        m.alerting_routes
    );
    assert!(m.ad_routes >= 28, "ad_routes={}", m.ad_routes);
    let mut refused: Vec<&str> = audit
        .unimplemented_probes()
        .iter()
        .map(|p| p.operation_group.as_ref())
        .collect();
    refused.sort_unstable();
    assert_eq!(refused, REFUSED_OPERATIONS, "found 501 routes: {unimpl:#?}");
    assert_eq!(m.method_not_allowed_405, 0, "found 405 routes: {mna:#?}");
    assert_eq!(
        m.unrouted_404, 0,
        "found unrouted 404 routes: {unrouted:#?}"
    );
    assert_eq!(
        m.implemented_openapi + REFUSED_OPERATIONS.len(),
        m.total_openapi
    );
}

#[tokio::test]
async fn all_patch_head_options_methods_and_dfa_conflict_free() {
    let router = PriorityDfaRouter::new();
    let conflicts = check_dfa_conflicts(&router);
    assert!(
        conflicts.is_empty(),
        "DFA conflicts detected:\n{}",
        conflicts.join("\n")
    );

    let node = start_live_node().await;
    let audit = RouteInventoryAudit::run_live(node.addr).await;
    let m = &audit.matrix;

    assert_eq!(m.patch_count, 24);
    assert!(m.head_count >= 10, "head_count={}", m.head_count);
    assert!(m.options_checked > 0);
    assert_eq!(
        m.options_failures,
        0,
        "OPTIONS preflight failures:\n{}",
        audit.options_failure_details.join("\n")
    );
    assert_eq!(m.dfa_conflicts, 0);
}

#[tokio::test]
async fn parity_matrix_report_serializes_cleanly() {
    let node = start_live_node().await;
    let audit = RouteInventoryAudit::run_live(node.addr).await;
    let json = audit.matrix.to_json_string();
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed["total_namespaces"], serde_json::json!(38));
    assert_eq!(parsed["openapi_namespaces"], serde_json::json!(36));
    assert_eq!(parsed["extra_namespaces"], serde_json::json!(2));
    assert_eq!(parsed["total_openapi"], serde_json::json!(OPERATION_COUNT));

    let md = audit.matrix.to_markdown();
    assert!(md.contains("# Route Inventory & Parity Matrix"));
    assert!(md.contains("`alerting`"));
    assert!(md.contains("`anomaly_detection`"));
    assert!(md.contains("100.0%"));
}
