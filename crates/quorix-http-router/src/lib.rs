//! Priority static OpenAPI DFA router and query-parameter allowlist tables.

#![deny(unsafe_code)]

pub mod query_params;
pub(crate) mod query_params_table;
pub mod router;

pub use router::{
    CORE_ROUTE_COUNT, HttpMethod, MAX_PATH_DEPTH, MAX_PATH_PARAMS, MethodMask, NAMESPACE_COUNT,
    OPENAPI_ROUTES, OPENAPI_SPEC_SHA256, OPERATION_COUNT, PathParam, PathParams, PriorityDfaRouter,
    RouteDef, RouteError, RouteMatch, UNIQUE_PATH_COUNT,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-http-router";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME];
