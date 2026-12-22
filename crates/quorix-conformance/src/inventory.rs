//! Compile-time and runtime OpenAPI route coverage inventory.
//!
//! Verifies at compile time that every `tier == 1` entry in [`OPENAPI_ROUTES`] is
//! covered by [`CORE_IMPLEMENTED_GROUPS`] and that every implemented group matches
//! at least one route in the pinned OpenAPI specification.

use std::collections::BTreeMap;

use quorix_http::{
    CORE_IMPLEMENTED_GROUPS, CORE_ROUTE_COUNT, EXTENDED_IMPLEMENTED_GROUPS, NAMESPACE_COUNT,
    OPENAPI_ROUTES, OPENAPI_SPEC_SHA256, OPERATION_COUNT, RouteDef, UNIQUE_PATH_COUNT,
};
use serde::{Deserialize, Serialize};

/// Compile-time constant byte-slice equality helper.
const fn str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Returns `true` if `group` appears in `implemented_groups`.
const fn contains_group(implemented_groups: &[&str], group: &str) -> bool {
    let mut i = 0;
    while i < implemented_groups.len() {
        if str_eq(implemented_groups[i], group) {
            return true;
        }
        i += 1;
    }
    false
}

/// Counts routes in `routes` whose `tier == 1`.
const fn count_core_routes(routes: &[RouteDef]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < routes.len() {
        if routes[i].tier == 1 {
            count += 1;
        }
        i += 1;
    }
    count
}

/// Counts routes in `routes` covered by `implemented_groups`.
const fn count_implemented_routes(routes: &[RouteDef], implemented_groups: &[&str]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < routes.len() {
        if contains_group(implemented_groups, routes[i].operation_group) {
            count += 1;
        }
        i += 1;
    }
    count
}

/// Counts `tier == 1` routes covered by `implemented_groups`.
const fn count_core_implemented(routes: &[RouteDef], implemented_groups: &[&str]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < routes.len() {
        if routes[i].tier == 1 && contains_group(implemented_groups, routes[i].operation_group) {
            count += 1;
        }
        i += 1;
    }
    count
}

/// Counts `tier == 1` routes NOT covered by `implemented_groups`.
const fn count_missing_core(routes: &[RouteDef], implemented_groups: &[&str]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < routes.len() {
        if routes[i].tier == 1 && !contains_group(implemented_groups, routes[i].operation_group) {
            count += 1;
        }
        i += 1;
    }
    count
}

/// Counts entries in `implemented_groups` that do not match any route in `routes`.
const fn count_unused_groups(routes: &[RouteDef], implemented_groups: &[&str]) -> usize {
    let mut unused = 0;
    let mut g = 0;
    while g < implemented_groups.len() {
        let mut matched = false;
        let mut r = 0;
        while r < routes.len() {
            if str_eq(routes[r].operation_group, implemented_groups[g]) {
                matched = true;
                break;
            }
            r += 1;
        }
        if !matched {
            unused += 1;
        }
        g += 1;
    }
    unused
}

/// Pinned SHA-256 digest of the OpenAPI specification backing the route inventory.
pub const INVENTORY_SPEC_SHA256: &str = OPENAPI_SPEC_SHA256;

/// Total number of OpenAPI `(METHOD, path)` operations verified at compile time.
pub const INVENTORY_TOTAL_ROUTES: usize = OPENAPI_ROUTES.len();

/// Total number of unique OpenAPI path templates verified at compile time.
pub const INVENTORY_UNIQUE_PATHS: usize = UNIQUE_PATH_COUNT;

/// Total number of OpenAPI namespaces verified at compile time.
pub const INVENTORY_NAMESPACE_COUNT: usize = NAMESPACE_COUNT;

/// Total number of `tier == 1` routes verified at compile time.
pub const INVENTORY_CORE_ROUTES: usize = count_core_routes(OPENAPI_ROUTES);

/// Total number of implemented routes across [`OPENAPI_ROUTES`].
pub const INVENTORY_IMPLEMENTED_ROUTES: usize =
    count_implemented_routes(OPENAPI_ROUTES, CORE_IMPLEMENTED_GROUPS);

/// Total number of unimplemented routes across [`OPENAPI_ROUTES`].
pub const INVENTORY_UNIMPLEMENTED_ROUTES: usize =
    INVENTORY_TOTAL_ROUTES - INVENTORY_IMPLEMENTED_ROUTES;

/// Total number of implemented `tier == 1` routes across [`OPENAPI_ROUTES`].
pub const INVENTORY_CORE_IMPLEMENTED_ROUTES: usize =
    count_core_implemented(OPENAPI_ROUTES, CORE_IMPLEMENTED_GROUPS);

/// Number of `tier == 1` routes missing from [`CORE_IMPLEMENTED_GROUPS`] (must be `0`).
pub const INVENTORY_MISSING_CORE_ROUTES: usize =
    count_missing_core(OPENAPI_ROUTES, CORE_IMPLEMENTED_GROUPS);

/// Number of entries in [`CORE_IMPLEMENTED_GROUPS`] with no matching route (must be `0`).
pub const INVENTORY_UNUSED_IMPLEMENTED_GROUPS: usize =
    count_unused_groups(OPENAPI_ROUTES, CORE_IMPLEMENTED_GROUPS);

/// Total number of core and extended implemented routes across [`OPENAPI_ROUTES`].
pub const INVENTORY_EXTENDED_IMPLEMENTED_ROUTES: usize =
    count_implemented_routes(OPENAPI_ROUTES, EXTENDED_IMPLEMENTED_GROUPS);

/// Number of entries in [`EXTENDED_IMPLEMENTED_GROUPS`] with no matching route (must be `0`).
pub const INVENTORY_UNUSED_EXTENDED_GROUPS: usize =
    count_unused_groups(OPENAPI_ROUTES, EXTENDED_IMPLEMENTED_GROUPS);

/// Number of `tier == 1` routes missing from [`EXTENDED_IMPLEMENTED_GROUPS`] (must be `0`).
pub const INVENTORY_MISSING_CORE_IN_EXTENDED: usize =
    count_missing_core(OPENAPI_ROUTES, EXTENDED_IMPLEMENTED_GROUPS);

// Compile-time invariants: fail the build if a route loses coverage or a stale group
// entry remains in `CORE_IMPLEMENTED_GROUPS` or `EXTENDED_IMPLEMENTED_GROUPS`.
const _: () = {
    assert!(INVENTORY_TOTAL_ROUTES == OPERATION_COUNT);
    assert!(INVENTORY_CORE_ROUTES == CORE_ROUTE_COUNT);
    assert!(INVENTORY_MISSING_CORE_ROUTES == 0);
    assert!(INVENTORY_UNUSED_IMPLEMENTED_GROUPS == 0);
    assert!(INVENTORY_CORE_IMPLEMENTED_ROUTES == INVENTORY_CORE_ROUTES);
    assert!(INVENTORY_UNUSED_EXTENDED_GROUPS == 0);
    assert!(INVENTORY_MISSING_CORE_IN_EXTENDED == 0);
    assert!(INVENTORY_EXTENDED_IMPLEMENTED_ROUTES >= INVENTORY_CORE_IMPLEMENTED_ROUTES);
    assert!(
        INVENTORY_IMPLEMENTED_ROUTES + INVENTORY_UNIMPLEMENTED_ROUTES == INVENTORY_TOTAL_ROUTES
    );
};

/// Coverage status of an individual OpenAPI route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteEntry {
    pub id: u16,
    pub method: String,
    pub path_template: String,
    pub namespace: String,
    pub operation_id: String,
    pub operation_group: String,
    pub tier: u8,
    pub implemented: bool,
}

/// Route coverage breakdown for a single OpenAPI namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceCoverage {
    pub namespace: String,
    pub total: usize,
    pub implemented: usize,
    pub unimplemented: usize,
    pub core_total: usize,
    pub core_implemented: usize,
    pub routes: Vec<RouteEntry>,
}

impl NamespaceCoverage {
    /// Returns the implementation percentage (`0.0..=100.0`) for this namespace.
    #[must_use]
    pub fn coverage_percent(&self) -> f64 {
        if self.total == 0 {
            return 100.0;
        }
        (self.implemented as f64 / self.total as f64) * 100.0
    }
}

/// Full route coverage inventory report across all OpenAPI namespaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteInventoryReport {
    pub spec_sha256: String,
    pub total_routes: usize,
    pub unique_paths: usize,
    pub namespace_count: usize,
    pub implemented_routes: usize,
    pub unimplemented_routes: usize,
    pub core_total: usize,
    pub core_implemented: usize,
    pub missing_core_count: usize,
    pub namespaces: Vec<NamespaceCoverage>,
}

impl RouteInventoryReport {
    /// Returns the overall implementation percentage (`0.0..=100.0`).
    #[must_use]
    pub fn overall_coverage_percent(&self) -> f64 {
        if self.total_routes == 0 {
            return 100.0;
        }
        (self.implemented_routes as f64 / self.total_routes as f64) * 100.0
    }
}

/// Computes the runtime route coverage inventory from `routes` and `implemented_groups`.
#[must_use]
pub fn compute_route_inventory(
    routes: &[RouteDef],
    implemented_groups: &[&str],
) -> RouteInventoryReport {
    let mut by_ns: BTreeMap<String, NamespaceCoverage> = BTreeMap::new();
    let mut implemented_routes = 0usize;
    let mut core_total = 0usize;
    let mut core_implemented = 0usize;
    let mut missing_core_count = 0usize;

    for route in routes {
        let is_impl = implemented_groups.contains(&route.operation_group);
        if is_impl {
            implemented_routes += 1;
        }
        if route.tier == 1 {
            core_total += 1;
            if is_impl {
                core_implemented += 1;
            } else {
                missing_core_count += 1;
            }
        }

        let ns = by_ns
            .entry(route.namespace.to_owned())
            .or_insert_with(|| NamespaceCoverage {
                namespace: route.namespace.to_owned(),
                total: 0,
                implemented: 0,
                unimplemented: 0,
                core_total: 0,
                core_implemented: 0,
                routes: Vec::new(),
            });
        ns.total += 1;
        if is_impl {
            ns.implemented += 1;
        } else {
            ns.unimplemented += 1;
        }
        if route.tier == 1 {
            ns.core_total += 1;
            if is_impl {
                ns.core_implemented += 1;
            }
        }
        ns.routes.push(RouteEntry {
            id: route.id,
            method: route.method.as_str().to_owned(),
            path_template: route.path_template.to_owned(),
            namespace: route.namespace.to_owned(),
            operation_id: route.operation_id.to_owned(),
            operation_group: route.operation_group.to_owned(),
            tier: route.tier,
            implemented: is_impl,
        });
    }

    let namespaces: Vec<NamespaceCoverage> = by_ns.into_values().collect();
    let total_routes = routes.len();

    RouteInventoryReport {
        spec_sha256: OPENAPI_SPEC_SHA256.to_owned(),
        total_routes,
        unique_paths: UNIQUE_PATH_COUNT,
        namespace_count: namespaces.len(),
        implemented_routes,
        unimplemented_routes: total_routes - implemented_routes,
        core_total,
        core_implemented,
        missing_core_count,
        namespaces,
    }
}

/// Computes the default route inventory for [`OPENAPI_ROUTES`] and [`EXTENDED_IMPLEMENTED_GROUPS`].
#[must_use]
pub fn compute_default_inventory() -> RouteInventoryReport {
    compute_route_inventory(OPENAPI_ROUTES, EXTENDED_IMPLEMENTED_GROUPS)
}

/// Returns every `tier == 1` route in `routes` missing from `implemented_groups`.
#[must_use]
pub fn find_missing_core_routes<'a>(
    routes: &'a [RouteDef],
    implemented_groups: &[&str],
) -> Vec<&'a RouteDef> {
    routes
        .iter()
        .filter(|route| route.tier == 1 && !implemented_groups.contains(&route.operation_group))
        .collect()
}

#[cfg(test)]
mod tests {
    use quorix_http::HttpMethod;

    use super::*;

    #[test]
    fn compile_time_metrics_match_openapi_table() {
        assert_eq!(INVENTORY_TOTAL_ROUTES, 815);
        assert_eq!(INVENTORY_UNIQUE_PATHS, 522);
        assert_eq!(INVENTORY_NAMESPACE_COUNT, 36);
        assert_eq!(INVENTORY_CORE_ROUTES, 85);
        assert_eq!(INVENTORY_CORE_IMPLEMENTED_ROUTES, 85);
        assert_eq!(INVENTORY_MISSING_CORE_ROUTES, 0);
        assert_eq!(INVENTORY_UNUSED_IMPLEMENTED_GROUPS, 0);
        assert_eq!(
            INVENTORY_IMPLEMENTED_ROUTES + INVENTORY_UNIMPLEMENTED_ROUTES,
            INVENTORY_TOTAL_ROUTES
        );
    }

    #[test]
    fn default_runtime_inventory_matches_compile_time_counts() {
        let report = compute_default_inventory();
        assert_eq!(report.total_routes, INVENTORY_TOTAL_ROUTES);
        assert_eq!(report.unique_paths, INVENTORY_UNIQUE_PATHS);
        assert_eq!(report.namespace_count, INVENTORY_NAMESPACE_COUNT);
        assert_eq!(
            report.implemented_routes,
            INVENTORY_EXTENDED_IMPLEMENTED_ROUTES
        );
        assert_eq!(
            report.unimplemented_routes,
            INVENTORY_TOTAL_ROUTES - INVENTORY_EXTENDED_IMPLEMENTED_ROUTES
        );
        assert_eq!(report.core_total, INVENTORY_CORE_ROUTES);
        assert_eq!(report.core_implemented, INVENTORY_CORE_IMPLEMENTED_ROUTES);
        assert_eq!(report.missing_core_count, 0);
        assert_eq!(report.namespaces.len(), 36);
    }

    #[test]
    fn detects_synthetic_missing_core_route() {
        let synthetic = [
            RouteDef {
                id: 0,
                method: HttpMethod::Get,
                path_template: "/",
                namespace: "core",
                operation_id: "info.0",
                operation_group: "info",
                tier: 1,
                param_names: &[],
            },
            RouteDef {
                id: 1,
                method: HttpMethod::Get,
                path_template: "/_missing_core",
                namespace: "core",
                operation_id: "missing.0",
                operation_group: "core.missing",
                tier: 1,
                param_names: &[],
            },
            RouteDef {
                id: 2,
                method: HttpMethod::Get,
                path_template: "/_extended",
                namespace: "indices",
                operation_id: "indices.future.0",
                operation_group: "indices.future",
                tier: 2,
                param_names: &[],
            },
        ];

        let missing = find_missing_core_routes(&synthetic, &["info"]);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].operation_group, "core.missing");

        let report = compute_route_inventory(&synthetic, &["info"]);
        assert_eq!(report.total_routes, 3);
        assert_eq!(report.implemented_routes, 1);
        assert_eq!(report.unimplemented_routes, 2);
        assert_eq!(report.core_total, 2);
        assert_eq!(report.core_implemented, 1);
        assert_eq!(report.missing_core_count, 1);
    }
}
