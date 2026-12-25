//! Priority-ordered static OpenAPI DFA router.
//!
//! Splits raw URI path bytes on `/` *before* percent-decoding so `%2F` remains
//! within a single path parameter segment, borrows unencoded ASCII segments
//! with zero heap allocation via [`Cow::Borrowed`], and resolves literal action
//! segments before dynamic parameters while honoring OpenSearch meta-index
//! targets at segment 0 (`_all`, `_none`, comma-separated lists, dotted system
//! indices, and cross-cluster `remote:index` patterns).

pub(crate) mod percent;
pub mod routes_table;

use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::mem;
use std::ops::{BitOr, BitOrAssign};

pub use routes_table::{
    CORE_ROUTE_COUNT, NAMESPACE_COUNT, OPENAPI_ROUTES, OPENAPI_SPEC_SHA256, OPERATION_COUNT,
    UNIQUE_PATH_COUNT,
};
use routes_table::{DFA_LITERAL_EDGES, DFA_STATES, NO_ROUTE, NO_STATE};

/// Maximum path segment depth in the pinned OpenAPI specification.
pub const MAX_PATH_DEPTH: usize = 7;

/// Stack-allocated path parameter buffer capacity (exceeds the spec maximum of 3).
pub const MAX_PATH_PARAMS: usize = 8;

/// HTTP methods supported by the OpenAPI route table and CORS preflight handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HttpMethod {
    Get = 0,
    Post = 1,
    Put = 2,
    Delete = 3,
    Patch = 4,
    Head = 5,
    Options = 6,
}

impl HttpMethod {
    /// Canonical list of all supported HTTP methods in bit/table order.
    pub const ALL: [Self; 7] = [
        Self::Get,
        Self::Post,
        Self::Put,
        Self::Delete,
        Self::Patch,
        Self::Head,
        Self::Options,
    ];

    /// Parses an uppercase HTTP method token from raw bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        match bytes {
            b"GET" => Some(Self::Get),
            b"POST" => Some(Self::Post),
            b"PUT" => Some(Self::Put),
            b"DELETE" => Some(Self::Delete),
            b"PATCH" => Some(Self::Patch),
            b"HEAD" => Some(Self::Head),
            b"OPTIONS" => Some(Self::Options),
            _ => None,
        }
    }

    /// Returns the canonical uppercase HTTP method string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Patch => "PATCH",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
        }
    }

    /// Returns the table index (`0..7`) for this method.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the single-bit mask value for this method.
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Returns a [`MethodMask`] containing only this method.
    pub const fn mask(self) -> MethodMask {
        MethodMask(self.bit())
    }
}

impl fmt::Display for HttpMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact bitmask representing a set of allowed [`HttpMethod`] values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MethodMask(pub u8);

impl MethodMask {
    pub const EMPTY: Self = Self(0);
    pub const GET: Self = HttpMethod::Get.mask();
    pub const POST: Self = HttpMethod::Post.mask();
    pub const PUT: Self = HttpMethod::Put.mask();
    pub const DELETE: Self = HttpMethod::Delete.mask();
    pub const PATCH: Self = HttpMethod::Patch.mask();
    pub const HEAD: Self = HttpMethod::Head.mask();
    pub const OPTIONS: Self = HttpMethod::Options.mask();

    /// Constructs a mask from raw bits.
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// Returns the raw bit representation.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if the mask contains no methods.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if `method` is present in the mask.
    pub const fn contains(self, method: HttpMethod) -> bool {
        (self.0 & method.bit()) != 0
    }

    /// Returns the union of two method masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns a copy of this mask with `method` added.
    pub const fn with(self, method: HttpMethod) -> Self {
        Self(self.0 | method.bit())
    }

    /// Returns the number of methods set in the mask.
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }
}

impl BitOr for MethodMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for MethodMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Display for MethodMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for method in HttpMethod::ALL {
            if self.contains(method) {
                if !first {
                    f.write_str(", ")?;
                }
                f.write_str(method.as_str())?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Static metadata for one OpenAPI `(METHOD, path)` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDef {
    pub id: u16,
    pub method: HttpMethod,
    pub path_template: &'static str,
    pub namespace: &'static str,
    pub operation_id: &'static str,
    pub operation_group: &'static str,
    pub tier: u8,
    pub param_names: &'static [&'static str],
}

/// Extracted path parameter binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathParam<'req> {
    pub name: &'static str,
    pub value: Cow<'req, str>,
}

/// Fixed stack-allocated collection of extracted [`PathParam`] bindings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathParams<'req> {
    entries: [Option<PathParam<'req>>; MAX_PATH_PARAMS],
    len: u8,
}

impl<'req> PathParams<'req> {
    /// Creates an empty stack-allocated parameter list.
    pub const fn new() -> Self {
        Self {
            entries: [const { None }; MAX_PATH_PARAMS],
            len: 0,
        }
    }

    /// Returns the number of extracted parameters.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if no parameters were extracted.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Looks up a parameter value by template name.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.iter()
            .find(|param| param.name == name)
            .map(|param| param.value.as_ref())
    }

    /// Returns the parameter binding at `index`, if present.
    pub fn get_param(&self, index: usize) -> Option<&PathParam<'req>> {
        if index >= self.len() {
            return None;
        }
        self.entries[index].as_ref()
    }

    /// Iterates over extracted parameter bindings in path order.
    pub fn iter(&self) -> impl Iterator<Item = &PathParam<'req>> {
        self.entries[..self.len()].iter().filter_map(Option::as_ref)
    }

    fn push(&mut self, param: PathParam<'req>) {
        let idx = self.len as usize;
        debug_assert!(idx < MAX_PATH_PARAMS, "path param count exceeded capacity");
        if idx < MAX_PATH_PARAMS {
            self.entries[idx] = Some(param);
            self.len += 1;
        }
    }
}

impl Default for PathParams<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Successful resolution produced by [`PriorityDfaRouter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteMatch<'req> {
    pub route: &'static RouteDef,
    pub params: PathParams<'req>,
    pub allowed_methods: MethodMask,
    pub is_cors_preflight: bool,
    pub is_implicit_head: bool,
}

/// Errors produced while decoding or matching a request URI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteError {
    NotFound,
    MethodNotAllowed { allowed: MethodMask },
    InvalidPercentEncoding,
    InvalidUtf8,
}

impl fmt::Display for RouteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("route not found"),
            Self::MethodNotAllowed { allowed } => {
                write!(f, "method not allowed; allowed: {allowed}")
            }
            Self::InvalidPercentEncoding => f.write_str("invalid percent-encoding in URI path"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in URI path"),
        }
    }
}

impl Error for RouteError {}

/// Zero-allocation (on ASCII fast-path) static Priority DFA router over all
/// pinned OpenSearch 3.10.1 OpenAPI routes.
#[derive(Debug, Clone, Copy, Default)]
pub struct PriorityDfaRouter;

impl PriorityDfaRouter {
    /// Creates a new handle to the static compiled OpenAPI DFA router.
    pub const fn new() -> Self {
        Self
    }

    /// Returns the total number of `(METHOD, path)` operations registered.
    pub const fn route_count(&self) -> usize {
        OPERATION_COUNT
    }

    /// Returns the total number of unique URL path templates registered.
    pub const fn unique_path_count(&self) -> usize {
        UNIQUE_PATH_COUNT
    }

    /// Returns the complete static OpenAPI route inventory slice.
    pub const fn routes(&self) -> &'static [RouteDef] {
        OPENAPI_ROUTES
    }

    /// Validates raw path bytes as UTF-8 and resolves the matching route.
    pub fn match_route_bytes<'req>(
        &self,
        method: HttpMethod,
        raw_path: &'req [u8],
    ) -> Result<RouteMatch<'req>, RouteError> {
        let uri = std::str::from_utf8(raw_path).map_err(|_| RouteError::InvalidUtf8)?;
        self.match_route(method, uri)
    }

    /// Resolves `method` and `raw_uri` (with optional `?query` suffix) against
    /// the static Priority DFA.
    pub fn match_route<'req>(
        &self,
        method: HttpMethod,
        raw_uri: &'req str,
    ) -> Result<RouteMatch<'req>, RouteError> {
        let raw_path = raw_uri.split_once('?').map_or(raw_uri, |(path, _)| path);
        if !raw_path.starts_with('/') {
            return Err(RouteError::NotFound);
        }

        let mut decoded: [Cow<'req, str>; MAX_PATH_DEPTH] =
            [const { Cow::Borrowed("") }; MAX_PATH_DEPTH];
        let seg_count = if raw_path == "/" {
            0
        } else {
            let rest = &raw_path[1..];
            let rest = rest.strip_suffix('/').unwrap_or(rest);
            if rest.is_empty() {
                return Err(RouteError::NotFound);
            }

            let has_percent = rest.as_bytes().contains(&b'%');
            let mut raw_segs: [&'req str; MAX_PATH_DEPTH] = [""; MAX_PATH_DEPTH];
            let mut count = 0usize;
            let mut over_depth = false;

            // Split on raw '/' BEFORE percent-decoding so '%2F' stays in one segment.
            for seg in rest.split('/') {
                if seg.is_empty() {
                    if has_percent {
                        percent::validate_segment(seg)?;
                    }
                    return Err(RouteError::NotFound);
                }
                if count >= MAX_PATH_DEPTH {
                    over_depth = true;
                    if has_percent {
                        percent::validate_segment(seg)?;
                    } else {
                        return Err(RouteError::NotFound);
                    }
                } else {
                    raw_segs[count] = seg;
                    count += 1;
                }
            }

            if has_percent {
                for i in 0..count {
                    decoded[i] = percent::decode_segment(raw_segs[i])?;
                }
            } else {
                for i in 0..count {
                    decoded[i] = Cow::Borrowed(raw_segs[i]);
                }
            }

            if over_depth {
                return Err(RouteError::NotFound);
            }
            count
        };

        if seg_count == 3
            && method == HttpMethod::Post
            && matches!(decoded[1].as_ref(), "_plugins" | "_opendistro")
            && decoded[2].as_ref() == "_asynchronous_search"
        {
            static INDEX_ASYNC_PLUGINS: RouteDef = RouteDef {
                id: u16::MAX,
                method: HttpMethod::Post,
                path_template: "/{index}/_plugins/_asynchronous_search",
                namespace: "asynchronous_search",
                operation_id: "asynchronous_search.search.index",
                operation_group: "asynchronous_search.search",
                tier: 2,
                param_names: &["index"],
            };
            static INDEX_ASYNC_OPENDISTRO: RouteDef = RouteDef {
                id: u16::MAX - 1,
                method: HttpMethod::Post,
                path_template: "/{index}/_opendistro/_asynchronous_search",
                namespace: "asynchronous_search",
                operation_id: "asynchronous_search.search.index_od",
                operation_group: "asynchronous_search.search",
                tier: 2,
                param_names: &["index"],
            };
            let route = if decoded[1].as_ref() == "_plugins" {
                &INDEX_ASYNC_PLUGINS
            } else {
                &INDEX_ASYNC_OPENDISTRO
            };
            let mut params = PathParams::new();
            params.push(PathParam {
                name: "index",
                value: mem::replace(&mut decoded[0], Cow::Borrowed("")),
            });
            return Ok(RouteMatch {
                route,
                params,
                allowed_methods: MethodMask::from_bits(1 << HttpMethod::Post.index()),
                is_cors_preflight: false,
                is_implicit_head: false,
            });
        }

        let mut param_positions = [0u8; MAX_PATH_PARAMS];
        let mut param_count = 0usize;
        let state_idx = match_state(
            0,
            0,
            method,
            &decoded[..seg_count],
            &mut param_positions,
            &mut param_count,
        )
        .ok_or(RouteError::NotFound)?;

        let state = &DFA_STATES[state_idx as usize];
        let allowed = MethodMask::from_bits(state.allowed_methods);
        let exact_id = state.method_routes[method.index()];

        let (route_id, is_cors_preflight, is_implicit_head) = if exact_id != NO_ROUTE {
            (exact_id, false, false)
        } else if method == HttpMethod::Head
            && state.method_routes[HttpMethod::Get.index()] != NO_ROUTE
        {
            (state.method_routes[HttpMethod::Get.index()], false, true)
        } else if method == HttpMethod::Options {
            let canonical_id = state
                .method_routes
                .iter()
                .copied()
                .find(|&id| id != NO_ROUTE)
                .ok_or(RouteError::NotFound)?;
            (canonical_id, true, false)
        } else {
            return Err(RouteError::MethodNotAllowed { allowed });
        };

        let route = &OPENAPI_ROUTES[route_id as usize];
        debug_assert_eq!(
            param_count,
            route.param_names.len(),
            "DFA parameter capture mismatch for {}",
            route.path_template
        );

        let mut params = PathParams::new();
        for (i, &name) in route.param_names.iter().enumerate() {
            let seg_pos = param_positions[i] as usize;
            let value = mem::replace(&mut decoded[seg_pos], Cow::Borrowed(""));
            params.push(PathParam { name, value });
        }

        Ok(RouteMatch {
            route,
            params,
            allowed_methods: allowed,
            is_cors_preflight,
            is_implicit_head,
        })
    }
}

/// Returns `true` when segment 0 must be routed to `{index}`/`{alias}` rather
/// than a static `_action` literal (`_all`, `_none`, comma-separated target
/// lists, dotted system indices, and CCS `remote:index` targets).
#[inline]
fn is_segment0_index_target(seg: &str) -> bool {
    !seg.starts_with('_')
        || seg == "_all"
        || seg == "_none"
        || seg.as_bytes().contains(&b',')
        || seg.as_bytes().contains(&b':')
}

#[inline]
fn lookup_literal(state_idx: u16, seg: &str) -> Option<u16> {
    let state = &DFA_STATES[state_idx as usize];
    let start = state.literals_start as usize;
    let end = start + state.literals_len as usize;
    let edges = &DFA_LITERAL_EDGES[start..end];
    edges
        .binary_search_by(|edge| edge.segment.cmp(seg))
        .ok()
        .map(|pos| edges[pos].next_state)
}

fn match_state(
    state_idx: u16,
    depth: usize,
    method: HttpMethod,
    segs: &[Cow<'_, str>],
    param_positions: &mut [u8; MAX_PATH_PARAMS],
    param_count: &mut usize,
) -> Option<u16> {
    let state = &DFA_STATES[state_idx as usize];
    if depth == segs.len() {
        return (state.allowed_methods != 0).then_some(state_idx);
    }

    let seg = segs[depth].as_ref();
    if depth == 0 {
        let is_index_target = is_segment0_index_target(seg);
        if is_index_target {
            if state.param_next == NO_STATE {
                return None;
            }
            let saved = *param_count;
            param_positions[saved] = 0;
            *param_count = saved + 1;
            let matched = match_state(
                state.param_next,
                depth + 1,
                method,
                segs,
                param_positions,
                param_count,
            );
            if matched.is_none() {
                *param_count = saved;
            }
            return matched;
        }

        if let Some(next) = lookup_literal(state_idx, seg) {
            return match_state(next, depth + 1, method, segs, param_positions, param_count);
        }
        // OpenSearch routes `PUT /_invalid_name` to index creation so that index-name
        // validation returns `400 invalid_index_name_exception` instead of a 404 handler miss.
        if method == HttpMethod::Put && seg.starts_with('_') && state.param_next != NO_STATE {
            let saved = *param_count;
            param_positions[saved] = 0;
            *param_count = saved + 1;
            let matched = match_state(
                state.param_next,
                depth + 1,
                method,
                segs,
                param_positions,
                param_count,
            );
            if matched.is_none() {
                *param_count = saved;
            }
            return matched;
        }
        return None;
    }

    // Priority 1: exact literal edge at depth >= 1.
    if let Some(next) = lookup_literal(state_idx, seg)
        && let Some(matched) =
            match_state(next, depth + 1, method, segs, param_positions, param_count)
    {
        return Some(matched);
    }

    // Priority 2: dynamic parameter edge (freely accepts '_' prefixes and
    // acts as fallback when a literal prefix has no complete route match).
    if state.param_next != NO_STATE {
        let saved = *param_count;
        param_positions[saved] = depth as u8;
        *param_count = saved + 1;
        if let Some(matched) = match_state(
            state.param_next,
            depth + 1,
            method,
            segs,
            param_positions,
            param_count,
        ) {
            return Some(matched);
        }
        *param_count = saved;
    }

    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;

    const CORE_GROUPS: &[&str] = &[
        // Core (14)
        "bulk",
        "count",
        "create",
        "delete",
        "exists",
        "exists_source",
        "get",
        "get_source",
        "index",
        "info",
        "mget",
        "msearch",
        "search",
        "update",
        // Indices (12)
        "indices.analyze",
        "indices.create",
        "indices.delete",
        "indices.exists",
        "indices.flush",
        "indices.get",
        "indices.get_mapping",
        "indices.get_settings",
        "indices.put_mapping",
        "indices.put_settings",
        "indices.refresh",
        "indices.stats",
        // Cat (4)
        "cat.health",
        "cat.indices",
        "cat.nodes",
        "cat.shards",
        // Cluster (4)
        "cluster.get_settings",
        "cluster.health",
        "cluster.put_settings",
        "cluster.stats",
        // Nodes (2)
        "nodes.info",
        "nodes.stats",
    ];

    #[test]
    fn route_inventory_and_dfa_invariants() {
        assert_eq!(OPENAPI_ROUTES.len(), OPERATION_COUNT);
        assert_eq!(OPENAPI_ROUTES.len(), 815);
        assert_eq!(UNIQUE_PATH_COUNT, 522);
        assert_eq!(NAMESPACE_COUNT, 36);
        assert_eq!(CORE_ROUTE_COUNT, 85);

        let mut unique_paths = BTreeSet::new();
        let mut unique_namespaces = BTreeSet::new();
        let mut core_count = 0usize;
        let core_expected: BTreeSet<&str> = CORE_GROUPS.iter().copied().collect();
        let mut core_seen = BTreeSet::new();

        for (idx, route) in OPENAPI_ROUTES.iter().enumerate() {
            assert_eq!(route.id as usize, idx);
            assert!((1..=5).contains(&route.tier));
            unique_paths.insert(route.path_template);
            unique_namespaces.insert(route.namespace);
            if route.tier == 1 {
                core_count += 1;
                core_seen.insert(route.operation_group);
                assert!(
                    core_expected.contains(route.operation_group),
                    "unexpected group: {}",
                    route.operation_group
                );
            } else {
                assert!(
                    !core_expected.contains(route.operation_group),
                    "group misclassified: {}",
                    route.operation_group
                );
            }
        }

        assert_eq!(unique_paths.len(), UNIQUE_PATH_COUNT);
        assert_eq!(unique_namespaces.len(), NAMESPACE_COUNT);
        assert_eq!(core_count, CORE_ROUTE_COUNT);
        assert_eq!(core_seen, core_expected);

        // Verify DFA state table integrity and sorted literal edge slices.
        for (state_idx, state) in DFA_STATES.iter().enumerate() {
            let start = state.literals_start as usize;
            let end = start + state.literals_len as usize;
            assert!(
                end <= DFA_LITERAL_EDGES.len(),
                "state {state_idx} edge slice out of bounds"
            );
            let edges = &DFA_LITERAL_EDGES[start..end];
            for pair in edges.windows(2) {
                assert!(
                    pair[0].segment < pair[1].segment,
                    "state {state_idx} literal edges not strictly sorted: {:?} >= {:?}",
                    pair[0].segment,
                    pair[1].segment
                );
            }
            for edge in edges {
                assert!((edge.next_state as usize) < DFA_STATES.len());
            }
            if state.param_next != NO_STATE {
                assert!((state.param_next as usize) < DFA_STATES.len());
            }
            let mut reconstructed_mask = 0u8;
            for method in HttpMethod::ALL {
                let rid = state.method_routes[method.index()];
                if rid != NO_ROUTE {
                    assert!((rid as usize) < OPENAPI_ROUTES.len());
                    assert_eq!(OPENAPI_ROUTES[rid as usize].method, method);
                    reconstructed_mask |= method.bit();
                }
            }
            assert_eq!(state.allowed_methods, reconstructed_mask);
        }
    }

    #[test]
    fn all_openapi_routes_resolve_unambiguously() {
        let router = PriorityDfaRouter::new();
        let mut resolved_paths = BTreeSet::new();

        for route in router.routes() {
            let concrete_path = if route.path_template == "/" {
                "/".to_owned()
            } else {
                let mut built = String::with_capacity(route.path_template.len() + 16);
                for seg in route.path_template[1..].split('/') {
                    built.push('/');
                    if let Some(name) = seg.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
                        built.push_str("val_");
                        built.push_str(name);
                    } else {
                        built.push_str(seg);
                    }
                }
                built
            };

            let matched = router
                .match_route(route.method, &concrete_path)
                .unwrap_or_else(|err| {
                    panic!(
                        "failed to match {} {} (via {}): {err}",
                        route.method, route.path_template, concrete_path
                    )
                });

            assert_eq!(
                matched.route.id,
                route.id,
                "wrong route for {} {}: expected {} ({}), got {} ({})",
                route.method,
                concrete_path,
                route.id,
                route.path_template,
                matched.route.id,
                matched.route.path_template
            );
            assert!(!matched.is_cors_preflight);
            assert!(!matched.is_implicit_head);
            assert_eq!(matched.params.len(), route.param_names.len());

            for (i, &expected_name) in route.param_names.iter().enumerate() {
                let param = matched.params.get_param(i).expect("param present");
                assert_eq!(param.name, expected_name);
                assert_eq!(param.value.as_ref(), format!("val_{expected_name}"));
                assert!(
                    matches!(param.value, Cow::Borrowed(_)),
                    "expected zero-copy Cow::Borrowed for {concrete_path}"
                );
            }

            resolved_paths.insert(route.path_template);
        }

        assert_eq!(resolved_paths.len(), UNIQUE_PATH_COUNT);
    }

    #[test]
    fn segment0_meta_indices_and_special_targets() {
        let router = PriorityDfaRouter::new();

        for (path, expected_index) in [
            ("/_all/_search", "_all"),
            ("/_none/_search", "_none"),
            ("/-excl,logs-*/_search", "-excl,logs-*"),
            ("/_all,-secret-*/_search", "_all,-secret-*"),
            ("/.opensearch-dashboards/_search", ".opensearch-dashboards"),
            ("/remoteA:logs-*/_search", "remoteA:logs-*"),
        ] {
            let m = router.match_route(HttpMethod::Get, path).unwrap();
            assert_eq!(m.route.path_template, "/{index}/_search", "path={path}");
            assert_eq!(m.params.get("index"), Some(expected_index));
        }

        let m_all_get = router.match_route(HttpMethod::Get, "/_all").unwrap();
        assert_eq!(m_all_get.route.path_template, "/{index}");
        assert_eq!(m_all_get.params.get("index"), Some("_all"));

        assert_eq!(
            router.match_route(HttpMethod::Get, "/_unknown"),
            Err(RouteError::NotFound)
        );
        assert_eq!(
            router.match_route(HttpMethod::Get, "/_plugins"),
            Err(RouteError::NotFound)
        );
        let put_invalid = router
            .match_route(HttpMethod::Put, "/_bad_index")
            .expect("PUT /_bad_index routes to index creation for name validation");
        assert_eq!(put_invalid.route.path_template, "/{index}");
        assert_eq!(put_invalid.params.get("index"), Some("_bad_index"));
        assert_eq!(
            router.match_route(HttpMethod::Delete, "/_search"),
            Err(RouteError::MethodNotAllowed {
                allowed: MethodMask::GET | MethodMask::POST,
            })
        );
    }

    #[test]
    fn underscore_params_after_action_literals() {
        let router = PriorityDfaRouter::new();

        let doc = router
            .match_route(HttpMethod::Get, "/idx/_doc/_123")
            .unwrap();
        assert_eq!(doc.route.path_template, "/{index}/_doc/{id}");
        assert_eq!(doc.params.get("index"), Some("idx"));
        assert_eq!(doc.params.get("id"), Some("_123"));

        let field = router
            .match_route(HttpMethod::Get, "/_mapping/field/_id,_source")
            .unwrap();
        assert_eq!(field.route.path_template, "/_mapping/field/{fields}");
        assert_eq!(field.params.get("fields"), Some("_id,_source"));

        let script = router
            .match_route(HttpMethod::Get, "/_scripts/_my_script")
            .unwrap();
        assert_eq!(script.route.path_template, "/_scripts/{id}");
        assert_eq!(script.params.get("id"), Some("_my_script"));

        let snap = router
            .match_route(HttpMethod::Get, "/_snapshot/_repo/_snap")
            .unwrap();
        assert_eq!(
            snap.route.path_template,
            "/_snapshot/{repository}/{snapshot}"
        );
        assert_eq!(snap.params.get("repository"), Some("_repo"));
        assert_eq!(snap.params.get("snapshot"), Some("_snap"));

        let user = router
            .match_route(
                HttpMethod::Get,
                "/_plugins/_security/api/internalusers/_admin",
            )
            .unwrap();
        assert_eq!(
            user.route.path_template,
            "/_plugins/_security/api/internalusers/{username}"
        );
        assert_eq!(user.params.get("username"), Some("_admin"));
    }

    #[test]
    fn percent_decoding_and_validation() {
        let router = PriorityDfaRouter::new();

        let put_folder = router
            .match_route(HttpMethod::Put, "/idx/_doc/folder%2Ffile.txt")
            .unwrap();
        assert_eq!(put_folder.route.path_template, "/{index}/_doc/{id}");
        let idx_param = put_folder.params.get_param(0).unwrap();
        let id_param = put_folder.params.get_param(1).unwrap();
        assert_eq!(idx_param.value.as_ref(), "idx");
        assert!(matches!(idx_param.value, Cow::Borrowed(_)));
        assert_eq!(id_param.value.as_ref(), "folder/file.txt");
        assert!(matches!(id_param.value, Cow::Owned(_)));

        let ab = router
            .match_route(HttpMethod::Get, "/idx/_doc/a%2Fb")
            .unwrap();
        assert_eq!(ab.params.get("id"), Some("a/b"));

        let deep = router
            .match_route(HttpMethod::Get, "/idx/_doc/folder%2Fsub%2Ffile.txt")
            .unwrap();
        assert_eq!(deep.params.get("id"), Some("folder/sub/file.txt"));

        let plus = router
            .match_route(HttpMethod::Get, "/idx/_doc/hello%20world+plus")
            .unwrap();
        assert_eq!(plus.params.get("id"), Some("hello world+plus"));

        let utf8 = router
            .match_route(HttpMethod::Get, "/idx/_doc/caf%C3%A9")
            .unwrap();
        assert_eq!(utf8.params.get("id"), Some("café"));

        assert_eq!(
            router.match_route(HttpMethod::Get, "/idx/_doc/bad%2G"),
            Err(RouteError::InvalidPercentEncoding)
        );
        assert_eq!(
            router.match_route(HttpMethod::Get, "/idx/_doc/trailing%"),
            Err(RouteError::InvalidPercentEncoding)
        );
        assert_eq!(
            router.match_route(HttpMethod::Get, "/idx/_doc/short%2"),
            Err(RouteError::InvalidPercentEncoding)
        );
        assert_eq!(
            router.match_route(HttpMethod::Get, "/idx/_doc/%FF"),
            Err(RouteError::InvalidUtf8)
        );
        assert_eq!(
            router.match_route(HttpMethod::Get, "/idx/_doc/%C0%AF"),
            Err(RouteError::InvalidUtf8)
        );
        assert_eq!(
            router.match_route_bytes(HttpMethod::Get, b"/idx/_doc/\xff"),
            Err(RouteError::InvalidUtf8)
        );
        // Over-depth malformed percent-encoding still returns InvalidPercentEncoding.
        assert_eq!(
            router.match_route(HttpMethod::Get, "/a/b/c/d/e/f/g/%2G"),
            Err(RouteError::InvalidPercentEncoding)
        );
    }

    #[test]
    fn trailing_slashes_query_strings_and_edge_paths() {
        let router = PriorityDfaRouter::new();

        let root = router.match_route(HttpMethod::Get, "/").unwrap();
        assert_eq!(root.route.path_template, "/");
        assert_eq!(root.route.operation_id, "info.0");

        let root_head = router.match_route(HttpMethod::Head, "/").unwrap();
        assert_eq!(root_head.route.operation_id, "ping.0");
        assert!(!root_head.is_implicit_head);

        let search_slash = router
            .match_route(HttpMethod::Get, "/idx/_search/")
            .unwrap();
        assert_eq!(search_slash.route.path_template, "/{index}/_search");
        assert_eq!(search_slash.params.get("index"), Some("idx"));

        let bulk_slash = router.match_route(HttpMethod::Post, "/_bulk/").unwrap();
        assert_eq!(bulk_slash.route.path_template, "/_bulk");

        let query = router
            .match_route(HttpMethod::Get, "/idx/_search?pretty=true")
            .unwrap();
        assert_eq!(query.route.path_template, "/{index}/_search");
        assert_eq!(query.params.get("index"), Some("idx"));

        for invalid in ["//", "/idx//_search", "", "idx/_search"] {
            assert_eq!(
                router.match_route(HttpMethod::Get, invalid),
                Err(RouteError::NotFound),
                "expected NotFound for {invalid:?}"
            );
        }
    }

    #[test]
    fn patch_security_routes_and_depth_backtracking() {
        let router = PriorityDfaRouter::new();

        for path in [
            "/_opendistro/_security/api/internalusers/alice",
            "/_plugins/_security/api/internalusers/alice",
            "/_plugins/_security/api/roles/admin",
            "/_opendistro/_security/api/securityconfig",
        ] {
            let m = router.match_route(HttpMethod::Patch, path).unwrap();
            assert_eq!(m.route.method, HttpMethod::Patch);
            assert_eq!(m.route.namespace, "security");
        }

        // Literal prefix with no terminal route backtracks to {id}.
        let exec = router
            .match_route(HttpMethod::Get, "/_scripts/painless/_execute")
            .unwrap();
        assert_eq!(exec.route.path_template, "/_scripts/painless/_execute");
        assert!(exec.params.is_empty());

        let script = router
            .match_route(HttpMethod::Get, "/_scripts/painless")
            .unwrap();
        assert_eq!(script.route.path_template, "/_scripts/{id}");
        assert_eq!(script.params.get("id"), Some("painless"));
    }

    #[test]
    fn head_fallback_cors_options_and_method_not_allowed() {
        let router = PriorityDfaRouter::new();

        // Explicit HEAD routes.
        for path in ["/", "/idx", "/idx/_doc/1"] {
            let m = router.match_route(HttpMethod::Head, path).unwrap();
            assert_eq!(m.route.method, HttpMethod::Head);
            assert!(!m.is_implicit_head);
            assert!(!m.is_cors_preflight);
        }

        // Implicit HEAD fallback to GET.
        for path in ["/_search", "/idx/_search"] {
            let m = router.match_route(HttpMethod::Head, path).unwrap();
            assert_eq!(m.route.method, HttpMethod::Get);
            assert!(m.is_implicit_head);
            assert!(!m.is_cors_preflight);
        }

        // HEAD on POST/PUT-only route returns 405.
        assert_eq!(
            router.match_route(HttpMethod::Head, "/_bulk"),
            Err(RouteError::MethodNotAllowed {
                allowed: MethodMask::POST | MethodMask::PUT,
            })
        );

        // CORS OPTIONS on existing paths.
        let opt_search = router.match_route(HttpMethod::Options, "/_search").unwrap();
        assert!(opt_search.is_cors_preflight);
        assert!(!opt_search.is_implicit_head);
        assert_eq!(
            opt_search.allowed_methods,
            MethodMask::GET | MethodMask::POST
        );

        let opt_bulk = router.match_route(HttpMethod::Options, "/_bulk").unwrap();
        assert!(opt_bulk.is_cors_preflight);
        assert_eq!(opt_bulk.allowed_methods, MethodMask::POST | MethodMask::PUT);

        let opt_doc = router
            .match_route(HttpMethod::Options, "/idx/_doc/1")
            .unwrap();
        assert!(opt_doc.is_cors_preflight);
        assert_eq!(opt_doc.params.get("index"), Some("idx"));
        assert_eq!(opt_doc.params.get("id"), Some("1"));
        assert_eq!(
            opt_doc.allowed_methods,
            MethodMask::GET
                | MethodMask::POST
                | MethodMask::PUT
                | MethodMask::DELETE
                | MethodMask::HEAD
        );

        assert_eq!(
            router.match_route(HttpMethod::Options, "/_nonexistent"),
            Err(RouteError::NotFound)
        );
    }

    #[cfg(not(miri))] // reads the local spec file (host FS is isolated under Miri)
    #[test]
    fn openapi_spec_sha256_matches_when_local_spec_present() {
        // Sanity-check our pure-Rust SHA-256 helper against the NIST "abc" vector.
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let candidate = env::var_os("QUORIX_OPENAPI_SPEC")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/opensearch-openapi.yaml")
            });

        if !candidate.is_file() {
            return;
        }

        let bytes = fs::read(&candidate).expect("failed to read OpenAPI spec file");
        assert_eq!(
            sha256_hex(&bytes),
            OPENAPI_SPEC_SHA256,
            "OpenAPI spec digest mismatch for {}",
            candidate.display()
        );
    }

    /// Minimal pure-Rust FIPS 180-4 SHA-256 digest used only by the optional
    /// offline spec-pin verification test so zero extra crates are added.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];

        let mut h: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];

        let bit_len = (data.len() as u64) * 8;
        let mut padded = Vec::with_capacity(data.len() + 72);
        padded.extend_from_slice(data);
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in padded.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
                w[i] = u32::from_be_bytes(word);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);

                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }

            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }

        let mut hex = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{word:08x}");
        }
        hex
    }
}
