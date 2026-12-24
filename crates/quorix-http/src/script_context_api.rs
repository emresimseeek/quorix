//! `GET /_script_context` and `GET /_scripts/painless/_context`: the script contexts and the
//! `execute` signature of each one.

#![deny(unsafe_code)]

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use serde_json::{Value, json};

use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::server::{FullBytesBody, HttpRequestContext, MatchedRoute, json_response};

type Resp = Response<FullBytesBody>;

const CONTEXTS_JSON: &str = include_str!("script_context_data.json");
const PAINLESS_API_JSON: &str = include_str!("painless_context_data.json");

const PAINLESS_CONTEXT_ROUTE: RouteDef = RouteDef {
    id: u16::MAX - 10,
    method: HttpMethod::Get,
    path_template: "/_scripts/painless/_context",
    namespace: "core",
    operation_id: "scripts_painless_context.0",
    operation_group: "scripts_painless_context",
    tier: 4,
    param_names: &[],
};

/// Tried before the route table: its `/_scripts/{id}/{context}` wildcards would answer 405.
#[must_use]
pub fn match_script_context_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if method != HttpMethod::Get || path != "/_scripts/painless/_context" {
        return None;
    }
    Some(MatchedRoute {
        route: &PAINLESS_CONTEXT_ROUTE,
        params: Vec::new(),
        allowed_methods: MethodMask::GET,
        is_cors_preflight: false,
        is_implicit_head: false,
    })
}

fn contexts() -> Vec<Value> {
    serde_json::from_str(CONTEXTS_JSON).unwrap_or_default()
}

/// Body of `GET /_script_context`.
pub fn op_get_script_context() -> QuorixResult<Resp> {
    Ok(json_response(
        StatusCode::OK,
        Bytes::from(serde_json::to_vec(&json!({ "contexts": contexts() })).unwrap_or_default()),
    ))
}

/// The Painless API of every context: shared class entries and, per context, the indices of
/// its classes next to its imported methods and bindings.
fn painless_api() -> &'static Value {
    static API: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    API.get_or_init(|| serde_json::from_str(PAINLESS_API_JSON).unwrap_or_default())
}

/// `GET /_scripts/painless/_context[?context=name]`.
pub fn op_painless_context(ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let api = painless_api();
    let contexts = api["contexts"].as_object();
    let body = match ctx.query.extra.get("context") {
        None => {
            let names: Vec<&str> = contexts
                .map(|map| map.keys().map(String::as_str).collect())
                .unwrap_or_default();
            json!({ "contexts": names })
        }
        Some(name) => {
            let Some(entry) = contexts.and_then(|map| map.get(name.as_str())) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("script context [{name}] not found"),
                });
            };
            let shared = api["classes"].as_array();
            let classes: Vec<&Value> = entry["classes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|at| at.as_u64())
                .filter_map(|at| shared.and_then(|all| all.get(usize::try_from(at).ok()?)))
                .collect();
            json!({
                "name": name,
                "classes": classes,
                "imported_methods": entry["imported_methods"],
                "class_bindings": entry["class_bindings"],
                "instance_bindings": entry["instance_bindings"],
            })
        }
    };
    Ok(json_response(
        StatusCode::OK,
        Bytes::from(serde_json::to_vec(&body).unwrap_or_default()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn painless_api_lists_classes_of_every_context() {
        let api = painless_api();
        let contexts = api["contexts"].as_object().expect("contexts");
        assert_eq!(contexts.len(), 27);
        let classes = api["classes"].as_array().expect("classes");
        for entry in contexts.values() {
            for at in entry["classes"].as_array().expect("class list") {
                assert!(
                    usize::try_from(at.as_u64().expect("index")).expect("fits") < classes.len()
                );
            }
        }
    }

    #[test]
    fn data_lists_the_contexts_with_their_execute_method() {
        let all = contexts();
        assert_eq!(all.len(), 29);
        for c in &all {
            assert_eq!(c["methods"][0]["name"], "execute");
            assert!(c["methods"][0]["return_type"].is_string());
        }
    }
}
