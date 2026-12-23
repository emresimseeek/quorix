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

/// `GET /_scripts/painless/_context[?context=name]`.
pub fn op_painless_context(ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let all = contexts();
    let body = match ctx.query.extra.get("context") {
        None => {
            let names: Vec<&str> = all.iter().filter_map(|c| c["name"].as_str()).collect();
            json!({ "contexts": names })
        }
        Some(name) => {
            if !all
                .iter()
                .any(|c| c["name"].as_str() == Some(name.as_str()))
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("script context [{name}] not found"),
                });
            }
            json!({
                "name": name,
                "classes": [],
                "imported_methods": [],
                "class_bindings": [],
                "instance_bindings": [],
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
    fn data_lists_the_contexts_with_their_execute_method() {
        let all = contexts();
        assert_eq!(all.len(), 29);
        for c in &all {
            assert_eq!(c["methods"][0]["name"], "execute");
            assert!(c["methods"][0]["return_type"].is_string());
        }
    }
}
