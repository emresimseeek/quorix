//! The cluster APIs that a cluster metrics monitor reads. Each one is a request of the node to
//! its own handler, with the rights of the monitor owner.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::SecurityContext;

use crate::admin_handler::UnifiedHttpHandler;
use crate::server::HttpHandler;

/// Longest answer that a monitor takes in.
const MAX_ANSWER_BYTES: usize = 16 * 1024 * 1024;
/// Characters that path parameters may not hold.
const ILLEGAL_PARAM_CHARS: &[char] = &[
    '\\', '?', '#', '%', '"', '\'', '<', '>', '|', ' ', '\t', '\n', '\r', '{', '}', '[', ']',
];

/// How an API type reads: where it lives on the node, whether it takes path parameters and the
/// key that wraps an answer that is a list.
struct Api {
    path: &'static str,
    /// Path parameters follow the path; a `{}` in the path says where they go instead.
    params: Params,
    query: &'static str,
    wrap: Option<&'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Params {
    None,
    Optional,
    Required,
}

fn api(api_type: &str) -> Option<Api> {
    let (path, params, query, wrap) = match api_type {
        "CLUSTER_HEALTH" => ("/_cluster/health", Params::Optional, "", None),
        "CLUSTER_STATS" => ("/_cluster/stats", Params::Optional, "", None),
        "CLUSTER_SETTINGS" => ("/_cluster/settings", Params::None, "", None),
        "NODES_STATS" => ("/_nodes/stats", Params::None, "", None),
        "CAT_INDICES" => (
            "/_cat/indices",
            Params::Optional,
            "format=json",
            Some("indices"),
        ),
        "CAT_SHARDS" => (
            "/_cat/shards",
            Params::Optional,
            "format=json",
            Some("shards"),
        ),
        "CAT_PENDING_TASKS" => ("/_cluster/pending_tasks", Params::None, "", None),
        "CAT_RECOVERY" => ("/_recovery", Params::Optional, "", None),
        "CAT_SNAPSHOTS" => ("/_snapshot/{}/_all", Params::Required, "", None),
        "CAT_TASKS" => ("/_tasks", Params::None, "", None),
        _ => return None,
    };
    Some(Api {
        path,
        params,
        query,
        wrap,
    })
}

/// The request target for `api_type` and its path parameters.
fn target(api_type: &str, path_params: &str) -> Result<(String, Option<&'static str>), String> {
    let api = api(api_type)
        .ok_or_else(|| format!("The API could not be determined from [{api_type}]."))?;
    let params = path_params.trim().trim_matches('/');
    if params.chars().any(|c| ILLEGAL_PARAM_CHARS.contains(&c)) {
        return Err(
            "The provided path parameters contain invalid characters or spaces.".to_owned(),
        );
    }
    if params.split('/').any(|part| part == "..") {
        return Err("The provided path parameters contain invalid characters.".to_owned());
    }
    if api.params == Params::Required && params.is_empty() {
        return Err("The API requires path parameters.".to_owned());
    }
    if api.params == Params::None && !params.is_empty() {
        return Err("The API does not use path parameters.".to_owned());
    }
    let mut path = if api.path.contains("{}") {
        api.path.replace("{}", params)
    } else if params.is_empty() {
        api.path.to_owned()
    } else {
        format!("{}/{params}", api.path)
    };
    if !api.query.is_empty() {
        path.push('?');
        path.push_str(api.query);
    }
    Ok((path, api.wrap))
}

/// Runs the API and returns its answer as JSON text.
pub(crate) fn run(
    handler: &Arc<UnifiedHttpHandler>,
    api_type: &str,
    path_params: &str,
    security: SecurityContext,
) -> Result<String, String> {
    let (path, wrap) = target(api_type, path_params)?;
    let ctx = crate::server::HttpRequestContext::internal_get(&path, security)?;
    let handle =
        tokio::runtime::Handle::try_current().map_err(|_| "the node is not running".to_owned())?;
    let handler = Arc::clone(handler);
    // The request runs on a thread of its own, so it is also safe to ask from a task.
    let response = std::thread::scope(|scope| {
        scope
            .spawn(|| handle.block_on(handler.handle(ctx)))
            .join()
            .map_err(|_| "the request failed".to_owned())
    })?;
    let body = response.body().as_bytes();
    if body.len() > MAX_ANSWER_BYTES {
        return Err("the answer is too large".to_owned());
    }
    let text = std::str::from_utf8(body).map_err(|_| "the answer is not text".to_owned())?;
    if !response.status().is_success() {
        let reason = serde_json::from_str::<serde_json::Value>(text)
            .ok()
            .and_then(|v| {
                v.pointer("/error/reason")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| format!("status {}", response.status().as_u16()));
        return Err(reason);
    }
    match wrap {
        Some(key) => {
            let rows: serde_json::Value =
                serde_json::from_str(text).map_err(|err| err.to_string())?;
            Ok(serde_json::json!({ key: rows }).to_string())
        }
        None => Ok(text.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_follow_the_api_type() {
        assert_eq!(target("CLUSTER_HEALTH", "").unwrap().0, "/_cluster/health");
        assert_eq!(
            target("CLUSTER_HEALTH", "logs-*").unwrap().0,
            "/_cluster/health/logs-*"
        );
        assert_eq!(
            target("CAT_SNAPSHOTS", "repo1").unwrap().0,
            "/_snapshot/repo1/_all"
        );
        assert_eq!(target("CAT_INDICES", "").unwrap().1, Some("indices"));
    }

    #[test]
    fn path_params_are_checked() {
        assert!(target("CAT_SNAPSHOTS", "").is_err());
        assert!(target("CAT_TASKS", "x").is_err());
        assert!(target("CLUSTER_STATS", "a b").is_err());
        assert!(target("CLUSTER_STATS", "../_security").is_err());
        assert!(target("NOPE", "").is_err());
    }
}
