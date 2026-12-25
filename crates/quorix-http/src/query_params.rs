//! Central rejection of unrecognized query parameters, matching OpenSearch `BaseRestHandler`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use quorix_common::{QuorixError, QuorixResult};

use crate::query_params_table::{COMMON_PARAMS, PARAM_SETS, ROUTE_PARAM_SET, UNCHECKED};
use crate::router::OPENAPI_ROUTES;

/// Parameters consumed only when `q` is present (`RestActions.urlParamsToQueryBuilder`).
const Q_DEPENDENT_PARAMS: &[&str] = &[
    "analyze_wildcard",
    "analyzer",
    "default_operator",
    "df",
    "lenient",
];

/// Parameters consumed only when `suggest_field` is present (`RestSearchAction.parseSearchSource`).
const SUGGEST_DEPENDENT_PARAMS: &[&str] = &["suggest_mode", "suggest_size", "suggest_text"];

/// Returns `false` when a parameter is present in `allowed` only under a condition that the
/// request's query map does not satisfy.
fn is_param_active(param: &str, allowed: &[&str], extra: &BTreeMap<String, String>) -> bool {
    if Q_DEPENDENT_PARAMS.contains(&param) && allowed.binary_search(&"q").is_ok() {
        return extra.contains_key("q");
    }
    if SUGGEST_DEPENDENT_PARAMS.contains(&param) && allowed.binary_search(&"suggest_field").is_ok()
    {
        return extra.contains_key("suggest_field");
    }
    if param == "task_execution_timeout" && allowed.binary_search(&"wait_for_completion").is_ok() {
        return extra
            .get("wait_for_completion")
            .is_some_and(|v| v.eq_ignore_ascii_case("false"));
    }
    true
}

/// Rejects query parameters not accepted by the matched route.
///
/// Allocates nothing when all parameters are known and does no lookup when `extra` is empty.
/// Routes outside the generated table or marked `UNCHECKED` (plugin and Quorix-only routes)
/// are skipped.
pub(crate) fn validate(
    route_id: u16,
    path: &str,
    param_names: &[&str],
    extra: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    if extra.is_empty() {
        return Ok(());
    }
    let Some(&set_idx) = ROUTE_PARAM_SET.get(route_id as usize) else {
        return Ok(());
    };
    if set_idx == UNCHECKED {
        return Ok(());
    }
    let allowed = PARAM_SETS[set_idx as usize];

    let mut invalid: Vec<&str> = Vec::new();
    for key in extra.keys() {
        let k = key.as_str();
        let in_allowed = allowed.binary_search(&k).is_ok() && is_param_active(k, allowed, extra);
        if !in_allowed && COMMON_PARAMS.binary_search(&k).is_err() && !param_names.contains(&k) {
            invalid.push(k);
        }
    }
    if invalid.is_empty() {
        return Ok(());
    }

    Err(QuorixError::IllegalArgument {
        reason: format_unrecognized(path, &invalid, allowed, param_names, extra),
    })
}

/// Validates query parameters against `/{index}/_search`.
pub(crate) fn check_search_params(
    path: &str,
    extra: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    static ROUTE: LazyLock<Option<u16>> = LazyLock::new(|| {
        OPENAPI_ROUTES
            .iter()
            .find(|route| route.path_template == "/{index}/_search")
            .map(|route| route.id)
    });
    match *ROUTE {
        Some(id) => validate(id, path, &[], extra),
        None => Ok(()),
    }
}

fn format_unrecognized(
    path: &str,
    invalids: &[&str],
    allowed: &[&str],
    param_names: &[&str],
    extra: &BTreeMap<String, String>,
) -> String {
    let mut msg = String::new();
    let suffix = if invalids.len() > 1 { "s" } else { "" };
    let _ = write!(
        msg,
        "request [{path}] contains unrecognized parameter{suffix}: "
    );

    let mut prev = Vec::new();
    let mut curr = Vec::new();
    let mut scored: Vec<(f32, &str)> = Vec::new();

    for (i, &invalid) in invalids.iter().enumerate() {
        if i > 0 {
            msg.push_str(", ");
        }
        let _ = write!(msg, "[{invalid}]");

        scored.clear();
        for &candidate in allowed
            .iter()
            .filter(|c| is_param_active(c, allowed, extra))
            .chain(COMMON_PARAMS.iter())
            .chain(param_names.iter())
        {
            if scored.iter().any(|&(_, existing)| existing == candidate) {
                continue;
            }
            let score = normalized_levenshtein(invalid, candidate, &mut prev, &mut curr);
            if score > 0.5f32 {
                scored.push((score, candidate));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

        match scored.as_slice() {
            [] => {}
            [(_, only)] => {
                let _ = write!(msg, " -> did you mean [{only}]?");
            }
            many => {
                msg.push_str(" -> did you mean any of [");
                for (j, &(_, name)) in many.iter().enumerate() {
                    if j > 0 {
                        msg.push_str(", ");
                    }
                    msg.push_str(name);
                }
                msg.push_str("]?");
            }
        }
    }

    msg
}

/// Normalized Levenshtein similarity matching Lucene `LevenshteinDistance.getDistance`:
/// `1.0 - edit_distance / max(len_a, len_b)`.
fn normalized_levenshtein(a: &str, b: &str, prev: &mut Vec<usize>, curr: &mut Vec<usize>) -> f32 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let n = a_chars.len();
    let m = b_chars.len();
    if n == 0 && m == 0 {
        return 1.0;
    }
    if n == 0 || m == 0 {
        return 0.0;
    }

    prev.clear();
    prev.extend(0..=m);
    curr.resize(m + 1, 0);

    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(prev, curr);
    }

    let dist = prev[m];
    1.0f32 - (dist as f32 / n.max(m) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::{HttpMethod, PriorityDfaRouter};

    fn route_id(method: HttpMethod, path: &str) -> u16 {
        PriorityDfaRouter::new()
            .match_route(method, path)
            .expect("route")
            .route
            .id
    }

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn reason(err: QuorixError) -> String {
        match err {
            QuorixError::IllegalArgument { reason } => reason,
            other => panic!("expected IllegalArgument, got {other}"),
        }
    }

    #[test]
    fn empty_and_known_params_pass() {
        let id = route_id(HttpMethod::Get, "/_cluster/health");
        assert!(validate(id, "/_cluster/health", &[], &BTreeMap::new()).is_ok());
        assert!(validate(id, "/_cluster/health", &[], &map(&[("level", "shards")])).is_ok());
        assert!(validate(id, "/_cluster/health", &[], &map(&[("pretty", "true")])).is_ok());
        let doc_id = route_id(HttpMethod::Get, "/{index}/_doc/{id}");
        assert!(
            validate(
                doc_id,
                "/idx/_doc/1",
                &["index", "id"],
                &map(&[("index", "idx"), ("id", "1")])
            )
            .is_ok()
        );
    }

    #[test]
    fn single_unknown_with_suggestion_matches_opensearch() {
        let id = route_id(HttpMethod::Get, "/_cluster/health");
        let err = validate(id, "/_cluster/health", &[], &map(&[("levl", "shards")])).unwrap_err();
        assert_eq!(
            reason(err),
            "request [/_cluster/health] contains unrecognized parameter: [levl] -> did you mean [level]?"
        );
    }

    #[test]
    fn multiple_unknown_are_sorted_alphabetically() {
        let id = route_id(HttpMethod::Get, "/_cat/indices");
        let err = validate(
            id,
            "/_cat/indices",
            &[],
            &map(&[("foo", "1"), ("bar", "2")]),
        )
        .unwrap_err();
        assert_eq!(
            reason(err),
            "request [/_cat/indices] contains unrecognized parameters: [bar], [foo]"
        );
    }

    #[test]
    fn multiple_suggestions_sorted_by_score_then_name() {
        let id = route_id(HttpMethod::Get, "/_search");
        let err = validate(id, "/_search", &[], &map(&[("_source_include", "a")])).unwrap_err();
        let text = reason(err);
        assert_eq!(
            text,
            "request [/_search] contains unrecognized parameter: [_source_include] -> did you mean any of [_source_includes, _source_excludes]?"
        );
    }

    #[test]
    fn short_typo_below_threshold_has_no_suggestion() {
        let id = route_id(HttpMethod::Get, "/_cluster/health");
        let err = validate(id, "/_cluster/health", &[], &map(&[("le", "1")])).unwrap_err();
        assert_eq!(
            reason(err),
            "request [/_cluster/health] contains unrecognized parameter: [le]"
        );
    }

    #[test]
    fn root_and_unchecked_plugin_routes() {
        let root_id = route_id(HttpMethod::Get, "/");
        let err = validate(root_id, "/", &[], &map(&[("foo", "1")])).unwrap_err();
        assert_eq!(
            reason(err),
            "request [/] contains unrecognized parameter: [foo]"
        );
        assert!(validate(u16::MAX, "/_quorix/custom", &[], &map(&[("anything", "1")])).is_ok());
    }

    #[test]
    fn cat_cluster_source_and_conditional_params_match_opensearch() {
        let aliases = route_id(HttpMethod::Get, "/_cat/aliases");
        assert!(validate(aliases, "/_cat/aliases", &[], &map(&[("local", "true")])).is_ok());
        assert!(validate(aliases, "/_cat/aliases", &[], &map(&[("limit", "1")])).is_ok());
        assert!(
            validate(
                aliases,
                "/_cat/aliases",
                &[],
                &map(&[("cluster_manager_timeout", "1s")])
            )
            .is_err()
        );
        assert!(
            validate(
                aliases,
                "/_cat/aliases",
                &[],
                &map(&[("master_timeout", "1s")])
            )
            .is_err()
        );
        for path in [
            "/_cat/count",
            "/_cat/fielddata",
            "/_cat/health",
            "/_cat/recovery",
            "/_cat/tasks",
        ] {
            let id = route_id(HttpMethod::Get, path);
            assert!(
                validate(id, path, &[], &map(&[("limit", "1")])).is_ok(),
                "{path}?limit"
            );
            for p in ["cluster_manager_timeout", "local", "master_timeout"] {
                assert!(
                    validate(id, path, &[], &map(&[(p, "true")])).is_err(),
                    "{path}?{p}"
                );
            }
        }
        assert!(
            validate(
                route_id(HttpMethod::Get, "/_cat/master"),
                "/_cat/master",
                &[],
                &map(&[("local", "true")])
            )
            .is_ok()
        );

        let search = route_id(HttpMethod::Get, "/{index}/_search");
        for p in [
            "analyze_wildcard",
            "analyzer",
            "default_operator",
            "df",
            "lenient",
            "suggest_mode",
            "suggest_size",
            "suggest_text",
        ] {
            assert!(
                validate(search, "/i/_search", &["index"], &map(&[(p, "true")])).is_err(),
                "{p}"
            );
        }
        assert!(
            validate(
                search,
                "/i/_search",
                &["index"],
                &map(&[("q", "a"), ("analyzer", "standard"), ("lenient", "true")])
            )
            .is_ok()
        );
        assert!(
            validate(
                search,
                "/i/_search",
                &["index"],
                &map(&[("suggest_field", "t"), ("suggest_text", "foo")])
            )
            .is_ok()
        );

        let open = route_id(HttpMethod::Post, "/{index}/_open");
        assert!(
            validate(
                open,
                "/i/_open",
                &["index"],
                &map(&[("task_execution_timeout", "1m")])
            )
            .is_err()
        );
        assert!(
            validate(
                open,
                "/i/_open",
                &["index"],
                &map(&[
                    ("wait_for_completion", "false"),
                    ("task_execution_timeout", "1m")
                ])
            )
            .is_ok()
        );

        assert!(
            validate(
                route_id(HttpMethod::Get, "/_cluster/settings"),
                "/_cluster/settings",
                &[],
                &map(&[("timeout", "1s")])
            )
            .is_err()
        );
        assert!(
            validate(
                route_id(HttpMethod::Get, "/_cluster/stats"),
                "/_cluster/stats",
                &[],
                &map(&[("flat_settings", "true")])
            )
            .is_err()
        );
        let source = route_id(HttpMethod::Get, "/{index}/_source/{id}");
        for p in ["version", "version_type"] {
            assert!(validate(source, "/i/_source/1", &["index", "id"], &map(&[(p, "1")])).is_err());
        }
        for path in ["/{index}/_delete_by_query", "/{index}/_update_by_query"] {
            assert!(
                validate(
                    route_id(HttpMethod::Post, path),
                    path,
                    &["index"],
                    &map(&[("typed_keys", "true")])
                )
                .is_err()
            );
        }
        assert!(
            validate(
                route_id(HttpMethod::Put, "/_component_template/{name}"),
                "/_component_template/t",
                &["name"],
                &map(&[("timeout", "1s")])
            )
            .is_err()
        );
    }

    #[test]
    fn route_param_set_matches_openapi_routes() {
        use crate::query_params_table::CHECKED_ROUTE_SIGNATURES;
        use crate::router::OPENAPI_ROUTES;

        assert_eq!(ROUTE_PARAM_SET.len(), OPENAPI_ROUTES.len());
        let mut checked_count = 0usize;
        for (idx, route) in OPENAPI_ROUTES.iter().enumerate() {
            assert_eq!(
                route.id as usize, idx,
                "route id mismatch at {idx}: {} {}",
                route.method, route.path_template
            );
            if ROUTE_PARAM_SET[idx] != UNCHECKED {
                checked_count += 1;
            }
        }
        assert_eq!(checked_count, CHECKED_ROUTE_SIGNATURES.len());
        for &(id, method, path_template) in CHECKED_ROUTE_SIGNATURES {
            let route = &OPENAPI_ROUTES[id as usize];
            assert_eq!(
                (route.method, route.path_template),
                (method, path_template),
                "ROUTE_PARAM_SET shifted for route id {id}"
            );
            assert_ne!(
                ROUTE_PARAM_SET[id as usize], UNCHECKED,
                "route id {id} ({method} {path_template}) unexpectedly UNCHECKED"
            );
        }
    }
}
