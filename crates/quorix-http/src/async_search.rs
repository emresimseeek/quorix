//! Asynchronous search (`/_plugins/_asynchronous_search`): a search that runs in the background
//! and whose result can be read, extended and deleted later.
//!
//! Results are kept in memory with a fixed ceiling on their total size; a result that does not
//! fit is dropped the way a response that fails to persist is.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hyper::StatusCode;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use serde_json::{Value, json};

#[cfg(test)]
use crate::async_search_store::{AsyncSearchStore, State};
use crate::async_search_store::{
    Done, Final, NewSearch, Owner, OwnerInfo, StoreLimits, StoredView,
};
pub(crate) use crate::async_search_store::{TimeValue, parse_time_value};
use crate::engine::{ClusterSettings, SingleNodeEngine};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = hyper::Response<FullBytesBody>;

const SETTING_PREFIXES: [&str; 2] = [
    "plugins.asynchronous_search.",
    "opendistro.asynchronous_search.",
];
const MIN_KEEP_ALIVE_MS: i64 = 60_000;

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

/// `keep_on_completion` is read as a boxed `Boolean`, so an empty or blank value means the
/// default (`false`) and not `true` as for plain flags.
fn parse_bool(name: &str, raw: Option<&str>) -> QuorixResult<bool> {
    match raw {
        None | Some("false") => Ok(false),
        Some("true") => Ok(true),
        Some(blank) if blank.trim().is_empty() => Ok(false),
        Some(other) => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
        ))),
    }
}

fn optional_time(params: &BTreeMap<String, String>, name: &str) -> QuorixResult<Option<TimeValue>> {
    params
        .get(name)
        .map(|raw| parse_time_value(raw, name))
        .transpose()
}

/// The limits of the plugin settings (`plugins.asynchronous_search.*`, with the deprecated
/// `opendistro.` names as fallback).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    max_keep_alive: TimeValue,
    max_wait: TimeValue,
    max_running_ms: i64,
    persist_failures: bool,
    concurrent: usize,
}

impl Limits {
    pub(crate) fn read(engine: &SingleNodeEngine) -> Self {
        let settings = engine.cluster_settings();
        let time = |name: &str, default_ms: i64| {
            setting(&settings, name)
                .and_then(|raw| parse_time_value(&raw, name).ok())
                .filter(|value| value.millis() > 0)
                .unwrap_or_else(|| TimeValue::from_millis(default_ms))
        };
        Self {
            max_keep_alive: time("max_keep_alive", 5 * 86_400_000),
            max_wait: time("max_wait_for_completion_timeout", 60_000),
            max_running_ms: time("max_search_running_time", 12 * 3_600_000).millis(),
            persist_failures: setting(&settings, "persist_search_failures")
                .is_some_and(|raw| raw == "true"),
            concurrent: setting(&settings, "node_concurrent_running_searches")
                .and_then(|raw| raw.parse::<usize>().ok())
                .unwrap_or(20),
        }
    }

    fn check_keep_alive(&self, keep_alive: TimeValue) -> QuorixResult<()> {
        if keep_alive.millis() > self.max_keep_alive.millis() {
            return Err(illegal(format!(
                "Keep alive for asynchronous search ({}) is too large. It must be less than ({}).This limit can be set by changing the [plugins.asynchronous_search.max_keep_alive] cluster level setting.",
                keep_alive.millis(),
                TimeValue::from_millis(self.max_keep_alive.millis()).display()
            )));
        }
        Ok(())
    }

    fn check_wait(&self, wait: TimeValue) -> QuorixResult<()> {
        if wait.millis() > self.max_wait.millis() {
            return Err(illegal(format!(
                "Wait for completion timeout for asynchronous search ({}) is too large. It must be less than ({}).This limit can be set by changing the [plugins.asynchronous_search.max_wait_for_completion_timeout] cluster level setting.",
                wait.millis(),
                TimeValue::from_millis(self.max_wait.millis()).display()
            )));
        }
        Ok(())
    }

    fn store_limits(self) -> StoreLimits {
        StoreLimits {
            max_running_ms: self.max_running_ms,
            persist_failures: self.persist_failures,
            concurrent: self.concurrent,
        }
    }
}

fn setting(settings: &ClusterSettings, name: &str) -> Option<String> {
    SETTING_PREFIXES.iter().find_map(|prefix| {
        let key = format!("{prefix}{name}");
        settings
            .transient
            .get(&key)
            .or_else(|| settings.persistent.get(&key))
            .map(|raw| raw.trim().trim_matches('"').to_owned())
    })
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn owner_of(engine: &SingleNodeEngine, sec: &SecurityContext, expr: Option<&str>) -> Owner {
    if sec.access.is_none() && sec.principal.username.is_empty() {
        return None;
    }
    let resolved = engine.access_targets(expr).unwrap_or_default();
    let mut targets = Vec::with_capacity(resolved.len());
    let mut rules = Vec::with_capacity(resolved.len());
    for names in resolved {
        let Some(concrete) = names.first().cloned() else {
            continue;
        };
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        rules.push(crate::field_rules::effective_rules(sec, &refs));
        targets.push(concrete);
    }
    let has_any_rules = sec.access.is_some() && !crate::field_rules::is_unrestricted(sec);
    Some(OwnerInfo {
        username: sec.principal.username.clone(),
        tenant: sec.tenant.clone(),
        backend_roles: sec.principal.backend_roles.clone(),
        targets,
        rules,
        has_any_rules,
    })
}

/// Allows access when the caller is the original `(username, tenant)` or holds every backend role
/// of the starter, AND still has `SEARCH` permission and identical effective rules on every
/// target index (re-resolved against current cluster state).
fn is_user_valid(
    current_sec: &SecurityContext,
    original: &Owner,
    mut resolve_names: impl FnMut(&str) -> Vec<String>,
) -> bool {
    let Some(orig) = original else {
        return true;
    };
    if current_sec.access.is_none() && current_sec.principal.username.is_empty() {
        return true;
    }
    let same_user =
        current_sec.principal.username == orig.username && current_sec.tenant == orig.tenant;
    if !same_user
        && !orig
            .backend_roles
            .iter()
            .all(|role| current_sec.principal.backend_roles.contains(role))
    {
        return false;
    }
    if orig.targets.is_empty() {
        let cur_has_any_rules =
            current_sec.access.is_some() && !crate::field_rules::is_unrestricted(current_sec);
        return orig.has_any_rules == cur_has_any_rules
            && current_sec.allows_index(crate::access::SEARCH, &["*"]);
    }
    orig.targets
        .iter()
        .zip(&orig.rules)
        .all(|(concrete, orig_rules)| {
            let names = resolve_names(concrete);
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            current_sec.allows_index(crate::access::SEARCH, &refs)
                && crate::field_rules::effective_rules(current_sec, &refs) == *orig_rules
        })
}

/// The error of `OpenSearchException#generateThrowableXContent`: the failure without `root_cause`.
fn error_json(err: &QuorixError) -> Vec<u8> {
    let mut envelope = crate::core_handler::search_failure_envelope(err)
        .unwrap_or_else(|| crate::server::err_to_http_envelope(err));
    crate::server::strip_envelope_markers(&mut envelope);
    let mut body = serde_json::to_value(envelope.error).unwrap_or(Value::Null);
    if let Some(members) = body.as_object_mut() {
        members.remove("root_cause");
    }
    serde_json::to_vec(&body).unwrap_or_default()
}

fn final_view(done: &Final) -> StoredView {
    StoredView {
        id: done.id.clone(),
        state: done.state,
        start_ms: done.start_ms,
        expiration_ms: done.expiration_ms,
        outcome: Some(Arc::clone(&done.outcome)),
    }
}

fn render_view(view: &StoredView) -> Resp {
    let mut out = Vec::with_capacity(256 + view.outcome.as_ref().map_or(0, |o| o.size()));
    out.push(b'{');
    if let Some(id) = &view.id {
        out.extend_from_slice(b"\"id\":");
        out.extend_from_slice(json_string(id).as_bytes());
        out.push(b',');
    }
    out.extend_from_slice(
        format!(
            "\"state\":\"{}\",\"start_time_in_millis\":{},\"expiration_time_in_millis\":{}",
            view.state.name(),
            view.start_ms,
            view.expiration_ms
        )
        .as_bytes(),
    );
    if let Some(outcome) = &view.outcome {
        if let Some(response) = &outcome.response {
            out.extend_from_slice(b",\"response\":");
            out.extend_from_slice(response);
        }
        if let Some(error) = &outcome.error {
            out.extend_from_slice(b",\"error\":");
            out.extend_from_slice(error);
        }
    }
    out.push(b'}');
    json_response(StatusCode::OK, out)
}

fn json_string(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

async fn wait_for_final(done: &mut Done, wait: TimeValue) -> Option<Arc<Final>> {
    let limit = Duration::from_millis(u64::try_from(wait.millis()).unwrap_or(0));
    match tokio::time::timeout(limit, done.wait_for(Option::is_some)).await {
        Ok(Ok(value)) => (*value).clone(),
        _ => None,
    }
}

/// `POST /_plugins/_asynchronous_search`
pub(crate) async fn submit(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let worker = Arc::clone(engine);
    submit_with(engine, ctx, move |expr, body, params, sec| {
        Box::pin(async move {
            let joined = tokio::task::spawn_blocking(move || {
                let mut out = Vec::with_capacity(1024);
                crate::core_handler::run_search(
                    &worker,
                    expr.as_deref(),
                    &body,
                    &params,
                    &sec,
                    &mut out,
                    None,
                )?;
                Ok(out)
            })
            .await;
            joined.unwrap_or_else(|err| {
                Err(QuorixError::Internal {
                    reason: format!("engine task failed: {err}"),
                    caused_by: None,
                })
            })
        })
    })
    .await
}

/// Submits an asynchronous search whose execution is provided by `run`.
///
/// The caller keeps the same parameter validation, owner binding, limits, persistence and
/// `wait_for_completion_timeout` behavior as a single-node search.
///
/// # Errors
///
/// Returns an error if the request parameters or search body are invalid or the store rejects
/// the new search.
pub async fn submit_with<R>(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    run: R,
) -> QuorixResult<Resp>
where
    R: FnOnce(
            Option<String>,
            hyper::body::Bytes,
            BTreeMap<String, String>,
            SecurityContext,
        ) -> quorix_common::BoxFuture<'static, QuorixResult<Vec<u8>>>
        + Send
        + 'static,
{
    let mut params = ctx.query.extra.clone();
    let expr = ctx
        .matched
        .param("index")
        .map(str::to_owned)
        .or_else(|| params.remove("index"));
    let wait_raw = params.remove("wait_for_completion_timeout");
    let keep_alive_raw = params.remove("keep_alive");
    let keep_raw = params.remove("keep_on_completion");
    params.remove("ccs_minimize_roundtrips");
    let scroll = params.contains_key("scroll");
    let body = ctx.effective_body.clone();

    let prechecked = {
        let engine = Arc::clone(engine);
        let (expr, body, params) = (expr.clone(), body.clone(), params.clone());
        tokio::task::spawn_blocking(move || {
            crate::core_handler::precheck_search(&engine, expr.as_deref(), &body, &params)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        })?
    };
    let suggest_only = match prechecked {
        Ok(suggest_only) => suggest_only,
        Err(err) => {
            return match crate::core_handler::search_failure_envelope(&err) {
                Some(envelope) => Ok(crate::server::error_envelope_response(&envelope)),
                None => Err(err),
            };
        }
    };

    let wait = match &wait_raw {
        Some(raw) => parse_time_value(raw, "wait_for_completion_timeout")?,
        None => TimeValue::from_millis(1_000),
    };
    let keep_alive = match &keep_alive_raw {
        Some(raw) => parse_time_value(raw, "keep_alive")?,
        None => TimeValue::from_millis(86_400_000),
    };
    let keep_on_completion = parse_bool("keep_on_completion", keep_raw.as_deref())?;

    let mut errors = Vec::new();
    if suggest_only {
        errors.push("suggest-only queries are not supported".to_owned());
    }
    if scroll {
        errors.push("scrolls are not supported".to_owned());
    }
    if keep_alive.millis() < MIN_KEEP_ALIVE_MS {
        errors.push(format!(
            "[keep_alive] must be greater than 1 minute, got: {}",
            keep_alive.display()
        ));
    }
    if wait.millis() < 0 {
        errors.push(format!(
            "[wait_for_completion_timeout] must be greater than 0 milliseconds, got: {}",
            wait.display()
        ));
    }
    if !errors.is_empty() {
        let numbered: String = errors
            .iter()
            .enumerate()
            .map(|(i, error)| format!("{}: {error};", i + 1))
            .collect();
        return Err(QuorixError::ActionRequestValidation {
            reason: format!("Validation Failed: {numbered}"),
        });
    }

    let limits = Limits::read(engine);
    limits.check_keep_alive(keep_alive)?;
    limits.check_wait(wait)?;

    let owner = owner_of(engine, &ctx.security_context, expr.as_deref());
    let (running, mut done) = engine.async_searches.register(
        crate::by_query::node_id(),
        NewSearch {
            owner,
            keep_alive,
            keep_on_completion,
        },
        limits.store_limits(),
        now_ms(),
    )?;
    let id = running.id.clone().unwrap_or_default();

    // The search keeps the context of the user who started it.
    let sec = ctx.security_context.clone();
    let worker = Arc::clone(engine);
    let key = id.clone();
    tokio::spawn(async move {
        let result = run(expr, body, params, sec).await;
        let limits = Limits::read(&worker);
        worker
            .async_searches
            .complete(&key, result, limits.store_limits(), now_ms(), error_json);
    });

    Ok(match wait_for_final(&mut done, wait).await {
        Some(finished) => render_view(&final_view(&finished)),
        None => render_view(&running),
    })
}

/// Answers `404` the way the plugin does when a search is unknown or belongs to somebody else.
fn answer_missing(err: QuorixError) -> QuorixResult<Resp> {
    match err {
        QuorixError::ResourceNotFound { resource_id, .. } => Ok(json_response(
            StatusCode::NOT_FOUND,
            serde_json::to_vec(&not_found_body(&resource_id)).unwrap_or_default(),
        )),
        other => Err(other),
    }
}

/// `GET /_plugins/_asynchronous_search/{id}`
pub(crate) async fn get(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx.matched.param("id").unwrap_or_default().to_owned();
    let params = &ctx.query.extra;
    let wait = optional_time(params, "wait_for_completion_timeout")?;
    let keep_alive = optional_time(params, "keep_alive")?;
    let limits = Limits::read(engine);
    if let Some(keep_alive) = keep_alive {
        limits.check_keep_alive(keep_alive)?;
    }
    let (view, done) = match engine.async_searches.lookup(
        &id,
        keep_alive,
        limits.store_limits(),
        now_ms(),
        |owner| {
            is_user_valid(&ctx.security_context, owner, |index| {
                engine.access_names(index)
            })
        },
    ) {
        Ok(found) => found,
        Err(err) => return answer_missing(err),
    };
    if let (Some(wait), Some(mut done)) = (wait, done)
        && let Some(finished) = wait_for_final(&mut done, wait).await
    {
        return Ok(render_view(&final_view(&finished)));
    }
    Ok(render_view(&view))
}

/// `DELETE /_plugins/_asynchronous_search/{id}`
pub(crate) fn delete(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx.matched.param("id").unwrap_or_default();
    let limits = Limits::read(engine);
    if let Err(err) = engine
        .async_searches
        .delete(id, limits.store_limits(), now_ms(), |owner| {
            is_user_valid(&ctx.security_context, owner, |index| {
                engine.access_names(index)
            })
        })
    {
        return answer_missing(err);
    }
    Ok(json_response(
        StatusCode::OK,
        serde_json::to_vec(&json!({ "acknowledged": true })).unwrap_or_default(),
    ))
}

/// `GET /_plugins/_asynchronous_search/stats`
pub(crate) fn stats(engine: &Arc<SingleNodeEngine>, cluster_name: &str) -> QuorixResult<Resp> {
    let c = engine.async_searches.counters();
    let node_id = crate::by_query::node_id();
    let body = json!({
        "_nodes": { "total": 1, "successful": 1, "failed": 0 },
        "cluster_name": cluster_name,
        "nodes": {
            node_id: {
                "asynchronous_search_stats": {
                    "submitted": c.submitted,
                    "initialized": c.initialized,
                    "running_current": c.running,
                    "persisted": c.persisted,
                    "search_failed": c.failed,
                    "search_completed": c.completed,
                    "rejected": c.rejected,
                    "persist_failed": c.persist_failed,
                    "cancelled": c.cancelled
                }
            }
        }
    });
    Ok(json_response(
        StatusCode::OK,
        serde_json::to_vec(&body).unwrap_or_default(),
    ))
}

/// Body of the `404` the plugin answers when a search is unknown or belongs to somebody else.
fn not_found_body(id: &str) -> Value {
    let reason = format!("Either the resource [{id}] does not exist or you do not have access");
    json!({
        "error": {
            "root_cause": [{ "type": "resource_not_found_exception", "reason": reason }],
            "type": "resource_not_found_exception",
            "reason": reason
        },
        "status": 404
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            max_keep_alive: TimeValue::from_millis(5 * 86_400_000),
            max_wait: TimeValue::from_millis(60_000),
            max_running_ms: 12 * 3_600_000,
            persist_failures: false,
            concurrent: 2,
        }
    }

    fn new_search(owner: Owner, keep_on_completion: bool) -> NewSearch {
        NewSearch {
            owner,
            keep_alive: TimeValue::from_millis(86_400_000),
            keep_on_completion,
        }
    }

    #[test]
    fn time_values_parse_and_print_like_opensearch() {
        let parse = |raw: &str| parse_time_value(raw, "keep_alive").map(TimeValue::millis);
        assert_eq!(parse("1s").unwrap(), 1_000);
        assert_eq!(parse("5D").unwrap(), 5 * 86_400_000);
        assert_eq!(parse("2m").unwrap(), 120_000);
        assert_eq!(parse("0").unwrap(), 0);
        assert_eq!(parse("-1").unwrap(), -1);
        assert!(
            parse("1.5s")
                .unwrap_err()
                .to_string()
                .contains("failed to parse [1.5s], fractional time values are not supported")
        );
        assert!(
            parse("10")
                .unwrap_err()
                .to_string()
                .contains("failed to parse setting [keep_alive] with value [10] as a time value: unit is missing or unrecognized")
        );
        assert_eq!(TimeValue::from_millis(5 * 86_400_000).display(), "5d");
        assert_eq!(TimeValue::from_millis(90 * 60_000).display(), "1.5h");
        assert_eq!(TimeValue::from_millis(500).display(), "500ms");
        assert_eq!(TimeValue::from_millis(-1).display(), "-1");
    }

    #[test]
    fn keep_on_completion_reads_blank_as_the_default() {
        assert!(!parse_bool("keep_on_completion", None).unwrap());
        assert!(!parse_bool("keep_on_completion", Some("")).unwrap());
        assert!(!parse_bool("keep_on_completion", Some("  ")).unwrap());
        assert!(parse_bool("keep_on_completion", Some("true")).unwrap());
        assert!(parse_bool("keep_on_completion", Some("yes")).is_err());
    }

    #[test]
    fn stored_error_has_no_root_cause() {
        let err = QuorixError::IndexNotFound {
            index: "nope".to_owned(),
            index_uuid: None,
        };
        let error: Value = serde_json::from_slice(&error_json(&err)).unwrap();
        assert_eq!(error["type"], json!("index_not_found_exception"));
        assert!(error.get("root_cause").is_none());
    }

    #[test]
    fn too_large_keep_alive_names_the_setting() {
        let err = limits()
            .check_keep_alive(TimeValue::from_millis(6 * 86_400_000))
            .unwrap_err()
            .to_string();
        assert!(err.contains(
            "Keep alive for asynchronous search (518400000) is too large. It must be less than (5d).This limit can be set by changing the [plugins.asynchronous_search.max_keep_alive] cluster level setting."
        ));
    }

    #[test]
    fn only_a_user_with_the_roles_of_the_starter_may_read() {
        let user = |name: &str, roles: &[&str]| {
            SecurityContext::new(
                quorix_common::Principal::new(name)
                    .with_backend_roles(roles.iter().map(|r| (*r).to_owned()).collect()),
                quorix_common::Tenant::Global,
                1,
            )
        };
        let admin = user("admin", &["a", "b"]);
        let starter_ctx = user("starter", &["a"]);
        let starter = Some(OwnerInfo {
            username: "starter".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["a".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let admin_owner = Some(OwnerInfo {
            username: "admin".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["a".to_owned(), "b".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let resolve = |idx: &str| vec![idx.to_owned()];
        assert!(is_user_valid(&admin, &starter, resolve));
        assert!(!is_user_valid(&starter_ctx, &admin_owner, resolve));
        assert!(is_user_valid(
            &SecurityContext::unrestricted(),
            &admin_owner,
            resolve
        ));
        let mut tightened = user("starter", &["a"]);
        tightened.fls = quorix_common::FlsPolicy::Exclude(vec!["secret".to_owned()]);
        assert!(!is_user_valid(&tightened, &starter, resolve));
    }

    #[test]
    fn lifecycle_counts_and_hides_results_of_others() {
        let store = AsyncSearchStore::default();
        let limits = limits();
        let owner = Some(OwnerInfo {
            username: "alice".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["team".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let alice = SecurityContext::new(
            quorix_common::Principal::new("alice").with_backend_roles(vec!["team".to_owned()]),
            quorix_common::Tenant::Global,
            1,
        );
        let stranger = SecurityContext::new(
            quorix_common::Principal::new("bob").with_backend_roles(vec!["other".to_owned()]),
            quorix_common::Tenant::Global,
            1,
        );
        let resolve = |idx: &str| vec![idx.to_owned()];
        let (view, done) = store
            .register(
                "test-node",
                new_search(owner, true),
                limits.store_limits(),
                1_000,
            )
            .unwrap();
        let id = view.id.clone().unwrap();
        let (_, _second) = store
            .register(
                "test-node",
                new_search(None, false),
                limits.store_limits(),
                1_000,
            )
            .unwrap();
        let rejected = store
            .register(
                "test-node",
                new_search(None, false),
                limits.store_limits(),
                1_000,
            )
            .unwrap_err();
        assert!(matches!(rejected, QuorixError::RejectedExecution { .. }));
        assert_eq!(store.counters().running, 2);

        store.complete(
            &id,
            Ok(b"{\"took\":1}".to_vec()),
            limits.store_limits(),
            2_000,
            error_json,
        );
        let finished = done.borrow().clone().unwrap();
        assert_eq!(finished.state, State::Persisting);

        let (stored, _) = store
            .lookup(&id, None, limits.store_limits(), 3_000, |owner| {
                is_user_valid(&alice, owner, resolve)
            })
            .unwrap();
        assert_eq!(stored.state, State::StoreResident);
        assert!(matches!(
            store.lookup(&id, None, limits.store_limits(), 3_000, |owner| {
                is_user_valid(&stranger, owner, resolve)
            }),
            Err(QuorixError::ResourceNotFound { .. })
        ));
        assert!(
            store
                .delete(&id, limits.store_limits(), 3_000, |owner| {
                    is_user_valid(&stranger, owner, resolve)
                })
                .is_err()
        );
        store
            .delete(&id, limits.store_limits(), 3_000, |owner| {
                is_user_valid(&alice, owner, resolve)
            })
            .unwrap();
        assert!(
            store
                .lookup(&id, None, limits.store_limits(), 3_000, |owner| {
                    is_user_valid(&alice, owner, resolve)
                })
                .is_err()
        );

        let c = store.counters();
        assert_eq!(
            (c.submitted, c.completed, c.persisted, c.rejected),
            (3, 1, 1, 1)
        );
    }

    #[test]
    fn expired_results_are_released() {
        let store = AsyncSearchStore::default();
        let limits = limits();
        let anon = SecurityContext::unrestricted();
        let resolve = |idx: &str| vec![idx.to_owned()];
        let (view, _done) = store
            .register(
                "test-node",
                new_search(None, true),
                limits.store_limits(),
                0,
            )
            .unwrap();
        let id = view.id.unwrap();
        store.complete(
            &id,
            Ok(vec![b'x'; 10]),
            limits.store_limits(),
            10,
            error_json,
        );
        assert_eq!(store.stored_bytes(), 10);
        assert!(
            store
                .lookup(&id, None, limits.store_limits(), 86_400_001, |owner| {
                    is_user_valid(&anon, owner, resolve)
                })
                .is_err()
        );
        assert_eq!(store.stored_bytes(), 0);
    }
}
