//! The user a background job acts for. Here the permissions of that identity are resolved from
//! the current configuration and live credentials before the job touches an index or the cluster.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{QuorixError, SecurityContext};
use quorix_plugins::{JobUser, acting_user};
use quorix_security::{ActionGroupRegistry, UserAccess, UserIdentity, on_behalf_of};
use serde_json::Value;

use crate::engine::SingleNodeEngine;
use crate::security_gate::{
    API_KEY_ID_ATTR, AUTHENTICATED_BY_API_KEY, AUTHENTICATED_BY_BEARER, TOKEN_EXP_ATTR,
    TOKEN_HASH_ATTR, TOKEN_INTERNAL_ATTR,
};

fn denied_context(creator: &SecurityContext) -> SecurityContext {
    let identity = UserIdentity::new(creator.principal.username.clone());
    let access = Arc::new(UserAccess::new(
        identity.clone(),
        &[],
        &ActionGroupRegistry::empty(),
    ));
    let principal = identity.to_principal(Vec::new());
    SecurityContext::new(principal, creator.tenant.clone(), creator.security_epoch)
        .with_access(access)
}

fn json_string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn system_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn intersect_roles(allowed: &[String], current: &[String]) -> Vec<String> {
    allowed
        .iter()
        .filter(|role| current.contains(role))
        .cloned()
        .collect()
}

fn scoped_context(
    engine: &SingleNodeEngine,
    creator: &SecurityContext,
    roles: &[String],
) -> SecurityContext {
    let store = engine.security_config_store();
    let mut identity = UserIdentity::new(creator.principal.username.clone())
        .with_backend_roles(creator.principal.backend_roles.clone());
    identity
        .attributes
        .clone_from(&creator.principal.attributes);
    let access = store.access_for_roles(identity.clone(), roles);
    let principal = identity.to_principal(access.roles().to_vec());
    SecurityContext::new(
        principal,
        creator.tenant.clone(),
        store.current_security_epoch(),
    )
    .with_access(access)
}

fn security_enforced(engine: &SingleNodeEngine) -> bool {
    engine
        .http_security_state()
        .is_some_and(|state| state.mode() == crate::security_gate::HttpSecurityMode::Enforced)
        || !engine.security_config_store().has_no_internal_users()
}

/// Permissions used when a stored job has no creator recorded.
pub(crate) fn missing_creator_security(engine: &SingleNodeEngine) -> SecurityContext {
    let empty = SecurityContext::unrestricted();
    if security_enforced(engine) {
        denied_context(&empty)
    } else {
        empty
    }
}

/// Resolves the current permissions for a job identity across internal users (including reserved
/// entries), API keys, static bearer tokens, and on-behalf-of tokens.
pub(crate) fn resolve_security(
    engine: &SingleNodeEngine,
    creator: &SecurityContext,
) -> SecurityContext {
    let store = engine.security_config_store();
    let auth_by = creator
        .principal
        .attributes
        .get(on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE)
        .map(String::as_str);

    match auth_by {
        Some(on_behalf_of::AUTHENTICATED_BY_TOKEN) => {
            if creator.principal.username.is_empty()
                || !on_behalf_of::verification_enabled(&store.on_behalf_of_section())
            {
                return denied_context(creator);
            }
            let Some(exp) = creator
                .principal
                .attributes
                .get(TOKEN_EXP_ATTR)
                .and_then(|raw| raw.parse::<u64>().ok())
            else {
                return denied_context(creator);
            };
            let now = engine
                .http_security_state()
                .map_or_else(system_secs, |state| state.now_secs());
            if now >= exp {
                return denied_context(creator);
            }
            let is_internal = creator
                .principal
                .attributes
                .get(TOKEN_INTERNAL_ATTR)
                .map(String::as_str)
                != Some("false");
            let roles = match crate::security_token_handler::internal_user_roles(
                store,
                &creator.principal.username,
            ) {
                Some(current) => intersect_roles(&creator.principal.roles, &current),
                None if is_internal => return denied_context(creator),
                None => creator.principal.roles.clone(),
            };
            scoped_context(engine, creator, &roles)
        }
        Some(AUTHENTICATED_BY_API_KEY) => {
            let (Some(key_id), Some(http_sec)) = (
                creator.principal.attributes.get(API_KEY_ID_ATTR),
                engine.http_security_state(),
            ) else {
                return denied_context(creator);
            };
            let Some((key_user, key_roles)) = http_sec.api_key_identity(key_id) else {
                return denied_context(creator);
            };
            if key_user.is_empty() || key_user != creator.principal.username {
                return denied_context(creator);
            }
            let roles = intersect_roles(&creator.principal.roles, &key_roles);
            scoped_context(engine, creator, &roles)
        }
        Some(AUTHENTICATED_BY_BEARER) => {
            let (Some(hash), Some(http_sec)) = (
                creator.principal.attributes.get(TOKEN_HASH_ATTR),
                engine.http_security_state(),
            ) else {
                return denied_context(creator);
            };
            let Some((token_user, token_roles)) = http_sec.bearer_token_identity(hash) else {
                return denied_context(creator);
            };
            if token_user.is_empty() || token_user != creator.principal.username {
                return denied_context(creator);
            }
            let roles = intersect_roles(&creator.principal.roles, &token_roles);
            scoped_context(engine, creator, &roles)
        }
        Some(_) => denied_context(creator),
        None => {
            if creator.principal.username.is_empty() {
                return if !security_enforced(engine) && creator.security_epoch == 0 {
                    creator.clone()
                } else {
                    denied_context(creator)
                };
            }
            let raw_users = store.get_raw("internalusers");
            if let Some(user) = raw_users
                .get(&creator.principal.username)
                .filter(|value| value.is_object())
            {
                let mut assigned = json_string_list(user.get("roles"));
                assigned.extend(json_string_list(user.get("opendistro_security_roles")));
                let backend_roles = json_string_list(user.get("backend_roles"));
                let mut identity = UserIdentity::new(creator.principal.username.clone())
                    .with_backend_roles(backend_roles);
                if let Some(attrs) = user.get("attributes").and_then(Value::as_object) {
                    for (key, value) in attrs {
                        let rendered = value
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| value.to_string());
                        identity = identity.with_attribute(key.clone(), rendered);
                    }
                }
                let access = store.access_for(identity.clone(), &assigned);
                let principal = identity.to_principal(access.roles().to_vec());
                return SecurityContext::new(
                    principal,
                    creator.tenant.clone(),
                    store.current_security_epoch(),
                )
                .with_access(access);
            }
            if security_enforced(engine) || creator.security_epoch > 0 {
                return denied_context(creator);
            }
            let mut identity = UserIdentity::new(creator.principal.username.clone())
                .with_backend_roles(creator.principal.backend_roles.clone());
            identity
                .attributes
                .clone_from(&creator.principal.attributes);
            let access = store.access_for(identity.clone(), &creator.principal.roles);
            let principal = identity.to_principal(access.roles().to_vec());
            SecurityContext::new(
                principal,
                creator.tenant.clone(),
                store.current_security_epoch(),
            )
            .with_access(access)
        }
    }
}

/// The user with the permissions that the current configuration grants now.
pub(crate) fn security_of(engine: &SingleNodeEngine, user: &JobUser) -> SecurityContext {
    resolve_security(engine, &user.to_security())
}

fn denied(err: QuorixError) -> String {
    match err {
        QuorixError::Forbidden { reason } => reason,
        other => other.to_string(),
    }
}

/// Whether `user` may run `action` on `index`.
pub(crate) fn may_index(
    engine: &SingleNodeEngine,
    user: &JobUser,
    action: &str,
    index: &str,
) -> bool {
    let names = engine.access_names(index);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    security_of(engine, user).allows_index(action, &names)
}

/// Fails with the reason of a refusal unless the user of the job on this thread may run `action`
/// on `index`. A job without a user is not limited.
pub(crate) fn check_index(
    engine: &SingleNodeEngine,
    action: &str,
    index: &str,
) -> Result<(), String> {
    let Some(user) = acting_user() else {
        return Ok(());
    };
    let names = engine.access_names(index);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    security_of(engine, &user)
        .check_index(action, &names)
        .map_err(denied)
}

/// Fails with the reason of a refusal unless the user of the job on this thread may run the
/// cluster `action`.
pub(crate) fn check_cluster(engine: &SingleNodeEngine, action: &str) -> Result<(), String> {
    let Some(user) = acting_user() else {
        return Ok(());
    };
    security_of(engine, &user)
        .check_cluster(action)
        .map_err(denied)
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::atomic::{AtomicU64, Ordering};

    use hyper::HeaderMap;
    use hyper::header::{AUTHORIZATION, HeaderValue};
    use quorix_security::on_behalf_of::{OnBehalfOfKeys, TokenRequest, issue};
    use quorix_security::{base64_encode, sha256_hex};
    use serde_json::json;

    use super::*;
    use crate::security_gate::HttpSecurityState;

    const IP: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
    static CLOCK: AtomicU64 = AtomicU64::new(1_100);

    fn test_clock() -> u64 {
        CLOCK.load(Ordering::Relaxed)
    }

    fn auth_headers(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(AUTHORIZATION, HeaderValue::from_str(value).expect("header"));
        headers
    }

    fn setup_engine() -> (
        Arc<SingleNodeEngine>,
        Arc<HttpSecurityState>,
        OnBehalfOfKeys,
    ) {
        let engine = SingleNodeEngine::new().expect("engine");
        let store = Arc::clone(engine.security_config_store());
        store.set_cluster_name("cluster-jobs");
        store
            .upsert_resource(
                "roles",
                "logs_reader",
                json!({
                    "cluster_permissions": ["cluster:monitor/state"],
                    "index_permissions": [{
                        "index_patterns": ["logs-*"],
                        "allowed_actions": ["indices:data/read/search"],
                    }],
                }),
                "system",
            )
            .expect("reader role");
        store
            .upsert_resource(
                "roles",
                "extra_writer",
                json!({
                    "index_permissions": [{
                        "index_patterns": ["*"],
                        "allowed_actions": ["indices:data/write/index"],
                    }],
                }),
                "system",
            )
            .expect("writer role");
        store
            .upsert_resource(
                "rolesmapping",
                "extra_writer",
                json!({"users": ["api_user", "bearer_user", "alice", "svc_reserved"]}),
                "system",
            )
            .expect("mapping");
        let obo_section = json!({
            "enabled": true,
            "signing_key": base64_encode(&[9u8; 64]),
        });
        store
            .replace_singleton(
                "securityconfig",
                json!({"dynamic": {"on_behalf_of": obo_section}}),
                "system",
            )
            .expect("obo config");
        let keys = OnBehalfOfKeys::from_section(&obo_section).expect("keys");

        CLOCK.store(1_100, Ordering::Relaxed);
        let mut gate = HttpSecurityState::enforced(Arc::clone(&store));
        gate.set_clock_secs(test_clock);
        gate.add_api_key("k1", "secret-1", "api_user", vec!["logs_reader".to_owned()]);
        gate.add_bearer_token("tok-1", "bearer_user", vec!["logs_reader".to_owned()]);
        let gate = Arc::new(gate);
        engine.set_http_security_state(Arc::clone(&gate));
        (engine, gate, keys)
    }

    #[tokio::test]
    async fn api_key_and_bearer_jobs_follow_live_credentials() {
        let (engine, gate, _) = setup_engine();

        let key_header = format!("ApiKey {}", base64_encode(b"k1:secret-1"));
        let key_ctx = gate
            .authenticate_and_authorize(&auth_headers(&key_header), "search", IP)
            .await
            .expect("api key auth");
        let resolved_key = resolve_security(&engine, &key_ctx);
        assert_eq!(resolved_key.principal.roles, vec!["logs_reader"]);
        assert!(resolved_key.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(!resolved_key.allows_index("indices:data/write/index", &["logs-1"]));
        assert!(gate.remove_api_key("k1"));
        assert!(
            !resolve_security(&engine, &key_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );

        // Re-registering the same key ID for another user does not match the stored creator.
        let mut rotated = (*gate).clone();
        rotated.add_api_key(
            "k1",
            "secret-2",
            "other_user",
            vec!["logs_reader".to_owned()],
        );
        assert!(
            !resolve_security(&engine, &key_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );

        let bearer_ctx = gate
            .authenticate_and_authorize(&auth_headers("Bearer tok-1"), "search", IP)
            .await
            .expect("bearer auth");
        let resolved_bearer = resolve_security(&engine, &bearer_ctx);
        assert_eq!(resolved_bearer.principal.roles, vec!["logs_reader"]);
        assert!(resolved_bearer.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(!resolved_bearer.allows_index("indices:data/write/index", &["logs-1"]));
        assert!(
            resolved_bearer
                .principal
                .attributes
                .get(TOKEN_HASH_ATTR)
                .is_some_and(|h| h == &sha256_hex(b"tok-1"))
        );

        let fallback_key_ctx = gate
            .authenticate_and_authorize(&auth_headers("ApiKey tok-1"), "search", IP)
            .await
            .expect("bearer fallback");
        assert!(
            resolve_security(&engine, &fallback_key_ctx)
                .allows_index("indices:data/read/search", &["logs-1"])
        );

        assert!(gate.remove_bearer_token("tok-1"));
        assert!(
            !resolve_security(&engine, &bearer_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );
        assert!(
            !resolve_security(&engine, &fallback_key_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );
    }

    #[tokio::test]
    async fn token_jobs_respect_expiry_configuration_and_user_state() {
        let (engine, gate, keys) = setup_engine();
        let store = engine.security_config_store();
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({
                    "password": "Pass-word-123!",
                    "opendistro_security_roles": ["logs_reader", "extra_writer"],
                }),
                "system",
            )
            .expect("alice");

        let make_token = |subject: &str, roles: &[&str], internal_user: bool| {
            let roles: Vec<String> = roles.iter().map(|r| (*r).to_owned()).collect();
            issue(
                &keys,
                &TokenRequest {
                    issuer: "cluster-jobs",
                    subject,
                    audience: "self-issued",
                    roles: &roles,
                    internal_user,
                    duration_secs: 300,
                    now_secs: 1_000,
                },
                [2; 12],
            )
            .expect("issue")
        };

        // Internal user token stays capped to token roles and current user roles.
        let internal_tok = make_token("alice", &["logs_reader"], true);
        let internal_ctx = gate
            .authenticate_and_authorize(
                &auth_headers(&format!("Bearer {internal_tok}")),
                "search",
                IP,
            )
            .await
            .expect("internal token auth");
        let resolved = resolve_security(&engine, &internal_ctx);
        assert_eq!(resolved.principal.roles, vec!["logs_reader"]);
        assert!(resolved.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(!resolved.allows_index("indices:data/write/index", &["logs-1"]));

        // External token stays capped to its own roles.
        let ext_tok = make_token("ext_svc", &["logs_reader"], false);
        let ext_ctx = gate
            .authenticate_and_authorize(&auth_headers(&format!("Bearer {ext_tok}")), "search", IP)
            .await
            .expect("external token auth");
        let resolved_ext = resolve_security(&engine, &ext_ctx);
        assert_eq!(resolved_ext.principal.roles, vec!["logs_reader"]);
        assert!(resolved_ext.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(!resolved_ext.allows_index("indices:data/write/index", &["logs-1"]));

        // Losing a role drops it for the internal user token.
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({
                    "password": "Pass-word-123!",
                    "opendistro_security_roles": ["extra_writer"],
                }),
                "system",
            )
            .expect("alice updated");
        assert!(
            !resolve_security(&engine, &internal_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );

        // Deleting the internal user denies the token.
        store
            .delete_resource("internalusers", "alice", "system")
            .expect("delete alice");
        assert!(
            !resolve_security(&engine, &internal_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );

        // Advancing clock past exp denies tokens.
        CLOCK.store(1_301, Ordering::Relaxed);
        assert!(
            !resolve_security(&engine, &ext_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );

        // Disabling token verification denies tokens even before expiry.
        CLOCK.store(1_100, Ordering::Relaxed);
        store
            .replace_singleton(
                "securityconfig",
                json!({"dynamic": {"on_behalf_of": {"enabled": false}}}),
                "system",
            )
            .expect("disable obo");
        assert!(
            !resolve_security(&engine, &ext_ctx)
                .allows_index("indices:data/read/search", &["logs-1"],)
        );
    }

    #[test]
    fn reserved_user_and_stored_job_user_follow_current_store() {
        let (engine, _, _) = setup_engine();
        let store = engine.security_config_store();
        store
            .upsert_resource(
                "internalusers",
                "svc_reserved",
                json!({
                    "password": "Pass-word-123!",
                    "reserved": true,
                    "opendistro_security_roles": ["logs_reader"],
                }),
                "system",
            )
            .expect("reserved user");

        let stored = JobUser {
            name: "svc_reserved".to_owned(),
            backend_roles: Vec::new(),
            roles: vec!["logs_reader".to_owned()],
            attributes: Default::default(),
        };
        let resolved = security_of(&engine, &stored);
        assert!(resolved.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(resolved.allows_index("indices:data/write/index", &["logs-1"]));

        // Revoking the role from the stored reserved user drops it on resolution.
        store
            .upsert_resource(
                "internalusers",
                "svc_reserved",
                json!({
                    "password": "Pass-word-123!",
                    "reserved": true,
                    "opendistro_security_roles": [],
                }),
                "system",
            )
            .expect("reserved updated");
        assert!(
            !security_of(&engine, &stored).allows_index("indices:data/read/search", &["logs-1"],)
        );

        // Deleting the reserved user drops all permissions on resolution.
        store
            .delete_resource("internalusers", "svc_reserved", "system")
            .expect("reserved deleted");
        assert!(security_of(&engine, &stored).principal.roles.is_empty());

        // Policy without stored user continues running.
        assert!(check_index(&engine, "indices:data/read/search", "logs-1").is_ok());
        assert!(check_cluster(&engine, "cluster:monitor/state").is_ok());

        // Unknown stored user while internal users exist has no permissions.
        let missing = JobUser {
            name: "gone_user".to_owned(),
            backend_roles: Vec::new(),
            roles: vec!["logs_reader".to_owned()],
            attributes: Default::default(),
        };
        assert!(
            !security_of(&engine, &missing).allows_index("indices:data/read/search", &["logs-1"],)
        );
    }
}
