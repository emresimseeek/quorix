//! Token endpoints of the security API: on-behalf-of tokens and service account credentials.

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_common::{Principal, QuorixResult};
use quorix_security::on_behalf_of::{
    AUTHENTICATED_BY_ATTRIBUTE, AUTHENTICATED_BY_TOKEN, DEFAULT_DURATION_SECS, DEFAULT_SERVICE,
    MAX_DURATION_SECS, OnBehalfOfKeys, TokenRequest, issue, issuing_enabled, random_nonce,
};
use quorix_security::{SecurityConfigStore, UserIdentity};
use serde_json::{Map, Value, json};

use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

const UNEXPECTED_ERROR: &str =
    "An unexpected error occurred. Please check the input and try again.";
const DISABLED_MESSAGE: &str = "The OnBehalfOf token generating API has been disabled, see {link to doc} for more information on this feature.";
const NO_TOKEN_FROM_TOKEN: &str = "Token-authenticated users cannot create new tokens";
const SERVICE_ACCOUNT_MESSAGE: &str =
    "An auth token could not be generated for the specified account.";

fn text(status: StatusCode, body: &str) -> Resp {
    let mut response = Response::new(FullBytesBody::new(Bytes::from(body.to_owned())));
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=UTF-8"),
    );
    response
}

fn json_error(status: StatusCode, message: &str) -> Resp {
    json_response(status, Bytes::from(json!({"error": message}).to_string()))
}

fn status_message(status: StatusCode, label: &str, message: &str) -> Resp {
    json_response(
        status,
        Bytes::from(json!({"status": label, "message": message}).to_string()),
    )
}

/// Whether the request was authenticated with an on-behalf-of token.
pub(crate) fn is_token_authenticated(principal: &Principal) -> bool {
    principal
        .attributes
        .get(AUTHENTICATED_BY_ATTRIBUTE)
        .is_some_and(|value| value == AUTHENTICATED_BY_TOKEN)
}

/// `POST .../obo/token` and `POST .../generateonbehalfoftoken`.
pub(crate) fn generate_on_behalf_of_token(
    store: &SecurityConfigStore,
    ctx: &HttpRequestContext,
    name: &str,
) -> Resp {
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let Some(nonce) = random_nonce() else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, UNEXPECTED_ERROR);
    };
    let mut caller = ctx.security_context.principal.clone();
    if caller.username.is_empty() {
        caller.username = name.to_owned();
    }
    on_behalf_of_response(store, &caller, &ctx.effective_body, now_secs, nonce)
}

/// Answers a token request; `now_secs` and `nonce` come from the caller.
pub(crate) fn on_behalf_of_response(
    store: &SecurityConfigStore,
    caller: &Principal,
    body: &[u8],
    now_secs: u64,
    nonce: [u8; 12],
) -> Resp {
    if is_token_authenticated(caller) {
        return text(StatusCode::FORBIDDEN, NO_TOKEN_FROM_TOKEN);
    }
    let section = store.on_behalf_of_section();
    if !issuing_enabled(&section) {
        return text(StatusCode::BAD_REQUEST, DISABLED_MESSAGE);
    }
    let unexpected = || json_error(StatusCode::INTERNAL_SERVER_ERROR, UNEXPECTED_ERROR);
    let Ok(Value::Object(request)) = serde_json::from_slice::<Value>(body) else {
        return unexpected();
    };
    if let Some(key) = request.keys().find(|key| {
        !["durationSeconds", "description", "service"]
            .iter()
            .any(|name| name.eq_ignore_ascii_case(key))
    }) {
        return json_error(
            StatusCode::BAD_REQUEST,
            &format!("Unrecognized parameter: {key}"),
        );
    }
    let Some(duration) = requested_duration(request.get("durationSeconds")) else {
        return json_error(StatusCode::BAD_REQUEST, "durationSeconds must be a number.");
    };
    let duration = duration.min(i64::try_from(MAX_DURATION_SECS).unwrap_or(i64::MAX));
    if !matches!(
        request.get("description"),
        None | Some(Value::Null | Value::String(_))
    ) {
        return unexpected();
    }
    let audience = match request.get("service") {
        None => Some(DEFAULT_SERVICE),
        Some(Value::Null) => None,
        Some(Value::String(service)) => Some(service.as_str()),
        Some(_) => return unexpected(),
    };
    let Some(audience) = audience.filter(|audience| !audience.is_empty()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Claims must be supplied with an audience value",
        );
    };
    if caller.username.is_empty() {
        return unexpected();
    }
    let Ok(duration_secs) = u64::try_from(duration)
        .map_err(drop)
        .and_then(|d| if d == 0 { Err(()) } else { Ok(d) })
    else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "The expiration time should be a positive integer",
        );
    };
    let Ok(keys) = OnBehalfOfKeys::from_section(&section) else {
        return unexpected();
    };
    let roles = mapped_roles(store, caller);
    let token = issue(
        &keys,
        &TokenRequest {
            issuer: &store.cluster_name(),
            subject: &caller.username,
            audience,
            roles: &roles,
            internal_user: store
                .get_raw("internalusers")
                .get(&caller.username)
                .is_some(),
            duration_secs,
            now_secs,
        },
        nonce,
    );
    let Some(token) = token else {
        return unexpected();
    };
    json_response(
        StatusCode::OK,
        Bytes::from(
            json!({
                "user": caller.username,
                "authenticationToken": token,
                "durationSeconds": duration_secs,
            })
            .to_string(),
        ),
    )
}

/// `durationSeconds` as the plugin reads it: absent means the default, a number must be an
/// `int`, a string must hold a `long`.
fn requested_duration(value: Option<&Value>) -> Option<i64> {
    match value {
        None => Some(DEFAULT_DURATION_SECS.try_into().ok()?),
        Some(Value::Number(number)) => number.as_i64().filter(|n| i32::try_from(*n).is_ok()),
        Some(Value::String(text)) => text.parse::<i64>().ok(),
        Some(_) => None,
    }
}

/// Roles an internal user has now (assigned and mapped), or `None` when there is no such user.
pub(crate) fn internal_user_roles(store: &SecurityConfigStore, name: &str) -> Option<Vec<String>> {
    let users = store.get_raw("internalusers");
    let user = users.get(name)?;
    let mut assigned = string_list(user.get("roles"));
    assigned.extend(string_list(user.get("opendistro_security_roles")));
    let identity = UserIdentity::new(name.to_owned())
        .with_backend_roles(string_list(user.get("backend_roles")));
    Some(store.access_for(identity, &assigned).roles().to_vec())
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Roles of the caller without those a client address would add.
fn mapped_roles(store: &SecurityConfigStore, caller: &Principal) -> Vec<String> {
    internal_user_roles(store, &caller.username).unwrap_or_else(|| {
        let identity = UserIdentity::new(caller.username.clone())
            .with_backend_roles(caller.backend_roles.clone());
        store.access_for(identity, &caller.roles).roles().to_vec()
    })
}

/// `POST .../internalusers/{username}/authtoken`: sets a new password on a service account and
/// returns it as a Basic credential.
pub(crate) fn service_account_token(
    store: &SecurityConfigStore,
    username: &str,
    principal: &str,
) -> QuorixResult<Resp> {
    let Some(Value::Object(user)) = store.get_raw("internalusers").get(username).cloned() else {
        return Ok(status_message(
            StatusCode::NOT_FOUND,
            "NOT_FOUND",
            &format!("user '{username}' not found."),
        ));
    };
    let attribute_is_true = |name: &str| {
        user.get("attributes")
            .and_then(|attributes| attributes.get(name))
            .is_some_and(|value| match value {
                Value::Bool(flag) => *flag,
                Value::String(text) => text.eq_ignore_ascii_case("true"),
                _ => false,
            })
    };
    let refused = || {
        Ok(status_message(
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            SERVICE_ACCOUNT_MESSAGE,
        ))
    };
    if !attribute_is_true("service") || !attribute_is_true("enabled") {
        return refused();
    }
    let Some(password) = quorix_security::generate_password() else {
        return refused();
    };
    let mut updated: Map<String, Value> = user;
    updated.insert("password".to_owned(), Value::String(password.clone()));
    if store
        .upsert_resource("internalusers", username, Value::Object(updated), principal)
        .is_err()
    {
        return refused();
    }
    let credential = quorix_security::base64url_encode(format!("{username}:{password}").as_bytes());
    Ok(status_message(
        StatusCode::OK,
        "OK",
        &format!("'{username}' authtoken generated Basic {credential}"),
    ))
}

/// `POST .../authtoken`: the plugin accepts the request and issues nothing.
pub(crate) fn authtoken_endpoint() -> Resp {
    status_message(StatusCode::OK, "OK", "")
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_security::on_behalf_of::verify;
    use quorix_security::{SecurityConfigStore, base64_encode};

    const NOW: u64 = 10_000;
    const NONCE: [u8; 12] = [5; 12];

    fn store(section: Value) -> SecurityConfigStore {
        let store = SecurityConfigStore::new();
        store.set_cluster_name("cluster-a");
        store
            .replace_singleton(
                "securityconfig",
                json!({"dynamic": {"on_behalf_of": section}}),
                "test",
            )
            .unwrap();
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "Str0ng!Passw0rd", "opendistro_security_roles": ["readall"]}),
                "test",
            )
            .unwrap();
        store
    }

    fn enabled() -> Value {
        json!({"enabled": true, "signing_key": base64_encode(&[7u8; 64])})
    }

    fn call(store: &SecurityConfigStore, caller: &Principal, body: &str) -> (StatusCode, String) {
        let reply = on_behalf_of_response(store, caller, body.as_bytes(), NOW, NONCE);
        let status = reply.status();
        (
            status,
            String::from_utf8_lossy(reply.body().as_bytes()).into_owned(),
        )
    }

    #[test]
    fn disabled_by_default_and_issues_no_token() {
        let (status, body) = call(&store(Value::Null), &Principal::new("alice"), "{}");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("has been disabled"));
        let (status, _) = call(
            &store(json!({"enabled": false})),
            &Principal::new("alice"),
            "{}",
        );
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn issues_a_token_the_verifier_accepts() {
        let store = store(enabled());
        let (status, body) = call(
            &store,
            &Principal::new("alice"),
            r#"{"description":"t","service":"svc","durationSeconds":"900"}"#,
        );
        assert_eq!(status, StatusCode::OK, "{body}");
        let reply: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(reply["user"], "alice");
        // The limit is 600 seconds.
        assert_eq!(reply["durationSeconds"], 600);
        let keys = OnBehalfOfKeys::from_section(&store.on_behalf_of_section()).unwrap();
        let token = reply["authenticationToken"].as_str().unwrap();
        let verified = verify(&keys, token, "cluster-a", NOW + 599).unwrap();
        assert_eq!(verified.subject, "alice");
        assert_eq!(verified.roles, vec!["readall".to_owned()]);
        assert!(verify(&keys, token, "cluster-a", NOW + 600).is_none());
    }

    #[test]
    fn bad_requests_are_refused_without_a_token() {
        let store = store(enabled());
        let alice = Principal::new("alice");
        for (body, status, text) in [
            (r#"{"bogus":1}"#, 400, "Unrecognized parameter: bogus"),
            (
                r#"{"durationSeconds":"x"}"#,
                400,
                "durationSeconds must be a number.",
            ),
            (
                r#"{"durationSeconds":1.5}"#,
                400,
                "durationSeconds must be a number.",
            ),
            (
                r#"{"durationSeconds":0}"#,
                400,
                "The expiration time should be a positive integer",
            ),
            (
                r#"{"durationSeconds":-5}"#,
                400,
                "The expiration time should be a positive integer",
            ),
            (
                r#"{"service":""}"#,
                400,
                "Claims must be supplied with an audience value",
            ),
            (r#"{"service":3}"#, 500, "An unexpected error occurred"),
            ("", 500, "An unexpected error occurred"),
            ("[]", 500, "An unexpected error occurred"),
        ] {
            let (got, reply) = call(&store, &alice, body);
            assert_eq!(got.as_u16(), status, "{body}: {reply}");
            assert!(reply.contains(text), "{body}: {reply}");
            assert!(!reply.contains("authenticationToken"), "{body}");
        }
    }

    #[test]
    fn unusable_keys_issue_nothing() {
        let short = store(json!({"enabled": true, "signing_key": base64_encode(&[1u8; 16])}));
        let (status, body) = call(&short, &Principal::new("alice"), "{}");
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!body.contains("authenticationToken"));
    }

    #[test]
    fn a_token_user_cannot_create_tokens() {
        let store = store(enabled());
        let mut caller = Principal::new("alice");
        caller.attributes.insert(
            AUTHENTICATED_BY_ATTRIBUTE.to_owned(),
            AUTHENTICATED_BY_TOKEN.to_owned(),
        );
        assert!(is_token_authenticated(&caller));
        let (status, body) = call(&store, &caller, "{}");
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, NO_TOKEN_FROM_TOKEN);
    }

    #[test]
    fn service_account_token_needs_a_service_account() {
        let store = store(Value::Null);
        let refused = service_account_token(&store, "alice", "admin").unwrap();
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let missing = service_account_token(&store, "nobody", "admin").unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        store
            .upsert_resource(
                "internalusers",
                "svc",
                json!({"password": "Str0ng!Passw0rd", "attributes": {"service": "true", "enabled": "true"}}),
                "test",
            )
            .unwrap();
        let before = store.get_raw("internalusers")["svc"]["hash"].clone();
        let reply = service_account_token(&store, "svc", "admin").unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(reply.body().as_bytes()).unwrap();
        let message = body["message"].as_str().unwrap();
        let credential = message
            .strip_prefix("'svc' authtoken generated Basic ")
            .unwrap();
        let decoded = quorix_security::base64url_decode(credential).unwrap();
        let decoded = String::from_utf8(decoded).unwrap();
        let (user, password) = decoded.split_once(':').unwrap();
        assert_eq!(user, "svc");
        let after = store.get_raw("internalusers")["svc"]["hash"].clone();
        assert_ne!(before, after);
        assert!(quorix_security::verify_password(password, after.as_str().unwrap()).unwrap());
    }
}
