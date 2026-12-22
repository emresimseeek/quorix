//! On-behalf-of tokens as Bearer credentials of the HTTP security gate.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use hyper::HeaderMap;
use hyper::header::{AUTHORIZATION, HeaderValue};
use quorix_http::HttpSecurityState;
use quorix_security::SecurityConfigStore;
use quorix_security::on_behalf_of::{OnBehalfOfKeys, TokenRequest, issue};
use serde_json::json;

const IP: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

fn clock() -> u64 {
    1_100
}

fn gate(section: serde_json::Value) -> (HttpSecurityState, OnBehalfOfKeys) {
    let store = Arc::new(SecurityConfigStore::new());
    store.set_cluster_name("cluster-a");
    store
        .replace_singleton(
            "securityconfig",
            json!({"dynamic": {"on_behalf_of": section}}),
            "test",
        )
        .unwrap();
    let keys = OnBehalfOfKeys::from_section(&json!({
        "signing_key": quorix_security::base64_encode(&[7u8; 64]),
    }))
    .unwrap();
    let mut state = HttpSecurityState::enforced(store);
    state.set_clock_secs(clock);
    (state, keys)
}

fn headers(token: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
    );
    headers
}

fn token(keys: &OnBehalfOfKeys, now_secs: u64, duration_secs: u64) -> String {
    let roles = vec!["readall".to_owned()];
    issue(
        keys,
        &TokenRequest {
            issuer: "cluster-a",
            subject: "alice",
            audience: "self-issued",
            roles: &roles,
            duration_secs,
            now_secs,
        },
        [1; 12],
    )
    .unwrap()
}

fn enabled() -> serde_json::Value {
    json!({"enabled": true, "signing_key": quorix_security::base64_encode(&[7u8; 64])})
}

#[tokio::test]
async fn a_valid_token_authenticates_with_the_roles_it_carries() {
    let (state, keys) = gate(enabled());
    let context = state
        .authenticate_and_authorize(&headers(&token(&keys, 1_000, 300)), "security.who_am_i", IP)
        .await
        .expect("token accepted");
    assert_eq!(context.principal.username, "alice");
    assert!(context.principal.roles.contains(&"readall".to_owned()));
    assert_eq!(
        context
            .principal
            .attributes
            .get("authenticated_by")
            .map(String::as_str),
        Some("onbehalfof_jwt")
    );
}

#[tokio::test]
async fn expired_unknown_or_disabled_tokens_are_refused() {
    let (state, keys) = gate(enabled());
    for bad in [token(&keys, 500, 300), "not-a-token".to_owned()] {
        let refused = state
            .authenticate_and_authorize(&headers(&bad), "security.who_am_i", IP)
            .await
            .expect_err("token refused");
        assert_eq!(refused.status(), 401);
    }
    let mut off = enabled();
    off["enabled"] = json!(false);
    let (state, keys) = gate(off);
    let refused = state
        .authenticate_and_authorize(&headers(&token(&keys, 1_000, 300)), "security.who_am_i", IP)
        .await
        .expect_err("disabled");
    assert_eq!(refused.status(), 401);
    let (state, keys) = gate(serde_json::Value::Null);
    assert!(
        state
            .authenticate_and_authorize(
                &headers(&token(&keys, 1_000, 300)),
                "security.who_am_i",
                IP
            )
            .await
            .is_err()
    );
}
