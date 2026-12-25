//! Static roles, action groups and tenants, and on-behalf-of tokens.

use std::collections::BTreeMap;

use quorix_common::AccessPolicy;
use quorix_security::on_behalf_of::{
    KeyError, OnBehalfOfKeys, TokenRequest, VerifiedToken, issue, issuing_enabled,
    verification_enabled, verify,
};
use quorix_security::{SecurityConfigError, SecurityConfigStore, UserIdentity, base64_encode};
use serde_json::{Value, json};

fn immutable_reason(result: Result<impl Sized, SecurityConfigError>) -> String {
    match result {
        Err(SecurityConfigError::Immutable { reason }) => reason,
        Err(other) => panic!("expected an immutable resource, got {other}"),
        Ok(_) => panic!("the change must be refused"),
    }
}

#[test]
fn static_entries_are_served_and_never_change() {
    let store = SecurityConfigStore::new();
    let role = store.get_resource("roles", "readall").expect("static role");
    assert_eq!(role["static"], true);
    assert_eq!(role["reserved"], true);
    assert!(store.get_resource("actiongroups", "crud").is_some());
    assert_eq!(
        store.get_resource("tenants", "global_tenant").unwrap()["static"],
        true
    );
    assert!(store.get_collection("roles").get("kibana_server").is_some());

    let who = "tester";
    assert_eq!(
        immutable_reason(store.upsert_resource("roles", "readall", json!({}), who)),
        "Resource 'readall' is static."
    );
    assert_eq!(
        immutable_reason(store.delete_resource("actiongroups", "crud", who)),
        "Resource 'crud' is static."
    );
    let patch = json!([{"op": "replace", "path": "/readall/description", "value": "x"}]);
    assert_eq!(
        immutable_reason(store.patch_collection("roles", &patch, who)),
        "Resource 'readall' is static."
    );
    let patch = json!([{"op": "remove", "path": "/readall"}]);
    immutable_reason(store.patch_collection("roles", &patch, who));
    let patch = json!([{"op": "add", "path": "/description", "value": "x"}]);
    immutable_reason(store.patch_resource("tenants", "global_tenant", &patch, who));

    // Nothing static is persisted.
    assert!(store.snapshot()["roles"].get("readall").is_none());
    // Other names stay writable.
    store
        .upsert_resource("roles", "mine", json!({"cluster_permissions": []}), who)
        .unwrap();
    let patch = json!([{"op": "add", "path": "/other", "value": {"cluster_permissions": []}}]);
    store.patch_collection("roles", &patch, who).unwrap();
    let stored = store.snapshot()["roles"].clone();
    assert!(stored.get("other").is_some() && stored.get("mine").is_some());
    assert!(stored.get("readall").is_none());
}

#[test]
fn reserved_stored_entries_cannot_change() {
    let store = SecurityConfigStore::new();
    let stored = BTreeMap::from([
        ("roles".to_owned(), json!({"kept": {"reserved": true}})),
        (
            "rolesmapping".to_owned(),
            json!({"kept": {"reserved": true, "users": ["a"]}}),
        ),
    ]);
    store.restore_state(stored, 1).unwrap();
    assert_eq!(
        immutable_reason(store.delete_resource("roles", "kept", "t")),
        "Resource 'kept' is reserved."
    );
    immutable_reason(store.upsert_resource("rolesmapping", "kept", json!({"users": []}), "t"));
    let patch = json!([{"op": "remove", "path": "/kept"}]);
    immutable_reason(store.patch_collection("rolesmapping", &patch, "t"));
}

#[test]
fn static_roles_apply_to_an_existing_data_directory() {
    let store = SecurityConfigStore::new();
    // A directory written before the static roles were served holds an empty role of that name.
    let stored = BTreeMap::from([(
        "roles".to_owned(),
        json!({"readall": {"cluster_permissions": [], "index_permissions": []}}),
    )]);
    store.restore_state(stored, 1).unwrap();
    let access = store.access_for(UserIdentity::new("bob"), &["readall".to_owned()]);
    assert!(access.allows_index("indices:data/read/search", &["logs"]));
    assert!(!access.allows_index("indices:data/write/index", &["logs"]));
    assert_eq!(
        store.get_resource("roles", "readall").unwrap()["static"],
        true
    );
}

fn section(encrypted: bool) -> Value {
    let mut section = json!({
        "enabled": true,
        "signing_key": base64_encode(&[7u8; 64]),
    });
    if encrypted {
        section["encryption_key"] = json!(base64_encode(&[9u8; 32]));
    }
    section
}

fn request<'a>(roles: &'a [String], now_secs: u64, duration_secs: u64) -> TokenRequest<'a> {
    TokenRequest {
        issuer: "cluster-a",
        subject: "alice",
        audience: "self-issued",
        roles,
        internal_user: false,
        duration_secs,
        now_secs,
    }
}

fn token(encrypted: bool) -> (OnBehalfOfKeys, String) {
    let keys = OnBehalfOfKeys::from_section(&section(encrypted)).unwrap();
    let roles = vec!["readall".to_owned(), "logstash".to_owned()];
    let token = issue(&keys, &request(&roles, 1_000, 300), [3u8; 12]).unwrap();
    (keys, token)
}

#[test]
fn tokens_round_trip_with_and_without_encrypted_roles() {
    for encrypted in [false, true] {
        let (keys, token) = token(encrypted);
        let payload = token.split('.').nth(1).unwrap();
        let claims: Value =
            serde_json::from_slice(&quorix_security::base64url_decode(payload).unwrap()).unwrap();
        assert_eq!(claims.get("roles").is_some(), !encrypted);
        assert_eq!(claims.get("encrypted_roles").is_some(), encrypted);
        assert_eq!(claims["exp"], 1_300);
        let verified = verify(&keys, &token, "cluster-a", 1_100).unwrap();
        assert_eq!(
            verified,
            VerifiedToken {
                subject: "alice".to_owned(),
                roles: vec!["readall".to_owned(), "logstash".to_owned()],
                internal_user: false,
                exp: 1_300,
            }
        );
    }
}

#[test]
fn tokens_outside_their_window_or_with_other_claims_are_refused() {
    let (keys, token) = token(true);
    assert!(verify(&keys, &token, "cluster-a", 1_300).is_none());
    assert!(verify(&keys, &token, "cluster-a", 999).is_none());
    assert!(verify(&keys, &token, "cluster-b", 1_100).is_none());

    let split = token.rfind('.').unwrap() + 1;
    let flipped = if token[split..].starts_with('A') {
        "B"
    } else {
        "A"
    };
    let forged = format!("{}{flipped}{}", &token[..split], &token[split + 1..]);
    assert!(verify(&keys, &forged, "cluster-a", 1_100).is_none());

    // The same claims signed with another key.
    let other = OnBehalfOfKeys::from_section(&json!({
        "signing_key": base64_encode(&[8u8; 64]),
        "encryption_key": base64_encode(&[9u8; 32]),
    }))
    .unwrap();
    assert!(verify(&other, &token, "cluster-a", 1_100).is_none());

    // A token without a signature part, or with the none algorithm.
    let parts: Vec<&str> = token.split('.').collect();
    let none_header = quorix_security::base64url_encode(br#"{"alg":"none"}"#);
    assert!(
        verify(
            &keys,
            &format!("{none_header}.{}.", parts[1]),
            "cluster-a",
            1_100
        )
        .is_none()
    );
    assert!(
        verify(
            &keys,
            &format!("{}.{}", parts[0], parts[1]),
            "cluster-a",
            1_100
        )
        .is_none()
    );
}

#[test]
fn keys_must_be_usable() {
    let too_short = json!({"signing_key": base64_encode(&[1u8; 32])});
    assert_eq!(
        OnBehalfOfKeys::from_section(&too_short).err(),
        Some(KeyError::InvalidSigningKey)
    );
    assert_eq!(
        OnBehalfOfKeys::from_section(&json!({})).err(),
        Some(KeyError::MissingSigningKey)
    );
    let bad_encryption = json!({
        "signing_key": base64_encode(&[1u8; 64]),
        "encryption_key": "not base64!",
    });
    assert_eq!(
        OnBehalfOfKeys::from_section(&bad_encryption).err(),
        Some(KeyError::InvalidEncryptionKey)
    );
    // Issuing needs `enabled: true`; checking needs a key and no `enabled: false`.
    assert!(!issuing_enabled(&json!({"signing_key": "x"})));
    assert!(verification_enabled(&json!({"signing_key": "x"})));
    assert!(!verification_enabled(
        &json!({"signing_key": "x", "enabled": false})
    ));
    assert!(!verification_enabled(&json!({"enabled": true})));
}

#[test]
fn oversized_tokens_are_not_parsed() {
    let (keys, token) = token(false);
    let padded = format!(
        "{token}{}",
        "A".repeat(quorix_security::on_behalf_of::MAX_TOKEN_BYTES)
    );
    assert!(verify(&keys, &padded, "cluster-a", 1_100).is_none());
}

#[test]
fn the_internal_user_mark_is_signed_and_returned() {
    let keys = OnBehalfOfKeys::from_section(&section(false)).unwrap();
    let roles = vec!["readall".to_owned()];
    let mut asked = request(&roles, 1_000, 300);
    asked.internal_user = true;
    let token = issue(&keys, &asked, [3u8; 12]).unwrap();
    assert!(
        verify(&keys, &token, "cluster-a", 1_100)
            .unwrap()
            .internal_user
    );
    // Dropping the mark invalidates the signature.
    let parts: Vec<&str> = token.split('.').collect();
    let payload = String::from_utf8(quorix_security::base64url_decode(parts[1]).unwrap()).unwrap();
    let stripped = payload.replace(r#","internal_user":true"#, "");
    assert_ne!(payload, stripped);
    let forged = format!(
        "{}.{}.{}",
        parts[0],
        quorix_security::base64url_encode(stripped.as_bytes()),
        parts[2]
    );
    assert!(verify(&keys, &forged, "cluster-a", 1_100).is_none());
}
