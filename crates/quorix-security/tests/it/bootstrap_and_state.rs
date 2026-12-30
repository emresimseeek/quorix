//! Initial admin bootstrap and durable security state hooks of `SecurityConfigStore`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use quorix_common::QuorixError;
use quorix_security::{INITIAL_ADMIN_USER, SecurityConfigStore, validate_initial_admin_password};
use serde_json::{Value, json};

type Seen = (u64, Option<String>);

const STRONG: &str = "Str0ng!Passw0rd";

#[test]
fn bootstrap_creates_admin_with_all_access_mapping() {
    let store = SecurityConfigStore::new();
    assert!(store.has_no_internal_users());
    assert!(store.bootstrap_initial_admin(STRONG).unwrap());

    let raw = store.get_raw("internalusers");
    let user = raw.get(INITIAL_ADMIN_USER).expect("admin user");
    assert_eq!(user["backend_roles"], json!(["admin"]));
    let hash = user["hash"].as_str().expect("hash stored");
    assert_ne!(hash, STRONG);
    assert!(user.get("password").is_none());

    let mapping = store.get_resource("rolesmapping", "all_access").unwrap();
    assert!(
        mapping["backend_roles"]
            .as_array()
            .unwrap()
            .contains(&json!("admin"))
    );
    assert!(
        mapping["users"]
            .as_array()
            .unwrap()
            .contains(&json!("admin"))
    );
    assert!(store.contains_resource("roles", "all_access"));
    assert!(store.current_security_epoch() > 0);
}

#[test]
fn bootstrap_never_overwrites_existing_users() {
    let store = SecurityConfigStore::new();
    store
        .upsert_resource(
            "internalusers",
            "alice",
            json!({"password": "An0ther!Pass99"}),
            "t",
        )
        .unwrap();
    let before = store.get_raw("internalusers");
    assert!(!store.bootstrap_initial_admin(STRONG).unwrap());
    assert_eq!(store.get_raw("internalusers"), before);
    assert!(!store.contains_resource("rolesmapping", "all_access"));

    // Running it twice on a fresh store keeps the first admin untouched.
    let store = SecurityConfigStore::new();
    assert!(store.bootstrap_initial_admin(STRONG).unwrap());
    let first = store.get_raw("internalusers");
    assert!(!store.bootstrap_initial_admin("Different!Pass123").unwrap());
    assert_eq!(store.get_raw("internalusers"), first);
}

#[test]
fn weak_passwords_are_rejected_without_leaking_them() {
    for weak in [
        "short",
        "password",
        "alllowercaseletters",
        "12345678",
        "Abcdefg1",
    ] {
        let err = validate_initial_admin_password(weak);
        if weak == "Abcdefg1" {
            assert!(err.is_ok(), "three classes are enough");
            continue;
        }
        let msg = err.expect_err(weak).to_string();
        assert!(msg.contains("too weak"), "{msg}");
        assert!(
            !msg.contains(weak) || weak.len() < 9,
            "password leaked: {msg}"
        );
    }
    let store = SecurityConfigStore::new();
    let err = store.bootstrap_initial_admin("weak").unwrap_err();
    assert!(matches!(
        err.to_quorix_error(),
        QuorixError::IllegalArgument { .. }
    ));
    assert!(store.has_no_internal_users());
}

#[test]
fn persister_sees_changed_kind_and_epoch_and_failure_keeps_memory() {
    let store = SecurityConfigStore::new();
    let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (seen_c, fail_c) = (Arc::clone(&seen), Arc::clone(&fail));
    store.set_state_persister(Some(Arc::new(move |epoch, change| {
        if fail_c.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(QuorixError::Io {
                reason: "disk full".to_owned(),
                caused_by: None,
            });
        }
        seen_c
            .lock()
            .unwrap()
            .push((epoch, change.map(|(kind, _)| kind.to_owned())));
        Ok(())
    })));

    store
        .upsert_resource("roles", "r1", json!({"cluster_permissions": ["*"]}), "t")
        .unwrap();
    assert_eq!(
        seen.lock().unwrap().as_slice(),
        &[(1, Some("roles".to_owned()))]
    );

    fail.store(true, std::sync::atomic::Ordering::SeqCst);
    let epoch = store.current_security_epoch();
    let err = store
        .upsert_resource("roles", "r2", json!({}), "t")
        .unwrap_err();
    assert_eq!(err.to_quorix_error().status_code(), 503);
    assert!(err.to_string().contains("disk full"));
    assert!(!store.contains_resource("roles", "r2"));
    assert_eq!(
        store.current_security_epoch(),
        epoch,
        "epoch must not move on failure"
    );
}

#[test]
fn restore_state_reloads_resources_and_keeps_epoch_monotonic() {
    let store = SecurityConfigStore::new();
    let mut resources: BTreeMap<String, Value> = BTreeMap::new();
    resources.insert(
        "roles".to_owned(),
        json!({"r1": {"cluster_permissions": ["*"]}}),
    );
    store.restore_state(resources, 41).unwrap();
    assert!(store.contains_resource("roles", "r1"));
    assert_eq!(store.current_security_epoch(), 41);

    // A stale (lower) epoch from an older document never moves it backwards.
    store.restore_state(BTreeMap::new(), 5).unwrap();
    assert_eq!(store.current_security_epoch(), 41);
    // The next mutation continues above the restored epoch.
    let out = store
        .upsert_resource("roles", "r2", json!({}), "t")
        .unwrap();
    assert_eq!(out.security_epoch, 42);

    let mut bad = BTreeMap::new();
    bad.insert("roles".to_owned(), json!("not an object"));
    assert!(store.restore_state(bad, 50).is_err());
}

#[test]
fn restore_state_clears_kinds_absent_from_restored_state() {
    let store = SecurityConfigStore::new();
    store
        .upsert_resource(
            "roles",
            "old_role",
            json!({"cluster_permissions": ["*"]}),
            "t",
        )
        .unwrap();
    store
        .upsert_resource("tenants", "old_tenant", json!({"description": "old"}), "t")
        .unwrap();
    assert!(store.contains_resource("roles", "old_role"));
    assert!(store.contains_resource("tenants", "old_tenant"));

    let mut restored = BTreeMap::new();
    restored.insert(
        "roles".to_owned(),
        json!({"new_role": {"cluster_permissions": ["cluster:monitor/*"]}}),
    );
    store.restore_state(restored, 10).unwrap();

    assert!(store.contains_resource("roles", "new_role"));
    assert!(!store.contains_resource("roles", "old_role"));
    assert!(!store.contains_resource("tenants", "old_tenant"));
    assert_eq!(
        store.get_raw("tenants"),
        SecurityConfigStore::new().get_raw("tenants")
    );
}

#[test]
fn apply_committed_batch_resets_removed_kind_to_default() {
    let store = SecurityConfigStore::new();
    store
        .upsert_resource("roles", "r1", json!({"cluster_permissions": ["*"]}), "t")
        .unwrap();
    assert!(store.contains_resource("roles", "r1"));
    let before_epoch = store.current_security_epoch();

    store
        .apply_committed_batch(quorix_security::CommittedSecurityState {
            entries: Vec::new(),
            removed: vec!["roles".to_owned()],
            state_version: 5,
            state_epoch: before_epoch + 1,
        })
        .unwrap();

    assert!(!store.contains_resource("roles", "r1"));
    assert_eq!(
        store.get_raw("roles"),
        SecurityConfigStore::new().get_raw("roles")
    );
    assert_eq!(store.current_security_epoch(), before_epoch + 1);
}
