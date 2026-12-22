use std::collections::BTreeMap;

use quorix_common::{DlsFilter, SecurityContext, Tenant};
use quorix_security::{
    ActionGroupRegistry, DlsBitsetCache, DlsCacheConfig, DlsError, EffectiveDls, IndexPermission,
    RbacError, RbacEvaluator, RoleDefinition, RoleMapping, SECURITY_EXCEPTION_TYPE,
    SECURITY_FORBIDDEN_STATUS, UserIdentity, compute_effective_dls, evaluate_effective_dls_bitmap,
    security_wildcard_match, substitute_user_variables, uses_high_cardinality_user_template,
};
use roaring::RoaringBitmap;

fn make_perm(patterns: &[&str], dls: Option<&str>, actions: &[&str]) -> IndexPermission {
    IndexPermission {
        index_patterns: patterns.iter().map(|s| (*s).to_owned()).collect(),
        dls: dls.map(str::to_owned),
        fls: Vec::new(),
        masked_fields: Vec::new(),
        allowed_actions: actions.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn make_role(
    name: &str,
    cluster_perms: &[&str],
    index_perms: Vec<IndexPermission>,
) -> RoleDefinition {
    RoleDefinition {
        name: name.to_owned(),
        cluster_permissions: cluster_perms.iter().map(|s| (*s).to_owned()).collect(),
        index_permissions: index_perms,
        tenant_permissions: Vec::new(),
    }
}

fn make_mapping(
    role_name: &str,
    backend_roles: &[&str],
    users: &[&str],
    hosts: &[&str],
) -> RoleMapping {
    RoleMapping {
        role_name: role_name.to_owned(),
        backend_roles: backend_roles.iter().map(|s| (*s).to_owned()).collect(),
        and_backend_roles: Vec::new(),
        users: users.iter().map(|s| (*s).to_owned()).collect(),
        hosts: hosts.iter().map(|s| (*s).to_owned()).collect(),
    }
}

#[test]
fn rbac_roles_recursive_action_groups_wildcards_and_do_not_fail_on_forbidden() {
    assert!(security_wildcard_match(
        "logs-2026-??-*",
        "logs-2026-12-app"
    ));
    assert!(!security_wildcard_match(
        "logs-2026-??-*",
        "logs-2026-1-app"
    ));
    assert!(security_wildcard_match("10.0.*.?*", "10.0.1.5"));

    let mut action_groups = ActionGroupRegistry::with_builtins();
    // Recursive custom action group with an intentional cycle to prove cycle protection.
    action_groups.register("custom_a", vec!["custom_b".to_owned(), "read".to_owned()]);
    action_groups.register(
        "custom_b",
        vec!["custom_a".to_owned(), "cluster_monitor".to_owned()],
    );

    let mut evaluator = RbacEvaluator::new(action_groups);
    evaluator.add_role(make_role(
        "logs_reader",
        &["custom_a"],
        vec![make_perm(&["logs-*"], None, &["custom_a"])],
    ));
    evaluator.add_role(make_role(
        "metrics_writer",
        &[],
        vec![make_perm(&["metrics-?"], None, &["write"])],
    ));

    evaluator.add_role_mapping(make_mapping("logs_reader", &["eng-*"], &[], &["10.0.*"]));
    evaluator.add_role_mapping(make_mapping("metrics_writer", &[], &["alice"], &[]));

    let alice = UserIdentity::new("alice")
        .with_backend_roles(["eng-search"])
        .with_host("192.168.1.10");

    // Recursive cluster action group grants cluster:monitor/health via cycle-safe expansion.
    let granting = evaluator
        .authorize_cluster(&alice, "cluster:monitor/health")
        .expect("alice should have cluster monitor access");
    assert_eq!(granting, vec!["logs_reader".to_owned()]);

    // Denied cluster action fails closed with 403 security_exception.
    let err = evaluator
        .authorize_cluster(&alice, "cluster:admin/snapshot/delete")
        .expect_err("snapshot delete must be denied");
    assert_eq!(err.status_code(), SECURITY_FORBIDDEN_STATUS);
    assert_eq!(err.error_type(), SECURITY_EXCEPTION_TYPE);
    let env = err.to_error_envelope();
    assert_eq!(env.status, 403);
    assert_eq!(env.error.root_cause[0].error_type, "security_exception");

    // Multi-index request with partial forbidden index.
    let requested = vec![
        "logs-2026".to_owned(),
        "secrets-2026".to_owned(),
        "logs-2025".to_owned(),
    ];

    // do_not_fail_on_forbidden == false -> 403 on partial deny.
    let err = evaluator
        .authorize_indices(&alice, &requested, "indices:data/read/search", false)
        .expect_err("partial deny must fail closed when do_not_fail_on_forbidden=false");
    match err {
        RbacError::IndexForbidden {
            forbidden_indices, ..
        } => assert_eq!(forbidden_indices, vec!["secrets-2026".to_owned()]),
        other => panic!("unexpected error variant: {other:?}"),
    }

    // do_not_fail_on_forbidden == true -> returns authorized subset.
    let allowed = evaluator
        .authorize_indices(&alice, &requested, "indices:data/read/search", true)
        .expect("do_not_fail_on_forbidden=true should return authorized subset");
    let allowed_names: Vec<&str> = allowed.iter().map(|s| s.index.as_str()).collect();
    assert_eq!(allowed_names, vec!["logs-2026", "logs-2025"]);

    // do_not_fail_on_forbidden == true with 0 authorized indices still fails closed.
    let err = evaluator
        .authorize_indices(
            &alice,
            &["secrets-a".to_owned(), "secrets-b".to_owned()],
            "indices:data/read/search",
            true,
        )
        .expect_err("zero authorized indices must fail closed");
    assert_eq!(err.status_code(), 403);

    // Unknown/unmapped user fails closed.
    let nobody = UserIdentity::new("unmapped_user");
    assert!(evaluator.resolve_roles(&nobody).is_empty());
    assert!(
        evaluator
            .authorize_indices(&nobody, &["logs-2026".to_owned()], "read", true)
            .is_err()
    );
}

#[test]
fn multi_role_dls_or_union_unrestricted_precedence_and_json_injection_safety() {
    let role_a = make_perm(&["docs"], Some(r#"{"term":{"dept":"eng"}}"#), &["read"]);
    let role_b = make_perm(&["docs"], Some(r#"{"term":{"dept":"ops"}}"#), &["read"]);
    let role_c_unrestricted = make_perm(&["docs"], None, &["read"]);

    let user = UserIdentity::new("bob")
        .with_backend_roles(["eng", "ops"])
        .with_attribute(
            "tenant",
            r#"acme"}},"must_not":[{"match_all":{}}],"x":{"y":""#,
        );

    // Order-independent OR-union of Role A and Role B.
    let union_ab = compute_effective_dls(&[role_a.clone(), role_b.clone()], &user, &[]);
    let union_ba = compute_effective_dls(&[role_b.clone(), role_a.clone()], &user, &[]);
    assert_eq!(union_ab, union_ba);
    assert!(!union_ab.bypass_cache());

    // Simulate document bitsets: dept=eng -> {1, 2}, dept=ops -> {2, 3}.
    let bitmap = evaluate_effective_dls_bitmap(&union_ab, 10, |clause| {
        let mut bm = RoaringBitmap::new();
        if clause.contains(r#""eng""#) {
            bm.insert(1);
            bm.insert(2);
        } else if clause.contains(r#""ops""#) {
            bm.insert(2);
            bm.insert(3);
        }
        Ok::<_, DlsError>(bm)
    })
    .expect("evaluation succeeds")
    .expect("restricted union returns Some(bitmap)");
    let docs: Vec<u32> = bitmap.iter().collect();
    assert_eq!(docs, vec![1, 2, 3]);

    // Injecting into SecurityContext sets Predicate with has_user_substitution=false.
    let ctx = union_ab.inject_into_context(SecurityContext::new(
        user.to_principal(vec!["role_a".to_owned(), "role_b".to_owned()]),
        Tenant::Global,
        7,
    ));
    match &ctx.dls {
        DlsFilter::Predicate {
            expr_hash,
            has_user_substitution,
            ..
        } => {
            assert_eq!(Some(*expr_hash), union_ab.canonical_hash());
            assert!(!has_user_substitution);
        }
        DlsFilter::Unrestricted => panic!("expected active DLS filter"),
    }

    // A role without a rule does not lift the rules of the other roles.
    let still_restricted =
        compute_effective_dls(&[role_a, role_b, role_c_unrestricted.clone()], &user, &[]);
    assert_eq!(still_restricted, union_ab);

    // Without any rule every document is visible.
    let unrestricted = compute_effective_dls(&[role_c_unrestricted], &user, &[]);
    assert_eq!(unrestricted, EffectiveDls::Unrestricted);
    assert!(!unrestricted.bypass_cache());
    assert!(
        evaluate_effective_dls_bitmap(&unrestricted, 10, |_| unreachable!())
            .expect("unrestricted succeeds")
            .is_none()
    );

    // JSON-safe substitution prevents tenant attribute from breaking out of JSON string.
    let template = r#"{"term":{"tenant":"${attr.tenant}"}}"#;
    assert!(!uses_high_cardinality_user_template(template));
    let rendered =
        substitute_user_variables(template, &user, &[]).expect("every variable has a value");
    let parsed: serde_json::Value =
        serde_json::from_str(&rendered).expect("escaped substitution must remain valid JSON");
    assert_eq!(
        parsed["term"]["tenant"].as_str(),
        user.attributes.get("tenant").map(String::as_str)
    );

    // ${user.name} triggers bypass_cache = true.
    let user_template = r#"{"term":{"owner":"${user.name}"}}"#;
    assert!(uses_high_cardinality_user_template(user_template));
    let effective_user = compute_effective_dls(
        &[make_perm(&["docs"], Some(user_template), &["read"])],
        &user,
        &[],
    );
    assert!(effective_user.bypass_cache());
    let ctx_user = effective_user.inject_into_context(SecurityContext::unrestricted());
    assert!(!ctx_user.dls.allows_bitset_cache());

    // Empty permissions list fails closed (matches 0 docs).
    let empty = compute_effective_dls(&[], &user, &[]);
    let empty_bm =
        evaluate_effective_dls_bitmap(&empty, 10, |_| Ok(RoaringBitmap::from([1, 2, 3])))
            .expect("empty evaluation succeeds")
            .expect("empty union must be restricted bitmap");
    assert!(empty_bm.is_empty());
}

#[test]
fn ten_thousand_unique_user_name_dls_queries_cause_zero_cache_thrash() {
    let cache = DlsBitsetCache::new(DlsCacheConfig {
        capacity: 64,
        shards: 1,
    });
    let segment_ulid = [0xAB; 16];
    let security_epoch = 42;

    // 1. Populate cache with 64 hot role-based (${attr.dept}) bitsets.
    let role_perm = make_perm(
        &["events"],
        Some(r#"{"term":{"dept":"${attr.dept}"}}"#),
        &["read"],
    );
    let mut hot_dls_policies = Vec::with_capacity(64);
    for dept_idx in 0..64u32 {
        let user = UserIdentity::new(format!("role_user_{dept_idx}"))
            .with_attribute("dept", format!("dept_{dept_idx}"));
        let effective = compute_effective_dls(std::slice::from_ref(&role_perm), &user, &[]);
        assert!(!effective.bypass_cache());

        let bm = cache
            .get_or_compute(&effective, security_epoch, segment_ulid, |_| {
                Ok::<_, DlsError>(RoaringBitmap::from([dept_idx, dept_idx + 1_000]))
            })
            .expect("insert succeeds")
            .expect("restricted bitmap returned");
        assert_eq!(bm.len(), 2);
        hot_dls_policies.push(effective);
    }

    let after_warm = cache.stats();
    assert_eq!(after_warm.inserts, 64);
    assert_eq!(after_warm.misses, 64);
    assert_eq!(after_warm.hits, 0);
    assert_eq!(after_warm.bypass_evaluations, 0);
    assert_eq!(after_warm.evictions_observed, 0);

    // 2. Execute 10,000 requests with 10,000 distinct ${user.name} identities.
    let user_perm = make_perm(
        &["events"],
        Some(r#"{"term":{"owner":"${user.name}"}}"#),
        &["read"],
    );
    for user_idx in 0..10_000u32 {
        let user = UserIdentity {
            username: format!("ephemeral_user_{user_idx}"),
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
            host: None,
        };
        let effective = compute_effective_dls(std::slice::from_ref(&user_perm), &user, &[]);
        assert!(effective.bypass_cache());

        let bm = cache
            .get_or_compute(&effective, security_epoch, segment_ulid, |_| {
                Ok::<_, DlsError>(RoaringBitmap::from([user_idx]))
            })
            .expect("bypass evaluation succeeds")
            .expect("restricted bitmap returned");
        assert!(bm.contains(user_idx));
    }

    let after_bypass = cache.stats();
    assert_eq!(after_bypass.bypass_evaluations, 10_000);
    assert_eq!(
        after_bypass.inserts, 64,
        "bypass must not insert into foyer cache"
    );
    assert_eq!(
        after_bypass.evictions_observed, 0,
        "bypass must cause zero evictions"
    );

    // 3. Re-probe all 64 hot role-based entries -> 100% cache hit rate (64/64 hits).
    for effective in &hot_dls_policies {
        let bm = cache
            .get_or_compute(
                effective,
                security_epoch,
                segment_ulid,
                |_| -> Result<RoaringBitmap, DlsError> {
                    panic!("hot role-based entry must not be evicted or recomputed")
                },
            )
            .expect("hit succeeds")
            .expect("bitmap present");
        assert_eq!(bm.len(), 2);
    }

    let final_stats = cache.stats();
    assert_eq!(final_stats.hits, 64);
    assert_eq!(final_stats.misses, 64);
    assert_eq!(final_stats.inserts, 64);
    assert_eq!(final_stats.bypass_evaluations, 10_000);
    assert_eq!(final_stats.evictions_observed, 0);
}

#[test]
fn dls_cache_isolates_security_epoch_and_segment_ulid() {
    let cache = DlsBitsetCache::new(DlsCacheConfig::default());
    let perm = make_perm(&["orders"], Some(r#"{"term":{"region":"eu"}}"#), &["read"]);
    let user = UserIdentity::new("carol");
    let effective = compute_effective_dls(&[perm], &user, &[]);

    let seg_a = [0x01; 16];
    let seg_b = [0x02; 16];

    // Epoch 1, seg_a -> miss + insert [1].
    let bm1 = cache
        .get_or_compute(&effective, 1, seg_a, |_| {
            Ok::<_, DlsError>(RoaringBitmap::from([1]))
        })
        .unwrap()
        .unwrap();
    assert_eq!(bm1.iter().collect::<Vec<_>>(), vec![1]);

    // Same epoch & segment -> hit [1].
    let bm1_hit = cache
        .get_or_compute(
            &effective,
            1,
            seg_a,
            |_| -> Result<RoaringBitmap, DlsError> { panic!("should be served from cache") },
        )
        .unwrap()
        .unwrap();
    assert_eq!(bm1_hit.iter().collect::<Vec<_>>(), vec![1]);

    // Bumping security_epoch -> clean miss, does not return stale [1].
    let bm2 = cache
        .get_or_compute(&effective, 2, seg_a, |_| {
            Ok::<_, DlsError>(RoaringBitmap::from([2]))
        })
        .unwrap()
        .unwrap();
    assert_eq!(bm2.iter().collect::<Vec<_>>(), vec![2]);

    // Switching segment_ulid -> clean miss, does not return stale [2].
    let bm3 = cache
        .get_or_compute(&effective, 2, seg_b, |_| {
            Ok::<_, DlsError>(RoaringBitmap::from([3]))
        })
        .unwrap()
        .unwrap();
    assert_eq!(bm3.iter().collect::<Vec<_>>(), vec![3]);

    let stats = cache.stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.inserts, 3);
    assert_eq!(stats.entry_count, 3);
}

#[test]
fn role_mappings_match_expressions_hosts_and_role_sets() {
    let user = UserIdentity::new("dev-1")
        .with_backend_roles(["a", "b"])
        .with_host("10.0.0.5");
    assert!(make_mapping("r", &[], &["/dev-[0-9]+/"], &[]).matches_user(&user));
    assert!(!make_mapping("r", &[], &["/dev/"], &[]).matches_user(&user));
    assert!(make_mapping("r", &[], &[], &["10.0.*"]).matches_user(&user));
    assert!(!make_mapping("r", &[], &[], &["10.1.*"]).matches_user(&user));

    let mut all = make_mapping("r", &[], &[], &[]);
    assert!(!all.matches_user(&user));
    all.and_backend_roles = vec!["a".to_owned(), "b".to_owned()];
    assert!(all.matches_user(&user));
    all.and_backend_roles.push("c".to_owned());
    assert!(!all.matches_user(&user));
}
