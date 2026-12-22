//! Integration tests for streaming zero-DOM FLS/masking `_source` projection and metadata API
//! isolation.

use std::collections::BTreeMap;
use std::time::Instant;

use blake2::{Blake2b, Digest as _, digest::consts::U32};
use quorix_common::{FlsPolicy, Principal, SecurityContext, Tenant};
use quorix_security::{
    CatIndexEntry, FieldMaskSpec, MaskHashAlgorithm, StreamingSourceProjector, TaskMetadataEntry,
    filter_aliases, filter_cat_indices, filter_field_caps, filter_mapping_fields,
    filter_stats_indices, filter_tasks_for_principal, filter_tasks_for_principal_with_indices,
    parse_masked_field_rule,
};
use ring::digest as ring_digest;
use serde_json::{Value, json};

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[test]
fn nested_objects_arrays_wildcards_fls_and_masking_parity() {
    let raw = br#"{
        "public": { "title": "status ok", "region": "eu-west", "secret": "TOP_SECRET_PUB" },
        "user": { "name": "alice", "ssn": "123-45-6789", "email": "alice@example.com", "pin": 9999 },
        "secret": { "api_key": "sk-live-secret-value" },
        "events": [
            { "ip": "10.0.0.1", "token": "tok-1", "kind": "login" },
            { "ip": "10.0.0.2", "token": "tok-2", "kind": "logout" }
        ],
        "meta": { "internal": { "secret": "DEEP_SECRET" } }
    }"#;

    let security = SecurityContext::new(Principal::new("alice"), Tenant::Custom("t1".into()), 1)
        .with_fls(FlsPolicy::Include(vec![
            "public.*".to_owned(),
            "user.*".to_owned(),
            "events[].ip".to_owned(),
            "events[].kind".to_owned(),
            "meta.*".to_owned(),
            "~*.secret".to_owned(),
            "~user.ssn".to_owned(),
        ]));

    let rules = vec![
        parse_masked_field_rule("user.email::/[^@]+@/::***@").expect("regex rule"),
        parse_masked_field_rule("events[].ip::blake2b").expect("blake2b rule"),
        parse_masked_field_rule("user.pin").expect("default hash rule on non-string"),
        parse_masked_field_rule("user.name::sha256").expect("sha256 rule"),
    ];

    let projector = StreamingSourceProjector::new(&security, rules);
    let mut out = Vec::new();
    projector.project(raw, &mut out).expect("projection ok");

    let out_str = std::str::from_utf8(&out).expect("valid utf-8");
    for forbidden in [
        "TOP_SECRET_PUB",
        "123-45-6789",
        "sk-live-secret-value",
        "tok-1",
        "tok-2",
        "DEEP_SECRET",
        "alice@example.com",
        "10.0.0.1",
        "10.0.0.2",
        "9999",
    ] {
        assert!(
            !out_str.contains(forbidden),
            "secret/masked value '{forbidden}' leaked in: {out_str}"
        );
    }

    let parsed: Value = serde_json::from_slice(&out).expect("valid JSON output");

    // public.* kept except *.secret
    assert_eq!(parsed["public"]["title"], "status ok");
    assert_eq!(parsed["public"]["region"], "eu-west");
    assert!(parsed["public"].get("secret").is_none());

    // secret.* stripped completely (no empty object left behind)
    assert!(parsed.get("secret").is_none());

    // meta.internal.secret stripped, so empty parent objects are pruned
    assert!(parsed.get("meta").is_none());

    // user.ssn stripped, user.pin non-string masked field omitted fail-closed
    assert!(parsed["user"].get("ssn").is_none());
    assert!(parsed["user"].get("pin").is_none());

    // Regex masking exact check
    assert_eq!(parsed["user"]["email"], "***@example.com");

    // SHA-256 masking exact check
    let expected_sha = hex_lower(ring_digest::digest(&ring_digest::SHA256, b"alice").as_ref());
    assert_eq!(parsed["user"]["name"], expected_sha);

    // BLAKE2b-256 masking inside array of nested objects
    let mut h1 = Blake2b::<U32>::new();
    h1.update(b"10.0.0.1");
    let expected_ip1 = hex_lower(h1.finalize().as_slice());

    let mut h2 = Blake2b::<U32>::new();
    h2.update(b"10.0.0.2");
    let expected_ip2 = hex_lower(h2.finalize().as_slice());

    assert_eq!(parsed["events"][0]["ip"], expected_ip1);
    assert_eq!(parsed["events"][0]["kind"], "login");
    assert!(parsed["events"][0].get("token").is_none());
    assert_eq!(parsed["events"][1]["ip"], expected_ip2);
    assert_eq!(parsed["events"][1]["kind"], "logout");
    assert!(parsed["events"][1].get("token").is_none());
}

#[test]
fn exclude_wildcard_and_salted_custom_hash_and_passthrough() {
    let raw = br#"{"keep":"hello","drop":{"a":1,"b":2},"token":"my-secret","nested":{"id":"42"}}"#;

    // Salted custom BLAKE2b + exclude pattern with leading '~'
    let security = SecurityContext::new(Principal::new("bob"), Tenant::Global, 2)
        .with_fls(FlsPolicy::Exclude(vec!["~drop.*".to_owned()]));
    let rules = vec![(
        "token".to_owned(),
        FieldMaskSpec::CustomAlgorithm {
            salt: Some("pepper:".to_owned()),
            algorithm: MaskHashAlgorithm::Blake2b256,
        },
    )];

    let projector = StreamingSourceProjector::new(&security, rules);
    let mut out = Vec::new();
    projector.project(raw, &mut out).expect("project ok");

    let parsed: Value = serde_json::from_slice(&out).expect("valid JSON");
    assert_eq!(parsed["keep"], "hello");
    assert!(parsed.get("drop").is_none());
    assert_eq!(parsed["nested"]["id"], "42");

    let mut hasher = Blake2b::<U32>::new();
    hasher.update(b"pepper:my-secret");
    assert_eq!(parsed["token"], hex_lower(hasher.finalize().as_slice()));

    // Unrestricted pass-through copies raw bytes verbatim
    let unrestricted = SecurityContext::unrestricted();
    let pass_projector = StreamingSourceProjector::new(&unrestricted, Vec::new());
    assert!(pass_projector.is_passthrough());
    pass_projector
        .project(raw, &mut out)
        .expect("passthrough ok");
    assert_eq!(out.as_slice(), raw);
}

#[test]
fn escaped_json_strings_and_parse_errors_handled_cleanly() {
    let raw = br#"{"msg":"hello \"world\"\nline2","email":"a.b@corp.io"}"#;
    let sec = SecurityContext::unrestricted();
    let rules = vec![parse_masked_field_rule("email::/[^@]+@/::redacted@").expect("rule")];
    let projector = StreamingSourceProjector::new(&sec, rules);
    let mut out = Vec::new();
    projector.project(raw, &mut out).expect("project ok");
    let parsed: Value = serde_json::from_slice(&out).expect("valid JSON");
    assert_eq!(parsed["msg"], "hello \"world\"\nline2");
    assert_eq!(parsed["email"], "redacted@corp.io");

    // Empty rules / malformed regex are rejected
    assert!(parse_masked_field_rule("").is_err());
    assert!(parse_masked_field_rule("email::/[unclosed/::x").is_err());
    assert!(parse_masked_field_rule("email::unknown_alg").is_err());
}

#[test]
fn cross_tenant_metadata_isolation_tasks_mappings_field_caps_cat_stats_aliases() {
    let tenant_a = SecurityContext::new(
        Principal::new("alice"),
        Tenant::Custom("tenant-a".into()),
        5,
    )
    .with_fls(FlsPolicy::Exclude(vec![
        "~secret".to_owned(),
        "~user.ssn".to_owned(),
    ]));
    let admin = SecurityContext::new(
        Principal::new("admin").with_roles(vec!["all_access".to_owned()]),
        Tenant::Global,
        5,
    );

    // 1. Tasks isolation (GET /_tasks?detailed)
    let tasks = vec![
        TaskMetadataEntry {
            task_id: "n1:100".to_owned(),
            node_id: "n1".to_owned(),
            action: "indices:data/read/search".to_owned(),
            principal: "alice".to_owned(),
            tenant: Tenant::Custom("tenant-a".into()),
            target_indices: vec!["tenant-a-logs".to_owned()],
            description: "search[tenant-a-logs] match status=200".to_owned(),
        },
        TaskMetadataEntry {
            task_id: "n1:200".to_owned(),
            node_id: "n1".to_owned(),
            action: "indices:data/read/search".to_owned(),
            principal: "bob".to_owned(),
            tenant: Tenant::Custom("tenant-b".into()),
            target_indices: vec!["tenant-b-payroll".to_owned()],
            description: "search[tenant-b-payroll] salary > 200000".to_owned(),
        },
    ];

    let visible_to_a = filter_tasks_for_principal(&tasks, &tenant_a, false);
    assert_eq!(visible_to_a.len(), 1);
    assert_eq!(visible_to_a[0].task_id, "n1:100");

    let visible_to_a_scoped = filter_tasks_for_principal_with_indices(
        &tasks,
        &tenant_a,
        false,
        &["tenant-a-*".to_owned()],
    );
    assert_eq!(visible_to_a_scoped.len(), 1);

    let visible_to_admin = filter_tasks_for_principal(&tasks, &admin, true);
    assert_eq!(visible_to_admin.len(), 2);

    // 2. Mapping FLS filter hides secret and user.ssn completely
    let mapping = json!({
        "tenant-a-logs": {
            "mappings": {
                "properties": {
                    "public_msg": { "type": "text" },
                    "secret": { "type": "keyword" },
                    "user": {
                        "properties": {
                            "name": { "type": "keyword" },
                            "ssn": { "type": "keyword" }
                        }
                    }
                }
            }
        }
    });

    let filtered_mapping = filter_mapping_fields(&mapping, &tenant_a);
    let props = &filtered_mapping["tenant-a-logs"]["mappings"]["properties"];
    assert!(props.get("public_msg").is_some());
    assert!(props.get("secret").is_none());
    assert!(props["user"]["properties"].get("name").is_some());
    assert!(props["user"]["properties"].get("ssn").is_none());

    // 3. Field caps FLS filter hides secret and user.ssn
    let field_caps = json!({
        "indices": ["tenant-a-logs"],
        "fields": {
            "public_msg": { "text": { "searchable": true } },
            "secret": { "keyword": { "searchable": true } },
            "user.name": { "keyword": { "searchable": true } },
            "user.ssn": { "keyword": { "searchable": true } }
        }
    });

    let filtered_caps = filter_field_caps(&field_caps, &tenant_a);
    let caps_fields = filtered_caps["fields"].as_object().expect("fields map");
    assert!(caps_fields.contains_key("public_msg"));
    assert!(caps_fields.contains_key("user.name"));
    assert!(!caps_fields.contains_key("secret"));
    assert!(!caps_fields.contains_key("user.ssn"));

    // 4. _cat/indices, _stats, _aliases expose only authorized indices
    let auth_a = vec!["tenant-a-*".to_owned()];
    let cat = vec![
        CatIndexEntry {
            index: "tenant-a-logs".to_owned(),
            tenant: Tenant::Custom("tenant-a".into()),
            principal: Some("alice".to_owned()),
            health: "green".to_owned(),
            docs_count: 100,
            store_size_bytes: 4096,
        },
        CatIndexEntry {
            index: "tenant-b-payroll".to_owned(),
            tenant: Tenant::Custom("tenant-b".into()),
            principal: Some("bob".to_owned()),
            health: "green".to_owned(),
            docs_count: 50,
            store_size_bytes: 2048,
        },
    ];
    let cat_a = filter_cat_indices(&cat, &tenant_a, false, &auth_a);
    assert_eq!(cat_a.len(), 1);
    assert_eq!(cat_a[0].index, "tenant-a-logs");
    assert_eq!(filter_cat_indices(&cat, &admin, true, &[]).len(), 2);

    let mut stats = BTreeMap::new();
    stats.insert(
        "tenant-a-logs".to_owned(),
        json!({"primaries": {"docs": {"count": 100}}}),
    );
    stats.insert(
        "tenant-b-payroll".to_owned(),
        json!({"primaries": {"docs": {"count": 50}}}),
    );
    let stats_a = filter_stats_indices(&stats, &tenant_a, false, &auth_a);
    assert_eq!(stats_a.len(), 1);
    assert!(stats_a.contains_key("tenant-a-logs"));

    let mut aliases = BTreeMap::new();
    aliases.insert(
        "tenant-a-logs".to_owned(),
        json!({"aliases": {"logs-current": {}}}),
    );
    aliases.insert(
        "tenant-b-payroll".to_owned(),
        json!({"aliases": {"payroll-current": {}}}),
    );
    let aliases_a = filter_aliases(&aliases, &tenant_a, false, &auth_a);
    assert_eq!(aliases_a.len(), 1);
    assert!(aliases_a.contains_key("tenant-a-logs"));
}

#[test]
fn throughput_sanity_debug_correctness() {
    let doc = br#"{"timestamp":"2026-12-20T08:00:00Z","service":"edge-gw","status":200,"user":{"name":"alice","ssn":"123-45-6789","email":"alice@example.com"},"bytes":4096}"#;
    let sec = SecurityContext::new(Principal::new("reader"), Tenant::Global, 1)
        .with_fls(FlsPolicy::Exclude(vec!["~user.ssn".to_owned()]));
    let rules = vec![parse_masked_field_rule("user.email::/[^@]+@/::***@").expect("rule")];

    let projector = StreamingSourceProjector::new(&sec, rules);
    let mut out = Vec::with_capacity(doc.len());
    for _ in 0..100 {
        projector.project(doc, &mut out).expect("project ok");
    }
    let out_str = std::str::from_utf8(&out).expect("utf-8");
    assert!(!out_str.contains("123-45-6789"));
    assert!(out_str.contains("***@example.com"));
}

#[test]
#[ignore = "run in --release mode for >= 1 GB/s throughput check"]
fn throughput_release_benchmark_sanity() {
    let doc = br#"{"timestamp":"2026-12-20T08:00:00Z","service":"edge-gw","region":"eu-central-1","status":200,"latency_ms":12.4,"path":"/api/v1/orders/12345","user":{"id":"u-9988","name":"alice","email":"alice@example.com","ssn":"123-45-6789"},"bytes":4096,"ok":true}"#;
    let iterations = 500_000usize;
    let total_bytes = (doc.len() * iterations) as f64;

    // 1. Pass-through throughput (must exceed 1 GB/s)
    let unrestricted = SecurityContext::unrestricted();
    let pass = StreamingSourceProjector::new(&unrestricted, Vec::new());
    let mut out = Vec::with_capacity(doc.len() * 2);
    let start = Instant::now();
    for _ in 0..iterations {
        pass.project(doc, &mut out).expect("passthrough");
        std::hint::black_box(out.len());
    }
    let pass_gb_s = (total_bytes / 1_000_000_000.0) / start.elapsed().as_secs_f64();
    eprintln!("passthrough throughput: {pass_gb_s:.2} GB/s");
    assert!(
        pass_gb_s >= 1.0,
        "expected >= 1.0 GB/s passthrough throughput, got {pass_gb_s:.2} GB/s"
    );

    // 2. Projected FLS + regex masking throughput
    let sec = SecurityContext::new(Principal::new("reader"), Tenant::Global, 1)
        .with_fls(FlsPolicy::Exclude(vec!["~user.ssn".to_owned()]));
    let rules = vec![parse_masked_field_rule("user.email::/[^@]+@/::***@").expect("rule")];
    let proj = StreamingSourceProjector::new(&sec, rules);
    let start = Instant::now();
    for _ in 0..iterations {
        proj.project(doc, &mut out).expect("project");
        std::hint::black_box(out.len());
    }
    let proj_gb_s = (total_bytes / 1_000_000_000.0) / start.elapsed().as_secs_f64();
    eprintln!("projected FLS+masking throughput: {proj_gb_s:.2} GB/s");
    assert!(proj_gb_s > 0.0);
}
