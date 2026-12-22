//! End-to-end integration tests for Geospatial IP2Geo (8 ops), Observability saved objects
//! (7 ops), and Security Analytics Sigma detectors (3 ops).

#![deny(unsafe_code)]
#![cfg(all(
    feature = "plugin-geo",
    feature = "plugin-obs",
    feature = "plugin-secana"
))]

use std::collections::BTreeMap;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use quorix_common::{Principal, SecurityContext, Tenant};
use quorix_plugins::geospatial::{GeoJson, parse_json as parse_geo_json};
use quorix_plugins::observability::parse_json as parse_obs_json;
use quorix_plugins::security_analytics::{SecAnaJson, parse_json as parse_secana_json};
use quorix_plugins::{
    GEOSPATIAL_API_OPERATIONS, GeoIpRecord, Ip2GeoTable, OBSERVABILITY_API_OPERATIONS,
    OFFICIAL_PLUGIN_COUNT, PluginRegistry, PluginRequest, SECURITY_ANALYTICS_API_OPERATIONS,
    SecurityAnalyticsEngine, SecurityAnalyticsPluginRouter, SigmaRule,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn req(method: &str, path: &str, body: &str) -> PluginRequest {
    PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: BTreeMap::new(),
        headers: BTreeMap::new(),
        body: body.as_bytes().to_vec(),
        path_params: BTreeMap::new(),
    }
}

fn req_with_query(method: &str, path: &str, query: &[(&str, &str)], body: &str) -> PluginRequest {
    let mut r = req(method, path, body);
    for (k, v) in query {
        r.query.insert((*k).to_owned(), (*v).to_owned());
    }
    r
}

fn restricted_user() -> SecurityContext {
    SecurityContext {
        principal: Principal {
            username: "limited".to_owned(),
            roles: vec!["no_plugin_role".to_owned()],
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
        },
        tenant: Tenant::Global,
        ..SecurityContext::unrestricted()
    }
}

#[test]
fn all_18_routes_registered_and_no_scaffolds_remain() {
    assert_eq!(GEOSPATIAL_API_OPERATIONS.len(), 8);
    assert_eq!(OBSERVABILITY_API_OPERATIONS.len(), 7);
    assert_eq!(SECURITY_ANALYTICS_API_OPERATIONS.len(), 3);
    assert_eq!(
        GEOSPATIAL_API_OPERATIONS.len()
            + OBSERVABILITY_API_OPERATIONS.len()
            + SECURITY_ANALYTICS_API_OPERATIONS.len(),
        18
    );

    let registry = PluginRegistry::with_compiled_plugins();
    if cfg!(feature = "all-plugins") {
        assert_eq!(registry.plugin_count(), OFFICIAL_PLUGIN_COUNT);
    }

    let sec = SecurityContext::unrestricted();
    block_on(async {
        for (method, path, op) in GEOSPATIAL_API_OPERATIONS
            .iter()
            .chain(OBSERVABILITY_API_OPERATIONS.iter())
            .chain(SECURITY_ANALYTICS_API_OPERATIONS.iter())
        {
            let concrete = path
                .replace("{name}", "missing-ds")
                .replace("{object_id}", "missing-obj");
            assert!(
                registry.matches_route(method, &concrete),
                "route not registered: {method} {path} ({op})"
            );
            let resp = registry
                .dispatch(req(method, &concrete, "{}"), &sec)
                .await
                .unwrap_or_else(|| panic!("dispatch returned None for {method} {concrete}"))
                .expect("dispatch ok");
            assert_ne!(
                resp.status, 501,
                "route still returning 501 scaffold: {method} {concrete} ({op})"
            );
        }
    });
}

#[test]
fn geospatial_datasource_crud_geojson_upload_and_auth() {
    let registry = PluginRegistry::with_compiled_plugins();
    let admin = SecurityContext::unrestricted();
    let denied = restricted_user();

    block_on(async {
        // Unauthorized user gets 403.
        let r403 = registry
            .dispatch(
                req("GET", "/_plugins/geospatial/ip2geo/datasource", ""),
                &denied,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(r403.status, 403);

        // PUT custom datasource with IPv4 + IPv6 CIDRs.
        let put_body = r#"{
            "endpoint": "https://example.invalid/geo.mmdb",
            "update_interval_in_days": 7,
            "entries": [
                {"cidr": "203.0.113.0/24", "country_iso_code": "TR", "city_name": "Istanbul", "location": [41.0082, 28.9784], "asn": 64498},
                {"cidr": "2001:db8::/32", "country_iso_code": "DE", "city_name": "Berlin", "location": {"lat": 52.52, "lon": 13.405}}
            ]
        }"#;
        let put_resp = registry
            .dispatch(
                req(
                    "PUT",
                    "/_plugins/geospatial/ip2geo/datasource/my-geo",
                    put_body,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(put_resp.status, 200);
        let pj = parse_geo_json(&put_resp.body).expect("json");
        assert_eq!(pj.get("acknowledged"), Some(&GeoJson::Bool(true)));

        // GET single datasource.
        let get_resp = registry
            .dispatch(
                req("GET", "/_plugins/geospatial/ip2geo/datasource/my-geo", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(get_resp.status, 200);
        assert!(String::from_utf8_lossy(&get_resp.body).contains("my-geo"));

        // GET list datasources (includes default + my-geo).
        let list_resp = registry
            .dispatch(
                req("GET", "/_plugins/geospatial/ip2geo/datasource", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(list_resp.status, 200);
        let lj = parse_geo_json(&list_resp.body).expect("json");
        assert!(
            lj.get("datasources")
                .and_then(GeoJson::as_array)
                .is_some_and(|a| a.len() >= 2)
        );

        // PUT settings.
        let settings_resp = registry
            .dispatch(
                req(
                    "PUT",
                    "/_plugins/geospatial/ip2geo/datasource/my-geo/_settings",
                    r#"{"update_interval_in_days": 14}"#,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(settings_resp.status, 200);
        assert!(String::from_utf8_lossy(&settings_resp.body).contains("14"));

        // POST & PUT GeoJSON upload + stats.
        let geojson = r#"{
            "index": "cities",
            "field": "location",
            "data": {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [28.97, 41.01]}},
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [13.40, 52.52]}}
                ]
            }
        }"#;
        let up_post = registry
            .dispatch(
                req("POST", "/_plugins/geospatial/geojson/_upload", geojson),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(up_post.status, 200);
        let up_put = registry
            .dispatch(
                req("PUT", "/_plugins/geospatial/geojson/_upload", geojson),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(up_put.status, 200);

        let stats_resp = registry
            .dispatch(req("GET", "/_plugins/geospatial/_upload/stats", ""), &admin)
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(stats_resp.status, 200);
        let sj = parse_geo_json(&stats_resp.body).expect("json");
        assert_eq!(
            sj.get("successful_uploads").and_then(GeoJson::as_u64),
            Some(2)
        );
        assert_eq!(
            sj.get("total_features_uploaded").and_then(GeoJson::as_u64),
            Some(4)
        );

        // DELETE datasource.
        let del_resp = registry
            .dispatch(
                req(
                    "DELETE",
                    "/_plugins/geospatial/ip2geo/datasource/my-geo",
                    "",
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(del_resp.status, 200);
        let get_after = registry
            .dispatch(
                req("GET", "/_plugins/geospatial/ip2geo/datasource/my-geo", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(get_after.status, 404);
    });
}

#[test]
fn ip2geo_longest_prefix_match_and_100k_throughput() {
    let mut table = Ip2GeoTable::new();
    let rec = |iso: &str, city: &str| GeoIpRecord {
        country_iso_code: Some(iso.to_owned()),
        country_name: Some(iso.to_owned()),
        city_name: Some(city.to_owned()),
        continent_name: None,
        location: Some((0.0, 0.0)),
        time_zone: Some("UTC".to_owned()),
        asn: Some(64512),
        org: Some("TestOrg".to_owned()),
    };

    // IPv4 overlapping prefixes: /8 < /16 < /24 < /26
    table
        .insert_cidr("10.0.0.0/8", rec("AA", "slash8"))
        .unwrap();
    table
        .insert_cidr("10.20.0.0/16", rec("BB", "slash16"))
        .unwrap();
    table
        .insert_cidr("10.20.30.0/24", rec("CC", "slash24"))
        .unwrap();
    table
        .insert_cidr("10.20.30.64/26", rec("DD", "slash26"))
        .unwrap();

    // IPv6 overlapping prefixes: /32 < /48 < /50
    table
        .insert_cidr("2001:db8::/32", rec("E1", "v6-32"))
        .unwrap();
    table
        .insert_cidr("2001:db8:abcd::/48", rec("E2", "v6-48"))
        .unwrap();
    table
        .insert_cidr("2001:db8:abcd:4000::/50", rec("E3", "v6-50"))
        .unwrap();

    assert_eq!(
        table.lookup_str("10.1.2.3").unwrap().city_name.as_deref(),
        Some("slash8")
    );
    assert_eq!(
        table.lookup_str("10.20.1.1").unwrap().city_name.as_deref(),
        Some("slash16")
    );
    assert_eq!(
        table
            .lookup_str("10.20.30.10")
            .unwrap()
            .city_name
            .as_deref(),
        Some("slash24")
    );
    assert_eq!(
        table
            .lookup_str("10.20.30.100")
            .unwrap()
            .city_name
            .as_deref(),
        Some("slash26")
    );
    assert_eq!(
        table
            .lookup_str("2001:db8::1")
            .unwrap()
            .city_name
            .as_deref(),
        Some("v6-32")
    );
    assert_eq!(
        table
            .lookup_str("2001:db8:abcd::1")
            .unwrap()
            .city_name
            .as_deref(),
        Some("v6-48")
    );
    assert_eq!(
        table
            .lookup_str("2001:db8:abcd:4001::1")
            .unwrap()
            .city_name
            .as_deref(),
        Some("v6-50")
    );
    // IPv4-mapped IPv6 falls back to IPv4 trie.
    assert_eq!(
        table
            .lookup_str("::ffff:10.20.30.10")
            .unwrap()
            .city_name
            .as_deref(),
        Some("slash24")
    );
    assert!(table.lookup_str("192.168.1.1").is_none());

    // Benchmark 100,000 mixed IPv4 + IPv6 lookups.
    let total_docs = 100_000usize;
    let ips: Vec<IpAddr> = (0..total_docs)
        .map(|i| {
            if i % 2 == 0 {
                IpAddr::V4(Ipv4Addr::new(10, 20, 30, (i & 0xFF) as u8))
            } else {
                IpAddr::V6(Ipv6Addr::new(
                    0x2001,
                    0x0db8,
                    0xabcd,
                    (i & 0xFFFF) as u16,
                    0,
                    0,
                    0,
                    1,
                ))
            }
        })
        .collect();

    let start = Instant::now();
    let mut hits = 0usize;
    for ip in &ips {
        if table.lookup(*ip).is_some() {
            hits += 1;
        }
    }
    let elapsed = start.elapsed();
    let docs_per_sec = total_docs as f64 / elapsed.as_secs_f64();
    eprintln!(
        "ip2geo throughput: {total_docs} mixed IPv4/IPv6 docs in {:.2}ms ({docs_per_sec:.0} docs/sec)",
        elapsed.as_secs_f64() * 1000.0
    );
    assert_eq!(hits, total_docs);
    assert!(
        docs_per_sec >= 100_000.0,
        "expected >= 100,000 docs/sec, got {docs_per_sec:.0}"
    );
}

#[test]
fn observability_saved_objects_crud_filters_batch_delete_and_stats() {
    let registry = PluginRegistry::with_compiled_plugins();
    let admin = SecurityContext::unrestricted();
    let denied = restricted_user();

    block_on(async {
        let r403 = registry
            .dispatch(req("GET", "/_plugins/_observability/object", ""), &denied)
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(r403.status, 403);

        // Create 3 saved objects of different types.
        let c1 = registry
            .dispatch(
                req(
                    "POST",
                    "/_plugins/_observability/object",
                    r#"{"operationalPanel":{"name":"Prod Latency Panel","visualizations":["v1"]}}"#,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(c1.status, 200);
        let id1 = parse_obs_json(&c1.body)
            .unwrap()
            .get_str("objectId")
            .unwrap()
            .to_owned();

        let c2 = registry
            .dispatch(
                req(
                    "POST",
                    "/_plugins/_observability/object",
                    r#"{"savedQuery":{"name":"Error Rate PPL","query":"source=logs | where status>=500"}}"#,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        let id2 = parse_obs_json(&c2.body)
            .unwrap()
            .get_str("objectId")
            .unwrap()
            .to_owned();

        let c3 = registry
            .dispatch(
                req(
                    "POST",
                    "/_plugins/_observability/object",
                    r#"{"savedVisualization":{"name":"CPU Heatmap","type":"heatmap"}}"#,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        let id3 = parse_obs_json(&c3.body)
            .unwrap()
            .get_str("objectId")
            .unwrap()
            .to_owned();

        // Filter by objectType & name.
        let list_panel = registry
            .dispatch(
                req_with_query(
                    "GET",
                    "/_plugins/_observability/object",
                    &[("objectType", "operationalPanel"), ("name", "latency")],
                    "",
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(list_panel.status, 200);
        let body_str = String::from_utf8_lossy(&list_panel.body);
        assert!(body_str.contains(&id1));
        assert!(!body_str.contains(&id2));

        // Update object 1.
        let upd = registry
            .dispatch(
                req(
                    "PUT",
                    &format!("/_plugins/_observability/object/{id1}"),
                    r#"{"operationalPanel":{"name":"Prod Latency Panel v2","visualizations":["v1","v2"]}}"#,
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(upd.status, 200);

        let get1 = registry
            .dispatch(
                req("GET", &format!("/_plugins/_observability/object/{id1}"), ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(get1.status, 200);
        assert!(String::from_utf8_lossy(&get1.body).contains("v2"));

        // Single delete object 3.
        let del3 = registry
            .dispatch(
                req(
                    "DELETE",
                    &format!("/_plugins/_observability/object/{id3}"),
                    "",
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(del3.status, 200);

        // Batch delete objects 1 & 2.
        let list_param = format!("{id1},{id2}");
        let batch_del = registry
            .dispatch(
                req_with_query(
                    "DELETE",
                    "/_plugins/_observability/object",
                    &[("objectIdList", list_param.as_str())],
                    "",
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(batch_del.status, 200);
        let bd_str = String::from_utf8_lossy(&batch_del.body);
        assert!(bd_str.contains("OK"));

        // _local/stats reflects zero remaining objects and recorded operations.
        let stats = registry
            .dispatch(
                req("GET", "/_plugins/_observability/_local/stats", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(stats.status, 200);
        let st_str = String::from_utf8_lossy(&stats.body);
        assert!(st_str.contains("\"objectCount\":0"));
    });
}

#[test]
fn security_analytics_sigma_yaml_json_and_correlations() {
    let yaml_rule = r#"
title: Suspicious PowerShell Encoded Command
id: 11111111-2222-3333-4444-555555555555
level: high
logsource:
    product: windows
    service: powershell
detection:
    selection:
        Image|endswith: '\powershell.exe'
        CommandLine|contains:
            - '-enc'
            - '-encodedcommand'
    filter:
        User|startswith: 'NT AUTHORITY\'
    condition: selection and not filter
"#;

    let json_rule = r#"{
        "id": "rule-brute-001",
        "title": "SSH Brute Force Attempt",
        "level": "critical",
        "logsource": {"product": "linux", "service": "sshd"},
        "detection": {
            "selection_auth": {"message|contains": "Failed password"},
            "selection_user": {"user|contains": ["root", "admin"]},
            "condition": "all of selection_*"
        }
    }"#;

    let engine = Arc::new(SecurityAnalyticsEngine::new());
    engine.register_rule("det-win", SigmaRule::parse(yaml_rule).expect("yaml sigma"));
    engine.register_rule(
        "det-linux",
        SigmaRule::parse(json_rule).expect("json sigma"),
    );

    // 1. Matching PowerShell doc (should emit finding + alert).
    let ps_evil = parse_secana_json(
        br#"{"Image":"C:\\Windows\\System32\\powershell.exe","CommandLine":"powershell -enc SQBFAFgA","User":"CORP\\alice","src_ip":"198.51.100.42"}"#,
    )
    .unwrap();
    let f1 = engine.evaluate_document("win-logs", &ps_evil);
    assert_eq!(f1.len(), 1);
    assert_eq!(f1[0].severity, "high");

    // 2. Filtered PowerShell doc (NT AUTHORITY\ -> benign, no finding).
    let ps_benign = parse_secana_json(
        br#"{"Image":"C:\\Windows\\System32\\powershell.exe","CommandLine":"powershell -enc ABC","User":"NT AUTHORITY\\SYSTEM","src_ip":"198.51.100.42"}"#,
    )
    .unwrap();
    assert!(engine.evaluate_document("win-logs", &ps_benign).is_empty());

    // 3. Matching SSH brute force from the SAME src_ip (correlates with f1!).
    let ssh_evil = parse_secana_json(
        br#"{"message":"Failed password for invalid user root","user":"root","src_ip":"198.51.100.42"}"#,
    )
    .unwrap();
    let f2 = engine.evaluate_document("linux-logs", &ssh_evil);
    assert_eq!(f2.len(), 1);
    assert_eq!(f2[0].severity, "critical");

    let registry = PluginRegistry::new();
    registry.register(Arc::new(SecurityAnalyticsPluginRouter::new(engine)));
    let admin = SecurityContext::unrestricted();
    let denied = restricted_user();

    block_on(async {
        let r403 = registry
            .dispatch(
                req("GET", "/_plugins/_security_analytics/alerts", ""),
                &denied,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(r403.status, 403);

        let alerts = registry
            .dispatch(
                req("GET", "/_plugins/_security_analytics/alerts", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(alerts.status, 200);
        let aj = parse_secana_json(&alerts.body).unwrap();
        assert_eq!(
            aj.get("total_alerts").and_then(|v| match v {
                SecAnaJson::Number(n) => Some(*n as u64),
                _ => None,
            }),
            Some(2)
        );

        let findings = registry
            .dispatch(
                req("GET", "/_plugins/_security_analytics/findings/_search", ""),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(findings.status, 200);
        let fj = parse_secana_json(&findings.body).unwrap();
        assert_eq!(
            fj.get("total_findings").and_then(|v| match v {
                SecAnaJson::Number(n) => Some(*n as u64),
                _ => None,
            }),
            Some(2)
        );

        let corr = registry
            .dispatch(
                req(
                    "GET",
                    "/_plugins/_security_analytics/findings/correlate",
                    "",
                ),
                &admin,
            )
            .await
            .expect("matched")
            .expect("ok");
        assert_eq!(corr.status, 200);
        let corr_str = String::from_utf8_lossy(&corr.body);
        assert!(corr_str.contains("198.51.100.42"));
    });
}
