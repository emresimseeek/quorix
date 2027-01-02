//! Field and masking rules over nested documents through an enforced HTTP server.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_security::{SecurityConfigStore, base64_encode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct SecuredServer {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    store: Arc<SecurityConfigStore>,
    handle: Option<ServerHandle>,
}

impl SecuredServer {
    async fn start() -> Self {
        let limit = 64 * 1024 * 1024;
        let breakers = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: limit,
                request: limit,
                in_flight_requests: limit,
                fielddata: limit,
                knn: limit,
                script: limit,
            },
            0,
        );
        let engine = quorix_http::new_engine().expect("engine");
        let store = Arc::clone(engine.security_config_store());
        store
            .upsert_resource(
                "internalusers",
                "admin",
                json!({"password": "pw", "roles": ["all_access"], "backend_roles": ["all_access"]}),
                "system",
            )
            .expect("seed admin");
        let handshake = NodeHandshakeInfo::default();
        let handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            handshake.clone(),
        ));
        let server = QuorixHttpServer::bind(
            HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .with_security_mode(HttpSecurityMode::Enforced),
            breakers,
        )
        .await
        .expect("bind")
        .with_security_store(Arc::clone(&store));
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            store,
            handle: Some(handle),
        }
    }

    fn add_user(&self, name: &str, role: Value) {
        self.store
            .upsert_resource("roles", name, role, "system")
            .expect("seed role");
        self.store
            .upsert_resource(
                "internalusers",
                name,
                json!({"password": "pw", "roles": [name], "backend_roles": [name]}),
                "system",
            )
            .expect("seed user");
    }

    async fn call(&self, user: &str, method: &str, target: &str, body: &str) -> (u16, Value) {
        let auth = format!("Basic {}", base64_encode(format!("{user}:pw").as_bytes()));
        let ct = if target.contains("_bulk") {
            "application/x-ndjson"
        } else {
            "application/json"
        };
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        let mut req = format!(
            "{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Authorization: {auth}\r\nContent-Type: {ct}\r\n"
        );
        if !body.is_empty() || matches!(method, "POST" | "PUT") {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.expect("write head");
        if !body.is_empty() {
            stream.write_all(body.as_bytes()).await.expect("write body");
        }
        stream.flush().await.expect("flush");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.expect("read");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http separator");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status: u16 = head
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("numeric status");
        let value = serde_json::from_slice(&raw[split + 4..]).unwrap_or(Value::Null);
        (status, value)
    }

    async fn seed_ledger(&self, index: &str) {
        let mapping = json!({
            "mappings": {
                "properties": {
                    "id": {"type": "keyword"},
                    "note": {"type": "text"},
                    "pay": {
                        "type": "nested",
                        "properties": {
                            "who": {"type": "keyword", "store": true},
                            "iban": {"type": "keyword", "store": true},
                            "card": {"type": "keyword", "store": true},
                            "memo": {"type": "text"},
                            "amount": {"type": "long"}
                        }
                    },
                    "orders": {
                        "type": "nested",
                        "properties": {
                            "ref": {"type": "keyword"},
                            "pay": {
                                "type": "nested",
                                "properties": {
                                    "who": {"type": "keyword"},
                                    "iban": {"type": "keyword"},
                                    "card": {"type": "keyword"},
                                    "amount": {"type": "long"}
                                }
                            }
                        }
                    }
                }
            }
        });
        let (st, v) = self
            .call("admin", "PUT", &format!("/{index}"), &mapping.to_string())
            .await;
        assert_eq!(st, 200, "{v}");
        let doc = json!({
            "id": "d1",
            "note": "public ledger entry",
            "pay": [
                {"who": "alice", "iban": "DE111", "card": "4111-2222", "memo": "wire alice", "amount": 10},
                {"who": "bob", "iban": "DE222", "card": "5555-6666", "memo": "wire bob", "amount": 20}
            ],
            "orders": [
                {
                    "ref": "ord-1",
                    "pay": [
                        {"who": "carol", "iban": "DE333", "card": "3782-9999", "amount": 30}
                    ]
                }
            ]
        });
        let (st, v) = self
            .call(
                "admin",
                "PUT",
                &format!("/{index}/_doc/1?refresh=true"),
                &doc.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }

    async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

#[tokio::test]
async fn nested_field_and_masking_rules_apply_by_full_path() {
    let server = SecuredServer::start().await;
    server.seed_ledger("ledger").await;

    server.add_user(
        "exclude_user",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["ledger"],
                "fls": ["~pay.iban", "~orders.pay.iban"],
                "masked_fields": [
                    "pay.card",
                    "orders.pay.card::/\\d{4}-/::XXXX-"
                ],
                "allowed_actions": ["read"]
            }]
        }),
    );
    server.add_user(
        "include_user",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["ledger"],
                "fls": ["id", "pay.who", "orders.pay.who"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    server.add_user(
        "wildcard_exclude",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["ledger"],
                "fls": ["~pay.*"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    server.add_user(
        "wildcard_include",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["ledger"],
                "fls": ["pay.w*"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    server.add_user(
        "custom_mask",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["ledger"],
                "masked_fields": [
                    "pay.card::/\\d{4}$/::****",
                    "pay.iban::sha256"
                ],
                "allowed_actions": ["read"]
            }]
        }),
    );

    // 1. Exclude + masking on one-level nested inner_hits and nested top_hits.
    let q_pay = json!({
        "query": {
            "nested": {
                "path": "pay",
                "query": {"term": {"pay.who": "alice"}},
                "inner_hits": {}
            }
        },
        "aggs": {
            "p": {
                "nested": {"path": "pay"},
                "aggs": {
                    "top": {"top_hits": {"size": 5, "sort": [{"pay.amount": "asc"}]}}
                }
            }
        }
    });
    let (st, res) = server
        .call(
            "exclude_user",
            "POST",
            "/ledger/_search",
            &q_pay.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let root_pay = &res["hits"]["hits"][0]["_source"]["pay"][0];
    let inner_pay = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["_source"];
    let agg_pay = &res["aggregations"]["p"]["top"]["hits"]["hits"][0]["_source"];
    for src in [root_pay, inner_pay, agg_pay] {
        assert_eq!(src["who"], "alice", "{res}");
        assert!(src.get("iban").is_none(), "iban kept in {src}");
        assert_ne!(src["card"], "4111-2222", "card unchanged in {src}");
    }
    assert_eq!(inner_pay["card"], root_pay["card"], "{res}");
    assert_eq!(agg_pay["card"], root_pay["card"], "{res}");

    // 2. Two levels deep: orders.pay inner_hits, orders inner_hits, and orders.pay top_hits.
    let q_orders = json!({
        "query": {
            "nested": {
                "path": "orders",
                "query": {"term": {"orders.ref": "ord-1"}},
                "inner_hits": {}
            }
        },
        "aggs": {
            "op": {
                "nested": {"path": "orders.pay"},
                "aggs": {
                    "top": {"top_hits": {"size": 5}}
                }
            }
        }
    });
    let (st, res) = server
        .call(
            "exclude_user",
            "POST",
            "/ledger/_search",
            &q_orders.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let ord_inner_pay =
        &res["hits"]["hits"][0]["inner_hits"]["orders"]["hits"]["hits"][0]["_source"]["pay"][0];
    let ord_agg_pay = &res["aggregations"]["op"]["top"]["hits"]["hits"][0]["_source"];
    for src in [ord_inner_pay, ord_agg_pay] {
        assert_eq!(src["who"], "carol", "{res}");
        assert!(src.get("iban").is_none(), "nested iban kept in {src}");
        assert_eq!(src["card"], "XXXX-9999", "{src}");
    }

    let q_orders_pay = json!({
        "query": {
            "nested": {
                "path": "orders.pay",
                "query": {"term": {"orders.pay.who": "carol"}},
                "inner_hits": {}
            }
        }
    });
    let (st, res) = server
        .call(
            "exclude_user",
            "POST",
            "/ledger/_search",
            &q_orders_pay.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let deep_inner =
        &res["hits"]["hits"][0]["inner_hits"]["orders.pay"]["hits"]["hits"][0]["_source"];
    assert_eq!(deep_inner["who"], "carol", "{res}");
    assert!(deep_inner.get("iban").is_none(), "{deep_inner}");
    assert_eq!(deep_inner["card"], "XXXX-9999", "{deep_inner}");

    // 3. Include list keeps allowed fields and drops the rest.
    let q_pay_nosort = json!({
        "query": {
            "nested": {
                "path": "pay",
                "query": {"term": {"pay.who": "alice"}},
                "inner_hits": {}
            }
        },
        "aggs": {
            "p": {
                "nested": {"path": "pay"},
                "aggs": {
                    "top": {"top_hits": {"size": 5}}
                }
            }
        }
    });
    let (st, res) = server
        .call(
            "include_user",
            "POST",
            "/ledger/_search",
            &q_pay_nosort.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let inner_inc = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["_source"];
    let agg_inc = &res["aggregations"]["p"]["top"]["hits"]["hits"][0]["_source"];
    assert_eq!(*inner_inc, json!({"who": "alice"}), "{res}");
    assert_eq!(*agg_inc, json!({"who": "alice"}), "{res}");

    let (st, res) = server
        .call(
            "include_user",
            "POST",
            "/ledger/_search",
            &q_orders_pay.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let deep_inc =
        &res["hits"]["hits"][0]["inner_hits"]["orders.pay"]["hits"]["hits"][0]["_source"];
    assert_eq!(*deep_inc, json!({"who": "carol"}), "{res}");

    // 4. Wildcard exclude removes every nested field; wildcard include keeps matching ones.
    let q_all_pay = json!({
        "query": {
            "nested": {
                "path": "pay",
                "query": {"match_all": {}},
                "inner_hits": {}
            }
        },
        "aggs": {
            "p": {
                "nested": {"path": "pay"},
                "aggs": {
                    "top": {"top_hits": {"size": 5}}
                }
            }
        }
    });
    let (st, res) = server
        .call(
            "wildcard_exclude",
            "POST",
            "/ledger/_search",
            &q_all_pay.to_string(),
        )
        .await;
    // Excluding every field beneath `pay` leaves the path nested, with nothing in its documents.
    assert_eq!(st, 200, "{res}");
    let empty = |hits: &Value| {
        let hits = hits["hits"]["hits"].as_array().expect("hits");
        assert!(!hits.is_empty(), "{res}");
        for hit in hits {
            assert_eq!(hit["_source"], json!({}), "{res}");
        }
    };
    empty(&res["hits"]["hits"][0]["inner_hits"]["pay"]);
    empty(&res["aggregations"]["p"]["top"]);

    let (st, res) = server
        .call(
            "wildcard_include",
            "POST",
            "/ledger/_search",
            &q_pay_nosort.to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let inner_winc = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["_source"];
    let agg_winc = &res["aggregations"]["p"]["top"]["hits"]["hits"][0]["_source"];
    assert_eq!(*inner_winc, json!({"who": "alice"}), "{res}");
    assert_eq!(*agg_winc, json!({"who": "alice"}), "{res}");

    // 5. Custom masking algorithm (regex replace and sha256) matches root _source.
    let (st, res) = server
        .call("custom_mask", "POST", "/ledger/_search", &q_pay.to_string())
        .await;
    assert_eq!(st, 200, "{res}");
    let root_cm = &res["hits"]["hits"][0]["_source"]["pay"][0];
    let inner_cm = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["_source"];
    let agg_cm = &res["aggregations"]["p"]["top"]["hits"]["hits"][0]["_source"];
    assert_eq!(root_cm["card"], "4111-****", "{res}");
    assert_eq!(inner_cm["card"], "4111-****", "{res}");
    assert_eq!(agg_cm["card"], "4111-****", "{res}");
    assert_eq!(inner_cm["iban"], root_cm["iban"], "{res}");
    assert_eq!(agg_cm["iban"], root_cm["iban"], "{res}");
    assert_ne!(inner_cm["iban"], "DE111", "{res}");

    server.stop().await;
}

fn contains_any(value: &Value, forbidden: &[&str]) -> Option<String> {
    let text = value.to_string();
    forbidden
        .iter()
        .find(|needle| text.contains(**needle))
        .map(|s| (*s).to_owned())
}

fn normalize_response(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for key in [
                "took",
                "took_in_millis",
                "_index",
                "pit_id",
                "_scroll_id",
                "id",
                "start_time_in_millis",
                "expiration_time_in_millis",
            ] {
                map.remove(key);
            }
            for (k, v) in map.iter_mut() {
                if k == "index_uuid" {
                    *v = Value::String("UUID".to_owned());
                } else {
                    normalize_response(v);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                normalize_response(item);
            }
        }
        Value::String(s) if s.contains("diff_a") || s.contains("diff_b") => {
            *s = s.replace("diff_a", "IDX").replace("diff_b", "IDX");
        }
        _ => {}
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[tokio::test]
async fn nested_field_rules_hold_across_surfaces() {
    let server = SecuredServer::start().await;
    server.seed_ledger("ledger").await;

    // Seed second document so collapse.inner_hits has multiple hits in a group.
    let doc2 = json!({
        "id": "d2",
        "note": "second ledger entry",
        "pay": [
            {"who": "alice", "iban": "DE444", "card": "4222-3333", "memo": "wire two", "amount": 15}
        ],
        "orders": [
            {"ref": "ord-2", "pay": [{"who": "dave", "iban": "DE555", "card": "3700-8888", "amount": 40}]}
        ]
    });
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/ledger/_doc/2?refresh=true",
            &doc2.to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");

    // Join index for has_child / has_parent inner_hits.
    let join_mapping = json!({
        "mappings": {
            "properties": {
                "rel": {"type": "join", "relations": {"parent": "child"}},
                "who": {"type": "keyword"},
                "iban": {"type": "keyword"},
                "card": {"type": "keyword"}
            }
        }
    });
    let (st, v) = server
        .call("admin", "PUT", "/family", &join_mapping.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/family/_doc/p1?refresh=true",
            &json!({"rel": "parent", "who": "root", "iban": "DE901", "card": "9111-0001"})
                .to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/family/_doc/c1?routing=p1&refresh=true",
            &json!({"rel": {"name": "child", "parent": "p1"}, "who": "kid", "iban": "DE902", "card": "9222-0002"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");

    // Percolator index.
    let perc_mapping = json!({
        "mappings": {
            "properties": {
                "query": {"type": "percolator"},
                "who": {"type": "keyword"},
                "iban": {"type": "keyword"}
            }
        }
    });
    let (st, v) = server
        .call("admin", "PUT", "/rules", &perc_mapping.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/rules/_doc/r1?refresh=true",
            &json!({"query": {"term": {"who": "alice"}}, "who": "alice", "iban": "DE999"})
                .to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");

    server.add_user(
        "reader",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster_monitor",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [
                {
                    "index_patterns": ["ledger"],
                    "fls": ["~pay.iban", "~orders.pay.iban"],
                    "masked_fields": ["pay.card::redact", "orders.pay.card::redact"],
                    "allowed_actions": ["crud", "indices:data/write/update/byquery", "indices:data/write/delete/byquery"]
                },
                {
                    "index_patterns": ["family"],
                    "fls": ["~iban"],
                    "masked_fields": ["card::redact"],
                    "allowed_actions": ["read"]
                },
                {
                    "index_patterns": ["rules"],
                    "fls": ["~iban"],
                    "allowed_actions": ["read"]
                },
                {
                    "index_patterns": ["copied"],
                    "allowed_actions": ["crud"]
                }
            ]
        }),
    );

    let forbidden = [
        "DE111",
        "DE222",
        "DE333",
        "DE444",
        "DE555",
        "DE901",
        "DE902",
        "DE999",
        "4111-2222",
        "5555-6666",
        "3782-9999",
        "4222-3333",
        "3700-8888",
        "9111-0001",
        "9222-0002",
    ];

    let cases: Vec<(&str, &str, &str, Value, u16)> = vec![
        (
            "inner_hits_source",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"_source": true}}}}),
            200,
        ),
        (
            "inner_hits_fields",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"fields": ["pay.who", "pay.iban", "pay.card"]}}}}),
            200,
        ),
        (
            "inner_hits_docvalue_fields",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"docvalue_fields": ["pay.who", "pay.iban", "pay.card"]}}}}),
            200,
        ),
        (
            "inner_hits_stored_fields",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"stored_fields": ["pay.who", "pay.iban", "pay.card"]}}}}),
            200,
        ),
        (
            "inner_hits_script_fields",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"script_fields": {"iban_src": {"script": {"source": "params._source.containsKey('iban') ? params._source.iban : 'none'"}}, "card_src": {"script": {"source": "params._source.containsKey('card') ? params._source.card : 'none'"}}}}}}}),
            200,
        ),
        (
            "inner_hits_highlight",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match": {"pay.memo": "wire"}}, "inner_hits": {"highlight": {"require_field_match": false, "highlight_query": {"match": {"pay.memo": "wire"}}, "fields": {"pay.memo": {}, "pay.iban": {}, "pay.card": {}}}}}}}),
            200,
        ),
        (
            "inner_hits_sort",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"sort": [{"pay.card": "asc"}]}}}}),
            200,
        ),
        (
            "inner_hits_explain",
            "POST",
            "/ledger/_search",
            json!({"query": {"nested": {"path": "pay", "query": {"term": {"pay.iban": "DE111"}}, "inner_hits": {"explain": true}}}}),
            200,
        ),
        (
            "nested_agg_top_hits",
            "POST",
            "/ledger/_search",
            json!({"size": 0, "aggs": {"p": {"nested": {"path": "pay"}, "aggs": {"top": {"top_hits": {"size": 10}}}}}}),
            200,
        ),
        (
            "nested_agg_top_metrics",
            "POST",
            "/ledger/_search",
            json!({"size": 0, "aggs": {"p": {"nested": {"path": "pay"}, "aggs": {"tm": {"top_metrics": {"metrics": [{"field": "pay.who"}, {"field": "pay.iban"}, {"field": "pay.card"}], "sort": {"pay.amount": "desc"}, "size": 5}}}}}}),
            200,
        ),
        (
            "nested_agg_scripted_metric",
            "POST",
            "/ledger/_search",
            json!({"size": 0, "aggs": {"p": {"nested": {"path": "pay"}, "aggs": {"sm": {"scripted_metric": {"init_script": "state.vals = []", "map_script": "if (doc['pay.iban'].size() > 0) { state.vals.add(doc['pay.iban'].value); } if (doc['pay.card'].size() > 0) { state.vals.add(doc['pay.card'].value); }", "combine_script": "return state.vals", "reduce_script": "def out = []; for (a in states) { out.addAll(a); } return out"}}}}}}),
            200,
        ),
        (
            "has_child_inner_hits",
            "POST",
            "/family/_search",
            json!({"query": {"has_child": {"type": "child", "query": {"match_all": {}}, "inner_hits": {}}}}),
            200,
        ),
        (
            "has_parent_inner_hits",
            "POST",
            "/family/_search",
            json!({"query": {"has_parent": {"parent_type": "parent", "query": {"match_all": {}}, "inner_hits": {}}}}),
            200,
        ),
        (
            "collapse_inner_hits",
            "POST",
            "/ledger/_search",
            json!({"collapse": {"field": "id", "inner_hits": {"name": "by_id", "size": 5}}, "query": {"match_all": {}}}),
            200,
        ),
        (
            "percolate",
            "POST",
            "/rules/_search",
            json!({"query": {"percolate": {"field": "query", "document": {"who": "alice", "iban": "SAFE"}}}}),
            200,
        ),
        (
            "explain_endpoint",
            "POST",
            "/ledger/_explain/1",
            json!({"query": {"nested": {"path": "pay", "query": {"term": {"pay.iban": "DE111"}}}}}),
            200,
        ),
        (
            "termvectors",
            "POST",
            "/ledger/_termvectors/1",
            json!({"fields": ["pay.who", "pay.iban", "pay.card", "pay.memo"]}),
            200,
        ),
        (
            "sql_over_nested_hidden",
            "POST",
            "/_plugins/_sql",
            json!({"query": "SELECT id, pay.who, pay.iban, pay.card FROM ledger"}),
            400,
        ),
        (
            "sql_over_nested_visible",
            "POST",
            "/_plugins/_sql",
            json!({"query": "SELECT id, \"pay.who\", \"pay.card\" FROM ledger"}),
            200,
        ),
        (
            "ppl_over_nested",
            "POST",
            "/_plugins/_ppl",
            json!({"query": "source=ledger | fields id, `pay.who`, `pay.card`"}),
            200,
        ),
        (
            "async_search",
            "POST",
            "/_plugins/_asynchronous_search?wait_for_completion_timeout=5s&indices=ledger",
            json!({"index": "ledger", "query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {}}}}),
            200,
        ),
        (
            "update_by_query_rejected",
            "POST",
            "/ledger/_update_by_query?refresh=true",
            json!({"query": {"match_all": {}}}),
            403,
        ),
    ];

    for (name, method, target, body, want_status) in cases {
        let (st, res) = server
            .call("reader", method, target, &body.to_string())
            .await;
        if name == "async_search" && st == 400 {
            let (st2, res2) = server
                .call(
                    "reader",
                    "POST",
                    "/ledger/_plugins/_asynchronous_search?wait_for_completion_timeout=5s",
                    &json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {}}}}).to_string(),
                )
                .await;
            assert_eq!(st2, 200, "{name}: {res2}");
            assert!(
                contains_any(&res2, &forbidden).is_none(),
                "{name} contained restricted value: {res2}"
            );
            continue;
        }
        assert_eq!(st, want_status, "{name}: {res}");
        if name == "inner_hits_stored_fields" {
            let fields = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["fields"];
            assert!(fields.get("pay.who").is_some(), "{name}: {res}");
            assert!(fields.get("pay.iban").is_none(), "{name}: {res}");
            assert_eq!(fields["pay.card"], json!(["[REDACTED]"]), "{name}: {res}");
        }
        if name == "inner_hits_highlight" {
            let hl = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["highlight"];
            assert!(hl.get("pay.memo").is_some(), "{name}: {res}");
            assert!(hl.get("pay.iban").is_none(), "{name}: {res}");
            assert!(hl.get("pay.card").is_none(), "{name}: {res}");
        }
        if name == "nested_agg_scripted_metric" {
            let vals = res["aggregations"]["p"]["sm"]["value"]
                .as_array()
                .expect("vals");
            assert!(vals.iter().any(|v| v == "[REDACTED]"), "{name}: {res}");
        }
        if name == "update_by_query_rejected" {
            let reason = res["error"]["reason"].as_str().unwrap_or("");
            assert!(
                reason.contains("FLS or Fieldmasking"),
                "{name}: expected FLS/masking rejection, got {res}"
            );
        }
        assert!(
            contains_any(&res, &forbidden).is_none(),
            "{name} contained restricted value: {res}"
        );
    }

    // Scroll
    let (st, scroll1) = server
        .call(
            "reader",
            "POST",
            "/ledger/_search?scroll=1m&size=1",
            &json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "scroll1: {scroll1}");
    assert!(
        contains_any(&scroll1, &forbidden).is_none(),
        "scroll1: {scroll1}"
    );
    if let Some(sid) = scroll1["_scroll_id"].as_str() {
        let (st, scroll2) = server
            .call(
                "reader",
                "POST",
                "/_search/scroll",
                &json!({"scroll": "1m", "scroll_id": sid}).to_string(),
            )
            .await;
        assert_eq!(st, 200, "scroll2: {scroll2}");
        assert!(
            contains_any(&scroll2, &forbidden).is_none(),
            "scroll2: {scroll2}"
        );
    }

    // PIT
    let (st, pit) = server
        .call(
            "reader",
            "POST",
            "/ledger/_search/point_in_time?keep_alive=1m",
            "",
        )
        .await;
    assert_eq!(st, 200, "pit: {pit}");
    let pit_id = pit["pit_id"].as_str().expect("pit_id");
    let (st, pit_res) = server
        .call(
            "reader",
            "POST",
            "/_search",
            &json!({
                "pit": {"id": pit_id, "keep_alive": "1m"},
                "query": {"nested": {"path": "orders.pay", "query": {"match_all": {}}, "inner_hits": {}}}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "pit_res: {pit_res}");
    assert!(
        contains_any(&pit_res, &forbidden).is_none(),
        "pit_res: {pit_res}"
    );

    // Reindex as restricted user drops hidden fields and masks card.
    let (st, v) = server.call("admin", "PUT", "/copied", "{}").await;
    assert_eq!(st, 200, "create copied: {v}");
    let (st, reidx) = server
        .call(
            "reader",
            "POST",
            "/_reindex?refresh=true",
            &json!({"source": {"index": "ledger"}, "dest": {"index": "copied"}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "reindex: {reidx}");
    assert_eq!(reidx["created"], 2, "reindex: {reidx}");
    let (st, copied) = server.call("admin", "GET", "/copied/_doc/1", "").await;
    assert_eq!(st, 200, "copied: {copied}");
    assert_eq!(
        copied["_source"]["pay"][0]["who"], "alice",
        "copied: {copied}"
    );
    assert!(
        copied["_source"]["pay"][0].get("iban").is_none(),
        "copied: {copied}"
    );
    assert_eq!(
        copied["_source"]["pay"][0]["card"], "[REDACTED]",
        "copied: {copied}"
    );
    assert!(
        contains_any(&copied, &forbidden).is_none(),
        "copied: {copied}"
    );

    // Delete-by-query using hidden field matches nothing.
    let (st, dbq) = server
        .call(
            "reader",
            "POST",
            "/ledger/_delete_by_query?refresh=true",
            &json!({"query": {"nested": {"path": "pay", "query": {"term": {"pay.iban": "DE111"}}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "dbq: {dbq}");
    assert_eq!(dbq["deleted"], 0, "dbq: {dbq}");

    server.stop().await;
}
#[tokio::test]
async fn nested_differential_hidden_values() {
    let server = SecuredServer::start().await;
    let mapping = json!({
        "mappings": {
            "derived": {
                "derived_secret": {
                    "type": "keyword",
                    "script": "emit(params._source.containsKey('iban') ? params._source.iban : 'missing')"
                },
                "derived_card": {
                    "type": "keyword",
                    "script": "emit(params._source.containsKey('card') ? params._source.card : 'missing')"
                },
                "derived_who": {
                    "type": "keyword",
                    "script": "emit(params._source.id)"
                }
            },
            "properties": {
                "id": {"type": "keyword"},
                "iban": {"type": "keyword"},
                "card": {"type": "keyword"},
                "cards": {"type": "keyword"},
                "nullable": {"type": "keyword"},
                "root_iban_alias": {"type": "alias", "path": "iban"},
                "root_card_alias": {"type": "alias", "path": "card"},
                "meta": {"type": "flat_object"},
                "pay": {
                    "type": "nested",
                    "properties": {
                        "who": {"type": "keyword", "store": true},
                        "iban": {"type": "keyword", "store": true},
                        "card": {"type": "keyword", "store": true},
                        "cards": {"type": "keyword"},
                        "nullable": {"type": "keyword"},
                        "memo": {"type": "text"},
                        "amount": {"type": "long"},
                        "iban_alias": {"type": "alias", "path": "pay.iban"},
                        "card_alias": {"type": "alias", "path": "pay.card"}
                    }
                },
                "orders": {
                    "type": "nested",
                    "properties": {
                        "ref": {"type": "keyword"},
                        "pay": {
                            "type": "nested",
                            "properties": {
                                "who": {"type": "keyword"},
                                "iban": {"type": "keyword"},
                                "card": {"type": "keyword"},
                                "amount": {"type": "long"}
                            }
                        }
                    }
                }
            }
        }
    });
    for (idx, iban1, card1, iban2, card2, iban3, card3) in [
        (
            "diff_a",
            "DE111-AAA",
            "4111-AAAA",
            "DE222-AAA",
            "5555-AAAA",
            "DE333-AAA",
            "3782-AAAA",
        ),
        (
            "diff_b",
            "DE999-ZZZ",
            "4999-ZZZZ",
            "DE888-ZZZ",
            "5888-ZZZZ",
            "DE777-ZZZ",
            "3700-ZZZZ",
        ),
    ] {
        let (st, v) = server
            .call("admin", "PUT", &format!("/{idx}"), &mapping.to_string())
            .await;
        assert_eq!(st, 200, "{v}");
        let doc = json!({
            "id": "d1",
            "iban": iban1,
            "card": card1,
            "cards": [card1, card2, Value::Null],
            "nullable": Value::Null,
            "meta": {"who": "public-flat", "iban": iban2, "card": card2},
            "pay": [
                {"who": "alice", "iban": iban1, "card": card1, "cards": [card1, Value::Null, card2], "nullable": Value::Null, "memo": "wire alice", "amount": 10},
                {"who": "bob", "iban": iban2, "card": card2, "cards": [card3], "nullable": "present", "memo": "wire bob", "amount": 20}
            ],
            "orders": [
                {"ref": "ord-1", "pay": [{"who": "carol", "iban": iban3, "card": card3, "amount": 30}]}
            ]
        });
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/{idx}/_doc/1?refresh=true"),
                &doc.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }

    server.add_user(
        "diff_user",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opensearch/ppl",
                "cluster:admin/opendistro/asynchronous_search/submit"
            ],
            "index_permissions": [{
                "index_patterns": ["diff_*"],
                "fls": ["~iban", "~root_iban_alias", "~pay.iban", "~pay.iban_alias", "~orders.pay.iban", "~meta.iban", "~derived_secret"],
                "masked_fields": [
                    "card::redact",
                    "root_card_alias::redact",
                    "cards::redact",
                    "nullable::redact",
                    "pay.card::redact",
                    "pay.card_alias::redact",
                    "pay.cards::redact",
                    "pay.nullable::redact",
                    "orders.pay.card::redact",
                    "meta.card::redact",
                    "derived_card::redact"
                ],
                "allowed_actions": ["read"]
            }]
        }),
    );

    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    let paths = ["pay", "orders", "orders.pay"];
    let terms = [
        "alice",
        "bob",
        "carol",
        "DE111-AAA",
        "DE999-ZZZ",
        "4111-AAAA",
        "4999-ZZZZ",
    ];
    let fields_pool = [
        "iban",
        "card",
        "cards",
        "nullable",
        "root_iban_alias",
        "root_card_alias",
        "meta",
        "meta.who",
        "meta.iban",
        "meta.card",
        "derived_who",
        "derived_secret",
        "derived_card",
        "pay.who",
        "pay.iban",
        "pay.card",
        "pay.cards",
        "pay.nullable",
        "pay.iban_alias",
        "pay.card_alias",
        "pay.amount",
        "orders.pay.who",
        "orders.pay.iban",
        "orders.pay.card",
    ];
    let sorts = [
        "_score",
        "pay.amount",
        "pay.who",
        "pay.card",
        "pay.card_alias",
        "cards",
        "root_card_alias",
        "orders.pay.amount",
        "orders.pay.card",
    ];

    for i in 0..360 {
        let kind = rng.pick(14);
        let (method, path_suffix, body) = match kind {
            0..=2 => {
                let p = paths[rng.pick(paths.len())];
                let qfield = if p == "orders" { "orders.ref" } else { "who" };
                let qval = if p == "orders" {
                    "ord-1"
                } else {
                    terms[rng.pick(terms.len())]
                };
                let inner_source = match rng.pick(4) {
                    0 => json!(true),
                    1 => json!(false),
                    2 => json!([fields_pool[rng.pick(fields_pool.len())]]),
                    _ => json!({"excludes": ["pay.memo"]}),
                };
                let mut inner = json!({
                    "_source": inner_source,
                    "size": 1 + rng.pick(5),
                    "explain": rng.pick(2) == 0,
                });
                if rng.pick(2) == 0 {
                    inner["fields"] = json!([fields_pool[rng.pick(fields_pool.len())]]);
                }
                if rng.pick(2) == 0 {
                    inner["docvalue_fields"] = json!([fields_pool[rng.pick(fields_pool.len())]]);
                }
                if rng.pick(2) == 0 {
                    inner["stored_fields"] = json!([fields_pool[rng.pick(fields_pool.len())]]);
                }
                if rng.pick(2) == 0 {
                    inner["sort"] = json!([sorts[rng.pick(sorts.len())]]);
                }
                if rng.pick(2) == 0 {
                    inner["script_fields"] = json!({
                        "k": {"script": {"source": "params._source.size()"}},
                        "c": {"script": {"source": "doc['pay.card'].size() > 0 ? doc['pay.card'].value : 'none'"}}
                    });
                }
                if rng.pick(2) == 0 {
                    inner["highlight"] = json!({
                        "require_field_match": false,
                        "highlight_query": {"match": {"pay.memo": "wire"}},
                        "fields": {"pay.memo": {}, "pay.iban": {}, "pay.card": {}}
                    });
                }
                let q = if qfield == "orders.ref" {
                    json!({"term": {"orders.ref": qval}})
                } else {
                    let mut term_obj = serde_json::Map::new();
                    match rng.pick(4) {
                        0 => {
                            term_obj.insert(format!("{p}.who"), json!(qval));
                            json!({"term": term_obj})
                        }
                        1 => {
                            term_obj.insert(format!("{p}.iban"), json!(qval));
                            json!({"term": term_obj})
                        }
                        2 if p == "pay" => {
                            term_obj.insert("pay.card_alias".to_owned(), json!(qval));
                            json!({"term": term_obj})
                        }
                        _ => json!({"match_all": {}}),
                    }
                };
                (
                    "POST",
                    "/_search",
                    json!({"query": {"nested": {"path": p, "query": q, "inner_hits": inner}}}),
                )
            }
            3 => {
                let p = if rng.pick(2) == 0 {
                    "pay"
                } else {
                    "orders.pay"
                };
                let sort_field = format!("{p}.amount");
                let mut sort_obj = serde_json::Map::new();
                sort_obj.insert(sort_field.clone(), json!("desc"));
                let mut t_sort_obj = serde_json::Map::new();
                t_sort_obj.insert(sort_field.clone(), json!("asc"));
                (
                    "POST",
                    "/_search",
                    json!({
                        "size": 0,
                        "aggs": {
                            "n": {
                                "nested": {"path": p},
                                "aggs": {
                                    "t": {"top_hits": {"size": 5, "sort": [t_sort_obj]}},
                                    "m": {"top_metrics": {"metrics": [{"field": format!("{p}.who")}, {"field": format!("{p}.iban")}, {"field": format!("{p}.card")}], "sort": sort_obj, "size": 3}},
                                    "g": {"terms": {"field": format!("{p}.iban")}}
                                }
                            }
                        }
                    }),
                )
            }
            4 => {
                let f = fields_pool[rng.pick(fields_pool.len())];
                (
                    "POST",
                    "/_termvectors/1",
                    json!({"fields": [f, "pay.memo"]}),
                )
            }
            5 => {
                let f = fields_pool[rng.pick(fields_pool.len())];
                let v = terms[rng.pick(terms.len())];
                let mut term_obj = serde_json::Map::new();
                term_obj.insert(f.to_owned(), json!(v));
                if f.starts_with("pay.") {
                    (
                        "POST",
                        "/_explain/1",
                        json!({"query": {"nested": {"path": "pay", "query": {"term": term_obj}}}}),
                    )
                } else {
                    ("POST", "/_explain/1", json!({"query": {"term": term_obj}}))
                }
            }
            6 => {
                let f = fields_pool[rng.pick(fields_pool.len())];
                (
                    "POST",
                    "/_plugins/_sql",
                    json!({"query": format!("SELECT id, \"{f}\" FROM IDX")}),
                )
            }
            7 => {
                let f = fields_pool[rng.pick(fields_pool.len())];
                (
                    "POST",
                    "/_plugins/_ppl",
                    json!({"query": format!("source=IDX | fields id, `{f}`")}),
                )
            }
            8 => {
                let f = fields_pool[rng.pick(fields_pool.len())];
                let v = terms[rng.pick(terms.len())];
                let mut term_obj = serde_json::Map::new();
                term_obj.insert(f.to_owned(), json!(v));
                (
                    "POST",
                    "/_search",
                    json!({
                        "query": {"term": term_obj},
                        "fields": [f, "derived_who", "derived_secret", "derived_card"],
                        "highlight": {"require_field_match": false, "highlight_query": {"match_all": {}}, "fields": {"derived_secret": {}, "derived_card": {}, "card": {}, "meta.card": {}}}
                    }),
                )
            }
            9 => {
                let s = sorts[rng.pick(sorts.len())];
                (
                    "POST",
                    "/_search",
                    json!({
                        "query": {"match_all": {}},
                        "sort": [s],
                        "explain": true
                    }),
                )
            }
            10 => {
                let f = ["meta", "meta.iban", "meta.card", "meta.who"][rng.pick(4)];
                (
                    "POST",
                    "/_search",
                    json!({
                        "size": 0,
                        "aggs": {
                            "th": {"top_hits": {"size": 1, "docvalue_fields": [f]}}
                        }
                    }),
                )
            }
            11 => {
                let f = ["cards", "root_card_alias", "derived_card"][rng.pick(3)];
                (
                    "POST",
                    "/_search",
                    json!({
                        "size": 0,
                        "aggs": {
                            "th": {"top_hits": {"size": 1, "sort": [{f: "asc"}]}},
                            "t": {"terms": {"field": f}}
                        }
                    }),
                )
            }
            12 => {
                let f = ["cards", "root_card_alias", "root_iban_alias"][rng.pick(3)];
                (
                    "POST",
                    "/_search",
                    json!({
                        "collapse": {"field": f},
                        "docvalue_fields": ["cards", "root_card_alias"],
                        "fields": ["root_card_alias", "cards", "derived_card"]
                    }),
                )
            }
            _ => {
                let v = ["4111-2222", "4222-3333", "[REDACTED]"][rng.pick(3)];
                (
                    "POST",
                    "/_search",
                    json!({
                        "query": {"term": {"derived_card": v}},
                        "sort": [{"derived_card": "asc"}],
                        "aggs": {"t": {"terms": {"field": "derived_card"}}}
                    }),
                )
            }
        };

        let (ta, ba) = if path_suffix.starts_with("/_plugins/") {
            (
                path_suffix.to_owned(),
                body.to_string().replace("IDX", "diff_a"),
            )
        } else {
            (format!("/diff_a{path_suffix}"), body.to_string())
        };
        let (tb, bb) = if path_suffix.starts_with("/_plugins/") {
            (
                path_suffix.to_owned(),
                body.to_string().replace("IDX", "diff_b"),
            )
        } else {
            (format!("/diff_b{path_suffix}"), body.to_string())
        };
        let (sa, mut ra) = server.call("diff_user", method, &ta, &ba).await;
        let (sb, mut rb) = server.call("diff_user", method, &tb, &bb).await;
        assert_eq!(
            sa, sb,
            "case {i} status mismatch for {method} {path_suffix} {body}: {ra} vs {rb}"
        );
        normalize_response(&mut ra);
        normalize_response(&mut rb);
        assert_eq!(
            ra, rb,
            "case {i} mismatch for {method} {path_suffix} {body}"
        );
    }

    server.stop().await;
}

#[tokio::test]
async fn cross_index_lookups_require_get_permission() {
    let server = SecuredServer::start().await;
    for (idx, body) in [
        (
            "/pub",
            json!({"mappings": {"properties": {"id": {"type": "keyword"}, "loc": {"type": "geo_shape"}}}}),
        ),
        (
            "/rules",
            json!({"mappings": {"properties": {"query": {"type": "percolator"}, "who": {"type": "keyword"}}}}),
        ),
        (
            "/restricted",
            json!({"mappings": {"properties": {"ids": {"type": "keyword"}, "shape": {"type": "geo_shape"}, "who": {"type": "keyword"}}}}),
        ),
    ] {
        let (st, v) = server.call("admin", "PUT", idx, &body.to_string()).await;
        assert_eq!(st, 200, "{idx}: {v}");
    }
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/pub/_doc/1?refresh=true",
            &json!({"id": "d1"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/rules/_doc/r1?refresh=true",
            &json!({"query": {"term": {"who": "alice"}}, "who": "alice"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/restricted/_doc/s1?refresh=true",
            &json!({"ids": ["d1"], "who": "alice"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");

    server.add_user(
        "pub_only",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["pub", "rules"],
                "allowed_actions": ["read"]
            }]
        }),
    );

    let (st, res) = server
        .call(
            "pub_only",
            "POST",
            "/pub/_search",
            &json!({"query": {"terms": {"id": {"index": "restricted", "id": "s1", "path": "ids"}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 403, "terms lookup: {res}");

    let (st, res) = server
        .call(
            "pub_only",
            "POST",
            "/rules/_search",
            &json!({"query": {"percolate": {"field": "query", "index": "restricted", "id": "s1"}}})
                .to_string(),
        )
        .await;
    assert_eq!(st, 403, "percolate: {res}");

    let (st, res) = server
        .call(
            "pub_only",
            "POST",
            "/pub/_search",
            &json!({"query": {"geo_shape": {"loc": {"indexed_shape": {"index": "restricted", "id": "s1", "path": "shape"}}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 403, "indexed_shape: {res}");

    let (st, res) = server
        .call(
            "pub_only",
            "POST",
            "/pub/_search",
            &json!({"query": {"more_like_this": {"fields": ["id"], "like": [{"_index": "restricted", "_id": "s1"}], "min_term_freq": 1, "min_doc_freq": 1}}}).to_string(),
        )
        .await;
    assert_eq!(st, 403, "more_like_this: {res}");

    server.stop().await;
}

#[tokio::test]
async fn field_rules_cover_arrays_objects_null_flat_derived_alias_and_sort() {
    let server = SecuredServer::start().await;
    let mapping = json!({
        "mappings": {
            "derived": {
                "derived_secret": {"type": "keyword", "script": "emit('SECRET-' + params._source.id)"},
                "derived_card": {"type": "keyword", "script": "emit('4111-2222')"},
                "derived_who": {"type": "keyword", "script": "emit('ok-' + params._source.id)"}
            },
            "properties": {
                "id": {"type": "keyword"},
                "iban": {"type": "keyword"},
                "card": {"type": "keyword"},
                "cards": {"type": "keyword"},
                "nullable": {"type": "keyword"},
                "root_iban_alias": {"type": "alias", "path": "iban"},
                "root_card_alias": {"type": "alias", "path": "card"},
                "meta": {"type": "flat_object"},
                "memo": {"type": "text"},
                "pay": {
                    "type": "nested",
                    "properties": {
                        "who": {"type": "keyword"},
                        "iban": {"type": "keyword"},
                        "card": {"type": "keyword"},
                        "cards": {"type": "keyword"},
                        "nullable": {"type": "keyword"},
                        "iban_alias": {"type": "alias", "path": "pay.iban"},
                        "card_alias": {"type": "alias", "path": "pay.card"}
                    }
                }
            }
        }
    });
    let (st, v) = server
        .call("admin", "PUT", "/all", &mapping.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    let doc = json!({
        "id": "d1",
        "iban": "DE-ROOT",
        "card": "4222-3333",
        "cards": ["4111-2222", "5555-6666", Value::Null],
        "nullable": Value::Null,
        "meta": {"who": "public-flat", "iban": "DE-FLAT", "card": "4000-1111"},
        "memo": "hello card 4222-3333",
        "pay": [
            {"who": "alice", "iban": "DE-NEST", "card": "4111-2222", "cards": ["4111-2222", Value::Null], "nullable": Value::Null}
        ]
    });
    let (st, v) = server
        .call("admin", "PUT", "/all/_doc/1?refresh=true", &doc.to_string())
        .await;
    assert_eq!(st, 201, "{v}");

    server.add_user(
        "scoped",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opensearch/ppl"],
            "index_permissions": [{
                "index_patterns": ["all"],
                "fls": ["~iban", "~root_iban_alias", "~pay.iban_alias", "~meta.iban", "~derived_secret"],
                "masked_fields": [
                    "cards::sha256",
                    "nullable::redact",
                    "root_card_alias::redact",
                    "pay::/\\d{4}$/::****",
                    "pay.card_alias::redact",
                    "meta.card::redact",
                    "derived_card::redact"
                ],
                "allowed_actions": ["read"]
            }]
        }),
    );

    // Same short name: root `iban` hidden while `pay.iban` stays visible.
    let (st, res) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"query": {"nested": {"path": "pay", "query": {"match_all": {}}, "inner_hits": {"_source": true}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let root_src = &res["hits"]["hits"][0]["_source"];
    assert!(root_src.get("iban").is_none(), "{res}");
    assert_eq!(root_src["nullable"], Value::Null, "{res}");
    let nested_src = &res["hits"]["hits"][0]["inner_hits"]["pay"]["hits"]["hits"][0]["_source"];
    assert!(
        nested_src.is_object(),
        "nested _source must stay object: {res}"
    );
    assert_eq!(nested_src["iban"], "DE-NEST", "{res}");
    assert_eq!(nested_src["card"], "4111-****", "{res}");
    assert_eq!(
        nested_src["cards"],
        json!(["4111-****", Value::Null]),
        "{res}"
    );
    assert_eq!(nested_src["nullable"], Value::Null, "{res}");

    // Multi-valued keyword sort compares masked SHA-256 bytes, not unmasked ordinals.
    let (st, sorted) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"query": {"match_all": {}}, "sort": [{"cards": "asc"}]}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{sorted}");
    assert_eq!(
        sorted["hits"]["hits"][0]["sort"][0],
        "0c227d2d9301c809f72e20bd9de3cdf8f46a66eaaee83033af376803c6d88c00",
        "{sorted}"
    );

    // flat_object parent hidden when descendant is restricted; allowed sub-field still works.
    let (st, flat_q) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"query": {"term": {"meta": "DE-FLAT"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{flat_q}");
    assert_eq!(flat_q["hits"]["total"]["value"], 0, "{flat_q}");
    let (st, flat_who) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"query": {"term": {"meta.who": "public-flat"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{flat_who}");
    assert_eq!(flat_who["hits"]["total"]["value"], 1, "{flat_who}");

    // derived fields respect FLS and masking in fields and highlight.
    let (st, der) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({
                "query": {"match_all": {}},
                "fields": ["derived_secret", "derived_card", "derived_who"],
                "highlight": {"require_field_match": false, "highlight_query": {"match_all": {}}, "fields": {"derived_secret": {}, "derived_card": {}, "derived_who": {}}}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{der}");
    let der_fields = &der["hits"]["hits"][0]["fields"];
    assert!(der_fields.get("derived_secret").is_none(), "{der}");
    assert_eq!(der_fields["derived_card"], json!(["[REDACTED]"]), "{der}");
    assert_eq!(der_fields["derived_who"], json!(["ok-d1"]), "{der}");
    let der_hl = &der["hits"]["hits"][0]["highlight"];
    assert!(der_hl.get("derived_secret").is_none(), "{der}");
    assert!(der_hl.get("derived_card").is_none(), "{der}");

    // alias rules apply in queries and sort.
    for q in [
        json!({"query": {"term": {"root_iban_alias": "DE-ROOT"}}}),
        json!({"query": {"term": {"root_card_alias": "4222-3333"}}}),
        json!({"query": {"nested": {"path": "pay", "query": {"term": {"pay.iban_alias": "DE-NEST"}}}}}),
        json!({"query": {"nested": {"path": "pay", "query": {"term": {"pay.card_alias": "4111-2222"}}}}}),
    ] {
        let (st, r) = server
            .call("scoped", "POST", "/all/_search", &q.to_string())
            .await;
        assert_eq!(st, 200, "{q}: {r}");
        assert_eq!(r["hits"]["total"]["value"], 0, "{q}: {r}");
    }
    // An alias whose masking rule differs from its target behaves as hidden.
    let (st, r) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"query": {"match_all": {}}, "sort": [{"root_card_alias": "asc"}]}).to_string(),
        )
        .await;
    assert_eq!(st, 400, "{r}");
    assert!(
        r.to_string()
            .contains("No mapping found for [root_card_alias]"),
        "{r}"
    );

    // Hidden alias returns nothing in fields, docvalue_fields and terms aggs.
    let (st, r) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({
                "fields": ["root_card_alias"],
                "docvalue_fields": ["root_card_alias"],
                "aggs": {"t": {"terms": {"field": "root_card_alias"}}}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{r}");
    assert!(r["hits"]["hits"][0].get("fields").is_none(), "{r}");
    assert_eq!(r["aggregations"]["t"]["buckets"], json!([]), "{r}");

    // Collapse on a hidden alias refuses with 400 (no mapping found).
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/all/_doc/2?refresh=true",
            &json!({
                "id": "d2",
                "iban": "DE-ROOT-2",
                "card": "5555-6666",
                "cards": ["9999-0000"]
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, r) = server
        .call(
            "scoped",
            "POST",
            "/all/_search",
            &json!({"collapse": {"field": "root_card_alias"}}).to_string(),
        )
        .await;
    assert_eq!(st, 400, "{r}");
    assert!(
        r.to_string()
            .contains("no mapping found for `root_card_alias`"),
        "{r}"
    );

    // /_explain suppresses hidden field metadata.
    let (st, exp) = server
        .call(
            "scoped",
            "POST",
            "/all/_explain/1",
            &json!({"query": {"term": {"iban": "DE-ROOT"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{exp}");
    assert!(!exp.to_string().contains("DE-ROOT"), "{exp}");

    server.stop().await;
}

#[tokio::test]
async fn field_rules_second_review_surfaces() {
    let server = SecuredServer::start().await;
    let mapping = json!({
        "mappings": {
            "derived": {
                "d_obj": {
                    "type": "object",
                    "script": r#"emit('{"who":"alice","iban":"DE111","card":"4111-2222"}')"#
                },
                "d_date": {
                    "type": "date",
                    "format": "yyyy-MM-dd",
                    "script": "emit(1735689600000L)"
                },
                "d_geo": {
                    "type": "geo_point",
                    "script": "emit(41.0, 29.0)"
                },
                "d_lit": {
                    "type": "keyword",
                    "script": "emit('4111-2222')"
                }
            },
            "properties": {
                "id": {"type": "keyword"},
                "title": {"type": "text"},
                "note": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "card": {"type": "keyword"},
                "cards": {"type": "keyword"},
                "secret_memo": {"type": "text"},
                "secret_kw": {"type": "keyword"},
                "root_card_alias": {"type": "alias", "path": "card"},
                "meta": {"type": "flat_object"}
            }
        }
    });
    let (st, v) = server
        .call("admin", "PUT", "/idx_a", &mapping.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/idx_b",
            &json!({"mappings": {"properties": {"title": {"type": "text"}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/idx_a/_doc/1?refresh=true",
            &json!({
                "id": "1",
                "title": "hello",
                "note": "secret-note",
                "card": "4222-3333",
                "cards": ["4111-2222", "5555-6666"],
                "secret_memo": "hidden text",
                "secret_kw": "kw",
                "meta": {"who": "pub", "card": "4000-1111"}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/idx_b/_doc/1?refresh=true",
            &json!({"title": "hello"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");

    // Role with flat_object masking ONLY (no FLS exclusion) tests may_mask_descendant.
    server.add_user(
        "mask_only",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opensearch/ppl"],
            "index_permissions": [{
                "index_patterns": ["idx_a"],
                "masked_fields": [
                    "meta.card::redact",
                    "root_card_alias::redact",
                    "note.raw::redact",
                    "cards::redact",
                    "d_obj.card::redact",
                    "d_date::redact",
                    "d_geo::redact",
                    "d_lit::redact"
                ],
                "fls": ["~d_obj.iban", "~secret_memo", "~secret_kw"],
                "allowed_actions": ["read"]
            }, {
                "index_patterns": ["idx_b"],
                "allowed_actions": ["read", "indices:admin/validate/query"]
            }]
        }),
    );

    // flat_object root suppressed in explain and hidden in field_caps / mapping.
    let (st, exp) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_explain/1",
            &json!({"query": {"term": {"meta": "4000-1111"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{exp}");
    let desc = exp["explanation"]["description"].as_str().unwrap_or("");
    assert!(!exp.to_string().contains("4000-1111"), "{exp}");
    assert!(
        !desc.contains("no matching term"),
        "flat_object meta shows up in explain: {exp}"
    );
    let (st, caps) = server
        .call("mask_only", "GET", "/idx_a/_field_caps?fields=meta", "")
        .await;
    assert_eq!(st, 200, "{caps}");
    assert!(
        caps["fields"].get("meta").is_none(),
        "flat_object meta shows up in field_caps: {caps}"
    );
    let (st, fmap) = server
        .call("mask_only", "GET", "/idx_a/_mapping/field/meta", "")
        .await;
    assert_eq!(st, 200, "{fmap}");
    assert!(
        fmap["idx_a"]["mappings"].get("meta").is_none(),
        "flat_object meta shows up in _mapping/field: {fmap}"
    );

    // Masked alias and masked multi-field return masked values in `fields`, never plaintext.
    // `docvalue_fields` deduplicates redacted multi-valued keyword entries.
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"fields": ["root_card_alias", "note.raw"], "docvalue_fields": ["cards"]})
                .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let fields = &res["hits"]["hits"][0]["fields"];
    assert!(fields.get("root_card_alias").is_none(), "{res}");
    assert_eq!(fields["note.raw"], json!(["[REDACTED]"]), "{res}");
    assert_eq!(fields["cards"], json!(["[REDACTED]"]), "{res}");

    // Collapse on redacted multi-valued keyword succeeds without 500 error.
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"collapse": {"field": "cards"}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");

    // Derived object projected under Exclude; date and geo_point masked after formatting.
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"fields": ["d_obj", "d_date", "d_geo", "d_lit"]}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let f = &res["hits"]["hits"][0]["fields"];
    assert_eq!(f["d_date"], json!(["[REDACTED]"]), "{res}");
    assert_eq!(f["d_geo"], json!(["[REDACTED]"]), "{res}");
    assert_eq!(f["d_lit"], json!(["[REDACTED]"]), "{res}");
    let obj_raw = f["d_obj"][0].as_str().expect("projected d_obj json");
    let obj: Value = serde_json::from_str(obj_raw).expect("valid json");
    assert_eq!(obj["who"], "alice", "{obj}");
    assert!(obj.get("iban").is_none(), "iban shows up in d_obj: {obj}");
    assert_eq!(obj["card"], "[REDACTED]", "card shows up in d_obj: {obj}");

    // Literal-emitting derived field enforces mask on query/sort/agg/SQL.
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"query": {"term": {"d_lit": "4111-2222"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(
        res["hits"]["total"]["value"], 0,
        "raw derived literal matched: {res}"
    );
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"sort": [{"d_lit": "asc"}], "aggs": {"t": {"terms": {"field": "d_lit"}}}})
                .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(res["hits"]["hits"][0]["sort"][0], "[REDACTED]", "{res}");
    assert_eq!(
        res["aggregations"]["t"]["buckets"][0]["key"], "[REDACTED]",
        "{res}"
    );

    // Derived object works under FlsPolicy::Include(["d_obj.who"]).
    server.add_user(
        "include_d_obj",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["idx_a"],
                "fls": ["d_obj.who"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    let (st, res) = server
        .call(
            "include_d_obj",
            "POST",
            "/idx_a/_search",
            &json!({"query": {"term": {"d_obj.who": "alice"}}, "fields": ["d_obj.who", "d_obj"]})
                .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 1, "{res}");
    assert_eq!(
        res["hits"]["hits"][0]["fields"]["d_obj.who"],
        json!(["alice"]),
        "{res}"
    );
    let inc_obj: Value = serde_json::from_str(
        res["hits"]["hits"][0]["fields"]["d_obj"][0]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(inc_obj, json!({"who": "alice"}), "{res}");

    // Agg validation on FLS-hidden fields treats them as unmapped (200, not 400).
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_a/_search",
            &json!({"size": 0, "aggs": {"s": {"sum": {"field": "secret_kw"}}, "t": {"terms": {"field": "secret_memo"}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "a hidden field is treated as unmapped: {res}");

    // /_validate/query?explain=true on unrestricted idx_b is unaffected by rules on idx_a.
    let (st, res) = server
        .call(
            "mask_only",
            "POST",
            "/idx_b/_validate/query?explain=true",
            &json!({"query": {"term": {"title": "hello"}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let expl = res["explanations"][0]["explanation"].as_str().unwrap_or("");
    assert!(
        !expl.contains("suppressed by security policy"),
        "idx_b broken: {res}"
    );
    assert!(
        expl.contains("title:hello"),
        "idx_b unexpected explanation: {res}"
    );

    // Async search ownership check: empty backend roles or different effective rules return 404.
    server.add_user(
        "async_admin",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opendistro/asynchronous_search/submit",
                "cluster:admin/opendistro/asynchronous_search/get",
                "cluster:admin/opendistro/asynchronous_search/delete"
            ],
            "index_permissions": [{"index_patterns": ["idx_a"], "allowed_actions": ["read"]}]
        }),
    );
    server.add_user(
        "async_reader",
        json!({
            "cluster_permissions": [
                "cluster:admin/opendistro/asynchronous_search/get",
                "cluster:admin/opendistro/asynchronous_search/delete"
            ],
            "index_permissions": [{
                "index_patterns": ["idx_a"],
                "fls": ["~secret_kw"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    let (st, sub) = server
        .call(
            "async_admin",
            "POST",
            "/idx_a/_plugins/_asynchronous_search?wait_for_completion_timeout=10s&keep_on_completion=true",
            &json!({"query": {"match_all": {}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{sub}");
    let async_id = sub["id"].as_str().expect("async id");
    let (st, r) = server
        .call(
            "async_reader",
            "GET",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    assert_eq!(st, 404, "cross-user async GET must return 404: {r}");
    let (st, r) = server
        .call(
            "async_reader",
            "DELETE",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    assert_eq!(st, 404, "cross-user async DELETE must return 404: {r}");
    let (st, r) = server
        .call(
            "async_admin",
            "GET",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    assert_eq!(st, 200, "owner async GET must succeed: {r}");
    let (st, r) = server
        .call(
            "async_admin",
            "DELETE",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    assert_eq!(st, 200, "owner async DELETE must succeed: {r}");

    server.stop().await;
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
#[tokio::test]
async fn ltr_log_enforces_alias_field_rules() {
    let server = SecuredServer::start().await;
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/ltr_items",
            &json!({
                "mappings": {
                    "properties": {
                        "title": {"type": "text"},
                        "iban": {"type": "keyword"},
                        "card": {"type": "keyword"},
                        "iban_alias": {"type": "alias", "path": "iban"},
                        "card_alias": {"type": "alias", "path": "card"}
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/ltr_items/_doc/1?refresh=true",
            &json!({"title": "ok", "iban": "DE-SECRET", "card": "4111-2222"}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server.call("admin", "PUT", "/_ltr/s_alias", "{}").await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/_ltr/s_alias/_featureset/fs_alias",
            &json!({
                "featureset": {
                    "name": "fs_alias",
                    "features": [
                        {
                            "name": "iban_hit",
                            "params": [],
                            "template_language": "mustache",
                            "template": {"term": {"iban_alias": "DE-SECRET"}}
                        },
                        {
                            "name": "card_hit",
                            "params": [],
                            "template_language": "mustache",
                            "template": {"term": {"card_alias": "4111-2222"}}
                        }
                    ]
                }
            })
            .to_string(),
        )
        .await;
    assert!(st == 200 || st == 201, "{v}");
    server.add_user(
        "ltr_scoped",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/ltr/*"],
            "index_permissions": [{
                "index_patterns": ["ltr_items"],
                "fls": ["~iban_alias"],
                "masked_fields": ["card_alias::redact"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    server
        .store
        .upsert_resource(
            "internalusers",
            "ltr_scoped",
            json!({
                "password": "pw",
                "roles": ["ltr_scoped"],
                "backend_roles": ["ltr_scoped", "ltr_read_access"]
            }),
            "system",
        )
        .expect("grant ltr_read_access");
    let (st, resp) = server
        .call(
            "ltr_scoped",
            "POST",
            "/ltr_items/_search",
            &json!({
                "ext": {
                    "ltr_log": {
                        "log_specs": [{
                            "name": "log0",
                            "named_query": "q_alias",
                            "missing_as_zero": true
                        }]
                    }
                },
                "query": {
                    "bool": {
                        "must": [{"match_all": {}}],
                        "filter": [{
                            "sltr": {
                                "_name": "q_alias",
                                "store": "s_alias",
                                "featureset": "fs_alias",
                                "params": {}
                            }
                        }]
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{resp}");
    let entries = resp["hits"]["hits"][0]["fields"]["_ltrlog"][0]["log0"]
        .as_array()
        .expect("ltrlog entries");
    for entry in entries {
        assert_eq!(
            entry["value"],
            json!(0.0),
            "restricted alias matched in ltr_log: {resp}"
        );
    }
    server.stop().await;
}

#[tokio::test]
async fn can_match_respects_alias_bound_rules() {
    let server = SecuredServer::start().await;
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/real_ledger",
            &json!({
                "mappings": {"properties": {"secret_amt": {"type": "long"}}},
                "aliases": {"ledger_alias": {}}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/open_ledger",
            &json!({
                "mappings": {"properties": {"secret_amt": {"type": "long"}}}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/real_ledger/_doc/1?refresh=true",
            &json!({"secret_amt": 100}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    let (st, v) = server
        .call(
            "admin",
            "PUT",
            "/open_ledger/_doc/1?refresh=true",
            &json!({"secret_amt": 2000000}).to_string(),
        )
        .await;
    assert_eq!(st, 201, "{v}");
    // Attach FLS exclusively to the alias name, never to the concrete index name.
    server.add_user(
        "alias_rule_user",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [
                {
                    "index_patterns": ["ledger_alias"],
                    "fls": ["~secret_amt"],
                    "allowed_actions": ["read"]
                },
                {
                    "index_patterns": ["open_ledger"],
                    "allowed_actions": ["read"]
                }
            ]
        }),
    );
    let (st, resp) = server
        .call(
            "alias_rule_user",
            "POST",
            "/ledger_alias,open_ledger/_search?pre_filter_shard_size=1",
            &json!({"query": {"range": {"secret_amt": {"gt": 999999}}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{resp}");
    assert_eq!(
        resp["_shards"]["skipped"],
        json!(0),
        "alias-bound rule must prevent shard pruning via raw bounds: {resp}"
    );
    server.stop().await;
}

struct TwinNeuralProvider;

impl quorix_search::NeuralInferenceProvider for TwinNeuralProvider {
    fn embed_dense(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                if t.to_lowercase().contains("rust") {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                }
            })
            .collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        Ok(vec![1.0, 0.0])
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<std::collections::HashMap<String, f32>>> {
        Ok(texts
            .iter()
            .map(|_| {
                let mut m = std::collections::HashMap::new();
                m.insert("k".to_owned(), 2.0);
                m
            })
            .collect())
    }

    fn rerank(
        &self,
        _model_id: &str,
        _query: &str,
        documents: &[String],
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        Ok(vec![1.0; documents.len()])
    }

    fn generate_rag(
        &self,
        _model_id: &str,
        prompt: &str,
        _context_docs: &[String],
    ) -> quorix_common::QuorixResult<String> {
        Ok(prompt.to_owned())
    }
}

/// Differences expected between the rule-projected index and its physical twin, each tied to
/// documented OpenSearch 3.10.1 behavior.
const KNOWN_TWIN_DIFFS: &[(&str, &str)] = &[
    (
        "copy_to",
        "copy_to copies raw field values at index time; restricted users see raw copied text if the target field is allowed (same as OpenSearch 3.10.1).",
    ),
    (
        "script_raw_value_type",
        "A masked numeric field stays mapped as numeric and exposes no doc values while _source holds the masked string; this intentionally fails closed compared to OpenSearch 3.10.1, which does not mask numeric doc values.",
    ),
    (
        "alias_rule_mismatch",
        "An alias whose masking rule differs from its target is treated as hidden rather than combining masks; collapse with inner_hits on a masked field is refused with 400.",
    ),
];

fn normalize_twin_value(val: &mut Value, index_name: &str, sibling: Option<&str>) {
    match val {
        Value::String(s) => {
            if s == index_name {
                *s = "TWIN".to_owned();
            } else if s.contains(index_name) {
                *s = s.replace(index_name, "TWIN");
            }
            if let Some(sib) = sibling
                && s.contains(sib)
            {
                *s = s.replace(sib, "SIB");
            }
        }
        Value::Array(arr) => {
            for item in arr {
                normalize_twin_value(item, index_name, sibling);
            }
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                if matches!(
                    k.as_str(),
                    "took"
                        | "index_uuid"
                        | "_scroll_id"
                        | "pit_id"
                        | "time_in_nanos"
                        | "rewrite_time"
                        | "expiration_time_in_millis"
                        | "start_time_in_millis"
                ) {
                    continue;
                }
                let nk = if k == index_name {
                    "TWIN".to_owned()
                } else if sibling == Some(k.as_str()) {
                    "SIB".to_owned()
                } else {
                    k
                };
                normalize_twin_value(&mut v, index_name, sibling);
                map.insert(nk, v);
            }
            if map.contains_key("response") && map.contains_key("state") {
                map.remove("id");
            }
            if let Some(Value::Object(bd)) = map.get_mut("breakdown") {
                for v in bd.values_mut() {
                    if v.is_number() {
                        *v = json!(0);
                    }
                }
            }
            if let Some(Value::Object(shards)) = map.get_mut("_shards") {
                shards.remove("failures");
            }
        }
        _ => {}
    }
}

fn twin_query_case(name: &str, restricted_mode: bool) -> Option<Value> {
    let field_kw = "tag";
    let body = match name {
        "match_all" => json!({"match_all": {}}),
        "match_none" => json!({"match_none": {}}),
        "term" => json!({"term": {"title": "rust"}}),
        "terms" => json!({"terms": {field_kw: ["one", "two"]}}),
        "ids" => json!({"ids": {"values": ["1", "2"]}}),
        "exists" => json!({"exists": {"field": "secret_*"}}),
        "prefix" => json!({"prefix": {"tag": "t"}}),
        "range" => json!({"range": {"amount": {"gte": 15, "lte": 35}}}),
        "terms_set" => {
            json!({"terms_set": {"tag": {"terms": ["one", "two"], "minimum_should_match_script": {"source": "1"}}}})
        }
        "wildcard" => json!({"wildcard": {"tag": "o*"}}),
        "regexp" => json!({"regexp": {"tag": "o.*"}}),
        "fuzzy" => json!({"fuzzy": {"tag": {"value": "onx", "fuzziness": 1}}}),
        "match" => json!({"match": {"title": "rust search"}}),
        "match_phrase" => json!({"match_phrase": {"title": "rust search"}}),
        "match_phrase_prefix" => json!({"match_phrase_prefix": {"title": "rust sea"}}),
        "match_bool_prefix" => json!({"match_bool_prefix": {"title": "rust sea"}}),
        "multi_match" => json!({"multi_match": {"query": "rust", "fields": ["title", "secret_*"]}}),
        "combined_fields" => {
            json!({"combined_fields": {"query": "rust", "fields": ["title", "body"]}})
        }
        "common" => json!({"common": {"title": {"query": "rust search"}}}),
        "query_string" => {
            json!({"query_string": {"query": "rust OR s1", "fields": ["title", "secret_*"]}})
        }
        "simple_query_string" => {
            json!({"simple_query_string": {"query": "rust", "fields": ["title", "secret_*"]}})
        }
        "intervals" => json!({"intervals": {"title": {"match": {"query": "rust"}}}}),
        "geo_bounding_box" => {
            json!({"geo_bounding_box": {"loc": {"top_left": {"lat": 42.0, "lon": 28.0}, "bottom_right": {"lat": 40.0, "lon": 30.0}}}})
        }
        "geo_distance" => {
            json!({"geo_distance": {"distance": "50km", "loc": {"lat": 41.0, "lon": 29.0}}})
        }
        "geo_polygon" => {
            json!({"geo_polygon": {"loc": {"points": [{"lat": 40.0, "lon": 28.0}, {"lat": 42.0, "lon": 28.0}, {"lat": 42.0, "lon": 30.0}, {"lat": 40.0, "lon": 30.0}]}}})
        }
        "geo_grid" => json!({"geo_grid": {"loc": {"geohash": "sx"}}}),
        "geo_shape" => {
            json!({"geo_shape": {"gs": {"shape": {"type": "envelope", "coordinates": [[28.0, 42.0], [30.0, 40.0]]}, "relation": "intersects"}}})
        }
        "shape" => {
            json!({"shape": {"xs": {"shape": {"type": "envelope", "coordinates": [[0.0, 10.0], [10.0, 0.0]]}, "relation": "intersects"}}})
        }
        "xy_shape" => {
            json!({"xy_shape": {"xs": {"shape": {"type": "envelope", "coordinates": [[0.0, 10.0], [10.0, 0.0]]}, "relation": "intersects"}}})
        }
        "span_term" => json!({"span_term": {"title": "rust"}}),
        "span_near" => {
            json!({"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}})
        }
        "span_or" => {
            json!({"span_or": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "query"}}]}})
        }
        "span_not" => {
            json!({"span_not": {"include": {"span_term": {"title": "rust"}}, "exclude": {"span_term": {"title": "index"}}}})
        }
        "span_first" => {
            json!({"span_first": {"match": {"span_term": {"title": "rust"}}, "end": 1}})
        }
        "span_multi" => json!({"span_multi": {"match": {"prefix": {"title": "r"}}}}),
        "span_containing" => {
            json!({"span_containing": {"little": {"span_term": {"title": "rust"}}, "big": {"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}}}})
        }
        "span_within" => {
            json!({"span_within": {"little": {"span_term": {"title": "rust"}}, "big": {"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}}}})
        }
        "span_field_masking" | "field_masking_span" => {
            if restricted_mode {
                json!({"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_field_masking": {"field": "secret_kw", "query": {"span_term": {"title": "rust"}}}}], "slop": 0, "in_order": false}})
            } else {
                json!({"match_none": {}})
            }
        }
        "bool" => {
            json!({"bool": {"must": [{"match": {"title": "rust"}}], "filter": [{"range": {"amount": {"gte": 10}}}]}})
        }
        "constant_score" => {
            json!({"constant_score": {"filter": {"term": {"tag": "one"}}, "boost": 2.0}})
        }
        "boosting" => {
            json!({"boosting": {"positive": {"match": {"title": "rust"}}, "negative": {"match": {"title": "index"}}, "negative_boost": 0.5}})
        }
        "dis_max" => {
            json!({"dis_max": {"queries": [{"match": {"title": "rust"}}, {"term": {"tag": "one"}}]}})
        }
        "function_score" => {
            json!({"function_score": {"query": {"match_all": {}}, "functions": [{"random_score": {"seed": 7, "field": "tag"}}]}})
        }
        "more_like_this" => {
            json!({"more_like_this": {"fields": ["title"], "like": [{"_id": "1"}]}})
        }
        "pinned" => json!({"pinned": {"ids": ["2"], "organic": {"match": {"title": "rust"}}}}),
        "distance_feature" => {
            json!({"distance_feature": {"field": "ts", "origin": "2024-01-02T00:00:00Z", "pivot": "1d"}})
        }
        "rank_feature" => json!({"rank_feature": {"field": "rf"}}),
        "rank_features" => json!({"rank_features": {"field": "rfs"}}),
        "nested" => {
            json!({"nested": {"path": "nested_items", "query": {"term": {"nested_items.name": "item1"}}}})
        }
        "hybrid" => {
            json!({"hybrid": {"queries": [{"match": {"title": "rust"}}, {"term": {"tag": "one"}}]}})
        }
        "script" => json!({"script": {"script": {"source": "doc['amount'].value >= 20"}}}),
        "script_score" => {
            json!({"script_score": {"query": {"match_all": {}}, "script": {"source": "doc['amount'].value"}}})
        }
        "wrapper" => json!({"wrapper": {"query": base64_encode(br#"{"term":{"tag":"one"}}"#)}}),
        "knn" => json!({"knn": {"vec": {"vector": [1.0, 0.0], "k": 2}}}),
        "neural" => {
            json!({"neural": {"vec": {"query_text": "rust", "model_id": "twin-stub", "k": 2}}})
        }
        "neural_sparse" => json!({"neural_sparse": {"rfs": {"query_tokens": {"k": 2.0}}}}),
        // Run against dedicated join / LTR twin indices below.
        "has_child" | "has_parent" | "parent_id" | "sltr" => {
            return None;
        }
        other => panic!("missing twin-index test case for query [{other}]"),
    };
    Some(body)
}

fn twin_agg_case(name: &str) -> Option<Value> {
    let body = match name {
        "avg" => json!({"a": {"avg": {"field": "amount"}}}),
        "sum" => json!({"a": {"sum": {"field": "amount"}}}),
        "min" => json!({"a": {"min": {"field": "amount"}}}),
        "max" => json!({"a": {"max": {"field": "amount"}}}),
        "value_count" => json!({"a": {"value_count": {"field": "amount"}}}),
        "stats" => json!({"a": {"stats": {"field": "amount"}}}),
        "extended_stats" => json!({"a": {"extended_stats": {"field": "amount"}}}),
        "weighted_avg" => {
            json!({"a": {"weighted_avg": {"value": {"field": "amount"}, "weight": {"field": "amount"}}}})
        }
        "cardinality" => json!({"a": {"cardinality": {"field": "tag"}}}),
        "percentiles" => json!({"a": {"percentiles": {"field": "amount", "percents": [50, 95]}}}),
        "percentile_ranks" => {
            json!({"a": {"percentile_ranks": {"field": "amount", "values": [20]}}})
        }
        "top_hits" => json!({"a": {"top_hits": {"size": 2, "sort": [{"amount": "asc"}]}}}),
        "top_metrics" => {
            json!({"a": {"top_metrics": {"metrics": {"field": "amount"}, "sort": {"amount": "asc"}}}})
        }
        "geo_bounds" => json!({"a": {"geo_bounds": {"field": "loc"}}}),
        "geo_centroid" => json!({"a": {"geo_centroid": {"field": "loc"}}}),
        "matrix_stats" => json!({"a": {"matrix_stats": {"fields": ["amount"]}}}),
        "median_absolute_deviation" => {
            json!({"a": {"median_absolute_deviation": {"field": "amount"}}})
        }
        "variable_width_histogram" => {
            json!({"a": {"variable_width_histogram": {"field": "amount", "buckets": 2}}})
        }
        "terms" => json!({"a": {"terms": {"field": "tag", "min_doc_count": 0}}}),
        "multi_terms" => {
            json!({"a": {"multi_terms": {"terms": [{"field": "tag"}, {"field": "code"}]}}})
        }
        "rare_terms" => json!({"a": {"rare_terms": {"field": "tag", "max_doc_count": 2}}}),
        "significant_terms" => json!({"a": {"significant_terms": {"field": "tag"}}}),
        "significant_text" => json!({"a": {"significant_text": {"field": "title"}}}),
        "adjacency_matrix" => {
            json!({"a": {"adjacency_matrix": {"filters": {"r": {"match": {"title": "rust"}}, "s": {"match": {"title": "search"}}}}}})
        }
        "histogram" => json!({"a": {"histogram": {"field": "amount", "interval": 10}}}),
        "date_histogram" => {
            json!({"a": {"date_histogram": {"field": "ts", "calendar_interval": "day"}}})
        }
        "auto_date_histogram" => {
            json!({"a": {"auto_date_histogram": {"field": "ts", "buckets": 2}}})
        }
        "range" => {
            json!({"a": {"range": {"field": "amount", "ranges": [{"to": 25}, {"from": 25}]}}})
        }
        "date_range" => {
            json!({"a": {"date_range": {"field": "ts", "ranges": [{"to": "2024-01-03T00:00:00Z"}]}}})
        }
        "ip_range" => json!({"a": {"ip_range": {"field": "ip", "ranges": [{"to": "10.0.0.3"}]}}}),
        "composite" => {
            json!({"a": {"composite": {"sources": [{"t": {"terms": {"field": "tag"}}}]}}})
        }
        "filter" => json!({"a": {"filter": {"term": {"tag": "one"}}}}),
        "filters" => json!({"a": {"filters": {"filters": {"one": {"term": {"tag": "one"}}}}}}),
        "missing" => json!({"a": {"missing": {"field": "secret_kw"}}}),
        "global" => json!({"a": {"global": {}}}),
        "sampler" => {
            json!({"a": {"sampler": {"shard_size": 10}, "aggs": {"t": {"terms": {"field": "tag"}}}}})
        }
        "diversified_sampler" => {
            json!({"a": {"diversified_sampler": {"field": "code"}, "aggs": {"c": {"value_count": {"field": "amount"}}}}})
        }
        "geo_distance" => {
            json!({"a": {"geo_distance": {"field": "loc", "origin": "41.0,29.0", "ranges": [{"to": 20000}]}}})
        }
        "geohash_grid" => json!({"a": {"geohash_grid": {"field": "loc", "precision": 4}}}),
        "geotile_grid" => json!({"a": {"geotile_grid": {"field": "loc", "precision": 5}}}),
        "geohex_grid" => json!({"a": {"geohex_grid": {"field": "loc", "precision": 3}}}),
        "nested" => {
            json!({"a": {"nested": {"path": "nested_items"}, "aggs": {"n": {"terms": {"field": "nested_items.name"}}}}})
        }
        "reverse_nested" => {
            json!({"a": {"nested": {"path": "nested_items"}, "aggs": {"r": {"reverse_nested": {}}}}})
        }
        "avg_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"avg_bucket": {"buckets_path": "h>s"}}})
        }
        "sum_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"sum_bucket": {"buckets_path": "h>s"}}})
        }
        "min_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"min_bucket": {"buckets_path": "h>s"}}})
        }
        "max_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"max_bucket": {"buckets_path": "h>s"}}})
        }
        "stats_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"stats_bucket": {"buckets_path": "h>s"}}})
        }
        "extended_stats_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"extended_stats_bucket": {"buckets_path": "h>s"}}})
        }
        "percentiles_bucket" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"percentiles_bucket": {"buckets_path": "h>s", "percents": [50]}}})
        }
        "bucket_sort" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"bs": {"bucket_sort": {"size": 2}}}}})
        }
        "cumulative_sum" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"cumulative_sum": {"buckets_path": "s"}}}}})
        }
        "derivative" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"derivative": {"buckets_path": "s"}}}}})
        }
        "serial_diff" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"serial_diff": {"buckets_path": "s", "lag": 1}}}}})
        }
        "moving_fn" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"moving_fn": {"buckets_path": "s", "window": 2, "script": "MovingFunctions.sum(values)"}}}}})
        }
        "moving_avg" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"moving_avg": {"buckets_path": "s", "window": 2}}}}})
        }
        "bucket_script" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"bucket_script": {"buckets_path": {"v": "s"}, "script": "params.v * 2"}}}}})
        }
        "bucket_selector" => {
            json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"bucket_selector": {"buckets_path": {"v": "s"}, "script": "params.v >= 20"}}}}})
        }
        "scripted_metric" => {
            json!({"a": {"scripted_metric": {"init_script": "state.c = 0", "map_script": "state.c += 1", "combine_script": "return state.c", "reduce_script": "long t = 0; for (x in states) { t += x; } return t"}}})
        }
        // `children` and `parent` run against the dedicated join twin indices below.
        "children" | "parent" => return None,
        // `multivalue_doc_count` is only listed in field_names.rs / node_aggregations.rs; parse_agg_spec has no match arm for it.
        "multivalue_doc_count" => return None,
        other => panic!("missing twin-index test case for aggregation [{other}]"),
    };
    Some(body)
}

#[tokio::test]
async fn twin_index_equivalence_single_node() {
    let server = SecuredServer::start().await;
    server
        .engine
        .set_neural_provider(Arc::new(TwinNeuralProvider));
    let sha =
        quorix_search::source_filter::doc_value_mask(&quorix_common::MaskingAlgorithm::Sha256Hash)
            .expect("sha256 mask");
    let mask_sha = |s: &str| String::from_utf8(sha(s.as_bytes())).expect("utf8");
    let regex_card = |s: &str| format!("XXXX-{}", &s[5..]);

    let mapping_a = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "body": {"type": "text"},
                "tag": {"type": "keyword"},
                "code": {"type": "keyword"},
                "code_alias": {"type": "alias", "path": "code"},
                "secret_kw": {"type": "keyword"},
                "secret_alias": {"type": "alias", "path": "secret_kw"},
                "card": {"type": "keyword"},
                "card_strict_alias": {"type": "alias", "path": "card"},
                "ssn": {"type": "keyword"},
                "secret_num": {"type": "long"},
                "amount": {"type": "long"},
                "ts": {"type": "date"},
                "ip": {"type": "ip"},
                "loc": {"type": "geo_point"},
                "gs": {"type": "geo_shape"},
                "secret_gs": {"type": "geo_shape"},
                "xs": {"type": "xy_shape"},
                "secret_xs": {"type": "xy_shape"},
                "vec": {"type": "knn_vector", "dimension": 2},
                "secret_vec": {"type": "knn_vector", "dimension": 2},
                "const_kw": {"type": "constant_keyword", "value": "prod"},
                "secret_obj": {"properties": {"env": {"type": "constant_keyword", "value": "prod"}, "note": {"type": "text"}}},
                "labels": {"type": "flat_object"},
                "meta": {"type": "flat_object"},
                "nested_items": {"type": "nested", "properties": {"name": {"type": "keyword"}, "secret": {"type": "keyword"}}},
                "obj": {"properties": {"pub_val": {"type": "keyword"}, "priv_val": {"type": "keyword"}}},
                "comp": {"type": "completion"},
                "secret_comp": {"type": "completion"},
                "rf": {"type": "rank_feature"},
                "rfs": {"type": "rank_features"},
                "secret_rfs": {"type": "rank_features"},
                "visible": {"type": "keyword"}
            }
        }
    });
    let mapping_b = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "body": {"type": "text"},
                "tag": {"type": "keyword"},
                "code": {"type": "keyword"},
                "card": {"type": "keyword"},
                "ssn": {"type": "keyword"},
                "amount": {"type": "long"},
                "ts": {"type": "date"},
                "ip": {"type": "ip"},
                "loc": {"type": "geo_point"},
                "gs": {"type": "geo_shape"},
                "xs": {"type": "xy_shape"},
                "vec": {"type": "knn_vector", "dimension": 2},
                "const_kw": {"type": "constant_keyword", "value": "prod"},
                "labels": {"type": "flat_object"},
                "nested_items": {"type": "nested", "properties": {"name": {"type": "keyword"}}},
                "obj": {"properties": {"pub_val": {"type": "keyword"}}},
                "comp": {"type": "completion"},
                "rf": {"type": "rank_feature"},
                "rfs": {"type": "rank_features"},
                "visible": {"type": "keyword"}
            }
        }
    });
    let mapping_pub = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {"title": {"type": "text"}, "tag": {"type": "keyword"}, "amount": {"type": "long"}}}
    });

    for (idx, body) in [
        ("/twin_a", &mapping_a),
        ("/twin_b", &mapping_b),
        ("/twin_pub", &mapping_pub),
    ] {
        let (st, v) = server.call("admin", "PUT", idx, &body.to_string()).await;
        assert_eq!(st, 200, "{idx}: {v}");
    }

    let raw_docs = [
        (
            "1",
            "rust search engine",
            "alpha beta gamma",
            json!(["one", "two"]),
            "G1",
            "s1",
            "4111-1111",
            "111-11-1111",
            901,
            10,
            "2024-01-01T00:00:00Z",
            "10.0.0.1",
            json!({"lat": 41.0, "lon": 29.0}),
            "prod",
            "core",
            "item1",
            "ns1",
            "p1",
            "x1",
            "rust",
            "h1",
            1.5,
            2.0,
            "yes",
        ),
        (
            "2",
            "rust distributed search",
            "alpha delta epsilon",
            json!(["two", "three"]),
            "G1",
            "s2",
            "4222-2222",
            "222-22-2222",
            902,
            20,
            "2024-01-02T00:00:00Z",
            "10.0.0.2",
            json!({"lat": 41.1, "lon": 29.1}),
            "dev",
            "core",
            "item2",
            "ns2",
            "p2",
            "x2",
            "search",
            "h2",
            2.5,
            3.0,
            "yes",
        ),
        (
            "3",
            "opensearch query dsl",
            "beta zeta eta",
            json!(["one"]),
            "G2",
            "s3",
            "4333-3333",
            "333-33-3333",
            903,
            30,
            "2024-01-03T00:00:00Z",
            "10.0.0.3",
            json!({"lat": 41.2, "lon": 29.2}),
            "prod",
            "search",
            "item3",
            "ns3",
            "p3",
            "x3",
            "query",
            "h3",
            3.5,
            4.0,
            "no",
        ),
        (
            "4",
            "engine rust index",
            "gamma theta iota",
            json!(["three"]),
            "G2",
            "s4",
            "4444-4444",
            "444-44-4444",
            904,
            40,
            "2024-01-04T00:00:00Z",
            "10.0.0.4",
            json!({"lat": 41.3, "lon": 29.3}),
            "staging",
            "idx",
            "item4",
            "ns4",
            "p4",
            "x4",
            "index",
            "h4",
            4.5,
            5.0,
            "yes",
        ),
    ];
    for d in &raw_docs {
        let vec_val = if d.1.contains("rust") {
            json!([1.0, 0.0])
        } else {
            json!([0.0, 1.0])
        };
        let gs_val = json!({"type": "point", "coordinates": [29.0, 41.0]});
        let xs_val = json!({"type": "point", "coordinates": [5.0, 5.0]});
        let doc_a = json!({
            "title": d.1, "body": d.2, "tag": d.3, "code": d.4,
            "secret_kw": d.5, "card": d.6, "ssn": d.7, "secret_num": d.8,
            "amount": d.9, "ts": d.10, "ip": d.11, "loc": d.12,
            "gs": gs_val, "secret_gs": gs_val,
            "xs": xs_val, "secret_xs": xs_val,
            "vec": vec_val, "secret_vec": vec_val,
            "const_kw": "prod",
            "secret_obj": {"env": "prod", "note": "hidden"},
            "labels": {"env": d.13, "team": d.14},
            "meta": {"who": "ok", "card": "4000-1"},
            "nested_items": [{"name": d.15, "secret": d.16}],
            "obj": {"pub_val": d.17, "priv_val": d.18},
            "comp": {"input": [d.19]},
            "secret_comp": {"input": [d.20]},
            "rf": d.21, "rfs": {"k": d.22}, "secret_rfs": {"k": d.22}, "visible": d.23
        });
        let doc_b = json!({
            "title": d.1, "body": d.2, "tag": d.3, "code": "[REDACTED]",
            "card": regex_card(d.6), "ssn": mask_sha(d.7),
            "amount": d.9, "ts": d.10, "ip": d.11, "loc": d.12,
            "gs": gs_val, "xs": xs_val, "vec": vec_val,
            "const_kw": "prod",
            "labels": {"env": d.13, "team": d.14},
            "nested_items": [{"name": d.15}],
            "obj": {"pub_val": d.17},
            "comp": {"input": [d.19]},
            "rf": d.21, "rfs": {"k": d.22}, "visible": d.23
        });
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_a/_doc/{}?refresh=true", d.0),
                &doc_a.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_b/_doc/{}?refresh=true", d.0),
                &doc_b.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_pub/_doc/{}?refresh=true", d.0),
                &json!({"title": "pub rust", "tag": "pub", "amount": d.9}).to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }

    server.add_user(
        "twin_user",
        json!({
            "cluster_permissions": [
                "cluster_composite_ops",
                "cluster:admin/opendistro/asynchronous_search/*",
                "cluster:admin/opensearch/ppl"
            ],
            "index_permissions": [
                {
                    "index_patterns": ["twin_a"],
                    "fls": ["~secret_*", "~meta", "~nested_items.secret", "~obj.priv_val"],
                    "masked_fields": ["code::redact", "card::/^\\d{4}-/::XXXX-", "card_strict_alias::redact", "ssn::sha256"],
                    "allowed_actions": ["read", "indices:admin/validate/query", "indices:admin/mappings/get", "indices:data/read/field_caps", "indices:data/read/tv", "indices:data/read/pit", "indices:data/read/scroll"]
                },
                {
                    "index_patterns": ["twin_pub"],
                    "allowed_actions": ["read", "indices:admin/validate/query", "indices:admin/mappings/get", "indices:data/read/field_caps"]
                }
            ]
        }),
    );

    let mut cases = 0usize;
    let mut diffs = Vec::new();
    let check = |label: &str,
                 st_a: u16,
                 mut res_a: Value,
                 st_b: u16,
                 mut res_b: Value,
                 diffs: &mut Vec<String>| {
        normalize_twin_value(&mut res_a, "twin_a", Some("twin_pub"));
        normalize_twin_value(&mut res_b, "twin_b", Some("twin_pub"));
        if matches!(label, "wildcard_docvalue_fields" | "wildcard_fields") {
            // See KNOWN_TWIN_DIFFS["alias_stricter_mask"].
            for resp in [&mut res_a, &mut res_b] {
                if let Some(hits) = resp["hits"]["hits"].as_array_mut() {
                    for hit in hits {
                        if let Some(fields) = hit["fields"].as_object_mut() {
                            fields.remove("card_strict_alias");
                        }
                    }
                }
            }
        }
        if st_a != st_b || res_a != res_b {
            diffs.push(format!(
                "[{label}] status {st_a} vs {st_b}\n  A={res_a}\n  B={res_b}"
            ));
        }
    };

    // Every query name known to the query parser.
    for &name in quorix_query::QUERY_NAMES {
        let Some(query) = twin_query_case(name, true) else {
            continue;
        };
        let req = json!({"query": query, "sort": ["_doc"]}).to_string();
        let (sa, ra) = server
            .call("twin_user", "POST", "/twin_a/_search", &req)
            .await;
        let (sb, rb) = server.call("admin", "POST", "/twin_b/_search", &req).await;
        check(&format!("query:{name}"), sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Every aggregation name known to the aggregation parser.
    for &name in quorix_agg::AGGREGATION_TYPES {
        let Some(aggs) = twin_agg_case(name) else {
            continue;
        };
        let req = json!({"size": 0, "aggs": aggs}).to_string();
        let (sa, ra) = server
            .call("twin_user", "POST", "/twin_a/_search", &req)
            .await;
        let (sb, rb) = server.call("admin", "POST", "/twin_b/_search", &req).await;
        check(&format!("agg:{name}"), sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Surface checks: wildcard fields, sort, search_after, rescore, explain, validate, profile, suggest, mapping, field_caps, count, get, mget, _source, msearch, scroll, PIT, termvectors, SQL, PPL.
    let surface_requests: Vec<(&str, &str, &str, Value)> = vec![
        (
            "wildcard_docvalue_fields",
            "POST",
            "/_search",
            json!({"docvalue_fields": ["*"], "sort": ["_doc"]}),
        ),
        (
            "wildcard_fields",
            "POST",
            "/_search",
            json!({"fields": ["*"], "sort": ["_doc"]}),
        ),
        (
            "wildcard_stored_fields",
            "POST",
            "/_search",
            json!({"stored_fields": ["_source"], "sort": ["_doc"]}),
        ),
        (
            "wildcard_highlight",
            "POST",
            "/_search",
            json!({"query": {"match": {"title": "rust"}}, "highlight": {"fields": {"*": {}}}, "sort": ["_doc"]}),
        ),
        (
            "sort_amount",
            "POST",
            "/_search",
            json!({"sort": [{"amount": "desc"}]}),
        ),
        (
            "search_after",
            "POST",
            "/_search",
            json!({"size": 2, "sort": [{"amount": "asc"}], "search_after": [10]}),
        ),
        (
            "rescore",
            "POST",
            "/_search",
            json!({"query": {"match": {"title": "rust"}}, "rescore": {"query": {"rescore_query": {"match": {"body": "alpha"}}}}}),
        ),
        (
            "explain",
            "POST",
            "/_search",
            json!({"query": {"match": {"title": "rust"}}, "explain": true, "sort": ["_doc"]}),
        ),
        (
            "validate_explain",
            "POST",
            "/_validate/query?explain=true",
            json!({"query": {"term": {"secret_kw": "s1"}}}),
        ),
        (
            "profile",
            "POST",
            "/_search",
            json!({"query": {"range": {"secret_num": {"gte": 1}}}, "profile": true}),
        ),
        (
            "suggest_term_hidden",
            "POST",
            "/_search",
            json!({"suggest": {"s": {"text": "s1", "term": {"field": "secret_kw"}}}}),
        ),
        (
            "suggest_comp_hidden",
            "POST",
            "/_search",
            json!({"suggest": {"s": {"prefix": "h", "completion": {"field": "secret_comp"}}}}),
        ),
        (
            "suggest_multi_pub",
            "POST",
            "/_search",
            json!({"suggest": {"s": {"text": "ru", "term": {"field": "title"}}}}),
        ),
        (
            "flat_object_disjoint_root",
            "POST",
            "/_search",
            json!({"query": {"term": {"labels": "prod"}}, "sort": ["_doc"]}),
        ),
        (
            "exists_secret_obj_const",
            "POST",
            "/_search",
            json!({"query": {"exists": {"field": "secret_obj"}}}),
        ),
        (
            "exists_secret_alias_wild",
            "POST",
            "/_search",
            json!({"query": {"exists": {"field": "secret_*"}}}),
        ),
        (
            "collapse_masked_code_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "code"}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "collapse_masked_hash_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "ssn"}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "collapse_masked_regex_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "card"}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "hidden_geo_shape",
            "POST",
            "/_search",
            json!({"query": {"geo_shape": {"secret_gs": {"shape": {"type": "envelope", "coordinates": [[28.0, 42.0], [30.0, 40.0]]}, "relation": "intersects"}}}}),
        ),
        (
            "hidden_xy_shape",
            "POST",
            "/_search",
            json!({"query": {"xy_shape": {"secret_xs": {"shape": {"type": "envelope", "coordinates": [[0.0, 10.0], [10.0, 0.0]]}, "relation": "intersects"}}}}),
        ),
        (
            "hidden_knn",
            "POST",
            "/_search",
            json!({"query": {"knn": {"secret_vec": {"vector": [1.0, 0.0], "k": 2}}}}),
        ),
        (
            "hidden_neural",
            "POST",
            "/_search",
            json!({"query": {"neural": {"secret_vec": {"query_text": "rust", "model_id": "twin-stub", "k": 2}}}}),
        ),
        (
            "hidden_neural_sparse",
            "POST",
            "/_search",
            json!({"query": {"neural_sparse": {"secret_rfs": {"query_tokens": {"k": 2.0}}}}}),
        ),
        (
            "mlt_same_index_no_get",
            "POST",
            "/_search",
            json!({"query": {"more_like_this": {"fields": ["title"], "like": [{"_index": "PLACEHOLDER", "_id": "1"}]}}}),
        ),
        ("field_caps", "GET", "/_field_caps?fields=*", Value::Null),
        ("mapping", "GET", "/_mapping", Value::Null),
        (
            "count",
            "POST",
            "/_count",
            json!({"query": {"match_all": {}}}),
        ),
        ("get_doc", "GET", "/_doc/1", Value::Null),
        ("source_doc", "GET", "/_source/1", Value::Null),
        ("mget", "POST", "/_mget", json!({"ids": ["1", "2"]})),
        ("termvectors", "GET", "/_termvectors/1", Value::Null),
    ];
    for (label, method, suffix, mut body) in surface_requests {
        let (path_a, path_b, body_a, body_b) = if label == "suggest_multi_pub" {
            (
                "/twin_a,twin_pub/_search".to_owned(),
                "/twin_b,twin_pub/_search".to_owned(),
                body.to_string(),
                body.to_string(),
            )
        } else if label == "mlt_same_index_no_get" {
            let mut b = body.clone();
            body["query"]["more_like_this"]["like"][0]["_index"] = json!("twin_a");
            b["query"]["more_like_this"]["like"][0]["_index"] = json!("twin_b");
            (
                format!("/twin_a{suffix}"),
                format!("/twin_b{suffix}"),
                body.to_string(),
                b.to_string(),
            )
        } else {
            let s = if body.is_null() {
                String::new()
            } else {
                body.to_string()
            };
            (
                format!("/twin_a{suffix}"),
                format!("/twin_b{suffix}"),
                s.clone(),
                s,
            )
        };
        let (sa, ra) = server.call("twin_user", method, &path_a, &body_a).await;
        let (sb, rb) = server.call("admin", method, &path_b, &body_b).await;
        check(label, sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Collapse with inner_hits on a masked field must be refused with 400.
    for f in ["code", "ssn", "card"] {
        let (st, res) = server
            .call(
                "twin_user",
                "POST",
                "/twin_a/_search",
                &json!({"collapse": {"field": f, "inner_hits": {"name": "grp", "size": 5}}, "sort": [{"amount": "asc"}]}).to_string(),
            )
            .await;
        assert_eq!(st, 400, "{f}: {res}");
        assert!(
            res.to_string()
                .contains("collapse with inner_hits is not supported on a masked field"),
            "{f}: {res}"
        );
        cases += 1;
    }

    // Two different masks on source field (`card` regex) and its alias (`card_strict_alias` redact)
    // hide the alias completely.
    let (st, res) = server
        .call(
            "twin_user",
            "POST",
            "/twin_a/_search",
            &json!({"fields": ["card", "card_strict_alias"], "sort": ["_doc"]}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    assert_eq!(
        res["hits"]["hits"][0]["fields"]["card"],
        json!(["XXXX-1111"]),
        "{res}"
    );
    assert!(
        res["hits"]["hits"][0]["fields"]
            .get("card_strict_alias")
            .is_none(),
        "{res}"
    );
    cases += 1;

    // Async search: submit as unrestricted user, tighten role on same username/tenant -> 404 on GET & DELETE.
    server.add_user(
        "async_tighten",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opendistro/asynchronous_search/*"],
            "index_permissions": [{"index_patterns": ["twin_a"], "allowed_actions": ["read"]}]
        }),
    );
    let (st, submitted) = server
        .call(
            "async_tighten",
            "POST",
            "/twin_a/_plugins/_asynchronous_search?keep_on_completion=true&wait_for_completion_timeout=10s",
            &json!({"query": {"match_all": {}}}).to_string(),
        )
        .await;
    assert_eq!(st, 200, "{submitted}");
    let async_id = submitted["id"].as_str().expect("async id").to_owned();
    server.store.upsert_resource(
        "roles",
        "async_tighten",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opendistro/asynchronous_search/*"],
            "index_permissions": [{"index_patterns": ["twin_a"], "fls": ["~secret_kw"], "allowed_actions": ["read"]}]
        }),
        "system",
    ).expect("update role");
    let (st_get, _) = server
        .call(
            "async_tighten",
            "GET",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    let (st_del, _) = server
        .call(
            "async_tighten",
            "DELETE",
            &format!("/_plugins/_asynchronous_search/{async_id}"),
            "",
        )
        .await;
    assert_eq!(st_get, 404, "tightened same-user GET must return 404");
    assert_eq!(st_del, 404, "tightened same-user DELETE must return 404");
    cases += 1;

    // SQL and PPL against twin.
    for (label, path, q_a, q_b) in [
        (
            "sql_select_star",
            "/_plugins/_sql",
            "SELECT title, code, labels FROM twin_a ORDER BY amount",
            "SELECT title, code, labels FROM twin_b ORDER BY amount",
        ),
        (
            "ppl_search",
            "/_plugins/_ppl",
            "source=twin_a | fields title, code, amount | sort amount",
            "source=twin_b | fields title, code, amount | sort amount",
        ),
    ] {
        let (sa, ra) = server
            .call(
                "twin_user",
                "POST",
                path,
                &json!({"query": q_a}).to_string(),
            )
            .await;
        let (sb, rb) = server
            .call("admin", "POST", path, &json!({"query": q_b}).to_string())
            .await;
        check(label, sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Multi-index search combining restricted twin_a with unrestricted twin_pub.
    let multi_req =
        json!({"query": {"match_all": {}}, "sort": [{"amount": "asc"}, "_doc"]}).to_string();
    let (sa, ra) = server
        .call("twin_user", "POST", "/twin_a,twin_pub/_search", &multi_req)
        .await;
    let (sb, rb) = server
        .call("admin", "POST", "/twin_b,twin_pub/_search", &multi_req)
        .await;
    check(
        "multi_index_with_unrestricted_sibling",
        sa,
        ra,
        sb,
        rb,
        &mut diffs,
    );
    cases += 1;

    // Include-list FLS twin check (`twin_a` vs projected `twin_inc_b`).
    let inc_mapping = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "tag": {"type": "keyword"},
                "code": {"type": "keyword"},
                "amount": {"type": "long"},
                "obj": {"properties": {"pub_val": {"type": "keyword"}}}
            }
        }
    });
    let (st, v) = server
        .call("admin", "PUT", "/twin_inc_b", &inc_mapping.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    for d in &raw_docs {
        let doc =
            json!({"title": d.1, "tag": d.3, "code": d.4, "amount": d.9, "obj": {"pub_val": d.17}});
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_inc_b/_doc/{}?refresh=true", d.0),
                &doc.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }
    server.add_user(
        "twin_inc_user",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["twin_a"],
                "fls": ["title", "tag", "code", "amount", "obj.pub_val"],
                "allowed_actions": ["read", "indices:admin/mappings/get", "indices:data/read/field_caps"]
            }]
        }),
    );
    for (label, method, suffix, body) in [
        (
            "inc_search",
            "POST",
            "/_search",
            json!({"query": {"match_all": {}}, "sort": [{"amount": "asc"}]}),
        ),
        ("inc_mapping", "GET", "/_mapping", Value::Null),
        (
            "inc_field_caps",
            "GET",
            "/_field_caps?fields=*",
            Value::Null,
        ),
    ] {
        let b = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        let (sa, mut ra) = server
            .call("twin_inc_user", method, &format!("/twin_a{suffix}"), &b)
            .await;
        let (sb, mut rb) = server
            .call("admin", method, &format!("/twin_inc_b{suffix}"), &b)
            .await;
        normalize_twin_value(&mut ra, "twin_a", None);
        normalize_twin_value(&mut rb, "twin_inc_b", None);
        if sa != sb || ra != rb {
            diffs.push(format!("[{label}] status {sa} vs {sb}\n  A={ra}\n  B={rb}"));
        }
        cases += 1;
    }

    // DLS + FLS + masking twin check (`twin_a` vs `twin_dls_b` omitting visible=="no").
    let (st, v) = server
        .call("admin", "PUT", "/twin_dls_b", &mapping_b.to_string())
        .await;
    assert_eq!(st, 200, "{v}");
    for d in raw_docs.iter().filter(|d| d.23 == "yes") {
        let vec_val = if d.1.contains("rust") {
            json!([1.0, 0.0])
        } else {
            json!([0.0, 1.0])
        };
        let gs_val = json!({"type": "point", "coordinates": [29.0, 41.0]});
        let xs_val = json!({"type": "point", "coordinates": [5.0, 5.0]});
        let doc = json!({
            "title": d.1, "body": d.2, "tag": d.3, "code": "[REDACTED]",
            "card": regex_card(d.6), "ssn": mask_sha(d.7),
            "amount": d.9, "ts": d.10, "ip": d.11, "loc": d.12,
            "gs": gs_val, "xs": xs_val, "vec": vec_val,
            "const_kw": "prod",
            "labels": {"env": d.13, "team": d.14},
            "nested_items": [{"name": d.15}],
            "obj": {"pub_val": d.17},
            "comp": {"input": [d.19]},
            "rf": d.21, "rfs": {"k": d.22}, "visible": d.23
        });
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_dls_b/_doc/{}?refresh=true", d.0),
                &doc.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
    }
    server.add_user(
        "twin_dls_user",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["twin_a"],
                "dls": "{\"term\":{\"visible\":\"yes\"}}",
                "fls": ["~secret_*", "~meta", "~nested_items.secret", "~obj.priv_val"],
                "masked_fields": ["code::redact", "card::/^\\d{4}-/::XXXX-", "card_strict_alias::redact", "ssn::sha256"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    let dls_req = json!({"query": {"match_all": {}}, "sort": [{"amount": "asc"}], "aggs": {"t": {"terms": {"field": "tag"}}}}).to_string();
    let (sa, mut ra) = server
        .call("twin_dls_user", "POST", "/twin_a/_search", &dls_req)
        .await;
    let (sb, mut rb) = server
        .call("admin", "POST", "/twin_dls_b/_search", &dls_req)
        .await;
    normalize_twin_value(&mut ra, "twin_a", None);
    normalize_twin_value(&mut rb, "twin_dls_b", None);
    if sa != sb || ra != rb {
        diffs.push(format!(
            "[dls_fls_mask] status {sa} vs {sb}\n  A={ra}\n  B={rb}"
        ));
    }
    cases += 1;

    // Scroll, PIT, _msearch, and derived object checks.
    let (sa, ra) = server
        .call(
            "twin_user",
            "POST",
            "/twin_a/_search?scroll=1m",
            &json!({"size": 2, "sort": ["_doc"]}).to_string(),
        )
        .await;
    let (sb, rb) = server
        .call(
            "admin",
            "POST",
            "/twin_b/_search?scroll=1m",
            &json!({"size": 2, "sort": ["_doc"]}).to_string(),
        )
        .await;
    let scroll_a = ra["_scroll_id"].as_str().unwrap_or("").to_owned();
    let scroll_b = rb["_scroll_id"].as_str().unwrap_or("").to_owned();
    check("scroll_page1", sa, ra, sb, rb, &mut diffs);
    cases += 1;
    if !scroll_a.is_empty() && !scroll_b.is_empty() {
        let (sa2, ra2) = server
            .call(
                "twin_user",
                "POST",
                "/_search/scroll",
                &json!({"scroll": "1m", "scroll_id": scroll_a}).to_string(),
            )
            .await;
        let (sb2, rb2) = server
            .call(
                "admin",
                "POST",
                "/_search/scroll",
                &json!({"scroll": "1m", "scroll_id": scroll_b}).to_string(),
            )
            .await;
        check("scroll_page2", sa2, ra2, sb2, rb2, &mut diffs);
        cases += 1;
    }

    let (sa, pa) = server
        .call(
            "twin_user",
            "POST",
            "/twin_a/_search/point_in_time?keep_alive=1m",
            "",
        )
        .await;
    let (sb, pb) = server
        .call(
            "admin",
            "POST",
            "/twin_b/_search/point_in_time?keep_alive=1m",
            "",
        )
        .await;
    assert_eq!(sa, 200, "{pa}");
    assert_eq!(sb, 200, "{pb}");
    let pit_a = pa["pit_id"].as_str().unwrap().to_owned();
    let pit_b = pb["pit_id"].as_str().unwrap().to_owned();
    let (sa, ra) = server
        .call(
            "twin_user",
            "POST",
            "/_search",
            &json!({"pit": {"id": pit_a, "keep_alive": "1m"}, "sort": ["_doc"]}).to_string(),
        )
        .await;
    let (sb, rb) = server
        .call(
            "admin",
            "POST",
            "/_search",
            &json!({"pit": {"id": pit_b, "keep_alive": "1m"}, "sort": ["_doc"]}).to_string(),
        )
        .await;
    check("pit_search", sa, ra, sb, rb, &mut diffs);
    cases += 1;

    let msearch_a = "{\"index\":\"twin_a\"}\n{\"query\":{\"match_all\":{}},\"sort\":[\"_doc\"]}\n";
    let msearch_b = "{\"index\":\"twin_b\"}\n{\"query\":{\"match_all\":{}},\"sort\":[\"_doc\"]}\n";
    let (sa, ra) = server
        .call("twin_user", "POST", "/_msearch", msearch_a)
        .await;
    let (sb, rb) = server.call("admin", "POST", "/_msearch", msearch_b).await;
    check("msearch", sa, ra, sb, rb, &mut diffs);
    cases += 1;

    let derived_req = json!({
        "derived": {
            "d_info": {
                "type": "object",
                "script": "emit('{\"pub\":\"ok\",\"priv\":\"secret\"}')"
            }
        },
        "fields": ["d_info"],
        "sort": ["_doc"]
    })
    .to_string();
    let (sa, ra) = server
        .call("twin_user", "POST", "/twin_a/_search", &derived_req)
        .await;
    let (sb, rb) = server
        .call("admin", "POST", "/twin_b/_search", &derived_req)
        .await;
    check("derived_object", sa, ra, sb, rb, &mut diffs);
    cases += 1;

    // Dedicated join twin indices (`has_child`, `has_parent`, `parent_id`, `children`, `parent`).
    let join_map_a = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "rel": {"type": "join", "relations": {"parent": "child"}},
                "title": {"type": "keyword"},
                "child_code": {"type": "keyword"},
                "secret_child_kw": {"type": "keyword"},
                "visible": {"type": "keyword"}
            }
        }
    });
    let join_map_b = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "rel": {"type": "join", "relations": {"parent": "child"}},
                "title": {"type": "keyword"},
                "child_code": {"type": "keyword"},
                "visible": {"type": "keyword"}
            }
        }
    });
    for (idx, body) in [("/twin_join_a", &join_map_a), ("/twin_join_b", &join_map_b)] {
        let (st, v) = server.call("admin", "PUT", idx, &body.to_string()).await;
        assert_eq!(st, 200, "{idx}: {v}");
    }
    for (id, routing, doc_a, doc_b) in [
        (
            "p1",
            None,
            json!({"rel": "parent", "title": "parent1", "visible": "yes"}),
            json!({"rel": "parent", "title": "parent1", "visible": "yes"}),
        ),
        (
            "p2",
            None,
            json!({"rel": "parent", "title": "parent2", "visible": "yes"}),
            json!({"rel": "parent", "title": "parent2", "visible": "yes"}),
        ),
        (
            "c1",
            Some("p1"),
            json!({"rel": {"name": "child", "parent": "p1"}, "child_code": "C1", "secret_child_kw": "sc1", "visible": "yes"}),
            json!({"rel": {"name": "child", "parent": "p1"}, "child_code": "[REDACTED]", "visible": "yes"}),
        ),
        (
            "c2",
            Some("p2"),
            json!({"rel": {"name": "child", "parent": "p2"}, "child_code": "C2", "secret_child_kw": "sc2", "visible": "no"}),
            json!({"rel": {"name": "child", "parent": "p2"}, "child_code": "[REDACTED]", "visible": "no"}),
        ),
    ] {
        let q = routing.map_or_else(
            || "refresh=true".to_owned(),
            |r| format!("routing={r}&refresh=true"),
        );
        let (st, v) = server
            .call(
                "admin",
                "PUT",
                &format!("/twin_join_a/_doc/{id}?{q}"),
                &doc_a.to_string(),
            )
            .await;
        assert_eq!(st, 201, "{v}");
        if doc_b["visible"] == "yes" {
            let (st, v) = server
                .call(
                    "admin",
                    "PUT",
                    &format!("/twin_join_b/_doc/{id}?{q}"),
                    &doc_b.to_string(),
                )
                .await;
            assert_eq!(st, 201, "{v}");
        }
    }
    server.add_user(
        "twin_join_user",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["twin_join_a"],
                "dls": "{\"term\":{\"visible\":\"yes\"}}",
                "fls": ["~secret_child_kw"],
                "masked_fields": ["child_code::redact"],
                "allowed_actions": ["read"]
            }]
        }),
    );
    for (label, body) in [
        (
            "query:has_child_hidden",
            json!({"query": {"has_child": {"type": "child", "query": {"term": {"secret_child_kw": "sc1"}}}}, "sort": ["_id"]}),
        ),
        (
            "query:has_child_visible",
            json!({"query": {"has_child": {"type": "child", "query": {"match_all": {}}}}, "sort": ["_id"]}),
        ),
        (
            "query:has_parent",
            json!({"query": {"has_parent": {"parent_type": "parent", "query": {"term": {"title": "parent1"}}}}, "sort": ["_id"]}),
        ),
        (
            "query:parent_id",
            json!({"query": {"parent_id": {"type": "child", "id": "p1"}}, "sort": ["_id"]}),
        ),
        (
            "agg:children",
            json!({"size": 0, "aggs": {"ch": {"children": {"type": "child"}, "aggs": {"c": {"terms": {"field": "child_code"}}}}}}),
        ),
        (
            "agg:parent",
            json!({"size": 0, "aggs": {"pa": {"parent": {"type": "parent"}, "aggs": {"t": {"terms": {"field": "title"}}}}}}),
        ),
    ] {
        let (sa, mut ra) = server
            .call(
                "twin_join_user",
                "POST",
                "/twin_join_a/_search",
                &body.to_string(),
            )
            .await;
        let (sb, mut rb) = server
            .call("admin", "POST", "/twin_join_b/_search", &body.to_string())
            .await;
        normalize_twin_value(&mut ra, "twin_join_a", None);
        normalize_twin_value(&mut rb, "twin_join_b", None);
        if sa != sb || ra != rb {
            diffs.push(format!("[{label}] status {sa} vs {sb}\n  A={ra}\n  B={rb}"));
        }
        cases += 1;
    }

    // Dedicated `sltr` twin check (when LTR plugin is enabled).
    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
    {
        let (st, v) = server.call("admin", "PUT", "/_ltr/twin_store", "").await;
        assert!(st == 200 || st == 201, "{v}");
        let (st, v) = server
            .call(
                "admin",
                "POST",
                "/_ltr/twin_store/_featureset/twin_fs",
                &json!({
                    "featureset": {
                        "features": [
                            {"name": "f_pub", "params": [], "template_language": "mustache", "template": {"term": {"tag": "one"}}},
                            {"name": "f_hidden", "params": [], "template_language": "mustache", "template": {"term": {"secret_kw": "s1"}}}
                        ]
                    }
                })
                .to_string(),
            )
            .await;
        assert!(st == 200 || st == 201, "{v}");
        server
            .store
            .upsert_resource(
                "internalusers",
                "twin_user",
                json!({
                    "password": "pw",
                    "roles": ["twin_user"],
                    "backend_roles": ["twin_user", "ltr_read_access"]
                }),
                "system",
            )
            .expect("grant ltr_read_access to twin_user");
        let sltr_body = json!({
            "query": {"bool": {"must": [{"match_all": {}}], "filter": [{"sltr": {"_name": "q_twin", "store": "twin_store", "featureset": "twin_fs", "params": {}}}]}},
            "sort": [{"amount": "asc"}]
        })
        .to_string();
        let (sa, ra) = server
            .call("twin_user", "POST", "/twin_a/_search", &sltr_body)
            .await;
        let (sb, rb) = server
            .call("admin", "POST", "/twin_b/_search", &sltr_body)
            .await;
        check("query:sltr", sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    assert!(
        diffs.is_empty(),
        "twin_index_equivalence_single_node failed ({} diffs out of {cases} cases; known={:?}):\n{}",
        diffs.len(),
        KNOWN_TWIN_DIFFS,
        diffs.join("\n")
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_nested_path_stays_nested_when_all_its_fields_are_hidden() {
    let server = SecuredServer::start().await;
    server.add_user(
        "blind",
        json!({"index_permissions": [{"index_patterns": ["void"], "fls": ["~o.*"],
            "allowed_actions": ["read"]}]}),
    );
    let mapping = json!({"mappings": {"properties": {
        "t": {"type": "keyword"},
        "o": {"type": "nested", "properties": {"a": {"type": "keyword"}}}
    }}});
    server
        .call("admin", "PUT", "/void", &mapping.to_string())
        .await;
    server
        .call(
            "admin",
            "PUT",
            "/void/_doc/1?refresh=true",
            r#"{"t":"x","o":[{"a":"y"}]}"#,
        )
        .await;
    let nested = json!({"nested": {"path": "o", "query": {"match_all": {}}, "inner_hits": {}}});
    for body in [
        json!({"query": nested}),
        json!({"size": 0, "aggs": {"n": {"nested": {"path": "o"}}}}),
        json!({"sort": [{"o.a": {"order": "asc", "nested": {"path": "o"}, "unmapped_type": "keyword"}}]}),
    ] {
        let (status, value) = server
            .call("blind", "POST", "/void/_search", &body.to_string())
            .await;
        assert_eq!(status, 200, "{body}: {value}");
    }
}
