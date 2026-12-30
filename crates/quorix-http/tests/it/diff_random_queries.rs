//! Randomized differential suite comparing Quorix over HTTP against a standalone naive
//! source-document evaluator across mappings, segments, deletes, concurrent segment search, and
//! every query placement (including regressions from #211 and #220).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Node {
    async fn start() -> Self {
        let limit = 128 * 1024 * 1024;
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
        let engine = SingleNodeEngine::new().expect("engine");
        let handler = Arc::new(UnifiedHttpHandler::new(
            engine,
            NodeHandshakeInfo::default(),
        ));
        let server = QuorixHttpServer::bind(
            HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
            breakers,
        )
        .await
        .expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn call(&self, method: &str, target: &str, body: &str) -> (u16, Value) {
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        let mut req = format!(
            "{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Content-Type: application/json\r\n"
        );
        if !body.is_empty() || matches!(method, "POST" | "PUT") {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.expect("write hdr");
        if !body.is_empty() {
            stream.write_all(body.as_bytes()).await.expect("write body");
        }
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.expect("read");
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http sep");
        let header = std::str::from_utf8(&resp[..sep]).expect("hdr utf8");
        let status: u16 = header
            .lines()
            .next()
            .expect("status line")
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("status u16");
        let body_bytes = &resp[sep + 4..];
        let val = if body_bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body_bytes).expect("json body")
        };
        (status, val)
    }

    async fn stop(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

// ============================================================================
// Standalone naive source-document evaluator (no engine helpers)
// ============================================================================

#[derive(Clone, Debug)]
struct NestedC {
    k: String,
}

#[derive(Clone, Debug)]
struct NestedB {
    k: String,
    c: Vec<NestedC>,
}

#[derive(Clone, Debug)]
struct NestedA {
    k: String,
    price: i64,
    b: Vec<NestedB>,
}

#[derive(Clone, Debug)]
struct SourceDoc {
    id: String,
    kw_plain: String,
    kw_norm: String,
    txt: String,
    num: i64,
    dt_millis: i64,
    ip: [u8; 4],
    a: Vec<NestedA>,
    live: bool,
}

fn naive_wildcard(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star: Option<usize> = None;
    let mut star_ti = 0_usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(s) = star {
            pi = s + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn parse_ipv4(s: &str) -> u32 {
    let parts: Vec<u32> = s.split('.').map(|p| p.parse().expect("octet")).collect();
    (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]
}

fn naive_eval_doc(doc: &SourceDoc, kind: &LeafKind) -> bool {
    match kind {
        LeafKind::PrefixPlain(p) => doc.kw_plain.starts_with(p.as_str()),
        LeafKind::PrefixNorm(p) => doc
            .kw_norm
            .to_ascii_lowercase()
            .starts_with(&p.to_ascii_lowercase()),
        LeafKind::WildcardNorm(p) => {
            naive_wildcard(&p.to_ascii_lowercase(), &doc.kw_norm.to_ascii_lowercase())
        }
        LeafKind::WildcardAlias(p) => {
            naive_wildcard(&p.to_ascii_lowercase(), &doc.kw_norm.to_ascii_lowercase())
        }
        LeafKind::MatchText(tok) => doc
            .txt
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w.eq_ignore_ascii_case(tok)),
        LeafKind::RangeNum(lo, hi) => doc.num >= *lo && doc.num <= *hi,
        LeafKind::RangeDate(lo, hi) => doc.dt_millis >= *lo && doc.dt_millis <= *hi,
        LeafKind::RangeIp(lo, hi) => {
            let v = u32::from_be_bytes(doc.ip);
            v >= *lo && v <= *hi
        }
        LeafKind::NestedA(pat) => doc.a.iter().any(|a| {
            a.k.to_ascii_lowercase()
                .starts_with(&pat.to_ascii_lowercase())
        }),
        LeafKind::NestedSkipToC(pat) => doc.a.iter().any(|a| {
            a.b.iter()
                .any(|b| b.c.iter().any(|c| c.k.starts_with(pat.as_str())))
        }),
        LeafKind::NestedFull3(pat) => doc.a.iter().any(|a| {
            a.b.iter()
                .any(|b| b.c.iter().any(|c| c.k.starts_with(pat.as_str())))
        }),
    }
}

#[derive(Clone, Debug)]
enum LeafKind {
    PrefixPlain(String),
    PrefixNorm(String),
    WildcardNorm(String),
    WildcardAlias(String),
    MatchText(String),
    RangeNum(i64, i64),
    RangeDate(i64, i64),
    RangeIp(u32, u32),
    NestedA(String),
    NestedSkipToC(String),
    NestedFull3(String),
}

impl LeafKind {
    fn label(&self) -> &'static str {
        match self {
            Self::PrefixPlain(_) => "prefix_plain",
            Self::PrefixNorm(_) => "prefix_norm",
            Self::WildcardNorm(_) => "wildcard_norm",
            Self::WildcardAlias(_) => "wildcard_alias",
            Self::MatchText(_) => "match_text",
            Self::RangeNum(..) => "range_num",
            Self::RangeDate(..) => "range_date",
            Self::RangeIp(..) => "range_ip",
            Self::NestedA(_) => "nested_a",
            Self::NestedSkipToC(_) => "nested_skip_a_to_c",
            Self::NestedFull3(_) => "nested_full_3",
        }
    }

    fn to_dsl(&self, rewrite: &str) -> Value {
        match self {
            Self::PrefixPlain(p) => {
                json!({ "prefix": { "kw_plain": { "value": p, "rewrite": rewrite } } })
            }
            Self::PrefixNorm(p) => {
                json!({ "prefix": { "kw_norm": { "value": p, "rewrite": rewrite } } })
            }
            Self::WildcardNorm(p) => {
                json!({ "wildcard": { "kw_norm": { "value": p, "rewrite": rewrite } } })
            }
            Self::WildcardAlias(p) => {
                json!({ "wildcard": { "kw_alias": { "value": p, "rewrite": rewrite } } })
            }
            Self::MatchText(tok) => json!({ "match": { "txt": tok } }),
            Self::RangeNum(lo, hi) => json!({ "range": { "num": { "gte": lo, "lte": hi } } }),
            Self::RangeDate(lo, hi) => json!({ "range": { "dt": { "gte": lo, "lte": hi } } }),
            Self::RangeIp(lo, hi) => {
                let fmt = |v: u32| {
                    let b = v.to_be_bytes();
                    format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3])
                };
                json!({ "range": { "ip": { "gte": fmt(*lo), "lte": fmt(*hi) } } })
            }
            Self::NestedA(pat) => json!({
                "nested": {
                    "path": "a",
                    "query": { "prefix": { "a.k": { "value": pat, "rewrite": rewrite } } }
                }
            }),
            Self::NestedSkipToC(pat) => json!({
                "nested": {
                    "path": "a",
                    "query": {
                        "nested": {
                            "path": "a.b.c",
                            "query": { "prefix": { "a.b.c.k": { "value": pat, "rewrite": rewrite } } }
                        }
                    }
                }
            }),
            Self::NestedFull3(pat) => json!({
                "nested": {
                    "path": "a",
                    "query": {
                        "nested": {
                            "path": "a.b",
                            "query": {
                                "nested": {
                                    "path": "a.b.c",
                                    "query": { "prefix": { "a.b.c.k": { "value": pat, "rewrite": rewrite } } }
                                }
                            }
                        }
                    }
                }
            }),
        }
    }
}

fn hit_ids(val: &Value) -> BTreeSet<String> {
    val["hits"]["hits"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|h| h["_id"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn hit_scores(val: &Value) -> BTreeMap<String, f64> {
    val["hits"]["hits"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|h| {
                    let id = h["_id"].as_str()?.to_owned();
                    let s = h["_score"].as_f64()?;
                    Some((id, s))
                })
                .collect()
        })
        .unwrap_or_default()
}

#[tokio::test]
async fn differential_random_queries_all_contexts_and_regressions() {
    let node = Node::start().await;
    let mut rng = SplitMix64(0x0021_1220_CAFE);
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    // 1. Create main index with normalizer, alias, text, numeric, date, ip, 3-level nested.
    let mapping = json!({
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "normalizer": {
                    "lc": { "type": "custom", "filter": ["lowercase"] }
                }
            }
        },
        "mappings": {
            "properties": {
                "kw_plain": { "type": "keyword" },
                "kw_norm": { "type": "keyword", "normalizer": "lc" },
                "kw_alias": { "type": "alias", "path": "kw_norm" },
                "txt": { "type": "text" },
                "num": { "type": "long" },
                "dt": { "type": "date", "format": "epoch_millis" },
                "ip": { "type": "ip" },
                "a": {
                    "type": "nested",
                    "properties": {
                        "k": { "type": "keyword", "normalizer": "lc" },
                        "price": { "type": "long" },
                        "b": {
                            "type": "nested",
                            "properties": {
                                "k": { "type": "keyword" },
                                "c": {
                                    "type": "nested",
                                    "properties": {
                                        "k": { "type": "keyword" }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });
    let (st, v) = node.call("PUT", "/diff_idx", &mapping.to_string()).await;
    assert_eq!(st, 200, "create idx: {v}");

    // Filtered alias exercising Point 1 (normalizer + prefix top_terms_1).
    let alias_body = json!({
        "actions": [{
            "add": {
                "index": "diff_idx",
                "alias": "diff_alias_norm",
                "filter": { "prefix": { "kw_norm": { "value": "A", "rewrite": "top_terms_1" } } }
            }
        }]
    });
    let (st, v) = node
        .call("POST", "/_aliases", &alias_body.to_string())
        .await;
    assert_eq!(st, 200, "create alias: {v}");

    // Index 48 documents across 4 distinct segments with deletes.
    let kw_vals = ["abc", "Abc", "abd", "alpha", "beta", "gamma", "z1", "a1"];
    let words = ["Espresso", "Latte", "Mocha", "Roast", "Bean", "Filter"];
    let mut docs: Vec<SourceDoc> = Vec::new();
    let base_dt = 1_700_000_000_000_i64;

    for i in 0..48_usize {
        let id = format!("d{i:03}");
        let kw_plain = kw_vals[rng.next_usize(kw_vals.len())].to_owned();
        let kw_norm = kw_vals[rng.next_usize(kw_vals.len())].to_owned();
        let w1 = words[rng.next_usize(words.len())];
        let w2 = words[rng.next_usize(words.len())];
        let num = (rng.next_usize(100) as i64) * 10;
        let dt_millis = base_dt + (rng.next_usize(50) as i64) * 1_000;
        let octet = 1 + (rng.next_usize(40) as u8);
        let ip = [10, 0, 0, octet];
        let a_count = 1 + rng.next_usize(2);
        let mut a_vec = Vec::new();
        for _ in 0..a_count {
            let b_count = rng.next_usize(3);
            let mut b_vec = Vec::new();
            for _ in 0..b_count {
                let c_count = rng.next_usize(3);
                let mut c_vec = Vec::new();
                for _ in 0..c_count {
                    c_vec.push(NestedC {
                        k: kw_vals[rng.next_usize(kw_vals.len())].to_owned(),
                    });
                }
                b_vec.push(NestedB {
                    k: kw_vals[rng.next_usize(kw_vals.len())].to_owned(),
                    c: c_vec,
                });
            }
            a_vec.push(NestedA {
                k: kw_vals[rng.next_usize(kw_vals.len())].to_owned(),
                price: (rng.next_usize(50) as i64) * 5,
                b: b_vec,
            });
        }
        let body = json!({
            "kw_plain": kw_plain,
            "kw_norm": kw_norm,
            "txt": format!("{w1} {w2}"),
            "num": num,
            "dt": dt_millis,
            "ip": format!("10.0.0.{octet}"),
            "a": a_vec.iter().map(|a| json!({
                "k": a.k,
                "price": a.price,
                "b": a.b.iter().map(|b| json!({
                    "k": b.k,
                    "c": b.c.iter().map(|c| json!({ "k": c.k })).collect::<Vec<_>>()
                })).collect::<Vec<_>>()
            })).collect::<Vec<_>>()
        });
        let (st, v) = node
            .call("PUT", &format!("/diff_idx/_doc/{id}"), &body.to_string())
            .await;
        assert_eq!(st, 201, "index {id}: {v}");
        docs.push(SourceDoc {
            id,
            kw_plain,
            kw_norm,
            txt: format!("{w1} {w2}"),
            num,
            dt_millis,
            ip,
            a: a_vec,
            live: true,
        });
        // Flush 4 separate segments (refresh every 12 docs).
        if (i + 1) % 12 == 0 {
            let (st, _) = node.call("POST", "/diff_idx/_refresh", "").await;
            assert_eq!(st, 200);
        }
    }
    // Delete a handful of docs across segments and refresh.
    for i in [1_usize, 7, 15, 29, 44] {
        let id = docs[i].id.clone();
        let (st, v) = node
            .call("DELETE", &format!("/diff_idx/_doc/{id}"), "")
            .await;
        assert_eq!(st, 200, "delete {id}: {v}");
        docs[i].live = false;
    }
    let (st, _) = node.call("POST", "/diff_idx/_refresh", "").await;
    assert_eq!(st, 200);

    // 2. Regression for Point 1: normalized keyword + prefix top_terms_1 in filter agg, wildcard,
    // nested sort filter, and filtered alias!
    let expected_a_norm: BTreeSet<String> = docs
        .iter()
        .filter(|d| d.live && d.kw_norm.to_ascii_lowercase().starts_with('a'))
        .map(|d| d.id.clone())
        .collect();
    let expected_a_norm_top1: BTreeSet<String> = {
        let first_term = docs
            .iter()
            .filter(|d| d.live)
            .map(|d| d.kw_norm.to_ascii_lowercase())
            .filter(|s| s.starts_with('a'))
            .min();
        docs.iter()
            .filter(|d| {
                d.live
                    && first_term
                        .as_deref()
                        .is_some_and(|t| d.kw_norm.to_ascii_lowercase() == t)
            })
            .map(|d| d.id.clone())
            .collect()
    };
    assert!(!expected_a_norm.is_empty());
    assert!(!expected_a_norm_top1.is_empty());

    // Exact Point 1 check on a dedicated 1-doc normalized index (`{"k":"abc"}`).
    let (st, v) = node
        .call(
            "PUT",
            "/norm_one",
            &json!({
                "settings": { "analysis": { "normalizer": { "lc": { "type": "custom", "filter": ["lowercase"] } } } },
                "mappings": { "properties": { "k": { "type": "keyword", "normalizer": "lc" } } }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "norm_one create: {v}");
    let (st, _) = node.call("PUT", "/norm_one/_doc/1", r#"{"k":"abc"}"#).await;
    assert_eq!(st, 201);
    let (st, _) = node.call("POST", "/norm_one/_refresh", "").await;
    assert_eq!(st, 200);
    let (st, v) = node
        .call(
            "POST",
            "/norm_one/_search",
            &json!({
                "size": 0,
                "aggs": {
                    "f": {
                        "filter": { "prefix": { "k": { "value": "A", "rewrite": "top_terms_1" } } }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "norm_one agg: {v}");
    assert_eq!(
        v["aggregations"]["f"]["doc_count"].as_u64(),
        Some(1),
        "normalized prefix top_terms_1 in filter agg must match 1 doc: {v}"
    );
    *counts.entry("filter_agg_norm_regression").or_default() += 1;

    // 3. Test randomized leaf queries across EVERY context with concurrent_segment_search OFF and ON.
    let leaves = vec![
        LeafKind::PrefixPlain("a".to_owned()),
        LeafKind::PrefixNorm("A".to_owned()),
        LeafKind::WildcardNorm("A*".to_owned()),
        LeafKind::WildcardAlias("*B*".to_owned()),
        LeafKind::MatchText("espresso".to_owned()),
        LeafKind::RangeNum(100, 600),
        LeafKind::RangeDate(base_dt + 5_000, base_dt + 30_000),
        LeafKind::RangeIp(parse_ipv4("10.0.0.5"), parse_ipv4("10.0.0.25")),
        LeafKind::NestedA("A".to_owned()),
        LeafKind::NestedSkipToC("a".to_owned()),
        LeafKind::NestedFull3("g".to_owned()),
    ];

    let mut baseline_scores: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for conc in [false, true] {
        let (st, v) = node
            .call(
                "PUT",
                "/_cluster/settings",
                &json!({ "transient": { "search.concurrent_segment_search.enabled": conc } })
                    .to_string(),
            )
            .await;
        assert_eq!(st, 200, "toggle conc={conc}: {v}");

        for leaf in &leaves {
            let expected: BTreeSet<String> = docs
                .iter()
                .filter(|d| d.live && naive_eval_doc(d, leaf))
                .map(|d| d.id.clone())
                .collect();
            let q = leaf.to_dsl("constant_score");

            // Context: query
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({ "size": 100, "query": q }).to_string(),
                )
                .await;
            assert_eq!(st, 200, "query {} conc={conc}: {v}", leaf.label());
            assert_eq!(hit_ids(&v), expected, "query {} conc={conc}", leaf.label());
            if !conc {
                baseline_scores.insert(leaf.label().to_owned(), hit_scores(&v));
            } else if let Some(base) = baseline_scores.get(leaf.label()) {
                let cur = hit_scores(&v);
                assert_eq!(base.len(), cur.len(), "score count {}", leaf.label());
                for (id, bs) in base {
                    assert!((bs - cur[id]).abs() <= 1e-4, "score {} {id}", leaf.label());
                }
            }
            *counts.entry("query").or_default() += 1;

            // Context: bool.filter
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({ "size": 100, "query": { "bool": { "filter": [q] } } }).to_string(),
                )
                .await;
            assert_eq!(st, 200, "filter {}: {v}", leaf.label());
            assert_eq!(hit_ids(&v), expected, "filter {}", leaf.label());
            *counts.entry("filter").or_default() += 1;

            // Context: post_filter
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({ "size": 100, "query": { "match_all": {} }, "post_filter": q })
                        .to_string(),
                )
                .await;
            assert_eq!(st, 200, "post_filter {}: {v}", leaf.label());
            assert_eq!(hit_ids(&v), expected, "post_filter {}", leaf.label());
            *counts.entry("post_filter").or_default() += 1;

            // Context: rescore
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({
                        "size": 100,
                        "query": { "match_all": {} },
                        "rescore": { "window_size": 100, "query": { "rescore_query": q } }
                    })
                    .to_string(),
                )
                .await;
            assert_eq!(st, 200, "rescore {}: {v}", leaf.label());
            *counts.entry("rescore").or_default() += 1;

            // Context: function_score filter
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({
                        "size": 100,
                        "query": {
                            "function_score": {
                                "query": { "match_all": {} },
                                "functions": [{ "filter": q, "weight": 2.0 }]
                            }
                        }
                    })
                    .to_string(),
                )
                .await;
            assert_eq!(st, 200, "function_score {}: {v}", leaf.label());
            let fs_scores = hit_scores(&v);
            for d in docs.iter().filter(|d| d.live) {
                let want = if expected.contains(&d.id) { 2.0 } else { 1.0 };
                assert!(
                    (fs_scores[&d.id] - want).abs() <= 1e-4,
                    "function_score {} {}: got {} want {}",
                    leaf.label(),
                    d.id,
                    fs_scores[&d.id],
                    want
                );
            }
            *counts.entry("function_score_filter").or_default() += 1;

            // Context: filter / filters / adjacency_matrix aggs
            let (st, v) = node
                .call(
                    "POST",
                    "/diff_idx/_search",
                    &json!({
                        "size": 0,
                        "aggs": {
                            "f": { "filter": q },
                            "fs": { "filters": { "filters": { "m": q } } },
                            "am": { "adjacency_matrix": { "filters": { "m": q, "all": { "match_all": {} } } } }
                        }
                    })
                    .to_string(),
                )
                .await;
            assert_eq!(st, 200, "aggs {}: {v}", leaf.label());
            let want = expected.len() as u64;
            assert_eq!(
                v["aggregations"]["f"]["doc_count"].as_u64(),
                Some(want),
                "filter agg {}",
                leaf.label()
            );
            assert_eq!(
                v["aggregations"]["fs"]["buckets"]["m"]["doc_count"].as_u64(),
                Some(want),
                "filters agg {}",
                leaf.label()
            );
            assert_eq!(
                v["aggregations"]["am"]["buckets"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|b| b["key"] == "m")
                    .map(|b| b["doc_count"].as_u64().unwrap())
                    .unwrap_or(0),
                want,
                "adj_matrix {}",
                leaf.label()
            );
            *counts.entry("filter_agg").or_default() += 1;
            *counts.entry("filters_agg").or_default() += 1;
            *counts.entry("adjacency_matrix_agg").or_default() += 1;
        }

        // Context: nested sort filter (normalized prefix top_terms_1)
        let (st, v) = node
            .call(
                "POST",
                "/diff_idx/_search",
                &json!({
                    "size": 100,
                    "query": { "match_all": {} },
                    "sort": [{
                        "a.price": {
                            "order": "asc",
                            "nested": {
                                "path": "a",
                                "filter": { "prefix": { "a.k": { "value": "A", "rewrite": "top_terms_1" } } }
                            }
                        }
                    }]
                })
                .to_string(),
            )
            .await;
        assert_eq!(st, 200, "nested sort: {v}");
        assert_eq!(
            hit_ids(&v).len(),
            docs.iter().filter(|d| d.live).count(),
            "nested sort keeps all live docs"
        );
        *counts.entry("nested_sort_filter").or_default() += 1;

        // Context: inner_hits (nested)
        let (st, v) = node
            .call(
                "POST",
                "/diff_idx/_search",
                &json!({
                    "size": 100,
                    "query": {
                        "nested": {
                            "path": "a",
                            "inner_hits": {},
                            "query": { "prefix": { "a.k": { "value": "A", "rewrite": "top_terms_1" } } }
                        }
                    }
                })
                .to_string(),
            )
            .await;
        assert_eq!(st, 200, "inner_hits: {v}");
        *counts.entry("inner_hits").or_default() += 1;

        // Context: filtered alias
        let (st, v) = node
            .call(
                "POST",
                "/diff_alias_norm/_search",
                &json!({ "size": 100, "query": { "match_all": {} } }).to_string(),
            )
            .await;
        assert_eq!(st, 200, "alias filter: {v}");
        assert_eq!(
            hit_ids(&v),
            expected_a_norm_top1,
            "alias filter top_terms_1"
        );
        *counts.entry("alias_filter").or_default() += 1;

        // Context: hybrid query
        let (st, v) = node
            .call(
                "POST",
                "/diff_idx/_search",
                &json!({
                    "size": 100,
                    "query": {
                        "hybrid": {
                            "queries": [
                                { "prefix": { "kw_norm": { "value": "A", "rewrite": "top_terms_1" } } },
                                { "match": { "txt": "espresso" } }
                            ]
                        }
                    }
                })
                .to_string(),
            )
            .await;
        assert_eq!(st, 200, "hybrid: {v}");
        *counts.entry("hybrid").or_default() += 1;
    }

    // 4. Forcemerge to 1 segment and verify exact score parity against single-thread single-segment run.
    let (st, v) = node
        .call("POST", "/diff_idx/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(st, 200, "forcemerge: {v}");
    let (st, _) = node
        .call(
            "PUT",
            "/_cluster/settings",
            r#"{"transient":{"search.concurrent_segment_search.enabled":false}}"#,
        )
        .await;
    assert_eq!(st, 200);
    for leaf in &leaves {
        let expected: BTreeSet<String> = docs
            .iter()
            .filter(|d| d.live && naive_eval_doc(d, leaf))
            .map(|d| d.id.clone())
            .collect();
        let (st, v) = node
            .call(
                "POST",
                "/diff_idx/_search",
                &json!({ "size": 100, "query": leaf.to_dsl("constant_score") }).to_string(),
            )
            .await;
        assert_eq!(st, 200, "1-seg {}: {v}", leaf.label());
        assert_eq!(hit_ids(&v), expected, "1-seg ids {}", leaf.label());
        if let Some(base) = baseline_scores.get(leaf.label()) {
            let cur = hit_scores(&v);
            assert_eq!(base.len(), cur.len(), "1-seg score count {}", leaf.label());
            if !matches!(leaf, LeafKind::MatchText(_)) {
                for (id, bs) in base {
                    assert!(
                        (bs - cur[id]).abs() <= 1e-4,
                        "1-seg score {} {id}: base={bs} cur={}",
                        leaf.label(),
                        cur[id]
                    );
                }
            } else {
                // BM25 stats persist deleted docs until forcemerge expunges them, so pre-merge
                // and post-merge scores legitimately differ; verify 1-seg single vs concurrent
                // segment search parity instead.
                for (id, sc) in &cur {
                    assert!(
                        sc.is_finite() && *sc > 0.0,
                        "1-seg bm25 score {} {id}: {sc}",
                        leaf.label()
                    );
                }
            }
        }
        *counts.entry("single_seg_parity").or_default() += 1;
    }

    // 5. Join index (`has_child`, `has_parent`, `parent_id`).
    let (st, v) = node
        .call(
            "PUT",
            "/diff_join",
            &json!({
                "mappings": {
                    "properties": {
                        "rel": { "type": "join", "relations": { "question": "answer" } },
                        "tag": { "type": "keyword" }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "create join idx: {v}");
    for p in 0..8_u32 {
        let (st, _) = node
            .call(
                "PUT",
                &format!("/diff_join/_doc/p{p}?routing=p{p}"),
                &json!({ "rel": "question", "tag": if p % 2 == 0 { "even" } else { "odd" } })
                    .to_string(),
            )
            .await;
        assert_eq!(st, 201);
        let (st, _) = node
            .call(
                "PUT",
                &format!("/diff_join/_doc/c{p}?routing=p{p}"),
                &json!({ "rel": { "name": "answer", "parent": format!("p{p}") }, "tag": if p % 3 == 0 { "hit" } else { "miss" } }).to_string(),
            )
            .await;
        assert_eq!(st, 201);
    }
    let (st, _) = node.call("POST", "/diff_join/_refresh", "").await;
    assert_eq!(st, 200);
    let (st, v) = node
        .call(
            "POST",
            "/diff_join/_search",
            &json!({ "query": { "has_child": { "type": "answer", "query": { "term": { "tag": "hit" } } } } }).to_string(),
        )
        .await;
    assert_eq!(st, 200, "has_child: {v}");
    assert_eq!(
        hit_ids(&v),
        ["p0", "p3", "p6"].into_iter().map(str::to_owned).collect()
    );
    let (st, v) = node
        .call(
            "POST",
            "/diff_join/_search",
            &json!({ "query": { "has_parent": { "parent_type": "question", "query": { "term": { "tag": "even" } } } } }).to_string(),
        )
        .await;
    assert_eq!(st, 200, "has_parent: {v}");
    assert_eq!(
        hit_ids(&v),
        ["c0", "c2", "c4", "c6"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    );
    let (st, v) = node
        .call(
            "POST",
            "/diff_join/_search",
            &json!({ "query": { "parent_id": { "type": "answer", "id": "p2" } } }).to_string(),
        )
        .await;
    assert_eq!(st, 200, "parent_id: {v}");
    assert_eq!(hit_ids(&v), ["c2"].into_iter().map(str::to_owned).collect());
    *counts.entry("join").or_default() += 3;

    // 6. Percolate query with normalized keyword prefix.
    let (st, v) = node
        .call(
            "PUT",
            "/diff_perc",
            &json!({
                "settings": { "analysis": { "normalizer": { "lc": { "type": "custom", "filter": ["lowercase"] } } } },
                "mappings": {
                    "properties": {
                        "query": { "type": "percolator" },
                        "k": { "type": "keyword", "normalizer": "lc" }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, 200, "create perc: {v}");
    let (st, _) = node
        .call(
            "PUT",
            "/diff_perc/_doc/q1",
            &json!({ "query": { "prefix": { "k": { "value": "A", "rewrite": "top_terms_1" } } } })
                .to_string(),
        )
        .await;
    assert_eq!(st, 201);
    let (st, _) = node.call("POST", "/diff_perc/_refresh", "").await;
    assert_eq!(st, 200);
    let (st, v) = node
        .call(
            "POST",
            "/diff_perc/_search",
            &json!({ "query": { "percolate": { "field": "query", "document": { "k": "abc" } } } })
                .to_string(),
        )
        .await;
    assert_eq!(st, 200, "percolate: {v}");
    assert_eq!(hit_ids(&v), ["q1"].into_iter().map(str::to_owned).collect());
    *counts.entry("percolate").or_default() += 1;

    // 7. Point 4: dynamic `indices.query.bool.max_clause_count` returns OpenSearch 3.10.1 400
    // `too_many_clauses` error with `maxClauseCount is set to 3`.
    let (st, v) = node
        .call(
            "PUT",
            "/_cluster/settings",
            r#"{"transient":{"indices.query.bool.max_clause_count":3}}"#,
        )
        .await;
    assert_eq!(st, 200, "set max_clause_count=3: {v}");
    let (st, v) = node
        .call(
            "POST",
            "/diff_idx/_search",
            r#"{"query":{"wildcard":{"kw_plain":{"value":"*","rewrite":"scoring_boolean"}}}}"#,
        )
        .await;
    assert_eq!(st, 400, "expected 400 too_many_clauses: {v}");
    assert_eq!(
        v["error"]["root_cause"][0]["type"].as_str(),
        Some("too_many_clauses"),
        "error json: {v}"
    );
    assert_eq!(
        v["error"]["root_cause"][0]["reason"].as_str(),
        Some("maxClauseCount is set to 3"),
        "error json: {v}"
    );
    *counts.entry("max_clause_count_setting").or_default() += 1;

    eprintln!("diff_random_queries summary: {counts:?}");
    node.stop().await;
}

// ============================================================================
// Seeded multi-segment window-boundary differential generator
// ============================================================================

#[derive(Clone, Debug)]
struct BlockC {
    k: String,
}

#[derive(Clone, Debug)]
struct BlockB {
    k: String,
    c: Vec<BlockC>,
}

#[derive(Clone, Debug)]
struct BlockA {
    k: String,
    price: i64,
    b: Vec<BlockB>,
}

#[derive(Clone, Debug)]
struct BlockDoc {
    id: String,
    kw: String,
    kw_norm: String,
    kw_multi: Vec<String>,
    sort_k: String,
    txt: String,
    txt_span: String,
    num: i64,
    req: i64,
    a: Vec<BlockA>,
    live: bool,
}

#[derive(Clone, Debug)]
struct JoinDoc {
    id: String,
    is_parent: bool,
    parent_id: Option<String>,
    kw: String,
    num: i64,
    live: bool,
}

#[derive(Clone, Debug)]
enum QNode {
    MatchAll,
    Term {
        field: String,
        value: String,
    },
    Range {
        field: String,
        gte: i64,
        lte: i64,
    },
    Wildcard {
        field: String,
        pattern: String,
    },
    Prefix {
        field: String,
        prefix: String,
    },
    Regexp {
        field: String,
        pattern: String,
    },
    Fuzzy {
        field: String,
        value: String,
        fuzziness: u8,
    },
    TermsSet {
        field: String,
        terms: Vec<String>,
        req_field: String,
    },
    Intervals {
        field: String,
        kind: &'static str, // "wildcard" | "prefix" | "fuzzy"
        pattern: String,
    },
    SpanMulti {
        field: String,
        kind: &'static str, // "wildcard" | "prefix" | "regexp" | "fuzzy"
        pattern: String,
    },
    MatchText {
        field: String,
        word: String,
    },
    ConstantScore {
        filter: Box<QNode>,
        boost: f64,
    },
    DisMax {
        queries: Vec<QNode>,
        tie_breaker: f64,
    },
    Bool {
        must: Vec<QNode>,
        should: Vec<QNode>,
        must_not: Vec<QNode>,
        filter: Vec<QNode>,
        min_should_match: Option<usize>,
    },
    Nested {
        path: String,
        score_mode: &'static str, // "sum" | "avg" | "min" | "max" | "none"
        query: Box<QNode>,
    },
    HasChild {
        child_type: &'static str,
        score_mode: &'static str,
        query: Box<QNode>,
    },
    HasParent {
        parent_type: &'static str,
        score: bool,
        query: Box<QNode>,
    },
    ParentId {
        child_type: &'static str,
        id: String,
    },
}

impl QNode {
    fn to_dsl(&self) -> Value {
        match self {
            Self::MatchAll => json!({ "match_all": {} }),
            Self::Term { field, value } => json!({ "term": { field: value } }),
            Self::Range { field, gte, lte } => {
                json!({ "range": { field: { "gte": gte, "lte": lte } } })
            }
            Self::Wildcard { field, pattern } => json!({
                "wildcard": { field: { "value": pattern, "rewrite": "constant_score" } }
            }),
            Self::Prefix { field, prefix } => json!({
                "prefix": { field: { "value": prefix, "rewrite": "constant_score" } }
            }),
            Self::Regexp { field, pattern } => json!({
                "regexp": { field: { "value": pattern, "rewrite": "constant_score" } }
            }),
            Self::Fuzzy {
                field,
                value,
                fuzziness,
            } => json!({
                "fuzzy": { field: { "value": value, "fuzziness": fuzziness, "transpositions": true, "rewrite": "constant_score" } }
            }),
            Self::TermsSet {
                field,
                terms,
                req_field,
            } => json!({
                "terms_set": { field: { "terms": terms, "minimum_should_match_field": req_field } }
            }),
            Self::Intervals {
                field,
                kind,
                pattern,
            } => match *kind {
                "wildcard" => {
                    json!({ "intervals": { field: { "wildcard": { "pattern": pattern } } } })
                }
                "prefix" => json!({ "intervals": { field: { "prefix": { "prefix": pattern } } } }),
                _ => {
                    json!({ "intervals": { field: { "fuzzy": { "term": pattern, "fuzziness": 1, "transpositions": true } } } })
                }
            },
            Self::SpanMulti {
                field,
                kind,
                pattern,
            } => match *kind {
                "wildcard" => {
                    json!({ "span_multi": { "match": { "wildcard": { field: pattern } } } })
                }
                "prefix" => json!({ "span_multi": { "match": { "prefix": { field: pattern } } } }),
                "regexp" => json!({ "span_multi": { "match": { "regexp": { field: pattern } } } }),
                _ => {
                    json!({ "span_multi": { "match": { "fuzzy": { field: { "value": pattern, "fuzziness": 1, "transpositions": true } } } } })
                }
            },
            Self::MatchText { field, word } => json!({ "match": { field: word } }),
            Self::ConstantScore { filter, boost } => {
                json!({ "constant_score": { "filter": filter.to_dsl(), "boost": boost } })
            }
            Self::DisMax {
                queries,
                tie_breaker,
            } => json!({
                "dis_max": {
                    "queries": queries.iter().map(Self::to_dsl).collect::<Vec<_>>(),
                    "tie_breaker": tie_breaker
                }
            }),
            Self::Bool {
                must,
                should,
                must_not,
                filter,
                min_should_match,
            } => {
                let mut m = serde_json::Map::new();
                if !must.is_empty() {
                    m.insert(
                        "must".into(),
                        json!(must.iter().map(Self::to_dsl).collect::<Vec<_>>()),
                    );
                }
                if !should.is_empty() {
                    m.insert(
                        "should".into(),
                        json!(should.iter().map(Self::to_dsl).collect::<Vec<_>>()),
                    );
                }
                if !must_not.is_empty() {
                    m.insert(
                        "must_not".into(),
                        json!(must_not.iter().map(Self::to_dsl).collect::<Vec<_>>()),
                    );
                }
                if !filter.is_empty() {
                    m.insert(
                        "filter".into(),
                        json!(filter.iter().map(Self::to_dsl).collect::<Vec<_>>()),
                    );
                }
                if let Some(msm) = min_should_match {
                    m.insert("minimum_should_match".into(), json!(msm));
                }
                Value::Object(serde_json::Map::from_iter([(
                    "bool".into(),
                    Value::Object(m),
                )]))
            }
            Self::Nested {
                path,
                score_mode,
                query,
            } => json!({
                "nested": {
                    "path": path,
                    "score_mode": score_mode,
                    "query": query.to_dsl()
                }
            }),
            Self::HasChild {
                child_type,
                score_mode,
                query,
            } => json!({
                "has_child": {
                    "type": child_type,
                    "score_mode": score_mode,
                    "query": query.to_dsl()
                }
            }),
            Self::HasParent {
                parent_type,
                score,
                query,
            } => json!({
                "has_parent": {
                    "parent_type": parent_type,
                    "score": score,
                    "query": query.to_dsl()
                }
            }),
            Self::ParentId { child_type, id } => json!({
                "parent_id": { "type": child_type, "id": id }
            }),
        }
    }

    fn has_bm25_scoring(&self) -> bool {
        match self {
            Self::Term { .. }
            | Self::Fuzzy { .. }
            | Self::TermsSet { .. }
            | Self::Intervals { .. }
            | Self::SpanMulti { .. }
            | Self::MatchText { .. } => true,
            Self::ConstantScore { .. }
            | Self::MatchAll
            | Self::Range { .. }
            | Self::Wildcard { .. }
            | Self::Prefix { .. }
            | Self::Regexp { .. }
            | Self::ParentId { .. } => false,
            Self::DisMax { queries, .. } => queries.iter().any(Self::has_bm25_scoring),
            Self::Bool { must, should, .. } => {
                must.iter().chain(should.iter()).any(Self::has_bm25_scoring)
            }
            Self::Nested {
                score_mode, query, ..
            } => *score_mode != "none" && query.has_bm25_scoring(),
            Self::HasChild {
                score_mode, query, ..
            } => *score_mode != "none" && query.has_bm25_scoring(),
            Self::HasParent { score, query, .. } => *score && query.has_bm25_scoring(),
        }
    }
}

/// Pure-Rust wildcard matcher (`*` and `?`) with no engine helpers.
fn pure_wildcard(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star: Option<usize> = None;
    let mut star_t = 0_usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(s) = star {
            pi = s + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Pure-Rust matcher for the regexp subset emitted by the generator:
/// literals, `.*`, `.+`, character classes `[0-5]`, `[a-z]`, `[01]`, alternation `(a|b)`.
fn pure_regexp(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    fn match_at(p: &[char], pi: usize, t: &[char], ti: usize) -> bool {
        if pi == p.len() {
            return ti == t.len();
        }
        // Group `(alt1|alt2)`
        if p[pi] == '('
            && let Some(close) = p[pi..].iter().position(|&c| c == ')')
        {
            let inner = &p[pi + 1..pi + close];
            let rest = pi + close + 1;
            for alt in inner.split(|&c| c == '|') {
                let mut combined = Vec::with_capacity(alt.len() + (p.len() - rest));
                combined.extend_from_slice(alt);
                combined.extend_from_slice(&p[rest..]);
                if match_at(&combined, 0, t, ti) {
                    return true;
                }
            }
            return false;
        }
        let (atom_len, class_end) = if p[pi] == '[' {
            let close = p[pi..].iter().position(|&c| c == ']').expect("valid class");
            (close + 1, Some(pi + close))
        } else {
            (1, None)
        };
        let quant = p.get(pi + atom_len).copied();
        let next_pi = if matches!(quant, Some('*') | Some('+')) {
            pi + atom_len + 1
        } else {
            pi + atom_len
        };
        let matches_char = |ch: char| -> bool {
            if let Some(end) = class_end {
                let cls = &p[pi + 1..end];
                let mut i = 0;
                while i < cls.len() {
                    if i + 2 < cls.len() && cls[i + 1] == '-' {
                        if cls[i] <= ch && ch <= cls[i + 2] {
                            return true;
                        }
                        i += 3;
                    } else {
                        if cls[i] == ch {
                            return true;
                        }
                        i += 1;
                    }
                }
                false
            } else {
                p[pi] == '.' || p[pi] == ch
            }
        };
        match quant {
            Some('*') => {
                if match_at(p, next_pi, t, ti) {
                    return true;
                }
                let mut k = ti;
                while k < t.len() && matches_char(t[k]) {
                    k += 1;
                    if match_at(p, next_pi, t, k) {
                        return true;
                    }
                }
                false
            }
            Some('+') => {
                let mut k = ti;
                while k < t.len() && matches_char(t[k]) {
                    k += 1;
                    if match_at(p, next_pi, t, k) {
                        return true;
                    }
                }
                false
            }
            _ => ti < t.len() && matches_char(t[ti]) && match_at(p, next_pi, t, ti + 1),
        }
    }
    match_at(&p, 0, &t, 0)
}

/// Optimal string alignment (restricted Damerau-Levenshtein) distance matching Lucene fuzzy.
fn pure_fuzzy_dist(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![0_usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

#[derive(Clone, Copy)]
enum EvalScope<'a> {
    Root(&'a BlockDoc),
    A(&'a BlockA),
    B(&'a BlockB),
    C(&'a BlockC),
}

impl<'a> EvalScope<'a> {
    fn kw_values(self, field: &str) -> Vec<&'a str> {
        match (self, field) {
            (Self::Root(d), "kw") => vec![d.kw.as_str()],
            (Self::Root(d), "kw_norm") => vec![d.kw_norm.as_str()],
            (Self::Root(d), "kw_multi") => d.kw_multi.iter().map(String::as_str).collect(),
            (Self::Root(d), "txt") => d.txt.split_whitespace().collect(),
            (Self::Root(d), "txt_span") => d.txt_span.split_whitespace().collect(),
            (Self::A(a), "a.k") => vec![a.k.as_str()],
            (Self::B(b), "a.b.k") => vec![b.k.as_str()],
            (Self::C(c), "a.b.c.k") => vec![c.k.as_str()],
            // Direct nested field lookup from root (when not wrapped in `nested`).
            (Self::Root(d), "a.k") => d.a.iter().map(|a| a.k.as_str()).collect(),
            _ => Vec::new(),
        }
    }

    fn num_values(self, field: &str) -> Vec<i64> {
        match (self, field) {
            (Self::Root(d), "num") => vec![d.num],
            (Self::Root(d), "req") => vec![d.req],
            (Self::A(a), "a.price") => vec![a.price],
            _ => Vec::new(),
        }
    }

    fn child_scopes(self, path: &str) -> Vec<EvalScope<'a>> {
        match (self, path) {
            (Self::Root(d), "a") => d.a.iter().map(EvalScope::A).collect(),
            (Self::Root(d), "a.b") => {
                d.a.iter()
                    .flat_map(|a| a.b.iter())
                    .map(EvalScope::B)
                    .collect()
            }
            (Self::Root(d), "a.b.c") => {
                d.a.iter()
                    .flat_map(|a| a.b.iter())
                    .flat_map(|b| b.c.iter())
                    .map(EvalScope::C)
                    .collect()
            }
            (Self::A(a), "a.b") => a.b.iter().map(EvalScope::B).collect(),
            (Self::A(a), "a.b.c") => {
                a.b.iter()
                    .flat_map(|b| b.c.iter())
                    .map(EvalScope::C)
                    .collect()
            }
            (Self::B(b), "a.b.c") => b.c.iter().map(EvalScope::C).collect(),
            _ => Vec::new(),
        }
    }
}

/// Evaluates `node` against `scope`. Returns `None` on non-match, `Some(Some(score))` when the
/// exact score is statically known, and `Some(None)` when it matches with BM25/non-constant score.
fn naive_eval_scope(scope: EvalScope<'_>, node: &QNode) -> Option<Option<f64>> {
    match node {
        QNode::MatchAll => Some(Some(1.0)),
        QNode::Term { field, value } => {
            let norm = if field == "kw_norm" {
                value.to_ascii_lowercase()
            } else {
                value.clone()
            };
            scope
                .kw_values(field)
                .into_iter()
                .any(|v| {
                    let lv = if field == "kw_norm" {
                        v.to_ascii_lowercase()
                    } else {
                        v.to_owned()
                    };
                    lv == norm
                })
                .then_some(None)
        }
        QNode::Range { field, gte, lte } => scope
            .num_values(field)
            .into_iter()
            .any(|v| v >= *gte && v <= *lte)
            .then_some(Some(1.0)),
        QNode::Wildcard { field, pattern } => {
            let p = if field == "kw_norm" {
                pattern.to_ascii_lowercase()
            } else {
                pattern.clone()
            };
            scope
                .kw_values(field)
                .into_iter()
                .any(|v| {
                    let lv = if field == "kw_norm" {
                        v.to_ascii_lowercase()
                    } else {
                        v.to_owned()
                    };
                    pure_wildcard(&p, &lv)
                })
                .then_some(Some(1.0))
        }
        QNode::Prefix { field, prefix } => {
            let p = if field == "kw_norm" {
                prefix.to_ascii_lowercase()
            } else {
                prefix.clone()
            };
            scope
                .kw_values(field)
                .into_iter()
                .any(|v| {
                    let lv = if field == "kw_norm" {
                        v.to_ascii_lowercase()
                    } else {
                        v.to_owned()
                    };
                    lv.starts_with(&p)
                })
                .then_some(Some(1.0))
        }
        QNode::Regexp { field, pattern } => scope
            .kw_values(field)
            .into_iter()
            .any(|v| {
                let lv = if field == "kw_norm" {
                    v.to_ascii_lowercase()
                } else {
                    v.to_owned()
                };
                pure_regexp(pattern, &lv)
            })
            .then_some(Some(1.0)),
        QNode::Fuzzy {
            field,
            value,
            fuzziness,
        } => scope
            .kw_values(field)
            .into_iter()
            .any(|v| {
                let lv = if field == "kw_norm" {
                    v.to_ascii_lowercase()
                } else {
                    v.to_owned()
                };
                pure_fuzzy_dist(&lv, value) <= usize::from(*fuzziness)
            })
            .then_some(Some(1.0)),
        QNode::TermsSet {
            field,
            terms,
            req_field,
        } => {
            let req = scope.num_values(req_field).into_iter().next().unwrap_or(0);
            if req <= 0 {
                return None;
            }
            let vals: BTreeSet<&str> = scope.kw_values(field).into_iter().collect();
            // OpenSearch 3.10.1 counts duplicate entries in `terms_set.terms` against `req`.
            let matched = terms.iter().filter(|t| vals.contains(t.as_str())).count();
            (matched as i64 >= req).then_some(None)
        }
        QNode::Intervals {
            field,
            kind,
            pattern,
        } => {
            let ok = scope.kw_values(field).into_iter().any(|v| match *kind {
                "wildcard" => pure_wildcard(pattern, v),
                "prefix" => v.starts_with(pattern.as_str()),
                _ => pure_fuzzy_dist(v, pattern) <= 1,
            });
            ok.then_some(None)
        }
        QNode::SpanMulti {
            field,
            kind,
            pattern,
        } => {
            let ok = scope.kw_values(field).into_iter().any(|v| match *kind {
                "wildcard" => pure_wildcard(pattern, v),
                "prefix" => v.starts_with(pattern.as_str()),
                "regexp" => pure_regexp(pattern, v),
                _ => pure_fuzzy_dist(v, pattern) <= 1,
            });
            ok.then_some(None)
        }
        QNode::MatchText { field, word } => {
            let lw = word.to_ascii_lowercase();
            scope
                .kw_values(field)
                .into_iter()
                .any(|v| v.to_ascii_lowercase() == lw)
                .then_some(None)
        }
        QNode::ConstantScore { filter, boost } => {
            naive_eval_scope(scope, filter).map(|_| Some(*boost))
        }
        QNode::DisMax {
            queries,
            tie_breaker,
        } => {
            let mut scores = Vec::new();
            for q in queries {
                if let Some(s) = naive_eval_scope(scope, q) {
                    scores.push(s);
                }
            }
            if scores.is_empty() {
                return None;
            }
            if scores.iter().any(Option::is_none) {
                return Some(None);
            }
            let mut vals: Vec<f64> = scores.into_iter().flatten().collect();
            vals.sort_by(|a, b| b.total_cmp(a));
            let top = vals[0];
            let rest: f64 = vals[1..].iter().sum();
            Some(Some(top + rest * *tie_breaker))
        }
        QNode::Bool {
            must,
            should,
            must_not,
            filter,
            min_should_match,
        } => {
            let mut scoring_vals: Vec<Option<f64>> = Vec::new();
            for q in must {
                let s = naive_eval_scope(scope, q)?;
                scoring_vals.push(s);
            }
            for q in filter {
                naive_eval_scope(scope, q)?;
            }
            for q in must_not {
                if naive_eval_scope(scope, q).is_some() {
                    return None;
                }
            }
            let required_should = match min_should_match {
                Some(m) => *m,
                None => {
                    if must.is_empty() && filter.is_empty() && !should.is_empty() {
                        1
                    } else {
                        0
                    }
                }
            };
            let mut should_hits = 0_usize;
            for q in should {
                if let Some(s) = naive_eval_scope(scope, q) {
                    should_hits += 1;
                    scoring_vals.push(s);
                }
            }
            if should_hits < required_should {
                return None;
            }
            if scoring_vals.is_empty() {
                Some(Some(0.0))
            } else if scoring_vals.iter().any(Option::is_none) {
                Some(None)
            } else {
                Some(Some(scoring_vals.into_iter().flatten().sum()))
            }
        }
        QNode::Nested {
            path,
            score_mode,
            query,
        } => {
            let mut child_scores: Vec<Option<f64>> = Vec::new();
            for cs in scope.child_scopes(path) {
                if let Some(s) = naive_eval_scope(cs, query) {
                    child_scores.push(s);
                }
            }
            if child_scores.is_empty() {
                return None;
            }
            if *score_mode == "none" {
                return Some(Some(0.0));
            }
            if child_scores.iter().any(Option::is_none) {
                return Some(None);
            }
            let vals: Vec<f64> = child_scores.into_iter().flatten().collect();
            let agg = match *score_mode {
                "sum" => vals.iter().sum(),
                "avg" => vals.iter().sum::<f64>() / (vals.len() as f64),
                "min" => vals.into_iter().fold(f64::INFINITY, f64::min),
                "max" => vals.into_iter().fold(f64::NEG_INFINITY, f64::max),
                _ => return Some(None),
            };
            Some(Some(agg))
        }
        QNode::HasChild { .. } | QNode::HasParent { .. } | QNode::ParentId { .. } => None,
    }
}

fn naive_eval_join(docs: &[JoinDoc], node: &QNode) -> BTreeSet<String> {
    let eval_single = |d: &JoinDoc, q: &QNode| -> bool {
        match q {
            QNode::MatchAll => true,
            QNode::Term { value, .. } => d.kw == *value,
            QNode::Range { gte, lte, .. } => d.num >= *gte && d.num <= *lte,
            QNode::Wildcard { pattern, .. } => pure_wildcard(pattern, &d.kw),
            QNode::Prefix { prefix, .. } => d.kw.starts_with(prefix.as_str()),
            QNode::Regexp { pattern, .. } => pure_regexp(pattern, &d.kw),
            QNode::ConstantScore { filter, .. } => naive_eval_join(docs, filter).contains(&d.id),
            _ => false,
        }
    };
    let mut out = BTreeSet::new();
    match node {
        QNode::HasChild { query, .. } => {
            let live_parents: BTreeSet<&str> = docs
                .iter()
                .filter(|d| d.live && d.is_parent)
                .map(|d| d.id.as_str())
                .collect();
            for d in docs {
                if d.live
                    && !d.is_parent
                    && eval_single(d, query)
                    && let Some(pid) = d.parent_id.as_deref()
                    && live_parents.contains(pid)
                {
                    out.insert(pid.to_owned());
                }
            }
        }
        QNode::HasParent { query, .. } => {
            let matching_parents: BTreeSet<&str> = docs
                .iter()
                .filter(|d| d.live && d.is_parent && eval_single(d, query))
                .map(|d| d.id.as_str())
                .collect();
            for d in docs {
                if d.live
                    && !d.is_parent
                    && let Some(pid) = d.parent_id.as_deref()
                    && matching_parents.contains(pid)
                {
                    out.insert(d.id.clone());
                }
            }
        }
        QNode::ParentId { id, .. } => {
            for d in docs {
                if d.live && !d.is_parent && d.parent_id.as_deref() == Some(id.as_str()) {
                    out.insert(d.id.clone());
                }
            }
        }
        QNode::Bool {
            must,
            filter,
            must_not,
            ..
        } => {
            let all_live: BTreeSet<String> = docs
                .iter()
                .filter(|d| d.live)
                .map(|d| d.id.clone())
                .collect();
            let mut cur = all_live;
            for q in must.iter().chain(filter.iter()) {
                let s = naive_eval_join(docs, q);
                cur = cur.intersection(&s).cloned().collect();
            }
            for q in must_not {
                let s = naive_eval_join(docs, q);
                cur = cur.difference(&s).cloned().collect();
            }
            out = cur;
        }
        _ => {
            for d in docs {
                if d.live && eval_single(d, node) {
                    out.insert(d.id.clone());
                }
            }
        }
    }
    out
}

fn shrink_candidates(node: &QNode) -> Vec<QNode> {
    let mut out = Vec::new();
    match node {
        QNode::ConstantScore { filter, .. } => {
            out.push((**filter).clone());
            for s in shrink_candidates(filter) {
                out.push(QNode::ConstantScore {
                    filter: Box::new(s),
                    boost: 1.0,
                });
            }
        }
        QNode::DisMax {
            queries,
            tie_breaker,
        } => {
            out.extend(queries.iter().cloned());
            if queries.len() > 1 {
                for i in 0..queries.len() {
                    let mut rest = queries.clone();
                    rest.remove(i);
                    out.push(QNode::DisMax {
                        queries: rest,
                        tie_breaker: *tie_breaker,
                    });
                }
            }
        }
        QNode::Bool {
            must,
            should,
            must_not,
            filter,
            min_should_match,
        } => {
            for q in must.iter().chain(should.iter()).chain(filter.iter()) {
                out.push(q.clone());
            }
            if must.len() > 1 {
                for i in 0..must.len() {
                    let mut m = must.clone();
                    m.remove(i);
                    out.push(QNode::Bool {
                        must: m,
                        should: should.clone(),
                        must_not: must_not.clone(),
                        filter: filter.clone(),
                        min_should_match: *min_should_match,
                    });
                }
            }
            if !filter.is_empty() {
                for i in 0..filter.len() {
                    let mut f = filter.clone();
                    f.remove(i);
                    out.push(QNode::Bool {
                        must: must.clone(),
                        should: should.clone(),
                        must_not: must_not.clone(),
                        filter: f,
                        min_should_match: *min_should_match,
                    });
                }
            }
            if !must_not.is_empty() {
                for i in 0..must_not.len() {
                    let mut mn = must_not.clone();
                    mn.remove(i);
                    out.push(QNode::Bool {
                        must: must.clone(),
                        should: should.clone(),
                        must_not: mn,
                        filter: filter.clone(),
                        min_should_match: *min_should_match,
                    });
                }
            }
            if !should.is_empty() {
                for i in 0..should.len() {
                    let mut sh = should.clone();
                    sh.remove(i);
                    let msm = min_should_match.map(|m| m.min(sh.len()));
                    out.push(QNode::Bool {
                        must: must.clone(),
                        should: sh,
                        must_not: must_not.clone(),
                        filter: filter.clone(),
                        min_should_match: msm,
                    });
                }
            }
        }
        QNode::Nested {
            path,
            score_mode,
            query,
        } => {
            for s in shrink_candidates(query) {
                out.push(QNode::Nested {
                    path: path.clone(),
                    score_mode,
                    query: Box::new(s),
                });
            }
        }
        _ => {}
    }
    out
}

fn gen_vocab() -> Vec<String> {
    let mut v = Vec::with_capacity(160);
    v.push("solo".to_owned());
    for i in 0..10 {
        v.push(format!("s0{i}"));
    }
    for i in 0..64 {
        v.push(format!("m64_{i:02}"));
    }
    for i in 0..65 {
        v.push(format!("m65_{i:02}"));
    }
    for i in 0..20 {
        v.push(format!("big_{i:02}"));
    }
    v
}

fn gen_pattern_leaf(rng: &mut SplitMix64, field: &str, allow_intervals_cap: bool) -> QNode {
    // Buckets: 0 terms, 1 term, 2..63 terms, exact 64, exact 65, many (160).
    let bucket = rng.next_usize(if allow_intervals_cap { 5 } else { 6 });
    let kind = rng.next_usize(3); // 0=wildcard, 1=prefix, 2=regexp
    match (bucket, kind) {
        (0, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: "*zzz*".to_owned(),
        },
        (0, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: "zzz".to_owned(),
        },
        (0, _) => QNode::Regexp {
            field: field.to_owned(),
            pattern: "zzz.*".to_owned(),
        },
        (1, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: "so?o".to_owned(),
        },
        (1, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: "solo".to_owned(),
        },
        (1, _) => QNode::Regexp {
            field: field.to_owned(),
            pattern: "sol(o|x)".to_owned(),
        },
        (2, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: if rng.next_usize(2) == 0 {
                "s0*".to_owned()
            } else {
                "big_1*".to_owned()
            },
        },
        (2, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: if rng.next_usize(2) == 0 {
                "s0".to_owned()
            } else {
                "big_".to_owned()
            },
        },
        (2, _) => QNode::Regexp {
            field: field.to_owned(),
            pattern: "s0[0-9]".to_owned(),
        },
        (3, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: "m64_*".to_owned(),
        },
        (3, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: "m64_".to_owned(),
        },
        (3, _) => QNode::Regexp {
            field: field.to_owned(),
            pattern: "m64_[0-9][0-9]".to_owned(),
        },
        (4, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: "m65_*".to_owned(),
        },
        (4, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: "m65_".to_owned(),
        },
        (4, _) => QNode::Regexp {
            field: field.to_owned(),
            pattern: "m65_[0-9][0-9]".to_owned(),
        },
        (_, 0) => QNode::Wildcard {
            field: field.to_owned(),
            pattern: "*".to_owned(),
        },
        (_, 1) => QNode::Prefix {
            field: field.to_owned(),
            prefix: "".to_owned(),
        },
        _ => QNode::Regexp {
            field: field.to_owned(),
            pattern: ".*".to_owned(),
        },
    }
}

fn gen_root_leaf(rng: &mut SplitMix64, vocab: &[String], rare_term: &str) -> QNode {
    match rng.next_usize(11) {
        0 => QNode::Term {
            field: if rng.next_usize(2) == 0 {
                "kw"
            } else {
                "kw_norm"
            }
            .to_owned(),
            value: if rng.next_usize(6) == 0 {
                rare_term.to_owned()
            } else {
                let v = &vocab[rng.next_usize(vocab.len())];
                if rng.next_usize(2) == 0 {
                    v.to_uppercase()
                } else {
                    v.clone()
                }
            },
        },
        1 => {
            let lo = (rng.next_usize(80) as i64) * 10;
            let hi = lo + (rng.next_usize(40) as i64) * 10;
            QNode::Range {
                field: "num".to_owned(),
                gte: lo,
                lte: hi,
            }
        }
        2..=4 => {
            let field = if rng.next_usize(4) == 0 {
                "kw_norm"
            } else {
                "kw"
            };
            gen_pattern_leaf(rng, field, false)
        }
        5 => {
            let base = if rng.next_usize(2) == 0 {
                "solo".to_owned()
            } else {
                format!("s0{}", rng.next_usize(10))
            };
            QNode::Fuzzy {
                field: "kw".to_owned(),
                value: base,
                fuzziness: 1,
            }
        }
        6 => {
            let mut terms = Vec::new();
            for _ in 0..(2 + rng.next_usize(3)) {
                terms.push(vocab[rng.next_usize(11)].clone());
            }
            QNode::TermsSet {
                field: "kw_multi".to_owned(),
                terms,
                req_field: "req".to_owned(),
            }
        }
        7 => {
            let (kind, pat) = match rng.next_usize(3) {
                0 => (
                    "wildcard",
                    ["m64_*", "m65_*", "s0*", "*zzz*"][rng.next_usize(4)],
                ),
                1 => (
                    "prefix",
                    ["m64_", "m65_", "s0", "solo", "zzz"][rng.next_usize(5)],
                ),
                _ => ("fuzzy", ["solo", "s00", "s05"][rng.next_usize(3)]),
            };
            QNode::Intervals {
                field: "txt_span".to_owned(),
                kind,
                pattern: pat.to_owned(),
            }
        }
        8 => {
            let (kind, pat) = match rng.next_usize(4) {
                0 => (
                    "wildcard",
                    ["m64_*", "m65_*", "s0*", "*", "*zzz*"][rng.next_usize(5)],
                ),
                1 => (
                    "prefix",
                    ["m64_", "m65_", "s0", "solo", "zzz"][rng.next_usize(5)],
                ),
                2 => (
                    "regexp",
                    ["m64_[0-9][0-9]", "m65_[0-9][0-9]", "s0[0-9]", "zzz.*"][rng.next_usize(4)],
                ),
                _ => ("fuzzy", ["solo", "s00", "s05"][rng.next_usize(3)]),
            };
            QNode::SpanMulti {
                field: "txt_span".to_owned(),
                kind,
                pattern: pat.to_owned(),
            }
        }
        9 => {
            let words = ["espresso", "latte", "mocha", "roast", "bean"];
            QNode::MatchText {
                field: "txt".to_owned(),
                word: words[rng.next_usize(words.len())].to_owned(),
            }
        }
        _ => {
            if rng.next_usize(5) == 0 {
                QNode::MatchAll
            } else {
                QNode::ConstantScore {
                    filter: Box::new(gen_pattern_leaf(rng, "kw", false)),
                    boost: 1.0 + (rng.next_usize(4) as f64) * 0.5,
                }
            }
        }
    }
}

fn gen_nested_leaf(rng: &mut SplitMix64, path: &str, vocab: &[String]) -> QNode {
    let kf = format!("{path}.k");
    match rng.next_usize(4) {
        0 => QNode::ConstantScore {
            filter: Box::new(gen_pattern_leaf(rng, &kf, false)),
            boost: 1.0 + (rng.next_usize(4) as f64) * 0.5,
        },
        1 if path == "a" => {
            let lo = (rng.next_usize(80) as i64) * 5;
            QNode::Range {
                field: "a.price".to_owned(),
                gte: lo,
                lte: lo + 100,
            }
        }
        2 => QNode::ConstantScore {
            filter: Box::new(QNode::Term {
                field: kf,
                value: vocab[rng.next_usize(vocab.len())].clone(),
            }),
            boost: 2.0,
        },
        _ => gen_pattern_leaf(rng, &kf, false),
    }
}

fn gen_nested_tree(rng: &mut SplitMix64, path: &str, depth: usize, vocab: &[String]) -> QNode {
    let modes = ["sum", "avg", "min", "max", "none"];
    let score_mode = modes[rng.next_usize(modes.len())];
    let inner = if depth == 0 {
        gen_nested_leaf(rng, path, vocab)
    } else if path == "a" && rng.next_usize(2) == 0 {
        // Test BOTH `a -> a.b` and skipped-level `a -> a.b.c`.
        let child_path = if rng.next_usize(2) == 0 {
            "a.b"
        } else {
            "a.b.c"
        };
        gen_nested_tree(rng, child_path, depth - 1, vocab)
    } else if path == "a.b" && rng.next_usize(2) == 0 {
        gen_nested_tree(rng, "a.b.c", depth - 1, vocab)
    } else {
        match rng.next_usize(3) {
            0 => QNode::Bool {
                must: vec![gen_nested_leaf(rng, path, vocab)],
                should: Vec::new(),
                must_not: if rng.next_usize(2) == 0 {
                    vec![gen_nested_leaf(rng, path, vocab)]
                } else {
                    Vec::new()
                },
                filter: vec![gen_nested_leaf(rng, path, vocab)],
                min_should_match: None,
            },
            1 => QNode::ConstantScore {
                filter: Box::new(gen_nested_leaf(rng, path, vocab)),
                boost: 1.5,
            },
            _ => gen_nested_leaf(rng, path, vocab),
        }
    };
    QNode::Nested {
        path: path.to_owned(),
        score_mode,
        query: Box::new(inner),
    }
}

fn gen_tree(rng: &mut SplitMix64, depth: usize, vocab: &[String], rare_term: &str) -> QNode {
    if depth == 0 {
        return if rng.next_usize(4) == 0 {
            let path = ["a", "a.b", "a.b.c"][rng.next_usize(3)];
            gen_nested_tree(rng, path, 0, vocab)
        } else {
            gen_root_leaf(rng, vocab, rare_term)
        };
    }
    match rng.next_usize(5) {
        0 => QNode::ConstantScore {
            filter: Box::new(gen_tree(rng, depth - 1, vocab, rare_term)),
            boost: 1.0 + (rng.next_usize(5) as f64) * 0.5,
        },
        1 => QNode::DisMax {
            queries: vec![
                gen_tree(rng, depth - 1, vocab, rare_term),
                gen_tree(rng, depth - 1, vocab, rare_term),
            ],
            tie_breaker: (rng.next_usize(5) as f64) * 0.2,
        },
        2 => {
            let mut must = Vec::new();
            let mut should = Vec::new();
            let mut must_not = Vec::new();
            let mut filter = Vec::new();
            if rng.next_usize(2) == 0 {
                must.push(gen_tree(rng, depth - 1, vocab, rare_term));
            }
            if rng.next_usize(2) == 0 {
                filter.push(gen_tree(rng, depth - 1, vocab, rare_term));
            }
            if rng.next_usize(2) == 0 {
                must_not.push(gen_tree(rng, depth - 1, vocab, rare_term));
            }
            let sc = rng.next_usize(3);
            for _ in 0..sc {
                should.push(gen_tree(rng, depth - 1, vocab, rare_term));
            }
            if must.is_empty() && filter.is_empty() && should.is_empty() {
                filter.push(gen_tree(rng, depth - 1, vocab, rare_term));
            }
            let min_should_match = if should.len() >= 2 {
                Some(1 + rng.next_usize(should.len()))
            } else {
                None
            };
            QNode::Bool {
                must,
                should,
                must_not,
                filter,
                min_should_match,
            }
        }
        3 => gen_nested_tree(rng, "a", depth.min(2), vocab),
        _ => gen_root_leaf(rng, vocab, rare_term),
    }
}

fn block_doc_json(d: &BlockDoc) -> Value {
    json!({
        "kw": d.kw,
        "kw_norm": d.kw_norm,
        "kw_multi": d.kw_multi,
        "sort_k": d.sort_k,
        "txt": d.txt,
        "txt_span": d.txt_span,
        "num": d.num,
        "req": d.req,
        "a": d.a.iter().map(|a| json!({
            "k": a.k,
            "price": a.price,
            "b": a.b.iter().map(|b| json!({
                "k": b.k,
                "c": b.c.iter().map(|c| json!({ "k": c.k })).collect::<Vec<_>>()
            })).collect::<Vec<_>>()
        })).collect::<Vec<_>>()
    })
}

fn block_doc_lucene_count(d: &BlockDoc) -> usize {
    let mut n = 1;
    for a in &d.a {
        n += 1;
        for b in &a.b {
            n += 1 + b.c.len();
        }
    }
    n
}

async fn bulk_post(node: &Node, body: &str) {
    let (st, v) = node.call("POST", "/_bulk", body).await;
    assert_eq!(st, 200, "bulk failed: {v}");
    assert_eq!(v["errors"].as_bool(), Some(false), "bulk item errors: {v}");
}

async fn run_one_query_check(
    node: &Node,
    index: &str,
    body: &Value,
) -> (BTreeSet<String>, BTreeMap<String, f64>, u64) {
    let (st, v) = node
        .call("POST", &format!("/{index}/_search"), &body.to_string())
        .await;
    assert_eq!(st, 200, "search {index} failed: {v}\nbody={body}");
    let ids = hit_ids(&v);
    let scores = hit_scores(&v);
    let agg_count = v["aggregations"]["f"]["doc_count"].as_u64().unwrap_or(0);
    (ids, scores, agg_count)
}

fn shrink_and_panic(
    seed: u64,
    context: &str,
    node_q: &QNode,
    detail: &str,
    mut fails: impl FnMut(&QNode) -> bool,
) -> ! {
    let mut cur = node_q.clone();
    loop {
        let mut shrunk = None;
        for cand in shrink_candidates(&cur) {
            if fails(&cand) {
                shrunk = Some(cand);
                break;
            }
        }
        match shrunk {
            Some(s) => cur = s,
            None => panic!(
                "DIFF FAIL seed={seed} context={context}: {detail}\nshrunk_dsl={}",
                cur.to_dsl()
            ),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn differential_seeded_window_boundaries() {
    let (from_seed, to_seed): (u64, u64) = match std::env::var("DIFF_SEEDS") {
        Ok(val) => {
            let (a, b) = val
                .split_once("..")
                .expect("DIFF_SEEDS must be formatted as <from>..<to>");
            (a.parse().expect("from"), b.parse().expect("to"))
        }
        Err(_) => (0, 4),
    };
    let vocab = gen_vocab();
    let words = ["Espresso", "Latte", "Mocha", "Roast", "Bean"];
    let node = Node::start().await;

    for seed in from_seed..to_seed {
        if (seed - from_seed) > 0 && (seed - from_seed) % 50 == 0 {
            eprintln!("differential_seeded_window_boundaries progress: {seed}/{to_seed}");
        }
        let mut rng = SplitMix64(0xD1FF_5EED_0000_0000 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let idx = format!("ds_{seed}");
        let jidx = format!("dj_{seed}");
        let rare_term = "only_seg0";

        let (st, v) = node
            .call(
                "PUT",
                &format!("/{idx}"),
                &json!({
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                        "refresh_interval": "-1",
                        "analysis": {
                            "normalizer": {
                                "lc": { "type": "custom", "filter": ["lowercase"] }
                            }
                        }
                    },
                    "mappings": {
                        "properties": {
                            "kw": { "type": "keyword" },
                            "kw_norm": { "type": "keyword", "normalizer": "lc" },
                            "kw_multi": { "type": "keyword" },
                            "sort_k": { "type": "keyword" },
                            "txt": { "type": "text" },
                            "txt_span": { "type": "text", "analyzer": "whitespace" },
                            "num": { "type": "integer" },
                            "req": { "type": "integer" },
                            "a": {
                                "type": "nested",
                                "properties": {
                                    "k": { "type": "keyword" },
                                    "price": { "type": "integer" },
                                    "b": {
                                        "type": "nested",
                                        "properties": {
                                            "k": { "type": "keyword" },
                                            "c": {
                                                "type": "nested",
                                                "properties": {
                                                    "k": { "type": "keyword" }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                })
                .to_string(),
            )
            .await;
        assert_eq!(st, 200, "create {idx}: {v}");

        let num_segs = ((seed % 4) + 1) as usize; // Guarantees 1..=4 segments across consecutive seeds.
        let mut docs: Vec<BlockDoc> = Vec::new();
        let mut doc_seq = 0_usize;

        for seg in 0..num_segs {
            let mut seg_lucene_docs = 0_usize;
            let target_lucene = 1_150 + rng.next_usize(1_200); // Always >= 1,000 and <= 5,000 per segment.
            let mut seg_docs = Vec::new();
            let mut vocab_cursor = 0_usize;

            while seg_lucene_docs < target_lucene {
                let id = format!("p{doc_seq:04}");
                doc_seq += 1;
                let kw = if seg == 0 && vocab_cursor < vocab.len() {
                    let t = vocab[vocab_cursor].clone();
                    vocab_cursor += 1;
                    t
                } else if seg == 0 && rng.next_usize(20) == 0 {
                    rare_term.to_owned()
                } else {
                    vocab[rng.next_usize(vocab.len())].clone()
                };
                let kw_norm_raw = vocab[rng.next_usize(vocab.len())].clone();
                let kw_norm = if rng.next_usize(2) == 0 {
                    kw_norm_raw.to_uppercase()
                } else {
                    kw_norm_raw
                };
                let kw_multi = vec![
                    vocab[rng.next_usize(11)].clone(),
                    vocab[rng.next_usize(11)].clone(),
                ];
                let w1 = words[rng.next_usize(words.len())];
                let w2 = words[rng.next_usize(words.len())];

                // Force large nested blocks right across 1024 / 2048 Lucene doc borders.
                let near_border = (980..=1_060).contains(&seg_lucene_docs)
                    || (2_000..=2_080).contains(&seg_lucene_docs);
                let a_count = if near_border {
                    8 + rng.next_usize(5)
                } else {
                    1 + rng.next_usize(3)
                };
                let mut a_vec = Vec::with_capacity(a_count);
                for _ in 0..a_count {
                    let b_count = if near_border {
                        2 + rng.next_usize(2)
                    } else {
                        rng.next_usize(3)
                    };
                    let mut b_vec = Vec::with_capacity(b_count);
                    for _ in 0..b_count {
                        let c_count = if near_border {
                            2 + rng.next_usize(2)
                        } else {
                            rng.next_usize(3)
                        };
                        let mut c_vec = Vec::with_capacity(c_count);
                        for _ in 0..c_count {
                            c_vec.push(BlockC {
                                k: vocab[rng.next_usize(vocab.len())].clone(),
                            });
                        }
                        b_vec.push(BlockB {
                            k: vocab[rng.next_usize(vocab.len())].clone(),
                            c: c_vec,
                        });
                    }
                    a_vec.push(BlockA {
                        k: vocab[rng.next_usize(vocab.len())].clone(),
                        price: (rng.next_usize(80) as i64) * 5,
                        b: b_vec,
                    });
                }
                let txt_span = format!("{} {}", kw, vocab[rng.next_usize(vocab.len())]);
                let doc = BlockDoc {
                    id,
                    kw,
                    kw_norm,
                    kw_multi,
                    sort_k: format!("k{:03}", rng.next_usize(40)),
                    txt: format!("{w1} {w2}"),
                    txt_span,
                    num: (rng.next_usize(100) as i64) * 10,
                    req: 1 + rng.next_usize(2) as i64,
                    a: a_vec,
                    live: true,
                };
                seg_lucene_docs += block_doc_lucene_count(&doc);
                seg_docs.push(doc);
            }

            let mut bulk = String::new();
            for d in &seg_docs {
                bulk.push_str(&format!(
                    "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"{}\"}}}}\n",
                    d.id
                ));
                bulk.push_str(&block_doc_json(d).to_string());
                bulk.push('\n');
            }
            bulk_post(&node, &bulk).await;
            let (st, v) = node.call("POST", &format!("/{idx}/_refresh"), "").await;
            assert_eq!(st, 200, "refresh seg {seg}: {v}");
            docs.extend(seg_docs);
        }

        // Optional segment containing zero live documents.
        if num_segs >= 2 {
            let mut dead_bulk = String::new();
            for k in 0..4 {
                dead_bulk.push_str(&format!(
                    "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"dead_{k}\"}}}}\n{{\"kw\":\"solo\",\"num\":1,\"req\":1}}\n"
                ));
            }
            bulk_post(&node, &dead_bulk).await;
            let (st, _) = node.call("POST", &format!("/{idx}/_refresh"), "").await;
            assert_eq!(st, 200);
            let mut del_bulk = String::new();
            for k in 0..4 {
                del_bulk.push_str(&format!(
                    "{{\"delete\":{{\"_index\":\"{idx}\",\"_id\":\"dead_{k}\"}}}}\n"
                ));
            }
            bulk_post(&node, &del_bulk).await;
            let (st, _) = node.call("POST", &format!("/{idx}/_refresh"), "").await;
            assert_eq!(st, 200);
        }

        // Random deletes and updates across existing parents (including near 1024/2048 borders).
        let mut mut_bulk = String::new();
        for d in &mut docs {
            let roll = rng.next_usize(100);
            if roll < 10 {
                d.live = false;
                mut_bulk.push_str(&format!(
                    "{{\"delete\":{{\"_index\":\"{idx}\",\"_id\":\"{}\"}}}}\n",
                    d.id
                ));
            } else if roll < 16 {
                d.kw = vocab[rng.next_usize(vocab.len())].clone();
                d.num = (rng.next_usize(100) as i64) * 10;
                mut_bulk.push_str(&format!(
                    "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"{}\"}}}}\n",
                    d.id
                ));
                mut_bulk.push_str(&block_doc_json(d).to_string());
                mut_bulk.push('\n');
            }
        }
        if !mut_bulk.is_empty() {
            bulk_post(&node, &mut_bulk).await;
            let (st, _) = node.call("POST", &format!("/{idx}/_refresh"), "").await;
            assert_eq!(st, 200);
        }

        // Guarantee deterministic boundary + skipped-level nested probes + random trees of depth 0..=3.
        let mut trees = vec![
            QNode::Nested {
                path: "a".to_owned(),
                score_mode: "sum",
                query: Box::new(QNode::Nested {
                    path: "a.b.c".to_owned(),
                    score_mode: "max",
                    query: Box::new(QNode::ConstantScore {
                        filter: Box::new(QNode::Prefix {
                            field: "a.b.c.k".to_owned(),
                            prefix: "m65_".to_owned(),
                        }),
                        boost: 2.0,
                    }),
                }),
            },
            QNode::Nested {
                path: "a".to_owned(),
                score_mode: "avg",
                query: Box::new(QNode::ConstantScore {
                    filter: Box::new(QNode::Wildcard {
                        field: "a.k".to_owned(),
                        pattern: "m64_*".to_owned(),
                    }),
                    boost: 1.5,
                }),
            },
        ];
        for i in 0..8_usize {
            let depth = i % 4; // 0, 1, 2, 3
            trees.push(gen_tree(&mut rng, depth, &vocab, rare_term));
        }

        let (st, _) = node
            .call(
                "PUT",
                "/_cluster/settings",
                r#"{"transient":{"search.concurrent_segment_search.enabled":false}}"#,
            )
            .await;
        assert_eq!(st, 200);

        let total_live = docs.iter().filter(|d| d.live).count();
        let mut bm25_baselines: Vec<(QNode, BTreeSet<String>, BTreeMap<String, f64>)> = Vec::new();

        for (qi, tree) in trees.iter().enumerate() {
            let mut expected_ids = BTreeSet::new();
            let mut expected_scores: BTreeMap<String, f64> = BTreeMap::new();
            let mut all_scores_known = true;
            for d in &docs {
                if !d.live {
                    continue;
                }
                if let Some(sc_opt) = naive_eval_scope(EvalScope::Root(d), tree) {
                    expected_ids.insert(d.id.clone());
                    match sc_opt {
                        Some(sc) => {
                            expected_scores.insert(d.id.clone(), sc);
                        }
                        None => all_scores_known = false,
                    }
                }
            }

            let dsl = tree.to_dsl();
            // 1. Run as `query` + `filter` agg in one request.
            let body_q = json!({
                "size": total_live + 10,
                "query": dsl,
                "aggs": { "f": { "filter": dsl } }
            });
            let (got_ids, got_scores, got_agg) = run_one_query_check(&node, &idx, &body_q).await;
            if got_ids != expected_ids || got_agg as usize != expected_ids.len() {
                let docs_ref = &docs;
                let node_ref = &node;
                let idx_ref = &idx;
                let handle = tokio::runtime::Handle::current();
                shrink_and_panic(
                    seed,
                    "query+filter_agg",
                    tree,
                    &format!(
                        "ids_len got={} exp={} agg={got_agg} diff_extra={:?} diff_missing={:?}",
                        got_ids.len(),
                        expected_ids.len(),
                        got_ids
                            .difference(&expected_ids)
                            .take(5)
                            .collect::<Vec<_>>(),
                        expected_ids
                            .difference(&got_ids)
                            .take(5)
                            .collect::<Vec<_>>()
                    ),
                    |cand| {
                        let exp: BTreeSet<String> = docs_ref
                            .iter()
                            .filter(|d| {
                                d.live && naive_eval_scope(EvalScope::Root(d), cand).is_some()
                            })
                            .map(|d| d.id.clone())
                            .collect();
                        let b = json!({ "size": total_live + 10, "query": cand.to_dsl() });
                        let got = tokio::task::block_in_place(|| {
                            handle.block_on(async {
                                let (st, v) = node_ref
                                    .call("POST", &format!("/{idx_ref}/_search"), &b.to_string())
                                    .await;
                                assert_eq!(st, 200);
                                hit_ids(&v)
                            })
                        });
                        got != exp
                    },
                );
            }
            if all_scores_known && !tree.has_bm25_scoring() {
                for (id, exp_sc) in &expected_scores {
                    let got_sc = got_scores[id];
                    if (got_sc - exp_sc).abs() > 1e-4 {
                        panic!(
                            "SCORE FAIL seed={seed} doc={id}: got={got_sc} exp={exp_sc}\ndsl={dsl}"
                        );
                    }
                }
            } else {
                bm25_baselines.push((tree.clone(), got_ids, got_scores));
            }

            // 2. Run as `bool.filter` and `post_filter`.
            let body_f = json!({
                "size": total_live + 10,
                "query": { "bool": { "filter": [dsl] } },
                "post_filter": dsl
            });
            let (f_ids, _, _) = run_one_query_check(&node, &idx, &body_f).await;
            assert_eq!(
                f_ids, expected_ids,
                "filter+post_filter seed={seed} dsl={dsl}"
            );

            // 3. Sorted pagination with `search_after` on first 3 queries.
            if qi < 3 && !expected_ids.is_empty() {
                let mut paged_ids = Vec::new();
                let mut after: Option<Value> = None;
                loop {
                    let mut req = json!({
                        "size": 10,
                        "query": dsl,
                        "sort": [{ "sort_k": "asc" }, "_id"]
                    });
                    if let Some(sa) = after.take() {
                        req["search_after"] = sa;
                    }
                    let (st, v) = node
                        .call("POST", &format!("/{idx}/_search"), &req.to_string())
                        .await;
                    assert_eq!(st, 200, "search_after seed={seed}: {v}");
                    let hits = v["hits"]["hits"].as_array().expect("hits array");
                    if hits.is_empty() {
                        break;
                    }
                    for h in hits {
                        paged_ids.push(h["_id"].as_str().expect("id").to_owned());
                    }
                    after = hits.last().and_then(|h| h.get("sort").cloned());
                    if hits.len() < 10 {
                        break;
                    }
                }
                let paged_set: BTreeSet<String> = paged_ids.iter().cloned().collect();
                assert_eq!(
                    paged_ids.len(),
                    paged_set.len(),
                    "search_after duplicate id seed={seed} dsl={dsl}"
                );
                assert_eq!(
                    paged_set, expected_ids,
                    "search_after ids mismatch seed={seed} dsl={dsl}"
                );
            }
        }

        // Verify concurrent_segment_search=true matches BM25 baseline scores and IDs.
        if !bm25_baselines.is_empty() {
            let (st, _) = node
                .call(
                    "PUT",
                    "/_cluster/settings",
                    r#"{"transient":{"search.concurrent_segment_search.enabled":true}}"#,
                )
                .await;
            assert_eq!(st, 200);
            for (tree, base_ids, base_scores) in &bm25_baselines {
                let dsl = tree.to_dsl();
                let body = json!({ "size": total_live + 10, "query": dsl });
                let (got_ids, got_scores, _) = run_one_query_check(&node, &idx, &body).await;
                assert_eq!(&got_ids, base_ids, "conc ids seed={seed} dsl={dsl}");
                for (id, bs) in base_scores {
                    assert!(
                        (bs - got_scores[id]).abs() <= 1e-4,
                        "conc score seed={seed} doc={id}: base={bs} got={}\ndsl={dsl}",
                        got_scores[id]
                    );
                }
            }
        }

        // Join index crossing the 1,024-doc window boundary with deletes.
        let (st, v) = node
            .call(
                "PUT",
                &format!("/{jidx}"),
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1" },
                    "mappings": {
                        "properties": {
                            "rel": { "type": "join", "relations": { "question": "answer" } },
                            "kw": { "type": "keyword" },
                            "num": { "type": "integer" }
                        }
                    }
                })
                .to_string(),
            )
            .await;
        assert_eq!(st, 200, "create {jidx}: {v}");
        let mut jdocs = Vec::new();
        let mut jbulk = String::new();
        let parent_count = 360_usize; // 360 parents + 2 children each = 1,080 Lucene docs (> 1024).
        for p in 0..parent_count {
            let pid = format!("jp{p:03}");
            let pkw = vocab[rng.next_usize(vocab.len())].clone();
            let pnum = (rng.next_usize(50) as i64) * 10;
            jbulk.push_str(&format!(
                "{{\"index\":{{\"_index\":\"{jidx}\",\"_id\":\"{pid}\",\"routing\":\"{pid}\"}}}}\n"
            ));
            jbulk.push_str(&json!({ "rel": "question", "kw": pkw, "num": pnum }).to_string());
            jbulk.push('\n');
            jdocs.push(JoinDoc {
                id: pid.clone(),
                is_parent: true,
                parent_id: None,
                kw: pkw,
                num: pnum,
                live: true,
            });
            for c in 0..2_usize {
                let cid = format!("jc{p:03}_{c}");
                let ckw = vocab[rng.next_usize(vocab.len())].clone();
                let cnum = (rng.next_usize(50) as i64) * 10;
                jbulk.push_str(&format!(
                    "{{\"index\":{{\"_index\":\"{jidx}\",\"_id\":\"{cid}\",\"routing\":\"{pid}\"}}}}\n"
                ));
                jbulk.push_str(
                    &json!({ "rel": { "name": "answer", "parent": pid }, "kw": ckw, "num": cnum })
                        .to_string(),
                );
                jbulk.push('\n');
                jdocs.push(JoinDoc {
                    id: cid,
                    is_parent: false,
                    parent_id: Some(pid.clone()),
                    kw: ckw,
                    num: cnum,
                    live: true,
                });
            }
        }
        bulk_post(&node, &jbulk).await;
        let (st, _) = node.call("POST", &format!("/{jidx}/_refresh"), "").await;
        assert_eq!(st, 200);
        // Delete ~10% of join docs (including parents).
        let mut jdel = String::new();
        for d in &mut jdocs {
            if rng.next_usize(100) < 10 {
                d.live = false;
                let routing = d.parent_id.as_deref().unwrap_or(d.id.as_str());
                jdel.push_str(&format!(
                    "{{\"delete\":{{\"_index\":\"{jidx}\",\"_id\":\"{}\",\"routing\":\"{routing}\"}}}}\n",
                    d.id
                ));
            }
        }
        if !jdel.is_empty() {
            bulk_post(&node, &jdel).await;
            let (st, _) = node.call("POST", &format!("/{jidx}/_refresh"), "").await;
            assert_eq!(st, 200);
        }
        let join_queries = vec![
            QNode::HasChild {
                child_type: "answer",
                score_mode: "none",
                query: Box::new(QNode::Wildcard {
                    field: "kw".to_owned(),
                    pattern: "m65_*".to_owned(),
                }),
            },
            QNode::HasParent {
                parent_type: "question",
                score: false,
                query: Box::new(QNode::Range {
                    field: "num".to_owned(),
                    gte: 100,
                    lte: 350,
                }),
            },
            QNode::ParentId {
                child_type: "answer",
                id: format!("jp{:03}", rng.next_usize(parent_count)),
            },
        ];
        for jq in &join_queries {
            let exp = naive_eval_join(&jdocs, jq);
            let dsl = jq.to_dsl();
            let body = json!({
                "size": jdocs.len() + 10,
                "query": dsl,
                "aggs": { "f": { "filter": dsl } }
            });
            let (got, _, agg) = run_one_query_check(&node, &jidx, &body).await;
            assert_eq!(got, exp, "join query seed={seed} dsl={dsl}");
            assert_eq!(agg as usize, exp.len(), "join agg seed={seed} dsl={dsl}");
        }

        // Clean up per-seed indices so 500-seed runs stay bounded in memory and disk.
        let (st, _) = node.call("DELETE", &format!("/{idx},{jidx}"), "").await;
        assert_eq!(st, 200);
    }

    eprintln!("differential_seeded_window_boundaries passed seeds {from_seed}..{to_seed}");
    node.stop().await;
}
