//! Painless Conformance Suite.
//!
//! Fast CI tests (always run in `cargo nextest run -p quorix-conformance`):
//! - `painless_yaml_e2e_suite`
//! - `painless_cross_tier_differential_fuzz_ci`
//! - `painless_script_score_tier1_bench_ci`
//!
//! Full-scale & live OpenSearch 3.10.1 differential tests (`#[ignore]`):
//! - `painless_cross_tier_differential_fuzz_100k`
//! - `painless_script_score_vs_opensearch_jvm_bench`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{
    ConformanceHttpClient, DEFAULT_PAINLESS_SEED, HttpRequest, PainlessFuzzConfig,
    run_painless_differential_fuzz, run_script_score_benchmark, run_scripted_metric_benchmark,
};
use serde_json::{Value, json};

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp data dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn start_ephemeral_node(
    prefix: &str,
    node_name: &str,
) -> (QuorixNode, TempDataDir, ConformanceHttpClient, String) {
    let temp = TempDataDir::new(prefix);
    let node = QuorixNode::start(NodeConfig {
        node_name: node_name.to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .expect("start QuorixNode");
    let url = format!("http://{}", node.local_addr());
    let client = ConformanceHttpClient::new(&url).with_timeout(Duration::from_secs(60));
    (node, temp, client, url)
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    send_json_query(client, method, path, Vec::new(), body).await
}

async fn send_json_query(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: Vec<(String, String)>,
    body: Option<&Value>,
) -> (u16, Value) {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: body.map(|b| b.to_string().into_bytes()),
        })
        .await
        .expect("http send");
    let parsed = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&resp.body).into_owned() }));
    (resp.status, parsed)
}

async fn send_json_ok(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Value {
    let (status, value) = send_json(client, method, path, body).await;
    assert!(
        (200..300).contains(&status),
        "{method} {path} returned HTTP {status}: {value}"
    );
    value
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn painless_yaml_e2e_suite() {
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_painless_e2e", "quorix-painless-e2e").await;

    // 1. Stored scripts CRUD (`PUT/GET/DELETE /_scripts/{id}`, `PUT /_scripts/{id}/{context}`).
    let put_resp = send_json_ok(
        &client,
        "PUT",
        "/_scripts/calc-total",
        Some(&json!({
            "script": {
                "lang": "painless",
                "source": "return params.price * params.qty;"
            }
        })),
    )
    .await;
    assert_eq!(put_resp["acknowledged"], json!(true));

    let get_resp = send_json_ok(&client, "GET", "/_scripts/calc-total", None).await;
    assert_eq!(get_resp["found"], json!(true));
    assert_eq!(get_resp["_id"], json!("calc-total"));
    assert_eq!(get_resp["script"]["lang"], json!("painless"));

    let put_ctx = send_json_ok(
        &client,
        "PUT",
        "/_scripts/score-boost/score",
        Some(&json!({
            "script": {
                "lang": "painless",
                "source": "return _score * params.factor;"
            }
        })),
    )
    .await;
    assert_eq!(put_ctx["acknowledged"], json!(true));

    let del_resp = send_json_ok(&client, "DELETE", "/_scripts/calc-total", None).await;
    assert_eq!(del_resp["acknowledged"], json!(true));

    let (missing_status, missing_body) =
        send_json(&client, "GET", "/_scripts/calc-total", None).await;
    assert_eq!(
        missing_status, 404,
        "deleted script should return 404: {missing_body}"
    );

    // 2. `POST /_scripts/painless/_execute` across contexts (`painless_test`, `score`, `filter`, `field`).
    let exec_test = send_json_ok(
        &client,
        "POST",
        "/_scripts/painless/_execute",
        Some(&json!({
            "script": {
                "source": "return params.x + params.y * 2L;",
                "params": { "x": 10, "y": 5 }
            },
            "context": "painless_test"
        })),
    )
    .await;
    assert_eq!(exec_test["result"], json!("20"));

    let exec_score = send_json_ok(
        &client,
        "POST",
        "/_scripts/painless/_execute",
        Some(&json!({
            "script": {
                "source": "return _score * params.boost;",
                "params": { "boost": 2.5 }
            },
            "context": "score",
            "context_setup": {
                "document": { "price": 100.0 }
            }
        })),
    )
    .await;
    assert!(
        exec_score.get("result").is_some(),
        "score execute missing result: {exec_score}"
    );

    let exec_filter = send_json_ok(
        &client,
        "POST",
        "/_scripts/painless/_execute",
        Some(&json!({
            "script": {
                "source": "return params.val > 10L;",
                "params": { "val": 42 }
            },
            "context": "filter"
        })),
    )
    .await;
    assert_eq!(exec_filter["result"], json!(true));

    let exec_field = send_json_ok(
        &client,
        "POST",
        "/_scripts/painless/_execute",
        Some(&json!({
            "script": {
                "source": "return doc['price'].value * 1.2;"
            },
            "context": "field",
            "context_setup": {
                "index": "painless_exec_idx",
                "document": { "price": 50.0 }
            }
        })),
    )
    .await;
    assert!(
        exec_field.get("result").is_some(),
        "field execute missing result: {exec_field}"
    );

    // 3. Create index with mappings + derived fields and seed docs.
    send_json_ok(
        &client,
        "PUT",
        "/items",
        Some(&json!({
            "mappings": {
                "properties": {
                    "name": { "type": "text" },
                    "category": { "type": "keyword" },
                    "price": { "type": "double" },
                    "qty": { "type": "long" },
                    "weight": { "type": "double" },
                    "tag": { "type": "keyword" }
                },
                "derived": {
                    "line_total": {
                        "type": "double",
                        "prefilter_field": "tag",
                        "script": {
                            "source": "emit(doc['price'].value * (double)doc['qty'].value);"
                        }
                    }
                }
            }
        })),
    )
    .await;

    let docs = [
        (
            "1",
            json!({ "name": "alpha widget", "category": "electronics", "price": 100.0, "qty": 2, "weight": 1.5, "tag": "elec" }),
        ),
        (
            "2",
            json!({ "name": "beta widget", "category": "electronics", "price": 50.0, "qty": 4, "weight": 0.5, "tag": "elec" }),
        ),
        (
            "3",
            json!({ "name": "gamma book", "category": "books", "price": 20.0, "qty": 5, "weight": 0.8, "tag": "book" }),
        ),
    ];
    for (id, doc) in &docs {
        let (status, val) = send_json_query(
            &client,
            "PUT",
            &format!("/items/_doc/{id}"),
            vec![("refresh".to_owned(), "true".to_owned())],
            Some(doc),
        )
        .await;
        assert!(
            (200..300).contains(&status),
            "PUT /items/_doc/{id} failed HTTP {status}: {val}"
        );
    }

    // 4. `script_score`, `script` filter, `script_fields`, `_script` sort.
    let (ss_status, ss_body) = send_json(
        &client,
        "POST",
        "/items/_search",
        Some(&json!({
            "query": {
                "script_score": {
                    "query": { "match_all": {} },
                    "script": { "source": "return doc['price'].value * doc['weight'].value;" }
                }
            },
            "script_fields": {
                "gross": {
                    "script": { "source": "return doc['price'].value * (double)doc['qty'].value;" }
                }
            },
            "sort": [
                {
                    "_script": {
                        "type": "number",
                        "script": { "source": "return doc['price'].value;" },
                        "order": "desc"
                    }
                }
            ]
        })),
    )
    .await;
    assert_eq!(
        ss_status, 200,
        "script_score/script_fields/_script sort failed: {ss_body}"
    );
    assert!(
        ss_body["hits"]["hits"]
            .as_array()
            .is_some_and(|h| h.len() == 3),
        "expected 3 hits in script_score search: {ss_body}"
    );

    let (sf_status, sf_body) = send_json(
        &client,
        "POST",
        "/items/_search",
        Some(&json!({
            "query": {
                "bool": {
                    "filter": [
                        {
                            "script": {
                                "script": { "source": "return doc['price'].value >= 50.0;" }
                            }
                        }
                    ]
                }
            }
        })),
    )
    .await;
    assert_eq!(sf_status, 200, "script filter failed: {sf_body}");
    assert!(
        sf_body["hits"]["hits"]
            .as_array()
            .is_some_and(|h| h.len() == 2),
        "expected 2 hits for price >= 50 filter: {sf_body}"
    );

    // 5. `scripted_metric`, `bucket_script`, `bucket_selector` aggregations.
    let (agg_status, agg_body) = send_json(
        &client,
        "POST",
        "/items/_search",
        Some(&json!({
            "size": 0,
            "aggs": {
                "total_value": {
                    "scripted_metric": {
                        "init_script": "state.sum = 0.0;",
                        "map_script": "state.sum += doc['price'].value * (double)doc['qty'].value;",
                        "combine_script": "return state.sum;",
                        "reduce_script": "double s = 0.0; for (a in states) { s += a; } return s;"
                    }
                },
                "by_cat": {
                    "terms": { "field": "category" },
                    "aggs": {
                        "sum_price": { "sum": { "field": "price" } },
                        "sum_qty": { "sum": { "field": "qty" } },
                        "avg_unit": {
                            "bucket_script": {
                                "buckets_path": {
                                    "p": "sum_price",
                                    "q": "sum_qty"
                                },
                                "script": "params.p / params.q"
                            }
                        },
                        "high_total": {
                            "bucket_selector": {
                                "buckets_path": { "p": "sum_price" },
                                "script": "params.p >= 50.0"
                            }
                        }
                    }
                }
            }
        })),
    )
    .await;
    assert_eq!(agg_status, 200, "scripted aggs failed: {agg_body}");
    let total = agg_body["aggregations"]["total_value"]["value"].as_f64();
    assert!(
        total.is_some_and(|v| v > 0.0),
        "scripted_metric must sum price * qty: {agg_body}"
    );

    // 6. `derived` fields (`fields`, `query`, `sort`, `aggs`).
    let (der_status, der_body) = send_json(
        &client,
        "POST",
        "/items/_search",
        Some(&json!({
            "fields": ["line_total"],
            "query": {
                "range": { "line_total": { "gte": 100.0 } }
            },
            "sort": [{ "line_total": "desc" }],
            "aggs": {
                "line_stats": { "stats": { "field": "line_total" } }
            }
        })),
    )
    .await;
    assert_eq!(der_status, 200, "derived fields search failed: {der_body}");

    // 7. Scripted `_update` (`ctx._source` mutation, `ctx.op = 'noop'`, `ctx.op = 'delete'`).
    let (upd_mut_status, upd_mut_body) = send_json_query(
        &client,
        "POST",
        "/items/_update/1",
        vec![("refresh".to_owned(), "true".to_owned())],
        Some(&json!({
            "script": {
                "source": "ctx._source.qty = ctx._source.qty + params.delta;",
                "params": { "delta": 3 }
            }
        })),
    )
    .await;
    assert_eq!(
        upd_mut_status, 200,
        "scripted _update mutation failed: {upd_mut_body}"
    );
    assert_eq!(upd_mut_body["result"], json!("updated"));

    let (upd_noop_status, upd_noop_body) = send_json_query(
        &client,
        "POST",
        "/items/_update/2",
        vec![("refresh".to_owned(), "true".to_owned())],
        Some(&json!({
            "script": {
                "source": "ctx.op = 'noop';"
            }
        })),
    )
    .await;
    assert_eq!(
        upd_noop_status, 200,
        "scripted _update noop failed: {upd_noop_body}"
    );
    assert_eq!(upd_noop_body["result"], json!("noop"));

    let (upd_del_status, upd_del_body) = send_json_query(
        &client,
        "POST",
        "/items/_update/3",
        vec![("refresh".to_owned(), "true".to_owned())],
        Some(&json!({
            "script": {
                "source": "ctx.op = 'delete';"
            }
        })),
    )
    .await;
    assert_eq!(
        upd_del_status, 200,
        "scripted _update delete failed: {upd_del_body}"
    );
    assert_eq!(upd_del_body["result"], json!("deleted"));

    // 8. Ingest `script` processor.
    send_json_ok(
        &client,
        "PUT",
        "/_ingest/pipeline/painless-enrich",
        Some(&json!({
            "processors": [
                {
                    "script": {
                        "lang": "painless",
                        "source": "ctx._source.enriched = ctx._source.price * 2;"
                    }
                }
            ]
        })),
    )
    .await;

    let (sim_status, sim_body) = send_json(
        &client,
        "POST",
        "/_ingest/pipeline/painless-enrich/_simulate",
        Some(&json!({
            "docs": [{ "_source": { "price": 21 } }]
        })),
    )
    .await;
    assert_eq!(sim_status, 200, "ingest script simulate failed: {sim_body}");
    assert_eq!(
        sim_body["docs"][0]["doc"]["_source"]["enriched"],
        json!(42),
        "unexpected ingest simulate body: {sim_body}"
    );

    // 9. Compilation rate limiter (`429` after exceeding configured limit).
    let (settings_status, settings_body) = send_json(
        &client,
        "PUT",
        "/_cluster/settings",
        Some(&json!({
            "transient": {
                "script.max_compilations_rate": "2/5m"
            }
        })),
    )
    .await;
    assert_eq!(
        settings_status, 200,
        "set script.max_compilations_rate failed: {settings_body}"
    );

    let mut saw_429 = false;
    for i in 0..8 {
        let (st, body) = send_json(
            &client,
            "POST",
            "/_scripts/painless/_execute",
            Some(&json!({
                "script": {
                    "source": format!("return {i}L + 100L;")
                },
                "context": "painless_test"
            })),
        )
        .await;
        if st == 429 {
            saw_429 = true;
            assert!(
                body["error"]["type"]
                    .as_str()
                    .is_some_and(|t| t.contains("circuit_breaking") || t.contains("script")),
                "unexpected 429 envelope: {body}"
            );
            break;
        }
    }
    assert!(
        saw_429,
        "expected HTTP 429 after exceeding script.max_compilations_rate=2/5m"
    );

    let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;
}

#[test]
fn painless_cross_tier_differential_fuzz_ci() {
    let config = PainlessFuzzConfig::ci();
    let report = run_painless_differential_fuzz(&config);
    println!("[PAINLESS_FUZZ_CI] {}", report.to_summary_text());

    assert_eq!(
        report.compile_errors, 0,
        "unexpected compile errors in generated scripts: {:?}",
        report.first_divergence
    );
    assert_eq!(
        report.divergences, 0,
        "cross-tier divergence detected: {:?}",
        report.first_divergence
    );
    assert_eq!(report.passed + report.error_matches, report.iterations);
    assert!(report.passed > 0, "expected valid scripts to execute");
    assert!(
        report.error_matches > 0,
        "expected edge-case error scripts to match across tiers"
    );
    assert!(
        report.slab_checks > 0,
        "expected sealed RX SlabTier1Engine checks to execute"
    );
}

#[test]
fn painless_script_score_tier1_bench_ci() {
    let script = "return _score * (doc['price'].value / 100.0 + doc['weight'].value);";
    let score_report = run_script_score_benchmark(2_000, script, DEFAULT_PAINLESS_SEED)
        .expect("script_score bench");
    println!("[SCRIPT_SCORE_CI] {}", score_report.to_summary_text());

    assert_eq!(score_report.docs, 2_000);
    assert!(
        score_report.used_tier1,
        "expected script_score to promote to Tier-1 JIT after 1,000 docs"
    );
    assert_eq!(score_report.tier_state, "tier1_ready");
    assert!(score_report.docs_per_sec > 0.0);
    assert!(score_report.score_checksum.is_finite() && score_report.score_checksum > 0.0);
    assert!(score_report.latency.p99_us >= score_report.latency.p50_us);

    let metric_report =
        run_scripted_metric_benchmark(2_000, DEFAULT_PAINLESS_SEED).expect("scripted_metric bench");
    println!("[SCRIPTED_METRIC_CI] {}", metric_report.to_summary_text());

    assert_eq!(metric_report.docs, 2_000);
    assert!(
        metric_report.used_tier1,
        "expected scripted_metric to promote to Tier-1 JIT after 1,000 docs"
    );
    assert_eq!(metric_report.tier_state, "tier1_ready");
    assert!(metric_report.docs_per_sec > 0.0);
    assert!(metric_report.score_checksum.is_finite() && metric_report.score_checksum > 0.0);
}

#[test]
#[ignore = "full 100K-iteration cross-tier differential fuzzer (run manually)"]
fn painless_cross_tier_differential_fuzz_100k() {
    let config = PainlessFuzzConfig::full_100k();
    let report = run_painless_differential_fuzz(&config);
    println!("[PAINLESS_FUZZ_100K] {}", report.to_summary_text());

    assert_eq!(
        report.compile_errors, 0,
        "compile error in 100K fuzz: {:?}",
        report.first_divergence
    );
    assert_eq!(
        report.divergences, 0,
        "cross-tier divergence in 100K fuzz: {:?}",
        report.first_divergence
    );
    assert_eq!(report.passed + report.error_matches, 100_000);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires live OpenSearch 3.10.1 at OPENSEARCH_URL (default http://127.0.0.1:9200)"]
async fn painless_script_score_vs_opensearch_jvm_bench() {
    let os_url = std::env::var("OPENSEARCH_URL").unwrap_or_else(|_| "http://127.0.0.1:9200".into());
    let os_client = ConformanceHttpClient::new(&os_url).with_timeout(Duration::from_secs(60));
    let (node, _dir, q_client, _q_url) =
        start_ephemeral_node("quorix_painless_jvm_cmp", "quorix-painless-jvm-cmp").await;

    let doc_count = 10_000usize;
    let index = "painless_jvm_cmp";
    let mapping = json!({
        "mappings": {
            "properties": {
                "price": { "type": "double" },
                "weight": { "type": "double" }
            }
        }
    });
    let mut bulk = String::new();
    for i in 0..doc_count {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{i}\"}}}}\n"
        ));
        bulk.push_str(&format!(
            "{{\"price\":{:.2},\"weight\":{:.2}}}\n",
            10.0 + (i % 500) as f64,
            0.5 + (i % 10) as f64 * 0.25
        ));
    }

    for (label, client) in [("quorix", &q_client), ("opensearch_jvm", &os_client)] {
        let _ = send_json(client, "DELETE", &format!("/{index}"), None).await;
        send_json_ok(client, "PUT", &format!("/{index}"), Some(&mapping)).await;
        let bulk_resp = client
            .send(&HttpRequest {
                method: "POST".to_owned(),
                path: "/_bulk".to_owned(),
                query: vec![("refresh".to_owned(), "true".to_owned())],
                headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
                body: Some(bulk.clone().into_bytes()),
            })
            .await
            .expect("bulk send");
        assert!(
            (200..300).contains(&bulk_resp.status),
            "{label} bulk failed HTTP {}",
            bulk_resp.status
        );

        let query = json!({
            "size": 10,
            "query": {
                "script_score": {
                    "query": { "match_all": {} },
                    "script": { "source": "return _score * (doc['price'].value / 100.0 + doc['weight'].value);" }
                }
            }
        });
        // Warm-up.
        send_json_ok(client, "POST", &format!("/{index}/_search"), Some(&query)).await;

        let t0 = Instant::now();
        let rounds = 20usize;
        for _ in 0..rounds {
            send_json_ok(client, "POST", &format!("/{index}/_search"), Some(&query)).await;
        }
        let elapsed = t0.elapsed();
        let docs_per_sec = (doc_count * rounds) as f64 / elapsed.as_secs_f64();
        println!(
            "[JVM_CMP] target={label} docs={doc_count} rounds={rounds} elapsed_ms={:.2} docs_per_sec={docs_per_sec:.0}",
            elapsed.as_secs_f64() * 1_000.0
        );
    }

    let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;
}
