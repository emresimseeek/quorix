//! Vector & Hybrid Conformance Suite.
//!
//! Fast CI tests (always run in `cargo nextest run -p quorix-conformance`):
//! - `in_memory_cohere_768d_hnsw_benchmark_gate`
//! - `on_disk_cohere_768d_qvec_diskann_benchmark_gate`
//! - `filtered_knn_selectivity_1_10_50_percent`
//! - `knn_cache_circuit_breaker_and_zero_leak_stability`
//! - `hybrid_fusion_search_pipelines_and_neural_stats_e2e`
//! - `search_pipeline_crud_and_neural_validation_smoke`
//!
//! Full-scale & live OpenSearch 3.10.1 differential tests (`#[ignore]`):
//! - `cohere_1m_in_memory_benchmark`
//! - `cohere_10m_on_disk_benchmark`
//! - `differential_hybrid_and_knn_against_opensearch_3_10_1`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_common::SegmentUlid;
use quorix_conformance::{
    BM25_SCORE_TOLERANCE, COHERE_DIM, ConformanceHttpClient, DiffMaskConfig, DifferentialRunner,
    DifferentialScenario, DifferentialStep, HttpRequest, VectorBenchGate, VectorBenchmarkConfig,
    build_knn_bulk_ndjson, generate_clustered_dataset, load_or_generate_dataset,
    run_http_knn_benchmark, run_sim_qvec_on_disk_probe,
};
use quorix_index::{
    KnnCacheKey, KnnCircuitBreakerConfig, KnnEntryBreakdown, KnnGraphCache, qvec_filename,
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
    let client =
        ConformanceHttpClient::new(&url).with_timeout(std::time::Duration::from_secs(3600));
    (node, temp, client, url)
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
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

async fn send_ndjson_ok(client: &ConformanceHttpClient, path: &str, ndjson: String) {
    let resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: path.to_owned(),
            query: vec![("refresh".to_owned(), "true".to_owned())],
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(ndjson.into_bytes()),
        })
        .await
        .expect("bulk send");
    assert!(
        (200..300).contains(&resp.status),
        "bulk {path} failed HTTP {}: {}",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_memory_cohere_768d_hnsw_benchmark_gate() {
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_vec_mem_bench", "quorix-vec-mem").await;
    let cfg = VectorBenchmarkConfig::scaled_in_memory(160, 16, COHERE_DIM);
    let dataset = load_or_generate_dataset(&cfg).expect("generate 768D dataset");

    let report = run_http_knn_benchmark(&client, "cohere_mem_ci", &cfg, &dataset)
        .await
        .expect("in_memory benchmark");
    println!("[BENCH] {}", report.to_summary_text());

    let gate = VectorBenchGate::cohere_1m_in_memory();
    if let Err(errs) = gate.evaluate(&report) {
        panic!(
            "in_memory benchmark gate failed: {errs:?}\n{}",
            report.to_summary_text()
        );
    }
    assert_eq!(report.dim, COHERE_DIM);
    assert!(report.build_time_ms >= 0.0);
    assert!(report.latency.p99_us >= report.latency.p50_us);

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_disk_cohere_768d_qvec_diskann_benchmark_gate() {
    let cfg = VectorBenchmarkConfig::scaled_on_disk(160, 16, COHERE_DIM);
    let dataset = load_or_generate_dataset(&cfg).expect("generate 768D dataset");

    let report = run_sim_qvec_on_disk_probe(&cfg, &dataset, 1.0)
        .await
        .expect("on_disk .qvec probe");
    println!("[BENCH] {}", report.to_summary_text());

    let budget = cfg.on_disk_ram_budget_bytes.expect("on_disk RAM budget");
    let gate = VectorBenchGate::cohere_10m_on_disk(budget);
    if let Err(errs) = gate.evaluate(&report) {
        panic!(
            "on_disk benchmark gate failed: {errs:?}\n{}",
            report.to_summary_text()
        );
    }
    assert!(
        report.on_disk_bytes > report.estimated_ram_bytes,
        "on_disk .qvec bytes ({}) must exceed compact RAM RaBitQ bytes ({})",
        report.on_disk_bytes,
        report.estimated_ram_bytes
    );
    assert!(
        report.graph_hop_iops > 0,
        "unfiltered on_disk search must record graph-hop disk IOPS"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_knn_selectivity_1_10_50_percent() {
    // Part A: on_disk RAM RaBitQ fast path (<=20% -> 0 graph_hop_iops) vs Vamana beam (50%).
    let disk_cfg = VectorBenchmarkConfig::scaled_on_disk(200, 10, COHERE_DIM);
    let disk_ds = load_or_generate_dataset(&disk_cfg).expect("generate disk dataset");

    let r1 = run_sim_qvec_on_disk_probe(&disk_cfg, &disk_ds, 0.01)
        .await
        .expect("1% probe");
    let r10 = run_sim_qvec_on_disk_probe(&disk_cfg, &disk_ds, 0.10)
        .await
        .expect("10% probe");
    let r50 = run_sim_qvec_on_disk_probe(&disk_cfg, &disk_ds, 0.50)
        .await
        .expect("50% probe");

    assert_eq!(
        r1.graph_hop_iops, 0,
        "1% selectivity must stay in RAM RaBitQ fast path"
    );
    assert_eq!(
        r10.graph_hop_iops, 0,
        "10% selectivity must stay in RAM RaBitQ fast path"
    );
    assert!(
        r50.graph_hop_iops > 0,
        "50% selectivity must use Vamana beam disk reads"
    );

    // Part B: live HTTP filtered k-NN across 1%, 10%, and 50% selectivity predicates.
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_vec_filter", "quorix-vec-filter").await;
    let ds = generate_clustered_dataset(200, 4, 64, 8, 0.06, 1337);
    send_json_ok(
        &client,
        "PUT",
        "/filtered_knn",
        Some(&json!({
            "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
            "mappings": {
                "properties": {
                    "b1": { "type": "boolean" },
                    "b10": { "type": "boolean" },
                    "b50": { "type": "boolean" },
                    "embedding": { "type": "knn_vector", "dimension": 64, "space_type": "cosinesimil" }
                }
            }
        })),
    )
    .await;
    send_ndjson_ok(
        &client,
        "/_bulk",
        build_knn_bulk_ndjson("filtered_knn", &ds),
    )
    .await;

    for (field, expected_max) in [("b1", 2_usize), ("b10", 10_usize), ("b50", 10_usize)] {
        let resp = send_json_ok(
            &client,
            "POST",
            "/filtered_knn/_search",
            Some(&json!({
                "size": 10,
                "query": {
                    "knn": {
                        "embedding": {
                            "vector": ds.query_vec(0),
                            "k": 10,
                            "filter": { "term": { field: true } }
                        }
                    }
                }
            })),
        )
        .await;
        let hits = resp["hits"]["hits"].as_array().expect("filtered hits");
        assert!(
            !hits.is_empty() && hits.len() <= expected_max,
            "selectivity {field} returned unexpected hit count {}",
            hits.len()
        );
        for hit in hits {
            assert_eq!(
                hit["_source"][field], true,
                "hit {} violated filter {field}=true",
                hit["_id"]
            );
        }
    }

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn knn_cache_circuit_breaker_and_zero_leak_stability() {
    // Part A: direct KnnGraphCache circuit breaker eviction & pin leak verification.
    let cache = KnnGraphCache::new(KnnCircuitBreakerConfig::with_limit_bytes(2048));
    let breakdown = KnnEntryBreakdown {
        graph_bytes: 512,
        rabitq_code_bytes: 256,
        soa_factor_bytes: 128,
    };
    let k0 = KnnCacheKey::new("idx_cb", "seg_0", "emb");
    let k1 = KnnCacheKey::new("idx_cb", "seg_1", "emb");
    let k2 = KnnCacheKey::new("idx_cb", "seg_2", "emb");

    let pin0 = cache
        .insert_and_pin(k0.clone(), breakdown, 1_000)
        .expect("insert and pin k0");
    assert!(
        cache
            .insert_or_touch(k1.clone(), breakdown, 1_000)
            .expect("insert k1")
    );
    // Inserting k2 exceeds 2048 bytes and must evict unpinned k1 while protecting pinned k0.
    assert!(
        cache
            .insert_or_touch(k2.clone(), breakdown, 1_000)
            .expect("insert k2")
    );

    let stats_mid = cache.stats();
    assert!(
        stats_mid.eviction_count >= 1,
        "expected cache eviction under memory pressure, got {}",
        stats_mid.eviction_count
    );
    assert_eq!(stats_mid.pinned_entry_count, 1);

    drop(pin0);
    let _ = cache.clear_index("idx_cb");
    let stats_after = cache.stats();
    assert_eq!(stats_after.pinned_entry_count, 0, "leaked pins detected");
    assert_eq!(
        stats_after.graph_memory_usage_bytes, 0,
        "leaked bytes detected after clear_index"
    );

    // Part B: live HTTP warmup, sustained traffic, stats, and clear_cache.
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_vec_cb_http", "quorix-vec-cb").await;
    let ds = generate_clustered_dataset(40, 8, 32, 4, 0.05, 99);
    send_json_ok(
        &client,
        "PUT",
        "/cb_idx",
        Some(&json!({
            "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
            "mappings": {
                "properties": {
                    "embedding": { "type": "knn_vector", "dimension": 32, "space_type": "cosinesimil" }
                }
            }
        })),
    )
    .await;
    send_ndjson_ok(&client, "/_bulk", build_knn_bulk_ndjson("cb_idx", &ds)).await;

    let warmup = send_json_ok(&client, "GET", "/_plugins/_knn/warmup/cb_idx", None).await;
    assert_eq!(warmup["_shards"]["failed"], 0);

    for i in 0..24 {
        let _ = send_json_ok(
            &client,
            "POST",
            "/cb_idx/_search",
            Some(&json!({
                "size": 5,
                "query": { "knn": { "embedding": { "vector": ds.query_vec(i % ds.query_len()), "k": 5 } } }
            })),
        )
        .await;
    }

    let stats_before = send_json_ok(&client, "GET", "/_plugins/_knn/stats", None).await;
    assert_eq!(stats_before["_nodes"]["failed"], 0);

    let cleared = send_json_ok(&client, "POST", "/_plugins/_knn/clear_cache/cb_idx", None).await;
    assert_eq!(cleared["_shards"]["failed"], 0);

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_fusion_search_pipelines_and_neural_stats_e2e() {
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_vec_hybrid", "quorix-vec-hybrid").await;
    let ds = generate_clustered_dataset(40, 4, 32, 4, 0.05, 2026);
    send_json_ok(
        &client,
        "PUT",
        "/hybrid_idx",
        Some(&json!({
            "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "embedding": { "type": "knn_vector", "dimension": 32, "space_type": "cosinesimil" }
                }
            }
        })),
    )
    .await;
    send_ndjson_ok(&client, "/_bulk", build_knn_bulk_ndjson("hybrid_idx", &ds)).await;

    // 1. Min-Max normalization-processor pipeline
    send_json_ok(
        &client,
        "PUT",
        "/_search/pipeline/pipe_minmax",
        Some(&json!({
            "phase_results_processors": [{
                "normalization-processor": {
                    "normalization": { "technique": "min_max" },
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": { "weights": [0.4, 0.6] }
                    }
                }
            }]
        })),
    )
    .await;

    // 2. L2 normalization-processor pipeline
    send_json_ok(
        &client,
        "PUT",
        "/_search/pipeline/pipe_l2",
        Some(&json!({
            "phase_results_processors": [{
                "normalization-processor": {
                    "normalization": { "technique": "l2" },
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": { "weights": [0.5, 0.5] }
                    }
                }
            }]
        })),
    )
    .await;

    // 3. RRF score-ranker-processor pipeline
    send_json_ok(
        &client,
        "PUT",
        "/_search/pipeline/pipe_rrf",
        Some(&json!({
            "phase_results_processors": [{
                "score-ranker-processor": {
                    "combination": { "technique": "rrf" }
                }
            }]
        })),
    )
    .await;

    let hybrid_body = json!({
        "size": 10,
        "query": {
            "hybrid": {
                "queries": [
                    { "match": { "title": "neural cohere" } },
                    { "knn": { "embedding": { "vector": ds.query_vec(0), "k": 10 } } }
                ]
            }
        }
    });

    for pipe in ["pipe_minmax", "pipe_l2", "pipe_rrf"] {
        let resp = send_json_ok(
            &client,
            "POST",
            &format!("/hybrid_idx/_search?search_pipeline={pipe}"),
            Some(&hybrid_body),
        )
        .await;
        let hits = resp["hits"]["hits"].as_array().expect("hybrid hits");
        assert!(!hits.is_empty(), "pipeline {pipe} returned empty hits");
        let scores: Vec<f64> = hits.iter().filter_map(|h| h["_score"].as_f64()).collect();
        for w in scores.windows(2) {
            assert!(
                w[0] + 1e-9 >= w[1],
                "pipeline {pipe} hits not sorted descending: {:?}",
                scores
            );
        }
    }

    let neural_stats = send_json_ok(&client, "GET", "/_plugins/_neural/stats", None).await;
    assert_eq!(neural_stats["_nodes"]["failed"], 0);
    let node_stats = &neural_stats["nodes"]["quorix-vec-hybrid"];
    assert_eq!(node_stats["hybrid_query_requests"], 3);
    assert_eq!(node_stats["normalization_processor_executions"], 2);
    assert_eq!(node_stats["score_ranker_processor_executions"], 1);

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_pipeline_crud_and_neural_validation_smoke() {
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_vec_smoke", "quorix-vec-smoke").await;

    // Verify deterministic .qvec naming convention helper.
    let ulid = SegmentUlid::from_bytes([0x12; 16]);
    assert!(qvec_filename(ulid).ends_with(".qvec"));

    // A neural query without a model is refused as in OpenSearch.
    send_json_ok(
        &client,
        "PUT",
        "/neural_smoke",
        Some(&json!({
            "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
            "mappings": {
                "properties": {
                    "embedding": { "type": "knn_vector", "dimension": 4, "space_type": "cosinesimil" }
                }
            }
        })),
    )
    .await;
    let (status, body) = send_json(
        &client,
        "POST",
        "/neural_smoke/_search",
        Some(&json!({
            "query": { "neural": { "embedding": { "query_text": "hello world", "k": 2 } } }
        })),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["reason"],
        "Invalid neural query: model_id must be provided."
    );

    // Verify search_pipeline GET / DELETE CRUD round-trip.
    send_json_ok(
        &client,
        "PUT",
        "/_search/pipeline/smoke_rrf",
        Some(&json!({
            "phase_results_processors": [{
                "score-ranker-processor": { "combination": { "technique": "rrf" } }
            }]
        })),
    )
    .await;
    let fetched = send_json_ok(&client, "GET", "/_search/pipeline/smoke_rrf", None).await;
    assert!(fetched["smoke_rrf"].is_object());
    send_json_ok(&client, "DELETE", "/_search/pipeline/smoke_rrf", None).await;

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "full-scale Cohere-1M in_memory benchmark (configure QUORIX_BENCH_N, QUORIX_BENCH_QUERIES, QUORIX_COHERE_FBIN)"]
async fn cohere_1m_in_memory_benchmark() {
    let cfg = VectorBenchmarkConfig::cohere_1m_in_memory().with_env_overrides();
    let dataset = load_or_generate_dataset(&cfg).expect("load/generate Cohere-1M dataset");
    let (node, _dir, client, _url) =
        start_ephemeral_node("quorix_cohere_1m", "quorix-cohere-1m").await;

    let report = run_http_knn_benchmark(&client, "cohere_1m", &cfg, &dataset)
        .await
        .expect("Cohere-1M benchmark");
    println!("[COHERE-1M] {}", report.to_summary_text());

    let gate = VectorBenchGate::cohere_1m_in_memory();
    if let Err(errs) = gate.evaluate(&report) {
        panic!("Cohere-1M gate failed: {errs:?}");
    }
    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "full-scale Cohere-10M on_disk benchmark (configure QUORIX_BENCH_N, QUORIX_BENCH_QUERIES, QUORIX_COHERE_FBIN)"]
async fn cohere_10m_on_disk_benchmark() {
    let cfg = VectorBenchmarkConfig::cohere_10m_on_disk().with_env_overrides();
    let dataset = load_or_generate_dataset(&cfg).expect("load/generate Cohere-10M dataset");

    let report = run_sim_qvec_on_disk_probe(&cfg, &dataset, 1.0)
        .await
        .expect("Cohere-10M on_disk probe");
    println!("[COHERE-10M] {}", report.to_summary_text());

    let budget = cfg.on_disk_ram_budget_bytes.expect("on_disk RAM budget");
    let gate = VectorBenchGate::cohere_10m_on_disk(budget);
    if let Err(errs) = gate.evaluate(&report) {
        panic!("Cohere-10M gate failed: {errs:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires live Docker OpenSearch 3.10.1 at OPENSEARCH_URL (default http://127.0.0.1:9200)"]
async fn differential_hybrid_and_knn_against_opensearch_3_10_1() {
    let os_url =
        std::env::var("OPENSEARCH_URL").unwrap_or_else(|_| "http://127.0.0.1:9200".to_owned());
    let (node, _dir, _client, qx_url) =
        start_ephemeral_node("quorix_vec_diff", "quorix-vec-diff").await;

    let ds = generate_clustered_dataset(40, 2, 16, 4, 0.05, 3101);
    let ndjson = build_knn_bulk_ndjson("diff_vec", &ds);

    let scenario = DifferentialScenario {
        name: "knn_and_hybrid_diff".to_owned(),
        steps: vec![
            DifferentialStep {
                name: "create_index".to_owned(),
                request: HttpRequest {
                    method: "PUT".to_owned(),
                    path: "/diff_vec".to_owned(),
                    query: Vec::new(),
                    headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                    body: Some(
                        json!({
                            "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
                            "mappings": {
                                "properties": {
                                    "b10": { "type": "boolean" },
                                    "title": { "type": "text" },
                                    "embedding": { "type": "knn_vector", "dimension": 16, "space_type": "cosinesimil" }
                                }
                            }
                        })
                        .to_string()
                        .into_bytes(),
                    ),
                },
                mask: DiffMaskConfig::default(),
            },
            DifferentialStep {
                name: "bulk_index".to_owned(),
                request: HttpRequest {
                    method: "POST".to_owned(),
                    path: "/_bulk".to_owned(),
                    query: vec![("refresh".to_owned(), "true".to_owned())],
                    headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
                    body: Some(ndjson.into_bytes()),
                },
                mask: DiffMaskConfig::default(),
            },
            DifferentialStep {
                name: "knn_search".to_owned(),
                request: HttpRequest {
                    method: "POST".to_owned(),
                    path: "/diff_vec/_search".to_owned(),
                    query: Vec::new(),
                    headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                    body: Some(
                        json!({
                            "size": 10,
                            "query": { "knn": { "embedding": { "vector": ds.query_vec(0), "k": 10 } } }
                        })
                        .to_string()
                        .into_bytes(),
                    ),
                },
                mask: DiffMaskConfig::default(),
            },
            DifferentialStep {
                name: "filtered_knn_search".to_owned(),
                request: HttpRequest {
                    method: "POST".to_owned(),
                    path: "/diff_vec/_search".to_owned(),
                    query: Vec::new(),
                    headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                    body: Some(
                        json!({
                            "size": 5,
                            "query": {
                                "knn": {
                                    "embedding": {
                                        "vector": ds.query_vec(0),
                                        "k": 5,
                                        "filter": { "term": { "b10": true } }
                                    }
                                }
                            }
                        })
                        .to_string()
                        .into_bytes(),
                    ),
                },
                mask: DiffMaskConfig::default(),
            },
        ],
    };

    let runner = DifferentialRunner::new(&os_url, &qx_url);
    let report = runner.run(&scenario).await;
    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;

    assert!(
        report.is_green(),
        "differential knn/hybrid suite failed:\n{}",
        report.to_summary_text()
    );
    assert!(
        report.max_score_delta < BM25_SCORE_TOLERANCE,
        "max score delta {} >= {}",
        report.max_score_delta,
        BM25_SCORE_TOLERANCE
    );
}
