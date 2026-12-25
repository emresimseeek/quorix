//! Integration tests for Murmur3 routing, Adaptive Replica Selection (ARS EWMA),
//! distributed scatter-gather (`query_then_fetch` / `dfs_query_then_fetch`), and DLS guards.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use quorix_cluster::{
    AdaptiveReplicaSelector, ArsConfig, BulkRouteItem, CollectionStatistics, CoordinatorRouter,
    DistributedSearchRequest, FetchedDoc, MgetRouteItem, MsearchSubRequest, PartialAggResult,
    PartialAggSpec, ScatterGatherCoordinator, SearchType, ShardDocHit, ShardFetchRequest,
    ShardFetchResponse, ShardQueryRequest, ShardQueryResponse, ShardSearchExecutor,
    compute_doc_shard_id, compute_shard_id,
};
use quorix_common::{
    BoxFuture, ClusterState, CoarseMap, DlsFilter, IndexMapping, IndexMetadata, IndexSettings,
    IndexUuid, NodeId, PrimaryTerm, Principal, QuorixError, QuorixResult, SecurityContext, ShardId,
    ShardRouting, ShardState, SimClock, SimRng, Tenant, calculate_shard_id,
};

#[derive(Debug, Clone)]
struct TestDoc {
    id: String,
    tenant: String,
    category: String,
    price: f64,
    ts_ms: i64,
    body_tokens: Vec<String>,
    raw_source: Vec<u8>,
}

impl TestDoc {
    fn term_freq(&self, term: &str) -> u64 {
        self.body_tokens
            .iter()
            .filter(|t| t.as_str() == term)
            .count() as u64
    }

    fn matches_dls(&self, security: &SecurityContext) -> bool {
        match &security.dls {
            DlsFilter::Unrestricted => true,
            DlsFilter::Predicate { raw_query_json, .. } => {
                // Lightweight test predicate matcher (zero JSON DOM allocation).
                if let Some(rest) = raw_query_json.strip_prefix("tenant:") {
                    self.tenant == rest
                } else {
                    true
                }
            }
        }
    }
}

struct MockShardStore {
    shards: BTreeMap<ShardId, Vec<TestDoc>>,
    dfs_calls: AtomicUsize,
    fetch_doc_count: AtomicUsize,
    fetched_pairs: Mutex<Vec<(ShardId, u32)>>,
}

impl MockShardStore {
    fn new(shards: BTreeMap<ShardId, Vec<TestDoc>>) -> Self {
        Self {
            shards,
            dfs_calls: AtomicUsize::new(0),
            fetch_doc_count: AtomicUsize::new(0),
            fetched_pairs: Mutex::new(Vec::new()),
        }
    }

    fn compute_local_stats(
        docs: &[TestDoc],
        query_terms: &[(String, String)],
        security: &SecurityContext,
    ) -> CollectionStatistics {
        let mut stats = CollectionStatistics::new();
        for doc in docs {
            if !doc.matches_dls(security) {
                continue;
            }
            stats.doc_count += 1;
            *stats
                .field_sum_total_term_freq
                .entry("body".to_owned())
                .or_insert(0) += doc.body_tokens.len() as u64;
            for (field, term) in query_terms {
                if field == "body" && doc.term_freq(term) > 0 {
                    *stats
                        .term_doc_freqs
                        .entry(field.clone())
                        .or_default()
                        .entry(term.clone())
                        .or_insert(0) += 1;
                }
            }
        }
        stats
    }

    fn compute_partial_aggs(
        docs: &[TestDoc],
        specs: &BTreeMap<String, PartialAggSpec>,
    ) -> BTreeMap<String, PartialAggResult> {
        let mut out = BTreeMap::new();
        for (name, spec) in specs {
            let result = match spec {
                PartialAggSpec::Terms { .. } => {
                    let mut buckets = BTreeMap::new();
                    for doc in docs {
                        *buckets.entry(doc.category.clone()).or_insert(0) += 1;
                    }
                    PartialAggResult::Terms { buckets }
                }
                PartialAggSpec::ValueCount { .. } => {
                    PartialAggResult::ValueCount(docs.len() as u64)
                }
                PartialAggSpec::Sum { .. } => {
                    PartialAggResult::Sum(docs.iter().map(|d| d.price).sum())
                }
                PartialAggSpec::Min { .. } => {
                    PartialAggResult::Min(docs.iter().map(|d| d.price).reduce(f64::min))
                }
                PartialAggSpec::Max { .. } => {
                    PartialAggResult::Max(docs.iter().map(|d| d.price).reduce(f64::max))
                }
                PartialAggSpec::Avg { .. } => PartialAggResult::Avg {
                    sum: docs.iter().map(|d| d.price).sum(),
                    count: docs.len() as u64,
                },
                PartialAggSpec::Stats { .. } => PartialAggResult::Stats {
                    count: docs.len() as u64,
                    min: docs.iter().map(|d| d.price).reduce(f64::min),
                    max: docs.iter().map(|d| d.price).reduce(f64::max),
                    sum: docs.iter().map(|d| d.price).sum(),
                },
                PartialAggSpec::Histogram { interval, .. } => {
                    let mut buckets = BTreeMap::new();
                    for doc in docs {
                        let key = (doc.price / *interval).floor() as i64;
                        *buckets.entry(key).or_insert(0) += 1;
                    }
                    PartialAggResult::Histogram { buckets }
                }
                PartialAggSpec::DateHistogram {
                    fixed_interval_ms, ..
                } => {
                    let mut buckets = BTreeMap::new();
                    for doc in docs {
                        let key = doc.ts_ms.div_euclid(*fixed_interval_ms) * *fixed_interval_ms;
                        *buckets.entry(key).or_insert(0) += 1;
                    }
                    PartialAggResult::DateHistogram { buckets }
                }
                PartialAggSpec::Percentiles { scale, .. } => PartialAggResult::Percentiles {
                    sketch: quorix_cluster::PercentileSketch::from_values(
                        docs.iter().map(|d| d.price),
                        *scale,
                    ),
                },
            };
            out.insert(name.clone(), result);
        }
        out
    }
}

impl ShardSearchExecutor for MockShardStore {
    fn collect_dfs_stats<'a>(
        &'a self,
        _node_id: &'a NodeId,
        _index: &'a str,
        shard_id: ShardId,
        query_terms: &'a [(String, String)],
        _remaining_timeout_ms: u64,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<CollectionStatistics>> {
        self.dfs_calls.fetch_add(1, Ordering::Relaxed);
        let docs = self.shards.get(&shard_id).cloned().unwrap_or_default();
        let terms = query_terms.to_vec();
        let sec = security.clone();
        Box::pin(async move { Ok(Self::compute_local_stats(&docs, &terms, &sec)) })
    }

    fn execute_query_phase<'a>(
        &'a self,
        _node_id: &'a NodeId,
        request: &'a ShardQueryRequest,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardQueryResponse>> {
        let docs = self
            .shards
            .get(&request.shard_id)
            .cloned()
            .unwrap_or_default();
        let req = request.clone();
        let sec = security.clone();

        Box::pin(async move {
            let local_stats = Self::compute_local_stats(&docs, &req.query_terms, &sec);
            let scoring_stats = req.global_stats.as_ref().unwrap_or(&local_stats);

            let mut matched_docs = Vec::new();
            let mut hits = Vec::new();

            for (doc_id, doc) in docs.iter().enumerate() {
                if !doc.matches_dls(&sec) {
                    continue;
                }
                let mut total_score = 0.0f64;
                let mut matched = req.query_terms.is_empty();
                for (field, term) in &req.query_terms {
                    if field == "body" {
                        let tf = doc.term_freq(term) as f64;
                        if tf > 0.0 {
                            matched = true;
                            total_score += scoring_stats.bm25_score(
                                field,
                                term,
                                tf,
                                doc.body_tokens.len() as f64,
                                1.2,
                                0.75,
                            );
                        }
                    }
                }
                if matched {
                    matched_docs.push(doc.clone());
                    hits.push(ShardDocHit {
                        shard_id: req.shard_id,
                        doc_id: doc_id as u32,
                        score: total_score as f32,
                    });
                }
            }

            hits.sort_by(quorix_cluster::compare_shard_hits);
            let total_hits = hits.len() as u64;
            hits.truncate(req.from_plus_size);
            let aggregations = Self::compute_partial_aggs(&matched_docs, &req.aggregations);

            Ok(ShardQueryResponse {
                shard_id: req.shard_id,
                total_hits,
                hits,
                aggregations,
                queue_depth: 0.0,
            })
        })
    }

    fn execute_fetch_phase<'a>(
        &'a self,
        _node_id: &'a NodeId,
        request: &'a ShardFetchRequest,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardFetchResponse>> {
        let docs = self
            .shards
            .get(&request.shard_id)
            .cloned()
            .unwrap_or_default();
        let req = request.clone();
        let sec = security.clone();
        self.fetch_doc_count
            .fetch_add(req.doc_ids.len(), Ordering::Relaxed);
        {
            let mut pairs = self.fetched_pairs.lock().expect("fetched_pairs lock");
            for &doc_id in &req.doc_ids {
                pairs.push((req.shard_id, doc_id));
            }
        }

        Box::pin(async move {
            let mut fetched = Vec::with_capacity(req.doc_ids.len());
            for doc_id in req.doc_ids {
                let doc = docs
                    .get(doc_id as usize)
                    .ok_or_else(|| QuorixError::Internal {
                        reason: format!("missing doc {doc_id}"),
                        caused_by: None,
                    })?;
                if !doc.matches_dls(&sec) {
                    return Err(QuorixError::Internal {
                        reason: "DLS violation in fetch phase".to_owned(),
                        caused_by: None,
                    });
                }
                fetched.push(FetchedDoc {
                    shard_id: req.shard_id,
                    doc_id,
                    id: doc.id.clone(),
                    source: doc.raw_source.clone(),
                });
            }
            Ok(ShardFetchResponse {
                shard_id: req.shard_id,
                docs: fetched,
                queue_depth: 0.0,
            })
        })
    }
}

fn build_cluster_state(
    index_name: &str,
    num_shards: u32,
    num_replicas: u32,
    node_count: usize,
    partition_size: Option<u32>,
) -> ClusterState {
    let cluster_uuid = IndexUuid::from_bytes([1u8; 16]);
    let index_uuid = IndexUuid::from_bytes([2u8; 16]);
    let mut settings = IndexSettings::new(num_shards, num_replicas);
    if let Some(p) = partition_size {
        settings
            .extra
            .insert("index.routing_partition_size".to_owned(), p.to_string());
    }

    let nodes: Vec<NodeId> = (0..node_count)
        .map(|i| NodeId::new(format!("node-{i}")).expect("node id"))
        .collect();
    let mut shards = Vec::new();
    for s in 0..num_shards {
        let primary_idx = (s as usize) % nodes.len();
        shards.push(ShardRouting {
            index_uuid,
            shard_id: ShardId::new(s),
            primary: true,
            node_id: Some(nodes[primary_idx].clone()),
            state: ShardState::Started,
            primary_term: PrimaryTerm::new(1),
        });
        for r in 1..=num_replicas {
            let replica_idx = (primary_idx + r as usize) % nodes.len();
            shards.push(ShardRouting {
                index_uuid,
                shard_id: ShardId::new(s),
                primary: false,
                node_id: Some(nodes[replica_idx].clone()),
                state: ShardState::Started,
                primary_term: PrimaryTerm::new(1),
            });
        }
    }

    let meta = Arc::new(IndexMetadata {
        uuid: index_uuid,
        name: index_name.to_owned(),
        settings,
        mapping: IndexMapping::new(),
        shards: Arc::from(shards),
        allocation: Default::default(),
        shard_allocations: Vec::new(),
    });

    let mut indices = CoarseMap::new();
    indices.insert(index_uuid, meta);
    let mut indices_by_name = CoarseMap::new();
    indices_by_name.insert(index_name.to_owned(), index_uuid);

    let mut state = ClusterState::empty(cluster_uuid, "quorix-test");
    state.indices = Arc::new(indices);
    state.indices_by_name = Arc::new(indices_by_name);
    state
}

fn build_corpus() -> Vec<TestDoc> {
    let templates = [
        (
            "alpha",
            "books",
            12.5,
            1_000,
            "rust search engine fast rust",
        ),
        (
            "alpha",
            "books",
            24.0,
            2_000,
            "distributed search cluster raft",
        ),
        (
            "alpha",
            "electronics",
            199.0,
            2_500,
            "fast vector search engine",
        ),
        ("beta", "books", 9.0, 3_000, "rust async tokio search"),
        ("beta", "home", 45.0, 4_000, "search query planner bm25"),
        (
            "alpha",
            "home",
            60.0,
            5_000,
            "rust rust memory safety engine",
        ),
        (
            "beta",
            "electronics",
            320.0,
            6_000,
            "cluster replica quorum wal",
        ),
        ("alpha", "books", 15.0, 7_000, "quorix rust search bm25"),
    ];

    let mut docs = Vec::new();
    for i in 0..80 {
        let (tenant, category, base_price, base_ts, text) = templates[i % templates.len()];
        let mut body_tokens: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
        if i % 5 == 0 {
            body_tokens.push("rust".to_owned());
        }
        if i % 7 == 0 {
            body_tokens.push("engine".to_owned());
            body_tokens.push("padding".to_owned());
        }
        let price = base_price + (i % 11) as f64;
        let ts_ms = base_ts + (i as i64) * 500;
        let id = format!("doc-{i:03}");
        let raw_source =
            format!(r#"{{"id":"{id}","tenant":"{tenant}","category":"{category}"}}"#).into_bytes();
        docs.push(TestDoc {
            id,
            tenant: tenant.to_owned(),
            category: category.to_owned(),
            price,
            ts_ms,
            body_tokens,
            raw_source,
        });
    }
    docs
}

#[tokio::test]
async fn five_node_ten_shard_dfs_exact_bm25_and_agg_parity() {
    let corpus = build_corpus();
    let num_shards = 10u32;

    // Partition corpus across 10 shards using OpenSearch Murmur3 routing.
    let mut sharded_docs: BTreeMap<ShardId, Vec<TestDoc>> = BTreeMap::new();
    for s in 0..num_shards {
        sharded_docs.insert(ShardId::new(s), Vec::new());
    }
    for doc in &corpus {
        let shard_id = compute_shard_id(&doc.id, num_shards, None).expect("compute shard");
        sharded_docs.entry(shard_id).or_default().push(doc.clone());
    }

    // Single-shard baseline containing the exact same corpus.
    let mut single_shard_docs = BTreeMap::new();
    single_shard_docs.insert(ShardId::new(0), corpus);

    let cluster_state = build_cluster_state("products", num_shards, 1, 5, None);
    let single_state = build_cluster_state("products", 1, 0, 1, None);

    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let ars_multi = Arc::new(AdaptiveReplicaSelector::with_defaults(clock.clone()));
    let ars_single = Arc::new(AdaptiveReplicaSelector::with_defaults(clock.clone()));

    let multi_store = Arc::new(MockShardStore::new(sharded_docs));
    let single_store = Arc::new(MockShardStore::new(single_shard_docs));

    let multi_coord = ScatterGatherCoordinator::new(ars_multi, clock.clone(), multi_store.clone());
    let single_coord = ScatterGatherCoordinator::new(ars_single, clock, single_store.clone());

    let mut aggs = BTreeMap::new();
    aggs.insert(
        "by_cat".to_owned(),
        PartialAggSpec::Terms {
            field: "category".to_owned(),
            size: 10,
        },
    );
    aggs.insert(
        "price_sum".to_owned(),
        PartialAggSpec::Sum {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "price_min".to_owned(),
        PartialAggSpec::Min {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "price_max".to_owned(),
        PartialAggSpec::Max {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "price_avg".to_owned(),
        PartialAggSpec::Avg {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "price_stats".to_owned(),
        PartialAggSpec::Stats {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "doc_count".to_owned(),
        PartialAggSpec::ValueCount {
            field: "price".to_owned(),
        },
    );
    aggs.insert(
        "price_hist".to_owned(),
        PartialAggSpec::Histogram {
            field: "price".to_owned(),
            interval: 50.0,
        },
    );
    aggs.insert(
        "ts_hist".to_owned(),
        PartialAggSpec::DateHistogram {
            field: "ts_ms".to_owned(),
            fixed_interval_ms: 5_000,
        },
    );

    let mut request = DistributedSearchRequest::new("products");
    request.search_type = SearchType::DfsQueryThenFetch;
    request.from = 0;
    request.size = 7;
    request.query_terms = vec![
        ("body".to_owned(), "rust".to_owned()),
        ("body".to_owned(), "engine".to_owned()),
    ];
    request.aggregations = aggs;

    let security = SecurityContext::unrestricted();
    let mut rng_a = SimRng::from_seed(77);
    let mut rng_b = SimRng::from_seed(77);

    let multi_resp = multi_coord
        .execute(&cluster_state, &request, &security, &mut rng_a)
        .await
        .expect("multi-shard dfs search");
    let single_resp = single_coord
        .execute(&single_state, &request, &security, &mut rng_b)
        .await
        .expect("single-shard baseline search");

    assert!(multi_resp.stats.dfs_executed);
    assert!(!multi_resp.stats.dfs_disabled_by_dls);
    assert_eq!(multi_resp.stats.shards_total, 10);
    assert_eq!(multi_resp.stats.shards_succeeded, 10);
    assert_eq!(multi_resp.stats.shards_failed, 0);
    assert_eq!(multi_store.dfs_calls.load(Ordering::Relaxed), 10);

    // Verify Fetch Phase fetches ONLY the winning `size` documents (zero wasted fetches).
    assert_eq!(multi_resp.stats.docs_fetched, request.size);
    assert_eq!(
        multi_store.fetch_doc_count.load(Ordering::Relaxed),
        request.size
    );
    assert_eq!(multi_resp.hits.len(), request.size);

    // Verify exact total hits and exact BM25 score parity within 1e-5.
    assert_eq!(multi_resp.total_hits, single_resp.total_hits);
    assert_eq!(multi_resp.hits.len(), single_resp.hits.len());

    let mut multi_scores: Vec<f32> = multi_resp.hits.iter().map(|h| h.score).collect();
    let mut single_scores: Vec<f32> = single_resp.hits.iter().map(|h| h.score).collect();
    multi_scores.sort_by(|a, b| b.total_cmp(a));
    single_scores.sort_by(|a, b| b.total_cmp(a));
    for (idx, (ms, ss)) in multi_scores.iter().zip(&single_scores).enumerate() {
        assert!(
            (*ms - *ss).abs() < 1e-5,
            "BM25 score mismatch at rank {idx}: multi={ms} single={ss}"
        );
    }

    // Verify all 9 aggregations match exactly (float tolerance 1e-6).
    assert_eq!(
        multi_resp.aggregations.get("by_cat"),
        single_resp.aggregations.get("by_cat")
    );
    assert_eq!(
        multi_resp.aggregations.get("doc_count"),
        single_resp.aggregations.get("doc_count")
    );
    assert_eq!(
        multi_resp.aggregations.get("price_hist"),
        single_resp.aggregations.get("price_hist")
    );
    assert_eq!(
        multi_resp.aggregations.get("ts_hist"),
        single_resp.aggregations.get("ts_hist")
    );
    assert_eq!(
        multi_resp.aggregations.get("price_min"),
        single_resp.aggregations.get("price_min")
    );
    assert_eq!(
        multi_resp.aggregations.get("price_max"),
        single_resp.aggregations.get("price_max")
    );

    match (
        multi_resp.aggregations.get("price_sum"),
        single_resp.aggregations.get("price_sum"),
    ) {
        (Some(PartialAggResult::Sum(a)), Some(PartialAggResult::Sum(b))) => {
            assert!((a - b).abs() < 1e-6, "sum mismatch: {a} vs {b}");
        }
        other => panic!("unexpected price_sum results: {other:?}"),
    }
    match (
        multi_resp.aggregations.get("price_avg"),
        single_resp.aggregations.get("price_avg"),
    ) {
        (Some(a), Some(b)) => {
            let av = a.avg_value().expect("multi avg");
            let bv = b.avg_value().expect("single avg");
            assert!((av - bv).abs() < 1e-6, "avg mismatch: {av} vs {bv}");
        }
        other => panic!("unexpected price_avg results: {other:?}"),
    }
    match (
        multi_resp.aggregations.get("price_stats"),
        single_resp.aggregations.get("price_stats"),
    ) {
        (
            Some(PartialAggResult::Stats {
                count: ac,
                min: amin,
                max: amax,
                sum: asum,
            }),
            Some(PartialAggResult::Stats {
                count: bc,
                min: bmin,
                max: bmax,
                sum: bsum,
            }),
        ) => {
            assert_eq!(ac, bc);
            assert_eq!(amin, bmin);
            assert_eq!(amax, bmax);
            assert!((asum - bsum).abs() < 1e-6);
        }
        other => panic!("unexpected price_stats results: {other:?}"),
    }
}

#[tokio::test]
async fn dls_auto_disables_dfs_and_prevents_leakage() {
    let corpus = build_corpus();
    let num_shards = 4u32;
    let mut sharded_docs: BTreeMap<ShardId, Vec<TestDoc>> = BTreeMap::new();
    for s in 0..num_shards {
        sharded_docs.insert(ShardId::new(s), Vec::new());
    }
    for doc in &corpus {
        let shard_id = compute_shard_id(&doc.id, num_shards, None).expect("compute shard");
        sharded_docs.entry(shard_id).or_default().push(doc.clone());
    }

    let expected_alpha_count = corpus.iter().filter(|d| d.tenant == "alpha").count() as u64;
    let state = build_cluster_state("products", num_shards, 1, 2, None);
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let ars = Arc::new(AdaptiveReplicaSelector::with_defaults(clock.clone()));
    let store = Arc::new(MockShardStore::new(sharded_docs));
    let coord = ScatterGatherCoordinator::new(ars, clock, store.clone());

    let dls_security = SecurityContext::new(
        Principal::new("alice"),
        Tenant::Custom("alpha".to_owned()),
        1,
    )
    .with_dls(DlsFilter::Predicate {
        expr_hash: 0xABCD,
        raw_query_json: "tenant:alpha".to_owned(),
        has_user_substitution: false,
    });

    let mut request = DistributedSearchRequest::new("products");
    request.search_type = SearchType::DfsQueryThenFetch;
    request.size = 100;

    let mut rng = SimRng::from_seed(99);
    let resp = coord
        .execute(&state, &request, &dls_security, &mut rng)
        .await
        .expect("dls search");

    // DFS pre-pass MUST be disabled automatically when DLS is active.
    assert!(resp.stats.dfs_disabled_by_dls);
    assert!(!resp.stats.dfs_executed);
    assert_eq!(store.dfs_calls.load(Ordering::Relaxed), 0);

    // Zero restricted ("beta") documents may leak.
    assert_eq!(resp.total_hits, expected_alpha_count);
    assert_eq!(resp.hits.len() as u64, expected_alpha_count);
    for hit in &resp.hits {
        let source_str = std::str::from_utf8(&hit.source).expect("utf8 source");
        assert!(
            source_str.contains(r#""tenant":"alpha""#),
            "restricted doc leaked: {source_str}"
        );
    }
}

#[test]
fn ars_shifts_traffic_on_50ms_latency_and_recovers() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let ars = AdaptiveReplicaSelector::new(
        clock.clone(),
        ArsConfig {
            ewma_alpha: 0.3,
            queue_weight: 1.0,
            inflight_weight: 1.0,
            epsilon: 0.05,
            recovery_half_life_ms: 5_000.0,
            initial_latency_ms: 0.0,
        },
    );

    let healthy = NodeId::new("node-healthy").expect("healthy node id");
    let degraded = NodeId::new("node-degraded").expect("degraded node id");
    let candidates = vec![healthy.clone(), degraded.clone()];
    let mut rng = SimRng::from_seed(2026);

    // Seed initial healthy vs degraded (50ms) observations and simulate 200 requests over ~2s.
    ars.record_response(&healthy, 1.0, 0.0);
    ars.record_response(&degraded, 50.0, 8.0);

    let mut healthy_picks = 0usize;
    let total_picks = 500usize;
    for _ in 0..total_picks {
        let chosen = ars
            .select_replica(&candidates, &mut rng)
            .expect("select replica");
        let guard = ars.begin_request(&chosen);
        assert_eq!(ars.snapshot(&chosen).outstanding_requests, 1);

        if chosen == healthy {
            healthy_picks += 1;
            clock.advance_ms(4);
            guard.finish(1.0, 0.0);
        } else {
            clock.advance_ms(4);
            guard.finish(50.0, 8.0);
        }
        assert_eq!(ars.snapshot(&chosen).outstanding_requests, 0);
    }

    let healthy_ratio = (healthy_picks as f64) / (total_picks as f64);
    assert!(
        healthy_ratio > 0.90,
        "expected >90% traffic to healthy node, got {:.2}%",
        healthy_ratio * 100.0
    );

    // Recovery: advance 10 seconds and feed healthy 1ms responses to the previously degraded node.
    clock.advance_ms(10_000);
    for _ in 0..25 {
        ars.record_response(&degraded, 1.0, 0.0);
        ars.record_response(&healthy, 1.0, 0.0);
    }
    assert!(
        ars.snapshot(&degraded).ewma_response_ms < 1.1,
        "expected degraded EWMA to converge near 1ms, got {}",
        ars.snapshot(&degraded).ewma_response_ms
    );

    let mut recovered_degraded_picks = 0usize;
    for _ in 0..400 {
        let chosen = ars
            .select_replica(&candidates, &mut rng)
            .expect("select after recovery");
        if chosen == degraded {
            recovered_degraded_picks += 1;
        }
    }
    assert!(
        recovered_degraded_picks > 120,
        "expected recovered node to regain balanced traffic, got {recovered_degraded_picks}/400"
    );
}

#[test]
fn murmur3_routing_and_coordinator_forwarding_batches() {
    let state = build_cluster_state("logs", 6, 1, 3, None);

    // Deterministic OpenSearch Murmur3 routing parity.
    for key in ["doc-1", "order-42", "İstanbul", "東京", "🚀"] {
        let s1 = compute_shard_id(key, 6, None).expect("compute shard");
        let s2 = calculate_shard_id(key, 6, 1).expect("common shard");
        assert_eq!(s1, s2);
        assert_eq!(
            compute_doc_shard_id(key, None, 6, None).expect("doc shard"),
            s1
        );
    }

    // Partitioned routing constrains one routing key to at most `p = 2` shards.
    let mut seen_shards = BTreeSet::new();
    for i in 0..100 {
        let doc_id = format!("evt-{i}");
        let shard = compute_doc_shard_id(&doc_id, Some("hot-tenant"), 6, Some(2))
            .expect("partitioned shard");
        seen_shards.insert(shard);
    }
    assert!(!seen_shards.is_empty() && seen_shards.len() <= 2);

    // Primary-only `_bulk` batching.
    let bulk_items: Vec<BulkRouteItem> = (0..30)
        .map(|i| BulkRouteItem {
            index: "logs".to_owned(),
            id: format!("log-{i}"),
            routing: None,
            payload: format!("{{\"n\":{i}}}").into_bytes(),
        })
        .collect();
    let bulk_batches =
        CoordinatorRouter::batch_bulk_by_primary(&state, bulk_items).expect("batch bulk");
    let total_batched: usize = bulk_batches.iter().map(|b| b.items.len()).sum();
    assert_eq!(total_batched, 30);
    for batch in &bulk_batches {
        let primary =
            CoordinatorRouter::resolve_primary(&state, "logs", batch.shard_id).expect("primary");
        assert_eq!(batch.node_id, primary);
    }

    // Multi-shard `_mget` batching with replica selection.
    let mget_items: Vec<MgetRouteItem> = (0..18)
        .map(|i| MgetRouteItem {
            index: "logs".to_owned(),
            id: format!("log-{i}"),
            routing: None,
        })
        .collect();
    let mget_batches = CoordinatorRouter::batch_mget_by_shard(&state, mget_items, |candidates| {
        // Always pick last candidate (replica) to verify selection hook is honored.
        Ok(candidates.last().expect("candidate").clone())
    })
    .expect("batch mget");
    let total_mget: usize = mget_batches.iter().map(|b| b.items.len()).sum();
    assert_eq!(total_mget, 18);
    assert!(mget_batches.len() > 1);

    // `_msearch` fan-out: unrouted hits all 6 shards; routed hits exactly 1 shard.
    let msearch_reqs = vec![
        MsearchSubRequest {
            index: "logs".to_owned(),
            routing: None,
            body: br#"{"query":{"match_all":{}}}"#.to_vec(),
        },
        MsearchSubRequest {
            index: "logs".to_owned(),
            routing: Some("tenant-x".to_owned()),
            body: br#"{"query":{"match_all":{}}}"#.to_vec(),
        },
    ];
    let planned = CoordinatorRouter::plan_msearch(&state, msearch_reqs, |candidates| {
        Ok(candidates[0].clone())
    })
    .expect("plan msearch");
    assert_eq!(planned.len(), 2);
    assert_eq!(planned[0].targets.len(), 6);
    assert_eq!(planned[1].targets.len(), 1);
    let expected_routed = compute_shard_id("tenant-x", 6, None).expect("routed shard");
    assert_eq!(planned[1].targets[0].0, expected_routed);
}
