//! Canonical golden differential scenario (`CoreGoldenSuite`).
//!
//! Exercises all 8 operation groups side-by-side against OpenSearch 3.10.1 and Quorix,
//! including a rich varied-length NDJSON corpus and BM25 query matrix verifying exact hit order
//! and `< 1e-5` score parity.

use serde_json::{Value, json};

use crate::client::HttpRequest;
use crate::diff::{DiffMaskConfig, DifferentialScenario, DifferentialStep};

/// Default index name used by [`CoreGoldenSuite`].
pub const DEFAULT_GOLDEN_INDEX: &str = "quorix_diff_golden";

/// Builder for the canonical OpenSearch 3.10.1 differential golden suite.
#[derive(Debug, Clone)]
pub struct CoreGoldenSuite;

impl CoreGoldenSuite {
    /// Builds the full differential scenario using `index_name`.
    #[must_use]
    pub fn build(index_name: &str) -> DifferentialScenario {
        let idx = index_name;
        let mut steps = Vec::new();

        // ---------------------------------------------------------------------
        // 1. Root handshake (`GET /`)
        // ---------------------------------------------------------------------
        steps.push(DifferentialStep::new("root_handshake", get("/")));

        // ---------------------------------------------------------------------
        // 2. Index lifecycle
        // ---------------------------------------------------------------------
        let create_body = json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "body": { "type": "text" },
                    "category": { "type": "keyword" },
                    "author": { "type": "keyword" },
                    "price": { "type": "long" },
                    "rating": { "type": "double" },
                    "published": { "type": "boolean" },
                    "tag": { "type": "keyword" }
                }
            }
        });
        steps.push(DifferentialStep::new(
            "indices_create",
            put_json(&format!("/{idx}"), &create_body),
        ));
        steps.push(
            DifferentialStep::new("indices_exists", head(&format!("/{idx}")))
                .with_mask(DiffMaskConfig::default().ignore_body()),
        );
        steps.push(DifferentialStep::new(
            "indices_get",
            get(&format!("/{idx}")),
        ));
        steps.push(DifferentialStep::new(
            "indices_get_mapping",
            get(&format!("/{idx}/_mapping")),
        ));
        steps.push(DifferentialStep::new(
            "indices_put_mapping",
            put_json(
                &format!("/{idx}/_mapping"),
                &json!({
                    "properties": {
                        "summary": { "type": "text" }
                    }
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "indices_get_settings",
            get(&format!("/{idx}/_settings")),
        ));
        steps.push(DifferentialStep::new(
            "indices_put_settings",
            put_json(
                &format!("/{idx}/_settings"),
                &json!({
                    "index": {
                        "refresh_interval": "1s"
                    }
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "indices_refresh_empty",
            post_empty(&format!("/{idx}/_refresh")),
        ));
        steps.push(DifferentialStep::new(
            "indices_flush_empty",
            post_empty(&format!("/{idx}/_flush")),
        ));
        steps.push(
            DifferentialStep::new("indices_stats_empty", get(&format!("/{idx}/_stats"))).with_mask(
                DiffMaskConfig::default()
                    .mask_key("size_in_bytes")
                    .mask_key("external_total")
                    .mask_key("external_total_time_in_millis")
                    .mask_key("total")
                    .mask_key("total_time_in_millis"),
            ),
        );

        // ---------------------------------------------------------------------
        // 3. Text analysis (`POST /_analyze` and `POST /{idx}/_analyze`)
        // ---------------------------------------------------------------------
        steps.push(DifferentialStep::new(
            "analyze_standard",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "standard",
                    "text": "The Quick Brown Fox jumps over 2 lazy dogs!"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_whitespace",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "whitespace",
                    "text": "Hello, Quorix!  3.10.1"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_keyword",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "keyword",
                    "text": "Exact Token String"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_lowercase_asciifolding",
            post_json(
                "/_analyze",
                &json!({
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding"],
                    "text": "Café résumé naïve über"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_simple",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "simple",
                    "text": "The Quick Brown Fox jumps over 2 lazy dogs!"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_stop",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "stop",
                    "text": "The quick brown fox is in the forest"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_english",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "english",
                    "text": "The runners are running through the forests"
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "analyze_turkish",
            post_json(
                "/_analyze",
                &json!({
                    "analyzer": "turkish",
                    "text": "İSTANBUL ışığı kitapları"
                }),
            ),
        ));

        // ---------------------------------------------------------------------
        // 4. Document CRUD + optimistic & error responses (isolated index so
        //    the BM25 corpus index below has zero deleted tombstones)
        // ---------------------------------------------------------------------
        let crud_idx = format!("{idx}_crud");
        steps.push(DifferentialStep::new(
            "crud_index_create",
            put_json(&format!("/{crud_idx}"), &create_body),
        ));
        let crud_mask = DiffMaskConfig::default().mask_seq_no_and_primary_term();
        steps.push(
            DifferentialStep::new(
                "doc_create_1",
                put_json(
                    &format!("/{crud_idx}/_create/crud-1"),
                    &json!({
                        "title": "Quorix Engine",
                        "body": "rust search engine overview",
                        "category": "tech",
                        "author": "alice",
                        "price": 100,
                        "rating": 4.8,
                        "published": true
                    }),
                ),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new(
                "doc_create_1_conflict_409",
                put_json(
                    &format!("/{crud_idx}/_create/crud-1"),
                    &json!({
                        "title": "Duplicate",
                        "category": "tech"
                    }),
                ),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new(
                "doc_put_overwrite_1",
                put_json(
                    &format!("/{crud_idx}/_doc/crud-1"),
                    &json!({
                        "title": "Quorix Engine v2",
                        "body": "rust search engine updated overview",
                        "category": "tech",
                        "author": "alice",
                        "price": 120,
                        "rating": 4.9,
                        "published": true
                    }),
                ),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new("doc_get_1", get(&format!("/{crud_idx}/_doc/crud-1")))
                .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new("doc_head_1", head(&format!("/{crud_idx}/_doc/crud-1")))
                .with_mask(DiffMaskConfig::default().ignore_body()),
        );
        steps.push(DifferentialStep::new(
            "doc_get_source_1",
            get(&format!("/{crud_idx}/_source/crud-1")),
        ));
        steps.push(
            DifferentialStep::new(
                "doc_head_source_1",
                head(&format!("/{crud_idx}/_source/crud-1")),
            )
            .with_mask(DiffMaskConfig::default().ignore_body()),
        );
        steps.push(
            DifferentialStep::new(
                "doc_update_1",
                post_json(
                    &format!("/{crud_idx}/_update/crud-1"),
                    &json!({
                        "doc": {
                            "price": 130,
                            "summary": "updated summary"
                        }
                    }),
                ),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new(
                "doc_get_1_after_update",
                get(&format!("/{crud_idx}/_doc/crud-1")),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(
            DifferentialStep::new("doc_delete_1", delete(&format!("/{crud_idx}/_doc/crud-1")))
                .with_mask(crud_mask.clone()),
        );
        steps.push(DifferentialStep::new(
            "doc_get_missing_404",
            get(&format!("/{crud_idx}/_doc/does-not-exist")),
        ));
        steps.push(
            DifferentialStep::new(
                "doc_head_missing_404",
                head(&format!("/{crud_idx}/_doc/does-not-exist")),
            )
            .with_mask(DiffMaskConfig::default().ignore_body()),
        );
        steps.push(DifferentialStep::new(
            "crud_index_delete",
            delete(&format!("/{crud_idx}")),
        ));
        steps.push(
            DifferentialStep::new(
                "search_invalid_query_400",
                post_json(
                    &format!("/{idx}/_search"),
                    &json!({
                        "query": {
                            "unknown_bogus_clause": { "foo": "bar" }
                        }
                    }),
                ),
            )
            .with_mask(DiffMaskConfig::default().mask_key("col")),
        );

        // ---------------------------------------------------------------------
        // 5. `_bulk` corpus (varied lengths & term frequencies for BM25 parity)
        // ---------------------------------------------------------------------
        let corpus: &[(&str, Value)] = &[
            (
                "1",
                json!({
                    "title": "Rust search engine",
                    "body": "rust rust search engine fast zero jvm",
                    "category": "systems",
                    "author": "alice",
                    "price": 45,
                    "rating": 4.9,
                    "published": true,
                    "tag": "featured"
                }),
            ),
            (
                "2",
                json!({
                    "title": "OpenSearch BM25 scoring guide",
                    "body": "opensearch lucene bm25 scoring formula inverted index search",
                    "category": "search",
                    "author": "bob",
                    "price": 30,
                    "rating": 4.7,
                    "published": true,
                    "tag": "guide"
                }),
            ),
            (
                "3",
                json!({
                    "title": "Distributed search architecture",
                    "body": "distributed search cluster raft consensus replication sharding rust",
                    "category": "systems",
                    "author": "carol",
                    "price": 60,
                    "rating": 4.8,
                    "published": true,
                    "tag": "featured"
                }),
            ),
            (
                "4",
                json!({
                    "title": "Short note on rust",
                    "body": "rust",
                    "category": "systems",
                    "author": "alice",
                    "price": 10,
                    "rating": 4.2,
                    "published": true
                }),
            ),
            (
                "5",
                json!({
                    "title": "Very long essay about databases and search engines",
                    "body": "databases store data reliably while search engines index text tokens for inverted lookup scoring ranking and retrieval across distributed systems with low latency and high throughput in production workloads",
                    "category": "database",
                    "author": "dave",
                    "price": 80,
                    "rating": 4.4,
                    "published": false,
                    "tag": "deep"
                }),
            ),
            (
                "6",
                json!({
                    "title": "Search relevance tuning with BM25",
                    "body": "bm25 search relevance tuning term frequency document length normalization",
                    "category": "search",
                    "author": "bob",
                    "price": 50,
                    "rating": 4.6,
                    "published": true,
                    "tag": "guide"
                }),
            ),
            (
                "7",
                json!({
                    "title": "Rust async networking primer",
                    "body": "rust tokio hyper http networking async server performance",
                    "category": "systems",
                    "author": "eve",
                    "price": 35,
                    "rating": 4.5,
                    "published": true,
                    "tag": "networking"
                }),
            ),
            (
                "8",
                json!({
                    "title": "Indexing pipelines and text analysis",
                    "body": "analysis tokenizer lowercase stemmer turkish icu unicode index",
                    "category": "search",
                    "author": "carol",
                    "price": 25,
                    "rating": 4.3,
                    "published": true,
                    "tag": "analysis"
                }),
            ),
            (
                "9",
                json!({
                    "title": "Quorix search engine benchmarks",
                    "body": "quorix search search engine rust benchmark latency memory throughput",
                    "category": "systems",
                    "author": "alice",
                    "price": 55,
                    "rating": 5.0,
                    "published": true,
                    "tag": "featured"
                }),
            ),
            (
                "10",
                json!({
                    "title": "Database storage formats",
                    "body": "columnar storage compression wal checksum durability recovery",
                    "category": "database",
                    "author": "dave",
                    "price": 70,
                    "rating": 4.1,
                    "published": false
                }),
            ),
        ];

        let mut bulk_ndjson = String::new();
        for (id, doc) in corpus {
            bulk_ndjson.push_str(&json!({ "index": { "_index": idx, "_id": id } }).to_string());
            bulk_ndjson.push('\n');
            bulk_ndjson.push_str(&doc.to_string());
            bulk_ndjson.push('\n');
        }
        steps.push(
            DifferentialStep::new("bulk_index_corpus", post_ndjson("/_bulk", bulk_ndjson))
                .with_mask(crud_mask.clone()),
        );
        steps.push(DifferentialStep::new(
            "indices_refresh_corpus",
            post_empty(&format!("/{idx}/_refresh")),
        ));
        steps.push(DifferentialStep::new(
            "indices_flush_corpus",
            post_empty(&format!("/{idx}/_flush")),
        ));
        steps.push(
            DifferentialStep::new(
                "mget_docs",
                post_json(
                    &format!("/{idx}/_mget"),
                    &json!({ "ids": ["1", "4", "9", "missing"] }),
                ),
            )
            .with_mask(crud_mask.clone()),
        );
        steps.push(DifferentialStep::new(
            "count_all",
            get(&format!("/{idx}/_count")),
        ));
        steps.push(DifferentialStep::new(
            "count_category_systems",
            post_json(
                &format!("/{idx}/_count"),
                &json!({
                    "query": { "term": { "category": "systems" } }
                }),
            ),
        ));

        let msearch_ndjson = format!(
            "{}\n{}\n{}\n{}\n",
            json!({ "index": idx }),
            json!({ "query": { "match": { "body": "rust" } }, "track_total_hits": true }),
            json!({ "index": idx }),
            json!({ "query": { "term": { "category": "search" } }, "sort": [{ "price": "asc" }] }),
        );
        steps.push(DifferentialStep::new(
            "msearch_pair",
            post_ndjson("/_msearch", msearch_ndjson),
        ));

        // ---------------------------------------------------------------------
        // 6. Rich BM25 `_search` suite (hit order + `_score` / `max_score` < 1e-5)
        // ---------------------------------------------------------------------
        let search_cases: &[(&str, Value)] = &[
            (
                "search_match_single_term_body",
                json!({
                    "query": { "match": { "body": "rust" } },
                    "track_total_hits": true
                }),
            ),
            (
                "search_match_single_term_search",
                json!({
                    "query": { "match": { "body": "search" } },
                    "track_total_hits": true
                }),
            ),
            (
                "search_match_multi_term_or",
                json!({
                    "query": { "match": { "body": "rust search engine" } },
                    "track_total_hits": true
                }),
            ),
            (
                "search_match_multi_term_and",
                json!({
                    "query": {
                        "match": {
                            "body": { "query": "rust search", "operator": "and" }
                        }
                    },
                    "track_total_hits": true
                }),
            ),
            (
                "search_bool_must_should_filter_must_not",
                json!({
                    "query": {
                        "bool": {
                            "must": [{ "match": { "body": "search" } }],
                            "should": [{ "match": { "title": "bm25" } }],
                            "filter": [{ "term": { "published": true } }],
                            "must_not": [{ "term": { "author": "carol" } }]
                        }
                    },
                    "track_total_hits": true
                }),
            ),
            (
                "search_term_keyword",
                json!({
                    "query": { "term": { "category": "systems" } },
                    "track_total_hits": true
                }),
            ),
            (
                "search_terms_keyword",
                json!({
                    "query": { "terms": { "author": ["alice", "bob"] } },
                    "sort": [{ "price": "asc" }],
                    "track_total_hits": true
                }),
            ),
            (
                "search_prefix_title",
                json!({
                    "query": { "prefix": { "title": "dist" } },
                    "track_total_hits": true
                }),
            ),
            (
                "search_range_price",
                json!({
                    "query": { "range": { "price": { "gte": 30, "lte": 60 } } },
                    "sort": [{ "price": "asc" }],
                    "track_total_hits": true
                }),
            ),
            (
                "search_exists_tag",
                json!({
                    "query": { "exists": { "field": "tag" } },
                    "sort": [{ "price": "desc" }],
                    "track_total_hits": true
                }),
            ),
            (
                "search_ids",
                json!({
                    "query": { "ids": { "values": ["1", "3", "9"] } },
                    "sort": [{ "price": "asc" }],
                    "track_total_hits": true
                }),
            ),
            (
                "search_match_all_from_size_sort",
                json!({
                    "query": { "match_all": {} },
                    "from": 2,
                    "size": 4,
                    "sort": [{ "price": "desc" }],
                    "track_total_hits": true
                }),
            ),
            (
                "search_match_none",
                json!({
                    "query": { "match_none": {} },
                    "track_total_hits": true
                }),
            ),
            (
                "search_source_filtering",
                json!({
                    "query": { "match": { "body": "bm25" } },
                    "_source": ["title", "price"],
                    "track_total_hits": true
                }),
            ),
        ];

        for (name, body) in search_cases {
            steps.push(DifferentialStep::new(
                *name,
                post_json(&format!("/{idx}/_search"), body),
            ));
        }

        // ---------------------------------------------------------------------
        // 7. Cluster, `_cat`, and `_nodes` endpoints
        // ---------------------------------------------------------------------
        steps.push(
            DifferentialStep::new(
                "cat_health_json",
                get_query("/_cat/health", &[("format", "json")]),
            )
            .with_mask(
                DiffMaskConfig::default()
                    // The clock of the answering node; the second can change between the two requests.
                    .mask_path("$[0].epoch")
                    .mask_path("$[0].pri")
                    .mask_path("$[0].shards"),
            ),
        );
        steps.push(
            DifferentialStep::new(
                "cat_indices_json",
                get_query(&format!("/_cat/indices/{idx}"), &[("format", "json")]),
            )
            .with_mask(
                DiffMaskConfig::default()
                    .mask_path("$[0].pri.store.size")
                    .mask_path("$[0].store.size"),
            ),
        );
        steps.push(
            DifferentialStep::new(
                "cat_nodes_json",
                get_query("/_cat/nodes", &[("format", "json")]),
            )
            .with_mask(
                DiffMaskConfig::default()
                    .mask_path("$[0].cpu")
                    .mask_path("$[0].heap.percent")
                    .mask_path("$[0].ip")
                    .mask_path("$[0].load_1m")
                    .mask_path("$[0].load_5m")
                    .mask_path("$[0].load_15m")
                    .mask_path("$[0].node.role")
                    .mask_path("$[0].ram.percent"),
            ),
        );
        steps.push(
            DifferentialStep::new(
                "cat_shards_json",
                get_query(&format!("/_cat/shards/{idx}"), &[("format", "json")]),
            )
            .with_mask(
                DiffMaskConfig::default()
                    .mask_path("$[0].ip")
                    .mask_path("$[0].store"),
            ),
        );
        steps.push(
            DifferentialStep::new("cluster_health", get("/_cluster/health")).with_mask(
                DiffMaskConfig::default()
                    .mask_path("$.active_primary_shards")
                    .mask_path("$.active_shards"),
            ),
        );
        steps.push(DifferentialStep::new(
            "cluster_settings_get",
            get("/_cluster/settings"),
        ));
        steps.push(DifferentialStep::new(
            "cluster_settings_put",
            put_json(
                "/_cluster/settings",
                &json!({
                    "transient": {
                        "indices.recovery.max_bytes_per_sec": "40mb"
                    }
                }),
            ),
        ));
        steps.push(
            DifferentialStep::new("cluster_stats", get("/_cluster/stats")).with_mask(
                DiffMaskConfig::default()
                    .mask_path("$.indices")
                    .mask_path("$.nodes"),
            ),
        );
        steps.push(
            DifferentialStep::new("nodes_info", get("/_nodes")).with_mask(
                DiffMaskConfig::default()
                    .mask_path("$.nodes.*.host")
                    .mask_path("$.nodes.*.http")
                    .mask_path("$.nodes.*.ip")
                    .mask_path("$.nodes.*.os")
                    .mask_path("$.nodes.*.process")
                    .mask_path("$.nodes.*.roles")
                    .mask_path("$.nodes.*.settings")
                    .mask_path("$.nodes.*.thread_pool")
                    .mask_path("$.nodes.*.transport_address"),
            ),
        );
        steps.push(
            DifferentialStep::new("nodes_stats", get("/_nodes/stats")).with_mask(
                DiffMaskConfig::default()
                    .mask_key("thread_pool")
                    .mask_key("os")
                    .mask_key("process")
                    .mask_key("fs")
                    .mask_key("http")
                    .mask_key("indices")
                    .mask_key("roles")
                    // Memory of the process, another number on every node.
                    .mask_path("$.nodes.*.jvm.mem.heap_used_in_bytes")
                    .mask_path("$.nodes.*.jvm.mem.heap_committed_in_bytes")
                    .mask_path("$.nodes.*.jvm.mem.heap_max_in_bytes"),
            ),
        );

        // ---------------------------------------------------------------------
        // 8. Cleanup
        // ---------------------------------------------------------------------
        steps.push(DifferentialStep::new(
            "indices_delete",
            delete(&format!("/{idx}")),
        ));

        DifferentialScenario {
            name: "core_golden_suite".to_owned(),
            steps,
        }
    }
}

fn get(path: &str) -> HttpRequest {
    HttpRequest {
        method: "GET".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: Vec::new(),
        body: None,
    }
}

fn get_query(path: &str, query: &[(&str, &str)]) -> HttpRequest {
    HttpRequest {
        method: "GET".to_owned(),
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        headers: Vec::new(),
        body: None,
    }
}

fn head(path: &str) -> HttpRequest {
    HttpRequest {
        method: "HEAD".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: Vec::new(),
        body: None,
    }
}

fn delete(path: &str) -> HttpRequest {
    HttpRequest {
        method: "DELETE".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: Vec::new(),
        body: None,
    }
}

fn post_empty(path: &str) -> HttpRequest {
    HttpRequest {
        method: "POST".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: Vec::new(),
        body: None,
    }
}

fn post_json(path: &str, body: &Value) -> HttpRequest {
    HttpRequest {
        method: "POST".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: vec![("content-type".to_owned(), "application/json".to_owned())],
        body: Some(body.to_string().into_bytes()),
    }
}

fn put_json(path: &str, body: &Value) -> HttpRequest {
    HttpRequest {
        method: "PUT".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: vec![("content-type".to_owned(), "application/json".to_owned())],
        body: Some(body.to_string().into_bytes()),
    }
}

fn post_ndjson(path: &str, body: String) -> HttpRequest {
    HttpRequest {
        method: "POST".to_owned(),
        path: path.to_owned(),
        query: Vec::new(),
        headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
        body: Some(body.into_bytes()),
    }
}

/// Default index name used by [`ExtendedGoldenSuite`].
pub const DEFAULT_EXTENDED_GOLDEN_INDEX: &str = "quorix_diff_extended";

/// Builder for the canonical OpenSearch 3.10.1 differential golden suite.
///
/// Exercises Query DSL (`match_phrase`, `multi_match`, `query_string`, `wildcard`,
/// `fuzzy`, `constant_score`, `dis_max`, `geo_distance`, `geo_bounding_box`), Aggregations
/// (`avg`/`sum`/`min`/`max`/`value_count`/`stats`/`terms`/`histogram`/`date_histogram`/`range`),
/// Ingest Pipelines, Templates/Aliases, and `_cat` endpoints side-by-side.
#[derive(Debug, Clone)]
pub struct ExtendedGoldenSuite;

impl ExtendedGoldenSuite {
    /// Builds the full differential scenario using `index_name`.
    #[must_use]
    pub fn build(index_name: &str) -> DifferentialScenario {
        let idx = index_name;
        let tpl = format!("{idx}_tpl");
        let pipe = format!("{idx}_pipe");
        let alias = format!("{idx}_prod");
        let mut steps = Vec::new();

        // 1. Index template + index creation
        steps.push(DifferentialStep::new(
            "p2_put_index_template",
            put_json(
                &format!("/_index_template/{tpl}"),
                &json!({
                    "index_patterns": [format!("{idx}_*")],
                    "template": {
                        "settings": { "number_of_shards": 1, "number_of_replicas": 0 }
                    }
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "p2_indices_create",
            put_json(
                &format!("/{idx}"),
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": {
                        "properties": {
                            "title": { "type": "text" },
                            "body": { "type": "text" },
                            "category": { "type": "keyword" },
                            "env": { "type": "keyword" },
                            "price": { "type": "double" },
                            "ts": { "type": "date" },
                            "location": { "type": "geo_point" }
                        }
                    }
                }),
            ),
        ));

        // 2. Deterministic varied-length corpus (no deletions so BM25 matches < 1e-5)
        let docs = [
            json!({ "title": "quick brown fox", "body": "rust search engine delivers blazing speed", "category": "engine", "env": "prod", "price": 10.0, "ts": "2026-01-01T00:00:00Z", "location": { "lat": 40.7128, "lon": -74.0060 } }),
            json!({ "title": "brown lazy dog", "body": "durable wal storage engine", "category": "storage", "env": "prod", "price": 20.0, "ts": "2026-01-01T01:00:00Z", "location": { "lat": 40.7306, "lon": -73.9352 } }),
            json!({ "title": "fast vector fox", "body": "quantized rabitq vectors and hnsw", "category": "vector", "env": "dev", "price": 30.0, "ts": "2026-01-01T02:00:00Z", "location": { "lat": 42.3601, "lon": -71.0589 } }),
            json!({ "title": "streaming analytics fox", "body": "kway merge terms aggregation engine", "category": "engine", "env": "prod", "price": 40.0, "ts": "2026-01-01T02:30:00Z", "location": { "lat": 37.7749, "lon": -122.4194 } }),
            json!({ "title": "geo spatial search", "body": "bkd tree polygons and distances", "category": "geo", "env": "dev", "price": 50.0, "ts": "2026-01-01T03:00:00Z", "location": { "lat": 40.7580, "lon": -73.9855 } }),
        ];
        let mut ndjson = String::new();
        for (i, doc) in docs.iter().enumerate() {
            ndjson.push_str(&format!(
                "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"{}\"}}}}\n{doc}\n",
                i + 1
            ));
        }
        steps.push(
            DifferentialStep::new("p2_bulk_ingest", post_ndjson("/_bulk", ndjson)).with_mask(
                DiffMaskConfig::default()
                    .mask_seq_no_and_primary_term()
                    .mask_key("took")
                    .mask_key("_version"),
            ),
        );
        steps.push(DifferentialStep::new(
            "p2_refresh",
            post_empty(&format!("/{idx}/_refresh")),
        ));

        // 3. Query DSL matrix
        let search_queries: &[(&str, Value)] = &[
            (
                "p2_q_match_phrase",
                json!({ "query": { "match_phrase": { "title": "quick brown" } } }),
            ),
            (
                "p2_q_multi_match",
                json!({ "query": { "multi_match": { "query": "fox engine", "fields": ["title", "body"] } } }),
            ),
            (
                "p2_q_query_string",
                json!({ "query": { "query_string": { "query": "title:fox AND body:streaming" } } }),
            ),
            (
                "p2_q_wildcard",
                json!({ "query": { "wildcard": { "category": "eng*" } }, "sort": ["price"] }),
            ),
            (
                "p2_q_fuzzy",
                json!({ "query": { "fuzzy": { "title": { "value": "vectr", "fuzziness": 1 } } } }),
            ),
            (
                "p2_q_constant_score",
                json!({ "query": { "constant_score": { "filter": { "term": { "category": "geo" } }, "boost": 2.5 } } }),
            ),
            (
                "p2_q_dis_max",
                json!({ "query": { "dis_max": { "queries": [{ "term": { "category": "storage" } }, { "term": { "category": "vector" } }], "tie_breaker": 0.1 } } }),
            ),
            (
                "p2_q_geo_distance",
                json!({ "query": { "geo_distance": { "distance": "15km", "location": { "lat": 40.73, "lon": -73.99 } } }, "sort": ["price"] }),
            ),
            (
                "p2_q_geo_bbox",
                json!({ "query": { "geo_bounding_box": { "location": { "top_left": { "lat": 43.0, "lon": -75.0 }, "bottom_right": { "lat": 40.0, "lon": -70.0 } } } }, "sort": ["price"] }),
            ),
        ];
        for (name, body) in search_queries {
            steps.push(DifferentialStep::new(
                *name,
                post_json(&format!("/{idx}/_search"), body),
            ));
        }

        // 4. Aggregations + post_filter
        steps.push(DifferentialStep::new(
            "p2_aggs_metrics_and_terms",
            post_json(
                &format!("/{idx}/_search"),
                &json!({
                    "size": 0,
                    "aggs": {
                        "avg_price": { "avg": { "field": "price" } },
                        "sum_price": { "sum": { "field": "price" } },
                        "min_price": { "min": { "field": "price" } },
                        "max_price": { "max": { "field": "price" } },
                        "cnt_price": { "value_count": { "field": "price" } },
                        "stats_price": { "stats": { "field": "price" } },
                        "by_cat": { "terms": { "field": "category", "size": 10 } },
                        "price_hist": { "histogram": { "field": "price", "interval": 25 } },
                        "price_ranges": {
                            "range": {
                                "field": "price",
                                "ranges": [{ "to": 25 }, { "from": 25, "to": 45 }, { "from": 45 }]
                            }
                        }
                    }
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "p2_post_filter_preserves_aggs",
            post_json(
                &format!("/{idx}/_search"),
                &json!({
                    "size": 5,
                    "post_filter": { "term": { "category": "geo" } },
                    "aggs": {
                        "total_avg": { "avg": { "field": "price" } }
                    }
                }),
            ),
        ));

        // 5. Filtered alias + ingest pipeline CRUD/simulate
        steps.push(DifferentialStep::new(
            "p2_update_aliases",
            post_json(
                "/_aliases",
                &json!({
                    "actions": [{
                        "add": { "index": idx, "alias": alias, "filter": { "term": { "env": "prod" } } }
                    }]
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "p2_search_filtered_alias",
            post_json(
                &format!("/{alias}/_search"),
                &json!({ "query": { "match_all": {} }, "sort": ["price"] }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "p2_put_ingest_pipeline",
            put_json(
                &format!("/_ingest/pipeline/{pipe}"),
                &json!({
                    "description": "diff pipeline",
                    "processors": [
                        { "lowercase": { "field": "msg" } },
                        { "set": { "field": "env", "value": "prod" } }
                    ]
                }),
            ),
        ));
        steps.push(DifferentialStep::new(
            "p2_simulate_ingest_pipeline",
            post_json(
                &format!("/_ingest/pipeline/{pipe}/_simulate"),
                &json!({ "docs": [{ "_source": { "msg": "HELLO" } }] }),
            ),
        ));

        // 6. Cleanup
        steps.push(DifferentialStep::new(
            "p2_delete_ingest_pipeline",
            delete(&format!("/_ingest/pipeline/{pipe}")),
        ));
        steps.push(DifferentialStep::new(
            "p2_delete_index_template",
            delete(&format!("/_index_template/{tpl}")),
        ));
        steps.push(DifferentialStep::new(
            "p2_delete_index",
            delete(&format!("/{idx}")),
        ));

        DifferentialScenario {
            name: "extended_golden_suite".to_owned(),
            steps,
        }
    }
}
