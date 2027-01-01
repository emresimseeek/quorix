//! Shadow parity verifier between Blue (OpenSearch) and Green (Quorix)
//! (`quorix migrate verify`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::clone_meta::is_dashboard_index;
use super::clone_meta::{cat_indices, data_stream_names, documents_of};
use super::scroll::Scroll;

const VERIFY_PAGE_SIZE: usize = 1000;
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};

/// Parsed CLI flags for `quorix migrate verify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyArgs {
    /// Source/Blue OpenSearch URL (`--source` or `--blue <url>`).
    pub blue: String,
    /// Target/Green Quorix URL (`--target` or `--green <url>`).
    pub green: String,
    /// Optional Basic Auth for Blue (`--blue-user`, `--source-user` or `--user`).
    pub blue_user: Option<String>,
    /// Optional Basic Auth for Green (`--green-user`, `--target-user` or `--user`).
    pub green_user: Option<String>,
    /// Optional PEM CA cert path (`--ca-cert`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS verification (`--insecure`).
    pub insecure: bool,
    /// Optional path to JSON query suite (`--queries <file.json>`).
    pub queries_path: Option<PathBuf>,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
    /// Include `.opensearch-dashboards*` / `.kibana*` saved-object indices.
    pub include_dashboards: bool,
    /// Data streams of the source are left behind on purpose (`--skip-data-streams`).
    pub skip_data_streams: bool,
    /// Optional explicit index allowlist (`--indices <csv>`).
    pub indices: Option<Vec<String>>,
    /// Deterministic PRNG seed for source-hash sampling (`--seed`).
    pub seed: u64,
    /// Number of documents per index to sample for `_source` hash parity (`--sample-size`).
    pub sample_size: usize,
}

/// Extended verification options shared with [`run_verify_with_clients_and_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Include `.opensearch-dashboards*` / `.kibana*` saved-object indices.
    pub include_dashboards: bool,
    /// Data streams of the source are left behind on purpose (`--skip-data-streams`).
    pub skip_data_streams: bool,
    /// Optional explicit index allowlist (`--indices <csv>`).
    pub indices: Option<Vec<String>>,
    /// Deterministic PRNG seed for source-hash sampling.
    pub seed: u64,
    /// Number of documents per index to sample for `_source` hash parity.
    pub sample_size: usize,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            include_dashboards: false,
            skip_data_streams: false,
            indices: None,
            seed: 42,
            sample_size: 10,
        }
    }
}

/// One configurable shadow query entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyQuery {
    /// Human-readable query name.
    pub name: String,
    /// Target index name (e.g. `orders` or `_all`).
    pub index: String,
    /// Query DSL body sent to `/_search`.
    pub body: Value,
    /// Optional execution mode: `"search"` (default) or `"pit_search_after"`.
    #[serde(default)]
    pub mode: Option<String>,
    /// Page size when `mode == "pit_search_after"`.
    #[serde(default)]
    pub page_size: Option<usize>,
}

/// Per-index `_count` parity check result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexCountParity {
    pub index: String,
    pub blue_count: Option<u64>,
    pub green_count: Option<u64>,
    pub matched: bool,
    pub diff: Option<String>,
}

/// Index inventory parity between source and target clusters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexListParity {
    pub source_indices: Vec<String>,
    pub target_indices: Vec<String>,
    pub missing_in_target: Vec<String>,
    pub extra_in_target: Vec<String>,
    pub matched: bool,
}

/// One field-level mapping drift entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappingFieldDiff {
    pub field: String,
    pub source_type: Option<String>,
    pub target_type: Option<String>,
    pub detail: String,
}

/// Per-index field-type mapping parity result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappingParity {
    pub index: String,
    pub matched: bool,
    pub source_field_count: usize,
    pub target_field_count: usize,
    pub diffs: Vec<MappingFieldDiff>,
}

/// Per-index document ID set parity result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocIdParity {
    pub index: String,
    pub source_doc_count: usize,
    pub target_doc_count: usize,
    pub missing_in_target: Vec<String>,
    pub extra_in_target: Vec<String>,
    pub matched: bool,
}

/// One sampled document source-hash mismatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceHashMismatch {
    pub doc_id: String,
    pub source_hash: Option<String>,
    pub target_hash: Option<String>,
    pub detail: String,
}

/// Per-index random-sampled `_source` canonical hash parity result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceHashParity {
    pub index: String,
    pub seed: u64,
    pub sample_size: usize,
    pub sampled: usize,
    pub matched: bool,
    pub mismatches: Vec<SourceHashMismatch>,
}

/// Per-index sample search Top-10 ranking parity result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankingParity {
    pub index: String,
    pub sort_field: Option<String>,
    pub source_top_ids: Vec<String>,
    pub target_top_ids: Vec<String>,
    pub matched: bool,
    pub diffs: Vec<String>,
}

/// Per-query shadow parity result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryParityResult {
    pub name: String,
    pub index: String,
    pub blue_total: u64,
    pub green_total: u64,
    pub blue_top_ids: Vec<String>,
    pub green_top_ids: Vec<String>,
    pub id_order_match: bool,
    pub id_overlap_ratio: f64,
    pub highlight_match: bool,
    pub blue_latency_ms: f64,
    pub green_latency_ms: f64,
    pub matched: bool,
    pub diffs: Vec<String>,
}

/// Aggregate latency summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub blue_p95_ms: f64,
    pub green_p95_ms: f64,
}

/// Full report produced by [`run_verify`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyReport {
    pub blue_url: String,
    pub green_url: String,
    pub all_matched: bool,
    #[serde(default)]
    pub index_list: Option<IndexListParity>,
    pub count_checks: Vec<IndexCountParity>,
    #[serde(default)]
    pub mapping_checks: Vec<MappingParity>,
    #[serde(default)]
    pub doc_id_checks: Vec<DocIdParity>,
    #[serde(default)]
    pub source_hash_checks: Vec<SourceHashParity>,
    #[serde(default)]
    pub ranking_checks: Vec<RankingParity>,
    pub query_checks: Vec<QueryParityResult>,
    pub latency: LatencySummary,
    /// What the source holds and no migration copied: data streams and closed indices.
    #[serde(default)]
    pub not_migrated: Vec<String>,
}

impl VerifyReport {
    /// Returns exit code `0` on 100% parity, `2` on any mismatch.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.all_matched { 0 } else { 2 }
    }
}

/// Loads a JSON query suite file (accepts either a top-level array or `{ "queries": [...] }`).
pub fn load_queries_file(path: &std::path::Path) -> Result<Vec<VerifyQuery>, MigrateHttpError> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| MigrateHttpError::Io(format!("read --queries {}: {e}", path.display())))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| MigrateHttpError::Json(format!("parse --queries {}: {e}", path.display())))?;
    let arr_val = if let Some(q) = val.get("queries") {
        q.clone()
    } else {
        val
    };
    serde_json::from_value::<Vec<VerifyQuery>>(arr_val).map_err(|e| {
        MigrateHttpError::Json(format!(
            "invalid query suite schema in {}: {e}",
            path.display()
        ))
    })
}

/// Runs automated shadow parity verification between Blue and Green clusters.
pub async fn run_verify(args: &VerifyArgs) -> Result<VerifyReport, MigrateHttpError> {
    let blue = MigrateHttpClient::new(
        HttpClientConfig::new(&args.blue)
            .with_basic_auth(args.blue_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let green = MigrateHttpClient::new(
        HttpClientConfig::new(&args.green)
            .with_basic_auth(args.green_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let queries = match args.queries_path.as_deref() {
        Some(path) => load_queries_file(path)?,
        None => Vec::new(),
    };
    let options = VerifyOptions {
        include_dashboards: args.include_dashboards,
        skip_data_streams: args.skip_data_streams,
        indices: args.indices.clone(),
        seed: args.seed,
        sample_size: args.sample_size,
    };
    run_verify_with_clients_and_options(&blue, &green, &queries, &options).await
}

/// Runs shadow parity verification using pre-built HTTP/HTTPS clients and queries.
pub async fn run_verify_with_clients(
    blue: &MigrateHttpClient,
    green: &MigrateHttpClient,
    queries: &[VerifyQuery],
) -> Result<VerifyReport, MigrateHttpError> {
    run_verify_with_clients_and_options(blue, green, queries, &VerifyOptions::default()).await
}

/// Runs shadow parity verification using pre-built HTTP/HTTPS clients, queries, and options.
pub async fn run_verify_with_clients_and_options(
    blue: &MigrateHttpClient,
    green: &MigrateHttpClient,
    queries: &[VerifyQuery],
    options: &VerifyOptions,
) -> Result<VerifyReport, MigrateHttpError> {
    // 1. Collect indices from both clusters and check inventory parity.
    let mut closed = BTreeSet::new();
    let mut not_migrated = Vec::new();
    let mut source_indices = BTreeSet::new();
    let dashboards = options.include_dashboards;
    collect_indices(
        blue,
        dashboards,
        &mut source_indices,
        &mut closed,
        &mut not_migrated,
    )
    .await?;
    let mut target_indices = BTreeSet::new();
    collect_indices(
        green,
        dashboards,
        &mut target_indices,
        &mut closed,
        &mut not_migrated,
    )
    .await?;
    if let Some(ref allow) = options.indices {
        let allow_set: BTreeSet<&str> = allow.iter().map(String::as_str).collect();
        source_indices.retain(|idx| allow_set.contains(idx.as_str()));
        target_indices.retain(|idx| allow_set.contains(idx.as_str()));
    }
    let index_list = IndexListParity {
        source_indices: source_indices.iter().cloned().collect(),
        target_indices: target_indices.iter().cloned().collect(),
        missing_in_target: source_indices
            .difference(&target_indices)
            .cloned()
            .collect(),
        extra_in_target: target_indices
            .difference(&source_indices)
            .cloned()
            .collect(),
        matched: source_indices == target_indices,
    };
    let indices: Vec<String> = source_indices.union(&target_indices).cloned().collect();
    for name in index_list
        .missing_in_target
        .iter()
        .filter(|n| closed.contains(*n))
    {
        not_migrated.push(format!(
            "index [{name}] is closed on the source and the target does not have it"
        ));
    }
    if !options.skip_data_streams {
        let mut streams = Vec::new();
        for client in [blue, green] {
            streams.push(data_stream_names(client).await?.unwrap_or_else(|why| {
                not_migrated.push(could_not_be_read(client, &why));
                Vec::new()
            }));
        }
        let on_target = streams.pop().unwrap_or_default();
        for name in streams.pop().unwrap_or_default() {
            let asked = options.indices.as_ref();
            if on_target.contains(&name) || asked.is_some_and(|list| !list.contains(&name)) {
                continue;
            }
            let documents = documents_of(blue, &name).await?;
            not_migrated.push(format!(
                "data stream [{name}] of the source, with {documents} documents, is not on the \
                 target (--skip-data-streams says that this is meant)"
            ));
        }
    }

    // 2. Exact `_count` parity per index.
    let mut count_checks = Vec::new();
    for idx in &indices {
        let path = format!("/{idx}/_count");
        let (bs, bj) = blue.get_json(&path).await?;
        let (gs, gj) = green.get_json(&path).await?;
        let blue_count = bs
            .is_success()
            .then(|| bj.get("count").and_then(Value::as_u64))
            .flatten();
        let green_count = gs
            .is_success()
            .then(|| gj.get("count").and_then(Value::as_u64))
            .flatten();
        let matched = blue_count.is_some() && blue_count == green_count;
        let diff = if matched {
            None
        } else {
            Some(format!(
                "count mismatch on [{idx}]: blue={blue_count:?} (HTTP {bs}), green={green_count:?} (HTTP {gs})"
            ))
        };
        count_checks.push(IndexCountParity {
            index: idx.clone(),
            blue_count,
            green_count,
            matched,
            diff,
        });
    }

    // 3. Deep parity: mappings, document ID sets, sampled `_source` hashes, Top-10 ranking.
    let mut mapping_checks = Vec::new();
    let mut doc_id_checks = Vec::new();
    let mut source_hash_checks = Vec::new();
    let mut ranking_checks = Vec::new();

    for idx in &indices {
        // A closed index cannot be read. The list and the count say what is wrong with it.
        if closed.contains(idx) {
            continue;
        }
        let (bs, bj) = blue.get_json(&format!("/{idx}/_mapping")).await?;
        let (gs, gj) = green.get_json(&format!("/{idx}/_mapping")).await?;
        // Both sides lacking a mapping endpoint indicates a minimal/stub endpoint surface;
        // skip deep checks rather than reporting spurious failures.
        if !bs.is_success() && !gs.is_success() {
            for (client, status) in [(blue, bs), (green, gs)] {
                if !matches!(status.0, 400 | 404 | 405) {
                    let why = format!("GET /{idx}/_mapping returned HTTP {status}");
                    not_migrated.push(could_not_be_read(client, &why));
                }
            }
            continue;
        }
        let source_fields = if bs.is_success() {
            extract_mapping_fields(&bj, idx)
        } else {
            BTreeMap::new()
        };
        let target_fields = if gs.is_success() {
            extract_mapping_fields(&gj, idx)
        } else {
            BTreeMap::new()
        };
        let mut mapping_diffs = Vec::new();
        let all_fields: BTreeSet<&String> =
            source_fields.keys().chain(target_fields.keys()).collect();
        for field in all_fields {
            let source_type = source_fields.get(field).cloned();
            let target_type = target_fields.get(field).cloned();
            match (&source_type, &target_type) {
                (Some(st), Some(tt)) if st == tt => {}
                (Some(st), Some(tt)) => {
                    mapping_diffs.push(MappingFieldDiff {
                        field: field.clone(),
                        source_type: Some(st.clone()),
                        target_type: Some(tt.clone()),
                        detail: format!(
                            "field-type drift on [{idx}] field [{field}]: source={st} target={tt}"
                        ),
                    });
                }
                (Some(st), None) => {
                    mapping_diffs.push(MappingFieldDiff {
                        field: field.clone(),
                        source_type: Some(st.clone()),
                        target_type: None,
                        detail: format!(
                            "missing field [{field}] on target for index [{idx}] (source type={st})"
                        ),
                    });
                }
                (None, Some(tt)) => {
                    mapping_diffs.push(MappingFieldDiff {
                        field: field.clone(),
                        source_type: None,
                        target_type: Some(tt.clone()),
                        detail: format!(
                            "unexpected field [{field}] on target for index [{idx}] (target type={tt})"
                        ),
                    });
                }
                (None, None) => {}
            }
        }
        mapping_checks.push(MappingParity {
            index: idx.clone(),
            matched: mapping_diffs.is_empty(),
            source_field_count: source_fields.len(),
            target_field_count: target_fields.len(),
            diffs: mapping_diffs,
        });

        // 3a. Every document of both sides, by `_id` and routing: its presence and its source.
        let documents = compare_documents(
            blue,
            green,
            idx,
            source_indices.contains(idx),
            target_indices.contains(idx),
        )
        .await?;
        doc_id_checks.push(documents.ids);
        source_hash_checks.push(SourceHashParity {
            index: idx.clone(),
            seed: options.seed,
            sample_size: options.sample_size,
            sampled: documents.compared,
            matched: documents.mismatches.is_empty(),
            mismatches: documents.mismatches,
        });

        // 3b. Top-10 ranking parity, by a field of the documents. Without one there is no order
        // that two clusters share: `_doc` is where each of them stored a document.
        let Some(sort_field) =
            choose_sort_field(&source_fields).or_else(|| choose_sort_field(&target_fields))
        else {
            continue;
        };
        let mut sort_clause = serde_json::Map::new();
        sort_clause.insert(
            sort_field.clone(),
            json!({ "order": "asc", "missing": "_last" }),
        );
        let body = json!({
            "size": 10,
            "query": { "match_all": {} },
            "sort": [Value::Object(sort_clause)]
        });
        let (bs, bj) = blue.post_json(&format!("/{idx}/_search"), &body).await?;
        let (gs, gj) = green.post_json(&format!("/{idx}/_search"), &body).await?;
        if bs.is_success() || gs.is_success() {
            let source_top_ids = if bs.is_success() {
                extract_top_ids(&bj)
            } else {
                Vec::new()
            };
            let target_top_ids = if gs.is_success() {
                extract_top_ids(&gj)
            } else {
                Vec::new()
            };
            let matched = bs.is_success()
                && gs.is_success()
                && (source_top_ids == target_top_ids || {
                    // Which of the documents with one sort value are first is each cluster's
                    // own. That all documents are there is compared above.
                    let s_sorts = extract_top_sort_keys(&bj);
                    !s_sorts.is_empty() && s_sorts == extract_top_sort_keys(&gj)
                });
            let mut diffs = Vec::new();
            if !matched {
                diffs.push(format!(
                    "top-10 ranking mismatch on [{idx}]: source={source_top_ids:?} target={target_top_ids:?}"
                ));
            }
            ranking_checks.push(RankingParity {
                index: idx.clone(),
                sort_field: Some(sort_field),
                source_top_ids,
                target_top_ids,
                matched,
                diffs,
            });
        }
    }

    // 4. Execute query suite against both clusters.
    let mut query_checks = Vec::new();
    let mut blue_latencies = Vec::with_capacity(queries.len());
    let mut green_latencies = Vec::with_capacity(queries.len());

    for q in queries {
        let is_pit = q.mode.as_deref() == Some("pit_search_after");
        let (blue_res, blue_ms) = if is_pit {
            execute_pit_search_after(blue, q).await?
        } else {
            execute_standard_search(blue, q).await?
        };
        let (green_res, green_ms) = if is_pit {
            execute_pit_search_after(green, q).await?
        } else {
            execute_standard_search(green, q).await?
        };
        blue_latencies.push(blue_ms);
        green_latencies.push(green_ms);

        let mut diffs = Vec::new();
        if blue_res.total != green_res.total {
            diffs.push(format!(
                "hits.total.value mismatch: blue={}, green={}",
                blue_res.total, green_res.total
            ));
        }

        let id_order_match = blue_res.ids == green_res.ids;
        let id_overlap_ratio = compute_overlap_ratio(&blue_res.ids, &green_res.ids);
        if !id_order_match {
            diffs.push(format!(
                "top-K _id mismatch (overlap={:.1}%): blue={:?}, green={:?}",
                id_overlap_ratio * 100.0,
                blue_res.ids,
                green_res.ids
            ));
        }

        let highlight_match = blue_res.highlights == green_res.highlights;
        if !highlight_match {
            diffs.push(format!(
                "highlight mismatch: blue={:?}, green={:?}",
                blue_res.highlights, green_res.highlights
            ));
        }

        let matched = diffs.is_empty();
        query_checks.push(QueryParityResult {
            name: q.name.clone(),
            index: q.index.clone(),
            blue_total: blue_res.total,
            green_total: green_res.total,
            blue_top_ids: blue_res.ids,
            green_top_ids: green_res.ids,
            id_order_match,
            id_overlap_ratio,
            highlight_match,
            blue_latency_ms: blue_ms,
            green_latency_ms: green_ms,
            matched,
            diffs,
        });
    }

    let all_matched = index_list.matched
        && count_checks.iter().all(|c| c.matched)
        && mapping_checks.iter().all(|m| m.matched)
        && doc_id_checks.iter().all(|d| d.matched)
        && source_hash_checks.iter().all(|s| s.matched)
        && ranking_checks.iter().all(|r| r.matched)
        && query_checks.iter().all(|q| q.matched)
        && not_migrated.is_empty();

    Ok(VerifyReport {
        blue_url: blue.base_url().to_owned(),
        green_url: green.base_url().to_owned(),
        all_matched,
        index_list: Some(index_list),
        count_checks,
        mapping_checks,
        doc_id_checks,
        source_hash_checks,
        ranking_checks,
        query_checks,
        not_migrated,
        latency: LatencySummary {
            blue_p95_ms: percentile_95(&mut blue_latencies),
            green_p95_ms: percentile_95(&mut green_latencies),
        },
    })
}

async fn collect_indices(
    client: &MigrateHttpClient,
    include_dashboards: bool,
    out: &mut BTreeSet<String>,
    closed: &mut BTreeSet<String>,
    unread: &mut Vec<String>,
) -> Result<(), MigrateHttpError> {
    let rows = cat_indices(client).await?.unwrap_or_else(|why| {
        unread.push(could_not_be_read(client, &why));
        Vec::new()
    });
    for (name, is_closed) in rows {
        if !name.starts_with('.') || include_dashboards && is_dashboard_index(&name) {
            if is_closed {
                closed.insert(name.clone());
            }
            out.insert(name);
        }
    }
    Ok(())
}

fn could_not_be_read(client: &MigrateHttpClient, why: &str) -> String {
    format!("could not be read on {}: {why}", client.base_url())
}

/// Documents by `_id` and routing, with a hash of their source.
type Documents = BTreeMap<(String, Option<String>), u64>;

struct Compared {
    ids: DocIdParity,
    compared: usize,
    mismatches: Vec<SourceHashMismatch>,
}

fn key_and_hash(hit: &Value) -> ((String, Option<String>), u64) {
    let id = hit["_id"].as_str().unwrap_or_default().to_owned();
    let routing = hit["_routing"].as_str().map(str::to_owned);
    ((id, routing), fnv1a_64(&canonical_json(&hit["_source"])))
}

/// What a report calls a document.
fn name((id, routing): &(String, Option<String>)) -> String {
    match routing {
        Some(routing) => format!("{id} (routing {routing})"),
        None => id.clone(),
    }
}

/// Calls `each` for every document of `index`.
async fn for_each_document(
    client: &MigrateHttpClient,
    index: &str,
    mut each: impl FnMut((String, Option<String>), u64),
) -> Result<(), MigrateHttpError> {
    let mut scroll = Scroll::new(client, index, VERIFY_PAGE_SIZE, None);
    let mut seen = 0u64;
    let read = async {
        while let Some(hits) = scroll.next().await? {
            for hit in &hits {
                let (key, hash) = key_and_hash(hit);
                each(key, hash);
                seen += 1;
            }
        }
        match scroll.total() {
            total if total == seen => Ok(()),
            total => Err(format!("the scroll gave {seen} of its {total} documents")),
        }
    }
    .await;
    scroll.close().await;
    read.map_err(|why| {
        MigrateHttpError::Protocol(format!(
            "documents of [{index}] on {}: {why}",
            client.base_url()
        ))
    })
}

/// Holds the documents of the source, by their hashes, and takes each one of the target off them.
async fn compare_documents(
    blue: &MigrateHttpClient,
    green: &MigrateHttpClient,
    index: &str,
    in_source: bool,
    in_target: bool,
) -> Result<Compared, MigrateHttpError> {
    let mut wanted = Documents::new();
    if in_source {
        for_each_document(blue, index, |key, hash| {
            wanted.insert(key, hash);
        })
        .await?;
    }
    let source_doc_count = wanted.len();
    let mut target_doc_count = 0;
    let mut compared = 0;
    let mut extra_in_target = Vec::new();
    let mut mismatches = Vec::new();
    let hex = |hash: u64| format!("{hash:016x}");
    if in_target {
        for_each_document(green, index, |key, target_hash| {
            target_doc_count += 1;
            let doc_id = key.0.clone();
            let named = name(&key);
            match wanted.remove(&key) {
                Some(source_hash) => {
                    compared += 1;
                    if source_hash != target_hash {
                        let (source, target) = (hex(source_hash), hex(target_hash));
                        mismatches.push(SourceHashMismatch {
                            doc_id,
                            detail: format!(
                                "source hash mismatch for document [{named}] in index [{index}]: \
                                 source={source} target={target}"
                            ),
                            source_hash: Some(source),
                            target_hash: Some(target),
                        });
                    }
                }
                None => {
                    mismatches.push(SourceHashMismatch {
                        doc_id,
                        source_hash: None,
                        target_hash: Some(hex(target_hash)),
                        detail: format!(
                            "unexpected document [{named}] in index [{index}] on target"
                        ),
                    });
                    extra_in_target.push(named);
                }
            }
        })
        .await?;
    }
    for (key, source_hash) in &wanted {
        mismatches.push(SourceHashMismatch {
            doc_id: key.0.clone(),
            source_hash: Some(hex(*source_hash)),
            target_hash: None,
            detail: format!(
                "missing document [{}] in index [{index}] on target",
                name(key)
            ),
        });
    }
    let missing_in_target: Vec<String> = wanted.keys().map(name).collect();
    extra_in_target.sort();
    Ok(Compared {
        ids: DocIdParity {
            index: index.to_owned(),
            source_doc_count,
            target_doc_count,
            matched: missing_in_target.is_empty() && extra_in_target.is_empty(),
            missing_in_target,
            extra_in_target,
        },
        compared,
        mismatches,
    })
}

fn extract_mapping_fields(resp: &Value, index: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let root = resp.get(index).or_else(|| {
        resp.as_object()
            .and_then(|obj| (obj.len() == 1).then(|| obj.values().next()).flatten())
    });
    let Some(root) = root else {
        return out;
    };
    let mappings = root.get("mappings").unwrap_or(root);
    if let Some(props) = mappings.get("properties").and_then(Value::as_object) {
        flatten_properties("", props, &mut out);
    }
    out
}

fn flatten_properties(
    prefix: &str,
    props: &serde_json::Map<String, Value>,
    out: &mut BTreeMap<String, String>,
) {
    for (name, def) in props {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        let ty = def
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("object")
            .to_owned();
        out.insert(path.clone(), ty);
        if let Some(sub) = def.get("properties").and_then(Value::as_object) {
            flatten_properties(&path, sub, out);
        }
        if let Some(fields) = def.get("fields").and_then(Value::as_object) {
            for (sub_name, sub_def) in fields {
                let sub_path = format!("{path}.{sub_name}");
                let sub_ty = sub_def
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("object")
                    .to_owned();
                out.insert(sub_path, sub_ty);
            }
        }
    }
}

fn choose_sort_field(fields: &BTreeMap<String, String>) -> Option<String> {
    const SORTABLE: &[&str] = &[
        "keyword", "long", "integer", "short", "byte", "double", "float", "date", "boolean",
    ];
    let mut candidates: Vec<&String> = fields
        .iter()
        .filter(|(name, ty)| !name.starts_with('_') && SORTABLE.contains(&ty.as_str()))
        .map(|(name, _)| name)
        .collect();
    candidates.sort_by(|a, b| {
        let a_nested = a.contains('.');
        let b_nested = b.contains('.');
        a_nested.cmp(&b_nested).then_with(|| a.cmp(b))
    });
    candidates.first().map(|name| (*name).clone())
}

fn extract_top_ids(resp: &Value) -> Vec<String> {
    resp.pointer("/hits/hits")
        .and_then(Value::as_array)
        .map(|hits| {
            hits.iter()
                .filter_map(|hit| hit.get("_id").and_then(Value::as_str).map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn extract_top_sort_keys(resp: &Value) -> Vec<Value> {
    resp.pointer("/hits/hits")
        .and_then(Value::as_array)
        .map(|hits| {
            hits.iter()
                .filter_map(|hit| hit.get("sort").cloned())
                .collect()
        })
        .unwrap_or_default()
}

fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned()));
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned()));
                out.push(':');
                write_canonical(&map[*key], out);
            }
            out.push('}');
        }
    }
}

fn fnv1a_64(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3u64);
    }
    hash
}

struct SearchSummary {
    total: u64,
    ids: Vec<String>,
    highlights: BTreeMap<String, Value>,
}

async fn execute_standard_search(
    client: &MigrateHttpClient,
    q: &VerifyQuery,
) -> Result<(SearchSummary, f64), MigrateHttpError> {
    let path = format!("/{}/_search", q.index);
    let start = Instant::now();
    let (status, resp) = client.post_json(&path, &q.body).await?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !status.is_success() {
        return Err(MigrateHttpError::Protocol(format!(
            "query [{}] on {} returned HTTP {status}",
            q.name,
            client.base_url()
        )));
    }
    Ok((extract_search_summary(&resp), elapsed_ms))
}

async fn execute_pit_search_after(
    client: &MigrateHttpClient,
    q: &VerifyQuery,
) -> Result<(SearchSummary, f64), MigrateHttpError> {
    let start = Instant::now();
    let (pit_st, pit_json) = client
        .post_json(&format!("/{}/_pit?keep_alive=1m", q.index), &json!({}))
        .await?;
    if !pit_st.is_success() {
        return Err(MigrateHttpError::Protocol(format!(
            "open PIT for query [{}] on {} returned HTTP {pit_st}",
            q.name,
            client.base_url()
        )));
    }
    let pit_id = pit_json
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            MigrateHttpError::Protocol(format!("missing pit id in response for query [{}]", q.name))
        })?
        .to_owned();

    let page_size = q.page_size.unwrap_or(100);
    let mut total = 0u64;
    let mut ids = Vec::new();
    let mut highlights = BTreeMap::new();
    let mut search_after: Option<Value> = None;

    for _page in 0..64 {
        let mut body = q.body.as_object().cloned().unwrap_or_default();
        body.insert("size".to_owned(), json!(page_size));
        body.insert(
            "pit".to_owned(),
            json!({ "id": pit_id, "keep_alive": "1m" }),
        );
        if let Some(sa) = &search_after {
            body.insert("search_after".to_owned(), sa.clone());
        }
        let (st, resp) = client.post_json("/_search", &Value::Object(body)).await?;
        if !st.is_success() {
            let _ = client
                .delete_json("/_pit", Some(&json!({ "id": pit_id })))
                .await;
            return Err(MigrateHttpError::Protocol(format!(
                "PIT search_after query [{}] on {} returned HTTP {st}",
                q.name,
                client.base_url()
            )));
        }
        let page_summary = extract_search_summary(&resp);
        if total == 0 {
            total = page_summary.total;
        }
        let page_hits = resp
            .pointer("/hits/hits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if page_hits.is_empty() {
            break;
        }
        ids.extend(page_summary.ids);
        highlights.extend(page_summary.highlights);
        if page_hits.len() < page_size {
            break;
        }
        search_after = page_hits.last().and_then(|h| h.get("sort")).cloned();
        if search_after.is_none() {
            break;
        }
    }

    let _ = client
        .delete_json("/_pit", Some(&json!({ "id": pit_id })))
        .await;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((
        SearchSummary {
            total,
            ids,
            highlights,
        },
        elapsed_ms,
    ))
}

fn extract_search_summary(resp: &Value) -> SearchSummary {
    let total = resp
        .pointer("/hits/total/value")
        .and_then(Value::as_u64)
        .or_else(|| resp.pointer("/hits/total").and_then(Value::as_u64))
        .unwrap_or(0);
    let mut ids = Vec::new();
    let mut highlights = BTreeMap::new();
    if let Some(hits) = resp.pointer("/hits/hits").and_then(Value::as_array) {
        for hit in hits {
            let id = hit
                .get("_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(hl) = hit.get("highlight")
                && !hl.is_null()
            {
                highlights.insert(id.clone(), hl.clone());
            }
            ids.push(id);
        }
    }
    SearchSummary {
        total,
        ids,
        highlights,
    }
}

fn compute_overlap_ratio(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let set_a: BTreeSet<&str> = a.iter().map(String::as_str).collect();
    let set_b: BTreeSet<&str> = b.iter().map(String::as_str).collect();
    let denom = set_a.len().max(set_b.len());
    if denom == 0 {
        return 1.0;
    }
    set_a.intersection(&set_b).count() as f64 / denom as f64
}

fn percentile_95(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() as f64) * 0.95).ceil() as usize;
    samples[idx.saturating_sub(1).min(samples.len() - 1)]
}

/// Renders a concise human-readable report for [`VerifyReport`].
#[must_use]
pub fn format_verify_report(report: &VerifyReport) -> String {
    let mut out = format!(
        "Quorix Migrate Verify Report\n\
         Blue:  {}\n\
         Green: {}\n\
         Latency p95: Blue {:.2} ms | Green {:.2} ms\n\n",
        report.blue_url, report.green_url, report.latency.blue_p95_ms, report.latency.green_p95_ms
    );

    if let Some(list) = &report.index_list {
        let status = if list.matched { "PASS" } else { "FAIL" };
        out.push_str(&format!(
            "Index list parity: [{status}] source={} target={}\n",
            list.source_indices.len(),
            list.target_indices.len()
        ));
        for idx in &list.missing_in_target {
            out.push_str(&format!("  missing index [{idx}] on target\n"));
        }
        for idx in &list.extra_in_target {
            out.push_str(&format!("  unexpected index [{idx}] on target\n"));
        }
    }

    for left in &report.not_migrated {
        out.push_str(&format!("not migrated: {left}\n"));
    }

    out.push_str("\nIndex _count parity:\n");
    for c in &report.count_checks {
        let status = if c.matched { "PASS" } else { "FAIL" };
        out.push_str(&format!(
            "  [{status}] {}: blue={:?} green={:?}{}\n",
            c.index,
            c.blue_count,
            c.green_count,
            c.diff
                .as_deref()
                .map(|d| format!(" ({d})"))
                .unwrap_or_default()
        ));
    }

    if !report.mapping_checks.is_empty() {
        out.push_str("\nMapping field-type parity:\n");
        for m in &report.mapping_checks {
            let status = if m.matched { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {}: source_fields={} target_fields={}\n",
                m.index, m.source_field_count, m.target_field_count
            ));
            for diff in &m.diffs {
                out.push_str(&format!("         diff: {}\n", diff.detail));
            }
        }
    }

    if !report.doc_id_checks.is_empty() {
        out.push_str("\nDocument ID set parity:\n");
        for d in &report.doc_id_checks {
            let status = if d.matched { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {}: source_docs={} target_docs={}\n",
                d.index, d.source_doc_count, d.target_doc_count
            ));
            for id in &d.missing_in_target {
                out.push_str(&format!(
                    "         diff: missing document [{id}] in index [{}] on target\n",
                    d.index
                ));
            }
            for id in &d.extra_in_target {
                out.push_str(&format!(
                    "         diff: extra document [{id}] in index [{}] on target\n",
                    d.index
                ));
            }
        }
    }

    if !report.source_hash_checks.is_empty() {
        out.push_str("\nSampled _source hash parity:\n");
        for s in &report.source_hash_checks {
            let status = if s.matched { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {}: sampled={} seed={} sample_size={}\n",
                s.index, s.sampled, s.seed, s.sample_size
            ));
            for mismatch in &s.mismatches {
                out.push_str(&format!("         diff: {}\n", mismatch.detail));
            }
        }
    }

    if !report.ranking_checks.is_empty() {
        out.push_str("\nSample search Top-10 ranking parity:\n");
        for r in &report.ranking_checks {
            let status = if r.matched { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {}: sort_field={} source={:?} target={:?}\n",
                r.index,
                r.sort_field.as_deref().unwrap_or("<_doc>"),
                r.source_top_ids,
                r.target_top_ids
            ));
            for diff in &r.diffs {
                out.push_str(&format!("         diff: {diff}\n"));
            }
        }
    }

    if !report.query_checks.is_empty() {
        out.push_str("\nQuery parity:\n");
        for q in &report.query_checks {
            let status = if q.matched { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {} ({}): total={} vs {}, overlap={:.0}%, hl={}, {:.2}ms vs {:.2}ms\n",
                q.name,
                q.index,
                q.blue_total,
                q.green_total,
                q.id_overlap_ratio * 100.0,
                if q.highlight_match { "ok" } else { "diff" },
                q.blue_latency_ms,
                q.green_latency_ms,
            ));
            for d in &q.diffs {
                out.push_str(&format!("         diff: {d}\n"));
            }
        }
    }

    if report.all_matched {
        out.push_str("\nResult: PASS (100% parity)\n");
    } else {
        out.push_str("\nResult: FAIL (parity mismatches detected)\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_overlap_and_p95() {
        let a = vec!["1".into(), "2".into(), "3".into(), "4".into()];
        let b = vec!["1".into(), "3".into(), "5".into(), "4".into()];
        assert!((compute_overlap_ratio(&a, &b) - 0.75).abs() < 1e-9);
        let mut lats = vec![10.0, 2.0, 5.0, 20.0, 1.0];
        assert!((percentile_95(&mut lats) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn canonical_json_does_not_depend_on_the_order_of_keys() {
        let a = json!({"b": 1, "a": [3, 2, 1]});
        let b = json!({"a": [3, 2, 1], "b": 1});
        assert_eq!(canonical_json(&a), canonical_json(&b));
    }

    #[test]
    fn extracts_nested_and_multifield_mappings() {
        let mapping = json!({
            "orders": {
                "mappings": {
                    "properties": {
                        "title": {
                            "type": "text",
                            "fields": { "keyword": { "type": "keyword" } }
                        },
                        "customer": {
                            "properties": {
                                "name": { "type": "keyword" }
                            }
                        },
                        "price": { "type": "double" }
                    }
                }
            }
        });
        let fields = extract_mapping_fields(&mapping, "orders");
        assert_eq!(fields.get("title").map(String::as_str), Some("text"));
        assert_eq!(
            fields.get("title.keyword").map(String::as_str),
            Some("keyword")
        );
        assert_eq!(
            fields.get("customer.name").map(String::as_str),
            Some("keyword")
        );
        assert_eq!(fields.get("price").map(String::as_str), Some("double"));
    }
}
