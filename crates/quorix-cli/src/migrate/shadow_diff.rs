//! Concurrent shadow-traffic diff between OpenSearch and Quorix (`quorix migrate shadow-diff`).
//!
//! Replays a deterministic 1%–100% sample of production search requests to both clusters
//! concurrently and reports latency distributions (`p50`/`p95`/`p99`/`max`), hit-count parity,
//! Top-10 rank overlap with Kendall tau rank correlation, per-cluster error counts, and an
//! overall pass/fail exit status.
//!
//! ## Zero-downtime cutover runbook
//!
//! 1. **Dual-write** — mirror live writes into Quorix while OpenSearch remains the source of truth.
//! 2. **Snapshot backfill** — `quorix migrate snapshot-import --repo <fs|s3://...>
//!    --snapshot <name> --target <quorix-url>` restores historical `_source` into `.qseg` shards.
//! 3. **Shadow-diff** — `quorix migrate shadow-diff --source <os-url> --target <quorix-url>
//!    --queries <ndjson-path> --sample-rate 0.1` gates on hit parity, Top-10 match, and Kendall
//!    tau ≈ 1.0 with zero errors.
//! 4. **Cutover** — `quorix migrate verify --source <os-url> --target <quorix-url> --json`, then
//!    switch production traffic to Quorix and retire dual-write.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};

/// Minimum accepted `--sample-rate` (1%).
pub const MIN_SHADOW_SAMPLE_RATE: f64 = 0.01;
/// Maximum accepted `--sample-rate` (100%).
pub const MAX_SHADOW_SAMPLE_RATE: f64 = 1.0;
/// Default replay concurrency.
pub const DEFAULT_SHADOW_CONCURRENCY: usize = 8;
/// Maximum number of detailed mismatches embedded in the report.
const MAX_REPORTED_MISMATCHES: usize = 100;

/// Parsed CLI flags for `quorix migrate shadow-diff`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowDiffArgs {
    /// Source OpenSearch URL (`--source <url>`).
    pub source: String,
    /// Target Quorix URL (`--target <url>`).
    pub target: String,
    /// Optional NDJSON query log path (`--queries <ndjson-path>`).
    pub queries_path: Option<PathBuf>,
    /// Sampling rate in `0.01..=1.0` (`--sample-rate`).
    pub sample_rate: f64,
    /// Concurrent replay workers (`--concurrency <N>`).
    pub concurrency: usize,
    /// Optional maximum number of sampled queries to replay (`--limit <N>`).
    pub limit: Option<usize>,
    /// Deterministic sampling seed (`--seed <u64>`).
    pub seed: u64,
    /// Optional Basic Auth for source (`--user` / `--source-user`).
    pub source_user: Option<String>,
    /// Optional Basic Auth for target (`--target-user`).
    pub target_user: Option<String>,
    /// Optional PEM CA cert path (`--ca-cert`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS certificate verification (`--insecure`).
    pub insecure: bool,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
}

impl Default for ShadowDiffArgs {
    fn default() -> Self {
        Self {
            source: String::new(),
            target: String::new(),
            queries_path: None,
            sample_rate: MAX_SHADOW_SAMPLE_RATE,
            concurrency: DEFAULT_SHADOW_CONCURRENCY,
            limit: None,
            seed: 42,
            source_user: None,
            target_user: None,
            ca_cert: None,
            insecure: false,
            json: false,
        }
    }
}

/// One shadow-replayed search request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowQuery {
    /// Human-readable query name.
    #[serde(default)]
    pub name: String,
    /// Target index name (used when `path` is absent).
    #[serde(default)]
    pub index: String,
    /// Request path, defaulting to `/{index}/_search` (or `/_search`).
    #[serde(default)]
    pub path: Option<String>,
    /// Query DSL body.
    #[serde(default)]
    pub body: Value,
}

/// Latency percentile distribution in milliseconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShadowLatency {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

impl ShadowLatency {
    fn from_samples(mut samples: Vec<f64>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&samples, 0.50);
        let p95 = percentile(&samples, 0.95);
        let p99 = percentile(&samples, 0.99);
        let max = *samples.last().unwrap_or(&0.0);
        Self {
            p50,
            p95,
            p99,
            max,
            p50_ms: p50,
            p95_ms: p95,
            p99_ms: p99,
            max_ms: max,
        }
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64) * q).ceil() as usize;
    sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
}

/// Latency distributions for both clusters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShadowLatencyPair {
    pub source: ShadowLatency,
    pub target: ShadowLatency,
}

/// Hit-count parity summary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitCountSummary {
    pub total_compared: u64,
    pub exact_hit_count_matches: u64,
    pub hit_count_mismatches: u64,
    pub max_hit_delta: u64,
}

/// Ranking overlap summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RankingSummary {
    pub exact_top10_matches: u64,
    pub exact_top10_match_rate: f64,
    pub top10_exact_match_rate: f64,
    pub kendall_tau: f64,
    pub kendall_tau_min: f64,
    pub kendall_tau_max: f64,
}

/// Per-cluster error counts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorCounts {
    pub source: u64,
    pub target: u64,
    pub total: u64,
}

/// One detailed shadow-diff mismatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowMismatch {
    pub name: String,
    pub index: String,
    pub detail: String,
    pub source_total: Option<u64>,
    pub target_total: Option<u64>,
    pub source_top10: Vec<String>,
    pub target_top10: Vec<String>,
    pub kendall_tau: f64,
}

/// Full report produced by [`run_shadow_diff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowDiffReport {
    pub source: String,
    pub target: String,
    pub total_queries: usize,
    pub sampled_queries: usize,
    pub executed_queries: usize,
    pub sample_rate: f64,
    pub seed: u64,
    pub concurrency: usize,
    pub latency: ShadowLatencyPair,
    pub source_latency: ShadowLatency,
    pub target_latency: ShadowLatency,
    pub hit_counts: HitCountSummary,
    pub exact_hit_count_matches: u64,
    pub max_hit_delta: u64,
    pub ranking: RankingSummary,
    pub exact_top10_match_rate: f64,
    pub top10_exact_match_rate: f64,
    pub kendall_tau: f64,
    pub source_errors: u64,
    pub target_errors: u64,
    pub error_counts: ErrorCounts,
    pub mismatch_count: u64,
    pub mismatches: Vec<ShadowMismatch>,
    pub passed: bool,
    pub all_matched: bool,
}

impl ShadowDiffReport {
    /// Returns exit code `0` when the shadow run passes, `2` on mismatches or errors.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.passed { 0 } else { 2 }
    }
}

/// Loads production search queries from an NDJSON (or JSON array) file.
pub fn load_shadow_queries_ndjson(path: &Path) -> Result<Vec<ShadowQuery>, MigrateHttpError> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| MigrateHttpError::Io(format!("read --queries {}: {e}", path.display())))?;
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut queries = Vec::new();
    if trimmed.starts_with('[') {
        let values: Vec<Value> = serde_json::from_str(trimmed).map_err(|e| {
            MigrateHttpError::Json(format!("parse --queries {}: {e}", path.display()))
        })?;
        for (idx, value) in values.into_iter().enumerate() {
            queries.push(parse_shadow_query(value, idx)?);
        }
        return Ok(queries);
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(Value::Array(items)) = value.get("queries") {
            for (idx, item) in items.iter().cloned().enumerate() {
                queries.push(parse_shadow_query(item, idx)?);
            }
            return Ok(queries);
        }
        queries.push(parse_shadow_query(value, 0)?);
        return Ok(queries);
    }
    for (line_no, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|e| {
            MigrateHttpError::Json(format!(
                "parse --queries {} line {}: {e}",
                path.display(),
                line_no + 1
            ))
        })?;
        queries.push(parse_shadow_query(value, line_no)?);
    }
    Ok(queries)
}

fn parse_shadow_query(value: Value, idx: usize) -> Result<ShadowQuery, MigrateHttpError> {
    let Value::Object(obj) = value else {
        return Err(MigrateHttpError::Json(format!(
            "query entry [{idx}] must be a JSON object"
        )));
    };
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("query-{idx}"));
    let index = obj
        .get("index")
        .or_else(|| obj.get("_index"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let path = obj.get("path").and_then(Value::as_str).map(str::to_owned);
    let body = if let Some(body) = obj.get("body") {
        body.clone()
    } else {
        let mut body_map = obj.clone();
        for key in ["name", "index", "_index", "path", "method", "description"] {
            body_map.remove(key);
        }
        if body_map.is_empty() {
            json!({ "query": { "match_all": {} }, "size": 10 })
        } else {
            if body_map.contains_key("query") && !body_map.contains_key("size") {
                body_map.insert("size".to_owned(), json!(10));
            }
            Value::Object(body_map)
        }
    };
    let path = path.unwrap_or_else(|| {
        if index.is_empty() || index == "_all" {
            "/_search".to_owned()
        } else {
            format!("/{index}/_search")
        }
    });
    Ok(ShadowQuery {
        name,
        index,
        path: Some(path),
        body,
    })
}

/// Runs concurrent shadow replay/diff between `--source` and `--target`.
pub async fn run_shadow_diff(args: &ShadowDiffArgs) -> Result<ShadowDiffReport, MigrateHttpError> {
    validate_shadow_args(args)?;
    let source = MigrateHttpClient::new(
        HttpClientConfig::new(&args.source)
            .with_basic_auth(args.source_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let target = MigrateHttpClient::new(
        HttpClientConfig::new(&args.target)
            .with_basic_auth(args.target_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let queries = match args.queries_path.as_deref() {
        Some(path) => load_shadow_queries_ndjson(path)?,
        None => discover_default_queries(&source).await?,
    };
    run_shadow_diff_with_clients(&source, &target, &queries, args).await
}

fn validate_shadow_args(args: &ShadowDiffArgs) -> Result<(), MigrateHttpError> {
    if !(MIN_SHADOW_SAMPLE_RATE..=MAX_SHADOW_SAMPLE_RATE).contains(&args.sample_rate)
        || args.sample_rate.is_nan()
    {
        return Err(MigrateHttpError::Protocol(format!(
            "--sample-rate must be within {MIN_SHADOW_SAMPLE_RATE}..={MAX_SHADOW_SAMPLE_RATE}, got {}",
            args.sample_rate
        )));
    }
    if args.concurrency == 0 {
        return Err(MigrateHttpError::Protocol(
            "--concurrency must be >= 1".to_owned(),
        ));
    }
    Ok(())
}

async fn discover_default_queries(
    source: &MigrateHttpClient,
) -> Result<Vec<ShadowQuery>, MigrateHttpError> {
    let (status, json) = source.get_json("/_cat/indices?format=json").await?;
    let mut queries = Vec::new();
    if status.is_success()
        && let Some(rows) = json.as_array()
    {
        let mut indices: Vec<String> = rows
            .iter()
            .filter_map(|row| row.get("index").and_then(Value::as_str))
            .filter(|name| !name.starts_with('.'))
            .map(str::to_owned)
            .collect();
        indices.sort();
        indices.dedup();
        for index in indices {
            queries.push(ShadowQuery {
                name: format!("match_all-{index}"),
                index: index.clone(),
                path: Some(format!("/{index}/_search")),
                body: json!({ "size": 10, "query": { "match_all": {} } }),
            });
        }
    }
    if queries.is_empty() {
        queries.push(ShadowQuery {
            name: "match_all-_all".to_owned(),
            index: "_all".to_owned(),
            path: Some("/_search".to_owned()),
            body: json!({ "size": 10, "query": { "match_all": {} } }),
        });
    }
    Ok(queries)
}

/// Runs shadow replay using pre-built HTTP/HTTPS clients and an in-memory query list.
pub async fn run_shadow_diff_with_clients(
    source: &MigrateHttpClient,
    target: &MigrateHttpClient,
    queries: &[ShadowQuery],
    args: &ShadowDiffArgs,
) -> Result<ShadowDiffReport, MigrateHttpError> {
    validate_shadow_args(args)?;
    let total_queries = queries.len();
    let selected = select_queries(queries, args);
    let sampled_queries = selected.len();

    let queries = Arc::new(selected);
    let source = Arc::new(source.clone());
    let target = Arc::new(target.clone());
    let concurrency = args.concurrency.max(1).min(queries.len().max(1));
    let mut handles = Vec::with_capacity(concurrency);
    for worker in 0..concurrency {
        let queries = Arc::clone(&queries);
        let source = Arc::clone(&source);
        let target = Arc::clone(&target);
        handles.push(tokio::spawn(async move {
            let mut outcomes = Vec::new();
            let mut idx = worker;
            while idx < queries.len() {
                let query = &queries[idx];
                let (source_res, target_res) = tokio::join!(
                    timed_shadow_search(&source, query),
                    timed_shadow_search(&target, query)
                );
                outcomes.push((idx, build_outcome(query, source_res, target_res)));
                idx += concurrency;
            }
            outcomes
        }));
    }

    let mut collected = Vec::with_capacity(sampled_queries);
    for handle in handles {
        match handle.await {
            Ok(outcomes) => collected.extend(outcomes),
            Err(join_err) => {
                return Err(MigrateHttpError::Io(format!(
                    "shadow-diff worker failed: {join_err}"
                )));
            }
        }
    }
    collected.sort_by_key(|(idx, _)| *idx);

    let mut source_latencies = Vec::with_capacity(collected.len());
    let mut target_latencies = Vec::with_capacity(collected.len());
    let mut exact_hit_count_matches = 0u64;
    let mut hit_count_mismatches = 0u64;
    let mut max_hit_delta = 0u64;
    let mut exact_top10_matches = 0u64;
    let mut kendall_sum = 0.0f64;
    let mut kendall_min = if collected.is_empty() {
        1.0
    } else {
        f64::INFINITY
    };
    let mut kendall_max = if collected.is_empty() {
        1.0
    } else {
        f64::NEG_INFINITY
    };
    let mut source_errors = 0u64;
    let mut target_errors = 0u64;
    let mut mismatch_count = 0u64;
    let mut mismatches = Vec::new();
    let mut all_passed = true;

    for (_, outcome) in collected {
        source_latencies.push(outcome.source_latency_ms);
        target_latencies.push(outcome.target_latency_ms);
        let mut details = Vec::new();
        if let Some(err) = &outcome.source_error {
            source_errors = source_errors.saturating_add(1);
            details.push(format!("source error: {err}"));
        }
        if let Some(err) = &outcome.target_error {
            target_errors = target_errors.saturating_add(1);
            details.push(format!("target error: {err}"));
        }
        let source_total = outcome.source.as_ref().map(|r| r.total);
        let target_total = outcome.target.as_ref().map(|r| r.total);
        match (source_total, target_total) {
            (Some(s), Some(t)) => {
                if s == t {
                    exact_hit_count_matches = exact_hit_count_matches.saturating_add(1);
                } else {
                    hit_count_mismatches = hit_count_mismatches.saturating_add(1);
                    details.push(format!("hit-count delta: source={s} target={t}"));
                    max_hit_delta = max_hit_delta.max(s.abs_diff(t));
                }
            }
            _ => {
                hit_count_mismatches = hit_count_mismatches.saturating_add(1);
            }
        }
        let source_ids = outcome
            .source
            .as_ref()
            .map(|r| r.top10.clone())
            .unwrap_or_default();
        let target_ids = outcome
            .target
            .as_ref()
            .map(|r| r.top10.clone())
            .unwrap_or_default();
        let tau = if outcome.source.is_some() && outcome.target.is_some() {
            kendall_tau(&source_ids, &target_ids)
        } else {
            0.0
        };
        kendall_sum += tau;
        kendall_min = kendall_min.min(tau);
        kendall_max = kendall_max.max(tau);
        if source_ids == target_ids {
            exact_top10_matches = exact_top10_matches.saturating_add(1);
        } else {
            details.push(format!(
                "top-10 mismatch: source={source_ids:?} target={target_ids:?} kendall_tau={tau:.4}"
            ));
        }
        if !details.is_empty() {
            mismatch_count = mismatch_count.saturating_add(1);
            all_passed = false;
            if mismatches.len() < MAX_REPORTED_MISMATCHES {
                mismatches.push(ShadowMismatch {
                    name: outcome.name,
                    index: outcome.index,
                    detail: details.join("; "),
                    source_total,
                    target_total,
                    source_top10: source_ids,
                    target_top10: target_ids,
                    kendall_tau: tau,
                });
            }
        }
    }

    let executed = source_latencies.len();
    let executed_u64 = u64::try_from(executed).unwrap_or(u64::MAX);
    let kendall_tau_value = if executed == 0 {
        1.0
    } else {
        kendall_sum / executed as f64
    };
    let exact_top10_rate = if executed == 0 {
        1.0
    } else {
        exact_top10_matches as f64 / executed as f64
    };
    let source_latency = ShadowLatency::from_samples(source_latencies);
    let target_latency = ShadowLatency::from_samples(target_latencies);
    let passed =
        all_passed && source_errors == 0 && target_errors == 0 && hit_count_mismatches == 0;

    Ok(ShadowDiffReport {
        source: source.base_url().to_owned(),
        target: target.base_url().to_owned(),
        total_queries,
        sampled_queries,
        executed_queries: executed,
        sample_rate: args.sample_rate,
        seed: args.seed,
        concurrency: args.concurrency,
        latency: ShadowLatencyPair {
            source: source_latency.clone(),
            target: target_latency.clone(),
        },
        source_latency,
        target_latency,
        hit_counts: HitCountSummary {
            total_compared: executed_u64,
            exact_hit_count_matches,
            hit_count_mismatches,
            max_hit_delta,
        },
        exact_hit_count_matches,
        max_hit_delta,
        ranking: RankingSummary {
            exact_top10_matches,
            exact_top10_match_rate: exact_top10_rate,
            top10_exact_match_rate: exact_top10_rate,
            kendall_tau: kendall_tau_value,
            kendall_tau_min: if executed == 0 { 1.0 } else { kendall_min },
            kendall_tau_max: if executed == 0 { 1.0 } else { kendall_max },
        },
        exact_top10_match_rate: exact_top10_rate,
        top10_exact_match_rate: exact_top10_rate,
        kendall_tau: kendall_tau_value,
        source_errors,
        target_errors,
        error_counts: ErrorCounts {
            source: source_errors,
            target: target_errors,
            total: source_errors.saturating_add(target_errors),
        },
        mismatch_count,
        mismatches,
        passed,
        all_matched: passed,
    })
}

fn select_queries(queries: &[ShadowQuery], args: &ShadowDiffArgs) -> Vec<ShadowQuery> {
    let mut out = Vec::new();
    let limit = args.limit;
    for (idx, query) in queries.iter().enumerate() {
        if let Some(max) = limit
            && out.len() >= max
        {
            break;
        }
        if should_sample(args.seed, idx, args.sample_rate) {
            out.push(query.clone());
        }
    }
    out
}

fn should_sample(seed: u64, idx: usize, rate: f64) -> bool {
    if rate >= MAX_SHADOW_SAMPLE_RATE {
        return true;
    }
    let mut state = seed
        .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^= state >> 31;
    let unit = (state >> 11) as f64 / ((1u64 << 53) as f64);
    unit < rate
}

struct SearchResponse {
    total: u64,
    top10: Vec<String>,
}

struct TimedResult {
    result: Result<SearchResponse, String>,
    latency_ms: f64,
}

async fn timed_shadow_search(client: &MigrateHttpClient, query: &ShadowQuery) -> TimedResult {
    let start = Instant::now();
    let path = query.path.as_deref().unwrap_or("/_search");
    let response = client.post_json(path, &query.body).await;
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let result = match response {
        Ok((status, resp)) if status.is_success() => Ok(extract_search_response(&resp)),
        Ok((status, resp)) => Err(format!(
            "HTTP {status}: {}",
            resp.pointer("/error/reason")
                .and_then(Value::as_str)
                .or_else(|| resp.get("message").and_then(Value::as_str))
                .map_or_else(|| resp.to_string(), str::to_owned)
        )),
        Err(err) => Err(err.to_string()),
    };
    TimedResult { result, latency_ms }
}

struct ShadowOutcome {
    name: String,
    index: String,
    source: Option<SearchResponse>,
    target: Option<SearchResponse>,
    source_latency_ms: f64,
    target_latency_ms: f64,
    source_error: Option<String>,
    target_error: Option<String>,
}

fn build_outcome(query: &ShadowQuery, source: TimedResult, target: TimedResult) -> ShadowOutcome {
    let (source_res, source_error) = match source.result {
        Ok(res) => (Some(res), None),
        Err(err) => (None, Some(err)),
    };
    let (target_res, target_error) = match target.result {
        Ok(res) => (Some(res), None),
        Err(err) => (None, Some(err)),
    };
    ShadowOutcome {
        name: query.name.clone(),
        index: query.index.clone(),
        source: source_res,
        target: target_res,
        source_latency_ms: source.latency_ms,
        target_latency_ms: target.latency_ms,
        source_error,
        target_error,
    }
}

fn extract_search_response(resp: &Value) -> SearchResponse {
    let total = resp
        .pointer("/hits/total/value")
        .and_then(Value::as_u64)
        .or_else(|| resp.pointer("/hits/total").and_then(Value::as_u64))
        .unwrap_or(0);
    let mut top10 = Vec::new();
    if let Some(hits) = resp.pointer("/hits/hits").and_then(Value::as_array) {
        for hit in hits.iter().take(10) {
            let id = hit
                .get("_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            top10.push(id);
        }
    }
    SearchResponse { total, top10 }
}

/// Computes the Kendall tau rank correlation coefficient (`[-1.0, 1.0]`) for Top-10 ID lists.
///
/// Pairs where an ID appears in only one list are treated as discordant, so missing or shifted
/// hits reduce the score below `1.0`. Identical ordered lists yield `1.0`; identical empty lists
/// also yield `1.0`.
#[must_use]
pub fn kendall_tau(source_ids: &[String], target_ids: &[String]) -> f64 {
    let a: Vec<&str> = source_ids.iter().take(10).map(String::as_str).collect();
    let b: Vec<&str> = target_ids.iter().take(10).map(String::as_str).collect();
    if a == b {
        return 1.0;
    }
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut union: Vec<&str> = Vec::new();
    let mut seen = BTreeSet::new();
    for id in a.iter().chain(b.iter()) {
        if seen.insert(*id) {
            union.push(*id);
        }
    }
    let n = union.len();
    if n < 2 {
        return 0.0;
    }
    let mut concordant = 0i64;
    let mut discordant = 0i64;
    for i in 0..n {
        for j in (i + 1)..n {
            let ai = a.iter().position(|id| *id == union[i]);
            let aj = a.iter().position(|id| *id == union[j]);
            let bi = b.iter().position(|id| *id == union[i]);
            let bj = b.iter().position(|id| *id == union[j]);
            match (ai, aj, bi, bj) {
                (Some(ai), Some(aj), Some(bi), Some(bj)) => {
                    if (ai < aj && bi < bj) || (ai > aj && bi > bj) {
                        concordant += 1;
                    } else {
                        discordant += 1;
                    }
                }
                _ => discordant += 1,
            }
        }
    }
    let denom = concordant + discordant;
    if denom == 0 {
        0.0
    } else {
        ((concordant - discordant) as f64 / denom as f64).clamp(-1.0, 1.0)
    }
}

/// Renders a concise human-readable report for [`ShadowDiffReport`].
#[must_use]
pub fn format_shadow_diff_report(report: &ShadowDiffReport) -> String {
    let mut out = format!(
        "Quorix Migrate shadow-diff\n\
         Source: {}\n\
         Target: {}\n\
         Queries: {} total | {} sampled | {} executed | sample_rate={:.3} seed={} concurrency={}\n\n\
         Latency (ms):\n\
           source: p50={:.2} p95={:.2} p99={:.2} max={:.2}\n\
           target: p50={:.2} p95={:.2} p99={:.2} max={:.2}\n\n\
         Hit counts: exact_matches={} mismatches={} max_delta={}\n\
         Top-10 ranking: exact_match_rate={:.4} kendall_tau={:.4} (min={:.4} max={:.4})\n\
         Errors: source={} target={}\n",
        report.source,
        report.target,
        report.total_queries,
        report.sampled_queries,
        report.executed_queries,
        report.sample_rate,
        report.seed,
        report.concurrency,
        report.source_latency.p50,
        report.source_latency.p95,
        report.source_latency.p99,
        report.source_latency.max,
        report.target_latency.p50,
        report.target_latency.p95,
        report.target_latency.p99,
        report.target_latency.max,
        report.hit_counts.exact_hit_count_matches,
        report.hit_counts.hit_count_mismatches,
        report.max_hit_delta,
        report.exact_top10_match_rate,
        report.kendall_tau,
        report.ranking.kendall_tau_min,
        report.ranking.kendall_tau_max,
        report.source_errors,
        report.target_errors,
    );
    if !report.mismatches.is_empty() {
        out.push_str("\nMismatches:\n");
        for mismatch in &report.mismatches {
            out.push_str(&format!(
                "  [{}] {}: {}\n",
                mismatch.index, mismatch.name, mismatch.detail
            ));
        }
    }
    if report.passed {
        out.push_str("\nResult: PASS\n");
    } else {
        out.push_str("\nResult: FAIL\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn kendall_tau_identical_reversed_and_missing() {
        let base = ids(&["a", "b", "c", "d", "e"]);
        assert!((kendall_tau(&base, &base) - 1.0).abs() < 1e-12);
        let reversed = ids(&["e", "d", "c", "b", "a"]);
        assert!((kendall_tau(&base, &reversed) + 1.0).abs() < 1e-12);
        let missing = ids(&["b", "c", "d", "e"]);
        let tau = kendall_tau(&base, &missing);
        assert!(tau < 1.0 && tau > -1.0);
        assert!(kendall_tau(&[], &[]) == 1.0);
    }

    #[test]
    fn parses_ndjson_and_flexible_query_shapes() {
        let tmp = std::env::temp_dir().join(format!(
            "quorix-shadow-queries-{}.ndjson",
            std::process::id()
        ));
        let content = r#"{"name":"q1","index":"orders","body":{"query":{"match_all":{}},"size":5}}
{"name":"q2","index":"logs","query":{"term":{"level":"info"}}}
{"path":"/orders/_search","body":{"size":3,"query":{"match_all":{}}}}
"#;
        std::fs::write(&tmp, content).expect("write queries");
        let queries = load_shadow_queries_ndjson(&tmp).expect("load queries");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(queries.len(), 3);
        assert_eq!(queries[0].path.as_deref(), Some("/orders/_search"));
        assert_eq!(queries[1].path.as_deref(), Some("/logs/_search"));
        assert_eq!(queries[1].body["size"], 10);
        assert_eq!(queries[2].path.as_deref(), Some("/orders/_search"));
    }

    #[test]
    fn latency_percentiles_are_reported() {
        let dist = ShadowLatency::from_samples(vec![1.0, 2.0, 3.0, 4.0, 100.0]);
        assert_eq!(dist.max, 100.0);
        assert_eq!(dist.max_ms, 100.0);
        assert!(dist.p50 <= dist.p95);
        assert!(dist.p95 <= dist.p99);
        assert!(dist.p99 <= dist.max);
    }
}
