//! Transform job round: runs the transform jobs that are due against the real indices. A job pages
//! through the composite buckets of its source with an after key, one page of buckets in memory at
//! a time. A continuous transform reads, after its first pass, only the buckets that hold documents
//! with a sequence number above the one it processed last.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_plugins::rollups::json::{JsonValue, parse_json};
use quorix_plugins::rollups::layout;
use quorix_plugins::{TransformCheckpoint, TransformEngine, TransformGroup, TransformJob};
use serde_json::{Value, json};

use crate::bucket_jobs as jobs;
use crate::engine::SingleNodeEngine;
use crate::rollup_time::Rounding;

/// Wall-clock time one round may spend on transforms.
const ROUND_BUDGET: Duration = Duration::from_secs(20);
/// Pages one job runs in a round.
const MAX_PAGES_PER_JOB: usize = 200;
/// Source indices whose sequence numbers one pass follows.
const MAX_SOURCE_INDICES: usize = 100;
/// Clauses one search on modified buckets may hold.
const MAX_CLAUSES: usize = 1024;

/// Runs the transform jobs that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(router) = crate::ism_live_backend::ism_backend(engine)
        .and_then(|backend| backend.jobs().map(|jobs| Arc::clone(&jobs.rollups)))
    else {
        return;
    };
    let transforms = router.transform_engine();
    let all = transforms.list_job_snapshots();
    if all.is_empty() {
        return;
    }
    let started = Instant::now();
    for (job, start_gen, checkpoint) in all
        .into_iter()
        .filter(|(job, _, _)| job.enabled && job.started)
    {
        if started.elapsed() >= ROUND_BUDGET {
            break;
        }
        if !job.continuous && checkpoint.cycles_completed > 0 {
            continue;
        }
        let unfinished = checkpoint.after_key.is_some() || checkpoint.seq_limits.is_some();
        let due = checkpoint.last_run_ms == 0
            || unfinished
            || now_ms
                >= jobs::next_run_ms(
                    &job.schedule,
                    job.schedule_interval_ms,
                    checkpoint.last_run_ms,
                );
        if !due {
            continue;
        }
        let _ = run_job(
            engine,
            &transforms,
            &job,
            start_gen,
            checkpoint,
            now_ms,
            started,
        );
    }
}

fn to_serde(value: &JsonValue) -> Value {
    serde_json::from_str(&value.to_json_string()).unwrap_or(Value::Null)
}

fn to_plugin(value: &Value) -> Option<JsonValue> {
    parse_json(&value.to_string()).ok()
}

fn selection(job: &TransformJob) -> Value {
    let query = to_serde(&job.data_selection_query);
    match query.get("query") {
        Some(inner) => inner.clone(),
        None if query.is_object() => query,
        None => json!({"match_all": {}}),
    }
}

/// The part of a pass that a round has done so far.
struct Pass {
    checkpoint: TransformCheckpoint,
    pages: usize,
}

struct TransformRunStamp {
    generation: Option<u64>,
    metadata_id: Option<String>,
    seq_no: u64,
    primary_term: u64,
    enabled_at_ms: Option<u64>,
    last_updated_time_ms: u64,
    start_checkpoint: TransformCheckpoint,
}

fn transform_matches(transforms: &TransformEngine, id: &str, stamp: &TransformRunStamp) -> bool {
    let Some(cur) = transforms.get_job(id) else {
        return false;
    };
    cur.enabled
        && cur.started
        && transforms.job_generation(id) == stamp.generation
        && cur.metadata_id == stamp.metadata_id
        && cur.seq_no == stamp.seq_no
        && cur.primary_term == stamp.primary_term
        && cur.enabled_at_ms == stamp.enabled_at_ms
        && cur.last_updated_time_ms == stamp.last_updated_time_ms
        && transforms.checkpoint_of(id).unwrap_or_default() == stamp.start_checkpoint
}

fn run_job(
    engine: &Arc<SingleNodeEngine>,
    transforms: &Arc<TransformEngine>,
    job: &TransformJob,
    start_gen: Option<u64>,
    start_checkpoint: TransformCheckpoint,
    now_ms: u64,
    started: Instant,
) -> Result<(), String> {
    let prepared = engine
        .plugin_registry()
        .run_plugin_job_step("rollup", || {
            let cur = transforms.get_job(&job.id)?;
            if !cur.enabled
                || !cur.started
                || transforms.job_generation(&job.id) != start_gen
                || transforms.checkpoint_of(&job.id).unwrap_or_default() != start_checkpoint
            {
                return None;
            }
            if cur.metadata_id.is_none() {
                transforms.set_metadata_id(&job.id, &jobs::random_id());
            }
            transforms.get_job(&job.id)
        })
        .map_err(|err| err.to_string())?;
    let Some(job) = prepared else {
        return Ok(());
    };
    let stamp = TransformRunStamp {
        generation: start_gen,
        metadata_id: job.metadata_id.clone(),
        seq_no: job.seq_no,
        primary_term: job.primary_term,
        enabled_at_ms: job.enabled_at_ms,
        last_updated_time_ms: job.last_updated_time_ms,
        start_checkpoint: start_checkpoint.clone(),
    };
    let exec = (|| -> Result<(TransformCheckpoint, bool), String> {
        let resolved = engine
            .resolve_search_targets(Some(&job.source_index), true, true)
            .map_err(|err| err.to_string())?;
        if resolved.indices.is_empty() {
            return Err(format!("No indices found for [{}]", job.source_index));
        }
        jobs::ensure_target(engine, &job.creator, &job.target_index, &json!({}))?;
        let mut pass = Pass {
            checkpoint: start_checkpoint,
            pages: 0,
        };
        let mut finished = false;
        let result = if job.continuous {
            continuous(engine, &job, &resolved, &mut pass, started)
        } else {
            full_pass(engine, &job, &selection(&job), &mut pass, started).map(|done| {
                if done {
                    pass.checkpoint.cycles_completed =
                        pass.checkpoint.cycles_completed.saturating_add(1);
                    finished = true;
                }
            })
        };
        result?;
        pass.checkpoint.last_run_ms = now_ms;
        pass.checkpoint.failure_reason = None;
        Ok((pass.checkpoint, finished))
    })();
    match exec {
        Ok((checkpoint, finished)) => {
            let _ = engine.plugin_registry().run_plugin_job_step("rollup", || {
                if transform_matches(transforms, &job.id, &stamp) {
                    if finished {
                        transforms.mark_finished(&job.id);
                    }
                    transforms.store_checkpoint(&job.id, checkpoint);
                }
            });
            Ok(())
        }
        Err(reason) => {
            let _ = engine.plugin_registry().run_plugin_job_step("rollup", || {
                if transform_matches(transforms, &job.id, &stamp) {
                    transforms.record_failure(&job.id, now_ms, &reason);
                }
            });
            Err(reason)
        }
    }
}

fn out_of_budget(pass: &Pass, started: Instant) -> bool {
    pass.pages >= MAX_PAGES_PER_JOB || started.elapsed() >= ROUND_BUDGET
}

/// Reads all buckets of `query`, a page at a time. Returns whether the pass is complete.
fn full_pass(
    engine: &Arc<SingleNodeEngine>,
    job: &TransformJob,
    query: &Value,
    pass: &mut Pass,
    started: Instant,
) -> Result<bool, String> {
    let page = job.page_size.clamp(1, 10_000);
    loop {
        if out_of_budget(pass, started) {
            return Ok(false);
        }
        let after = pass.checkpoint.after_key.as_ref().map(to_serde);
        let body = layout::transform_search_body(job, after.as_ref(), page, query, true);
        let answer = jobs::search(engine, &job.source_index, &body, &job.creator)?;
        let composite = answer
            .get("aggregations")
            .and_then(|aggs| aggs.get(&job.id))
            .cloned()
            .unwrap_or(Value::Null);
        let buckets = composite
            .get("buckets")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut docs = Vec::with_capacity(buckets.len());
        for bucket in &buckets {
            docs.push(layout::transform_bucket_to_doc(job, bucket)?);
        }
        jobs::write_docs(engine, &job.creator, &job.target_index, &docs)?;
        note_page(pass, &buckets);
        let more =
            buckets.len() >= page && composite.get("after_key").is_some_and(|key| !key.is_null());
        if !more {
            pass.checkpoint.after_key = None;
            pass.checkpoint.completed = true;
            return Ok(true);
        }
        pass.checkpoint.after_key = composite.get("after_key").and_then(to_plugin);
        pass.checkpoint.completed = false;
    }
}

fn note_page(pass: &mut Pass, buckets: &[Value]) {
    let seen: u64 = buckets
        .iter()
        .filter_map(|bucket| bucket.get("doc_count").and_then(Value::as_u64))
        .sum();
    let checkpoint = &mut pass.checkpoint;
    checkpoint.pages_completed = checkpoint.pages_completed.saturating_add(1);
    checkpoint.buckets_processed = checkpoint
        .buckets_processed
        .saturating_add(buckets.len() as u64);
    checkpoint.source_docs_seen = checkpoint.source_docs_seen.saturating_add(seen);
    pass.pages += 1;
}

fn numbers(value: Option<&JsonValue>) -> BTreeMap<String, u64> {
    value
        .and_then(JsonValue::as_object)
        .map(|map| {
            map.iter()
                .filter_map(|(key, number)| number.as_u64().map(|n| (key.clone(), n)))
                .collect()
        })
        .unwrap_or_default()
}

fn to_object(map: &BTreeMap<String, u64>) -> JsonValue {
    let mut out = JsonValue::object();
    for (key, number) in map {
        out.insert(key.clone(), JsonValue::u64(*number));
    }
    out
}

/// The highest sequence number of `index` matching `alias_filters`, if it holds documents.
fn highest_seq_no(
    engine: &SingleNodeEngine,
    job: &TransformJob,
    index: &str,
    alias_filters: &[String],
) -> Result<Option<u64>, String> {
    let query =
        crate::engine::wrap_json_query_with_alias_filters(json!({"match_all": {}}), alias_filters)
            .map_err(|err| err.to_string())?;
    let body = json!({
        "size": 1,
        "_source": false,
        "seq_no_primary_term": true,
        "track_total_hits": false,
        "sort": [{"_seq_no": "desc"}],
        "query": query,
    });
    let answer = jobs::search(engine, index, &body, &job.creator)?;
    Ok(answer
        .pointer("/hits/hits/0/_seq_no")
        .and_then(Value::as_u64))
}

fn continuous(
    engine: &Arc<SingleNodeEngine>,
    job: &TransformJob,
    resolved: &quorix_index::ResolvedTarget,
    pass: &mut Pass,
    started: Instant,
) -> Result<(), String> {
    let sources = &resolved.indices;
    if sources.len() > MAX_SOURCE_INDICES {
        return Err(format!(
            "A continuous transform can follow at most {MAX_SOURCE_INDICES} source indices, [{}] has {}",
            job.source_index,
            sources.len()
        ));
    }
    let marks = pass.checkpoint.seq_marks.as_ref().map(|m| numbers(Some(m)));
    if pass.checkpoint.seq_limits.is_none() {
        let mut limits = BTreeMap::new();
        for index in sources {
            if let Some(upper) = highest_seq_no(engine, job, index, resolved.filters_for(index))? {
                let changed = marks
                    .as_ref()
                    .is_none_or(|known| known.get(index).is_none_or(|mark| upper > *mark));
                if changed {
                    limits.insert(index.clone(), upper);
                }
            }
        }
        if limits.is_empty() {
            return Ok(());
        }
        pass.checkpoint.seq_limits = Some(to_object(&limits));
        pass.checkpoint.after_key = None;
    }
    let limits = numbers(pass.checkpoint.seq_limits.as_ref());
    let done = if marks.is_none() {
        let done = full_pass(engine, job, &selection(job), pass, started)?;
        if done {
            pass.checkpoint.seq_marks = Some(to_object(&limits));
        }
        done
    } else {
        modified_buckets(engine, job, resolved, pass, started)?
    };
    if done {
        pass.checkpoint.seq_limits = None;
        pass.checkpoint.cycles_completed = pass.checkpoint.cycles_completed.saturating_add(1);
    }
    Ok(())
}

/// The condition that a document of a bucket meets.
fn bucket_condition(group: &TransformGroup, key: &Value) -> Value {
    let source = group.source_field();
    if key.is_null() {
        return json!({"bool": {"must_not": [{"exists": {"field": source}}]}});
    }
    match group {
        TransformGroup::Terms { .. } => json!({"term": {source: key}}),
        TransformGroup::Histogram { interval, .. } => {
            let start = key.as_f64().unwrap_or(0.0);
            json!({"range": {source: {"gte": start, "lt": start + interval}}})
        }
        TransformGroup::DateHistogram {
            fixed_interval_ms,
            calendar_interval,
            timezone,
            ..
        } => {
            let start = key.as_i64().unwrap_or(0);
            let end = Rounding::new(
                *fixed_interval_ms,
                calendar_interval.as_deref(),
                timezone.as_deref(),
            )
            .map_or_else(
                || start.saturating_add(i64::try_from(*fixed_interval_ms).unwrap_or(i64::MAX)),
                |rounding| rounding.next(start),
            );
            json!({"range": {source: {
                "gte": start, "lt": end, "format": "epoch_millis",
                "time_zone": timezone.as_deref().unwrap_or("UTC"),
            }}})
        }
    }
}

/// Records that `index` is processed up to `limit`.
fn finish_index(pass: &mut Pass, index: &str, limit: u64) {
    let mut marks = numbers(pass.checkpoint.seq_marks.as_ref());
    marks.insert(index.to_owned(), limit);
    pass.checkpoint.seq_marks = Some(to_object(&marks));
    let mut limits = numbers(pass.checkpoint.seq_limits.as_ref());
    limits.remove(index);
    pass.checkpoint.seq_limits = Some(to_object(&limits));
}

/// Reads, index by index, the buckets that hold documents above the processed sequence numbers
/// and computes them anew. Returns whether the pass is complete.
fn modified_buckets(
    engine: &Arc<SingleNodeEngine>,
    job: &TransformJob,
    resolved: &quorix_index::ResolvedTarget,
    pass: &mut Pass,
    started: Instant,
) -> Result<bool, String> {
    let page = job
        .page_size
        .min(MAX_CLAUSES / (job.groups.len() + 1))
        .max(1);
    let select = selection(job);
    loop {
        let limits = numbers(pass.checkpoint.seq_limits.as_ref());
        let Some((index, limit)) = limits.iter().next().map(|(name, at)| (name.clone(), *at))
        else {
            return Ok(true);
        };
        let range = match numbers(pass.checkpoint.seq_marks.as_ref()).get(&index) {
            Some(mark) => json!({"gt": mark, "lte": limit}),
            None => json!({"lte": limit}),
        };
        let discover = crate::engine::wrap_json_query_with_alias_filters(
            json!({"bool": {
                "must": [select.clone()],
                "filter": [{"range": {"_seq_no": range}}],
            }}),
            resolved.filters_for(&index),
        )
        .map_err(|err| err.to_string())?;
        loop {
            if out_of_budget(pass, started) {
                return Ok(false);
            }
            let after = pass.checkpoint.after_key.as_ref().map(to_serde);
            let body = layout::transform_search_body(job, after.as_ref(), page, &discover, false);
            let answer = jobs::search(engine, &index, &body, &job.creator)?;
            let composite = answer
                .get("aggregations")
                .and_then(|aggs| aggs.get(&job.id))
                .cloned()
                .unwrap_or(Value::Null);
            let found = composite
                .get("buckets")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if !found.is_empty() {
                recompute(engine, job, &select, &found, pass)?;
            }
            if found.len() >= page && composite.get("after_key").is_some_and(|key| !key.is_null()) {
                pass.checkpoint.after_key = composite.get("after_key").and_then(to_plugin);
                continue;
            }
            pass.checkpoint.after_key = None;
            break;
        }
        finish_index(pass, &index, limit);
    }
}

/// Computes the buckets `found` over all documents of the source and writes them.
fn recompute(
    engine: &Arc<SingleNodeEngine>,
    job: &TransformJob,
    select: &Value,
    found: &[Value],
    pass: &mut Pass,
) -> Result<(), String> {
    let keys: Vec<Value> = found
        .iter()
        .filter_map(|bucket| bucket.get("key").cloned())
        .collect();
    let clauses: Vec<Value> = keys
        .iter()
        .map(|key| {
            let conditions: Vec<Value> = job
                .groups
                .iter()
                .map(|group| {
                    bucket_condition(group, key.get(group.target_field()).unwrap_or(&Value::Null))
                })
                .collect();
            json!({"bool": {"filter": conditions}})
        })
        .collect();
    let query = json!({"bool": {
        "must": [select.clone()],
        "should": clauses,
        "minimum_should_match": 1,
    }});
    let body = layout::transform_search_body(
        job,
        None,
        keys.len().saturating_mul(4).saturating_add(16),
        &query,
        true,
    );
    let answer = jobs::search(engine, &job.source_index, &body, &job.creator)?;
    let buckets: Vec<Value> = answer
        .pointer(&format!(
            "/aggregations/{}/buckets",
            escape_pointer(&job.id)
        ))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|bucket| bucket.get("key").is_some_and(|key| keys.contains(key)))
        .collect();
    let mut docs = Vec::with_capacity(buckets.len());
    for bucket in &buckets {
        docs.push(layout::transform_bucket_to_doc(job, bucket)?);
    }
    jobs::write_docs(engine, &job.creator, &job.target_index, &docs)?;
    note_page(pass, &buckets);
    Ok(())
}

fn escape_pointer(name: &str) -> String {
    name.replace('~', "~0").replace('/', "~1")
}
