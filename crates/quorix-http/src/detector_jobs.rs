//! Runs anomaly detectors over the real indices of the node and keeps their results in the
//! result index.
//!
//! [`run_due`] is called by the background task of the node. A real-time detector looks at one
//! window of its interval per round, a historical task walks through its date range in bounded
//! steps. A failure is recorded on the task and the next window is tried as usual.

#![cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
#![deny(unsafe_code)]

use std::sync::{Arc, Weak};

use crate::alerting_jobs::JobHooks;
use crate::engine::SingleNodeEngine;

/// Result index used when a detector names none.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const DEFAULT_RESULT_INDEX: &str = ".opendistro-anomaly-results";
/// Most entities of a window that are scored.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const MAX_ENTITIES: usize = 1000;
/// Most windows of a historical task that one round processes.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const MAX_HISTORICAL_WINDOWS: u64 = 100;
/// How long results stay in the default result index (the retention setting of OpenSearch).
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const RESULT_RETENTION_MS: u64 = 30 * 24 * 60 * 60 * 1000;
/// Time between two cleanups of the result index.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const PURGE_EVERY_MS: u64 = 10 * 60 * 1000;
/// Results removed by one cleanup.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
const PURGE_BATCH: usize = 1000;

#[cfg(not(any(feature = "all-plugins", feature = "plugin-ad")))]
pub(crate) fn run_due(_engine: &Arc<SingleNodeEngine>, _now_ms: u64) {}

/// Runs the detectors that are due at `now_ms`.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    use crate::alerting_jobs::{flush_dirty, is_leader, run_bounded};
    flush_dirty(engine);
    let hooks = engine.job_hooks();
    let Some(ad) = hooks.ad() else {
        return;
    };
    let realtime = ad.realtime_jobs();
    let historical = ad.historical_jobs();
    if (realtime.is_empty() && historical.is_empty()) || !is_leader(engine) {
        return;
    }
    let mut jobs: Vec<(String, Box<dyn FnOnce() + Send>)> = Vec::new();
    let last_purge = hooks
        .last_purge_ms
        .load(std::sync::atomic::Ordering::Acquire);
    if now_ms.saturating_sub(last_purge) >= PURGE_EVERY_MS {
        hooks
            .last_purge_ms
            .store(now_ms, std::sync::atomic::Ordering::Release);
        let engine = Arc::clone(engine);
        jobs.push((
            "ad:purge".to_owned(),
            Box::new(move || purge_old_results(&engine, now_ms)),
        ));
    }
    for job in realtime {
        let engine = Arc::clone(engine);
        let ad = Arc::clone(ad);
        let key = format!("ad:{}", job.detector.detector_id);
        jobs.push((
            key,
            Box::new(move || run_realtime(&engine, &ad, &job, now_ms)),
        ));
    }
    for (task, detector) in historical {
        let engine = Arc::clone(engine);
        let ad = Arc::clone(ad);
        let key = format!("adh:{}", task.task_id);
        jobs.push((
            key,
            Box::new(move || run_historical(&engine, &ad, &task, &detector)),
        ));
    }
    run_bounded(hooks, jobs);
    flush_dirty(engine);
}

/// Deletes results older than the retention period from the default result index.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn purge_old_results(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let body = serde_json::json!({
        "size": PURGE_BATCH,
        "_source": false,
        "query": {"range": {"execution_end_time": {"lt": now_ms.saturating_sub(RESULT_RETENTION_MS)}}},
    });
    let sec = quorix_common::SecurityContext::unrestricted();
    if !crate::job_access::is_local(
        engine,
        DEFAULT_RESULT_INDEX,
        crate::job_access::Access::Write,
    ) {
        let by_query = serde_json::json!({"query": body["query"]});
        let _ = crate::job_access::delete_by_query(
            engine,
            DEFAULT_RESULT_INDEX,
            &by_query.to_string(),
            PURGE_BATCH,
            &sec,
        );
        return;
    }
    let Ok(response) =
        crate::alerting_jobs::search_value(engine, DEFAULT_RESULT_INDEX, &body.to_string(), &sec)
    else {
        return;
    };
    let hits = response
        .pointer("/hits/hits")
        .and_then(serde_json::Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    for hit in hits {
        let (Some(index), Some(id)) = (
            hit.get("_index").and_then(serde_json::Value::as_str),
            hit.get("_id").and_then(serde_json::Value::as_str),
        ) else {
            continue;
        };
        let _ = engine.delete_doc(index, id, &crate::engine::WriteOptions::default());
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn run_realtime(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    job: &quorix_plugins::RealtimeJob,
    now_ms: u64,
) {
    let detector = &job.detector;
    let interval = detector.detection_interval_minutes.max(1) * 60_000;
    let delay = detector.window_delay_minutes * 60_000;
    let anchor = detector.enabled_time_ms.unwrap_or(now_ms);
    let reference = now_ms.saturating_sub(delay);
    if reference < anchor + interval {
        return;
    }
    let end = anchor + (reference - anchor) / interval * interval;
    if job.last_window_end_ms.is_some_and(|last| last >= end) {
        return;
    }
    let outcome = process_window(engine, ad, detector, end - interval, end);
    // A failed window is not repeated; the next interval is a fresh attempt.
    ad.record_window_end(&detector.detector_id, end);
    ad.note_task_error(&detector.detector_id, outcome.err());
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn run_historical(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    task: &quorix_plugins::AdTask,
    detector: &quorix_plugins::AnomalyDetector,
) {
    use quorix_plugins::TaskState;
    let Some(range) = task.detection_date_range else {
        return;
    };
    let interval = detector.detection_interval_minutes.max(1) * 60_000;
    let mut cursor = task.current_piece_ms.unwrap_or(range.start_time_ms);
    for _ in 0..MAX_HISTORICAL_WINDOWS {
        if cursor >= range.end_time_ms
            || ad
                .get_task(&task.task_id)
                .is_none_or(|current| current.state != TaskState::Running)
        {
            break;
        }
        let end = (cursor + interval).min(range.end_time_ms);
        if let Err(error) = process_window(engine, ad, detector, cursor, end) {
            ad.finish_task(&task.task_id, TaskState::Failed, Some(error));
            return;
        }
        cursor = end;
    }
    if cursor >= range.end_time_ms {
        ad.finish_task(&task.task_id, TaskState::Finished, None);
    } else {
        ad.set_task_progress(&task.task_id, cursor);
    }
}

/// Aggregates the features of one window and feeds them to the detector.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn process_window(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    detector: &quorix_plugins::AnomalyDetector,
    start_ms: u64,
    end_ms: u64,
) -> Result<(), String> {
    use serde_json::{Map, Value, json};
    let features: Vec<_> = detector
        .features
        .iter()
        .filter(|feature| feature.feature_enabled)
        .collect();
    if features.is_empty() {
        return Err("the detector has no enabled feature".to_owned());
    }
    let mut aggs = Map::new();
    let mut names = Vec::with_capacity(features.len());
    for feature in &features {
        let defined = feature
            .aggregation_query
            .as_ref()
            .and_then(|query| serde_json::from_str::<Value>(&query.to_json_string()).ok())
            .and_then(|value| match value {
                Value::Object(map) if !map.is_empty() => Some(map),
                _ => None,
            });
        let map = defined.unwrap_or_else(|| {
            let mut fallback = Map::new();
            fallback.insert(
                feature.feature_id.clone(),
                json!({"avg": {"field": feature.field}}),
            );
            fallback
        });
        if let Some(name) = map.keys().next() {
            names.push(name.clone());
        }
        aggs.extend(map);
    }
    let filter = detector
        .filter_query
        .as_ref()
        .and_then(|query| serde_json::from_str::<Value>(&query.to_json_string()).ok())
        .unwrap_or_else(|| json!({"match_all": {}}));
    let mut body = json!({
        "size": 0,
        "query": {"bool": {"filter": [
            filter,
            {"range": {detector.time_field.clone(): {"gte": start_ms, "lt": end_ms}}},
        ]}},
    });
    let categorized = !detector.category_field.is_empty();
    body["aggs"] = if categorized {
        let sources: Vec<Value> = detector
            .category_field
            .iter()
            .enumerate()
            .map(|(position, field)| json!({format!("c{position}"): {"terms": {"field": field}}}))
            .collect();
        json!({"__entities": {
            "composite": {"size": MAX_ENTITIES, "sources": sources},
            "aggs": Value::Object(aggs),
        }})
    } else {
        Value::Object(aggs)
    };
    let sec = detector
        .creator
        .as_ref()
        .map_or_else(quorix_common::SecurityContext::unrestricted, |creator| {
            crate::alerting_jobs::job_security(engine, creator)
        });
    let response = crate::alerting_jobs::search_value(
        engine,
        &detector.indices.join(","),
        &body.to_string(),
        &sec,
    )?;
    let aggregations = response.get("aggregations").cloned().unwrap_or(Value::Null);
    let mut first_error = None;
    let mut score = |entity: Option<String>, scope: &Value| {
        let values: Vec<Option<f64>> = names
            .iter()
            .map(|name| aggregate_value(scope.get(name)))
            .collect();
        if values.iter().all(Option::is_none) {
            return;
        }
        let values: Vec<f64> = values.into_iter().map(|v| v.unwrap_or(0.0)).collect();
        if let Err(error) = ad.ingest_window(
            &detector.detector_id,
            entity.as_deref(),
            start_ms,
            end_ms,
            &values,
        ) {
            first_error.get_or_insert(error);
        }
    };
    if categorized {
        let buckets = aggregations
            .pointer("/__entities/buckets")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        for bucket in buckets {
            let key = bucket
                .get("key")
                .and_then(Value::as_object)
                .map(|object| {
                    object
                        .values()
                        .map(|value| match value {
                            Value::String(text) => text.clone(),
                            other => other.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            score(Some(key), bucket);
        }
    } else {
        score(None, &aggregations);
    }
    first_error.map_or(Ok(()), Err)
}

/// The number that an aggregation result stands for.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn aggregate_value(result: Option<&serde_json::Value>) -> Option<f64> {
    let result = result?;
    if let Some(value) = result.get("value") {
        return value.as_f64();
    }
    if let Some(values) = result.get("values").and_then(serde_json::Value::as_object) {
        return values.values().find_map(serde_json::Value::as_f64);
    }
    result.get("doc_count").and_then(serde_json::Value::as_f64)
}

/// Keeps the results of detectors in their result index.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
pub(crate) struct IndexResultStore {
    hooks: Weak<JobHooks>,
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
impl IndexResultStore {
    pub(crate) fn new(hooks: Weak<JobHooks>) -> Self {
        Self { hooks }
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
impl quorix_plugins::AdResultStore for IndexResultStore {
    fn store(&self, record: &quorix_plugins::AnomalyResultRecord) {
        let Some(engine) = self.hooks.upgrade().and_then(|hooks| hooks.engine()) else {
            return;
        };
        let Some(ad) = self.hooks.upgrade().and_then(|hooks| hooks.ad().cloned()) else {
            return;
        };
        let source = ad.result_document(record);
        let _ = engine.index_doc(
            &record.result_index,
            None,
            source.to_json_string().as_bytes(),
            &crate::engine::WriteOptions::default(),
        );
    }

    fn search_raw(
        &self,
        expression: &str,
        body: &str,
        sec: &quorix_common::SecurityContext,
    ) -> Option<Result<String, (u16, String)>> {
        let engine = self.hooks.upgrade().and_then(|hooks| hooks.engine())?;
        let sec = crate::alerting_jobs::job_security(&engine, sec);
        let mut out = Vec::with_capacity(4096);
        let outcome = crate::core_handler::run_search(
            &engine,
            Some(expression),
            body.as_bytes(),
            &std::collections::BTreeMap::new(),
            &sec,
            &mut out,
            None,
        );
        Some(match outcome {
            Ok(_) => String::from_utf8(out).map_err(|_| (500, "invalid response".to_owned())),
            Err(err) => {
                let response = crate::server::error_response(&err);
                Err((
                    response.status().as_u16(),
                    String::from_utf8_lossy(response.body().as_bytes()).into_owned(),
                ))
            }
        })
    }

    fn search(
        &self,
        detector_id: Option<&str>,
        result_index: Option<&str>,
        size: usize,
    ) -> Option<Vec<quorix_plugins::AnomalyResultRecord>> {
        use serde_json::{Value, json};
        let engine = self.hooks.upgrade().and_then(|hooks| hooks.engine())?;
        let expression = result_index.unwrap_or(DEFAULT_RESULT_INDEX);
        let query = detector_id.map_or_else(
            || json!({"match_all": {}}),
            |id| json!({"match_phrase": {"detector_id": id}}),
        );
        let body = json!({
            "size": size.min(10_000),
            "sort": [{"data_end_time": {"order": "desc", "unmapped_type": "long"}}],
            "query": query,
        });
        let sec = quorix_common::SecurityContext::unrestricted();
        let response =
            crate::alerting_jobs::search_value(&engine, expression, &body.to_string(), &sec)
                .ok()?;
        let hits = response.pointer("/hits/hits")?.as_array()?;
        let number =
            |source: &Value, key: &str| source.get(key).and_then(Value::as_u64).unwrap_or(0);
        let floats = |source: &Value, key: &str| -> Vec<f64> {
            source
                .get(key)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.get("data").unwrap_or(item).as_f64())
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut records = Vec::with_capacity(hits.len());
        for hit in hits {
            let source = hit.get("_source")?;
            records.push(quorix_plugins::AnomalyResultRecord {
                detector_id: source.get("detector_id")?.as_str()?.to_owned(),
                task_id: source
                    .get("task_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                entity: source.get("entity").and_then(Value::as_array).map(|parts| {
                    parts
                        .iter()
                        .filter_map(|part| part.get("value").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join(",")
                }),
                result_index: hit
                    .get("_index")
                    .and_then(Value::as_str)
                    .unwrap_or(expression)
                    .to_owned(),
                data_start_time_ms: number(source, "data_start_time"),
                data_end_time_ms: number(source, "data_end_time"),
                anomaly_score: source
                    .get("anomaly_score")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                anomaly_grade: source
                    .get("anomaly_grade")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                confidence: source
                    .get("confidence")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                feature_values: floats(source, "feature_data"),
                expected_values: floats(source, "expected_values"),
                attribution: floats(source, "attribution"),
            });
        }
        Some(records)
    }
}
