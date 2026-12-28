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
    use crate::alerting_jobs::{is_leader, run_bounded};
    let hooks = engine.job_hooks();
    let Some(ad) = hooks.ad() else {
        return;
    };
    let realtime = ad.realtime_job_snapshots();
    let historical = ad.historical_job_snapshots();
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
    for snapshot in realtime {
        let engine = Arc::clone(engine);
        let ad = Arc::clone(ad);
        let key = format!("ad:{}", snapshot.job.detector.detector_id);
        jobs.push((
            key,
            Box::new(move || run_realtime(&engine, &ad, &snapshot, now_ms)),
        ));
    }
    for snapshot in historical {
        let engine = Arc::clone(engine);
        let ad = Arc::clone(ad);
        let key = format!("adh:{}", snapshot.task.task_id);
        jobs.push((
            key,
            Box::new(move || run_historical(&engine, &ad, &snapshot)),
        ));
    }
    run_bounded(hooks, jobs);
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

#[cfg(all(test, any(feature = "all-plugins", feature = "plugin-ad")))]
pub(crate) fn run_realtime_for_test(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    snapshot: &quorix_plugins::RealtimeJobSnapshot,
    now_ms: u64,
) {
    run_realtime(engine, ad, snapshot, now_ms);
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn run_realtime(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    snapshot: &quorix_plugins::RealtimeJobSnapshot,
    now_ms: u64,
) {
    let detector = &snapshot.job.detector;
    let interval = detector.detection_interval_minutes.max(1) * 60_000;
    let delay = detector.window_delay_minutes * 60_000;
    let anchor = detector.enabled_time_ms.unwrap_or(now_ms);
    let reference = now_ms.saturating_sub(delay);
    if reference < anchor + interval {
        return;
    }
    let end = anchor + (reference - anchor) / interval * interval;
    if snapshot
        .job
        .last_window_end_ms
        .is_some_and(|last| last >= end)
    {
        return;
    }
    let observations = collect_window_observations(engine, detector, end - interval, end);
    // Check the stamp and apply model state, counters, results, and checkpoint together under
    // the plugin gate so a concurrent recreation is never touched.
    let applied = engine
        .plugin_registry()
        .run_plugin_job_step("anomaly-detection", || {
            let obs_ref = observations
                .as_ref()
                .map(Vec::as_slice)
                .map_err(String::as_str);
            ad.apply_realtime_window_if_matches(
                &detector.detector_id,
                &snapshot.stamp,
                end - interval,
                end,
                obs_ref,
            )
        });
    if let Ok(Some(records)) = applied {
        ad.store_results(&records);
    }
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn run_historical(
    engine: &Arc<SingleNodeEngine>,
    ad: &Arc<quorix_plugins::AdEngine>,
    snapshot: &quorix_plugins::HistoricalJobSnapshot,
) {
    let task = &snapshot.task;
    let detector = &snapshot.detector;
    let Some(range) = task.detection_date_range else {
        return;
    };
    let start_cursor = task.current_piece_ms;
    let interval = detector.detection_interval_minutes.max(1) * 60_000;
    let mut cursor = start_cursor.unwrap_or(range.start_time_ms);
    let mut windows = Vec::new();
    let mut query_error = None;
    for _ in 0..MAX_HISTORICAL_WINDOWS {
        if cursor >= range.end_time_ms {
            break;
        }
        let end = (cursor + interval).min(range.end_time_ms);
        match collect_window_observations(engine, detector, cursor, end) {
            Ok(obs) => {
                windows.push((cursor, end, obs));
                cursor = end;
            }
            Err(error) => {
                query_error = Some(error);
                break;
            }
        }
    }
    let applied = engine
        .plugin_registry()
        .run_plugin_job_step("anomaly-detection", || {
            ad.apply_historical_windows_if_matches(
                &detector.detector_id,
                &task.task_id,
                &snapshot.stamp,
                start_cursor,
                cursor,
                range.end_time_ms,
                &windows,
                query_error,
            )
        });
    if let Ok(Some(records)) = applied {
        ad.store_results(&records);
    }
}

/// Aggregates the features of one window without mutating detector state.
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
fn collect_window_observations(
    engine: &Arc<SingleNodeEngine>,
    detector: &quorix_plugins::AnomalyDetector,
    start_ms: u64,
    end_ms: u64,
) -> Result<Vec<quorix_plugins::EntityObservation>, String> {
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
    let sec = match detector.creator.as_ref() {
        Some(creator) => crate::alerting_jobs::job_security(engine, creator),
        None => crate::alerting_jobs::missing_creator_security(engine),
    };
    let response = crate::alerting_jobs::search_value(
        engine,
        &detector.indices.join(","),
        &body.to_string(),
        &sec,
    )?;
    let aggregations = response.get("aggregations").cloned().unwrap_or(Value::Null);
    let mut observations = Vec::new();
    let mut collect = |key: String, display: Option<String>, scope: &Value| {
        let values: Vec<Option<f64>> = names
            .iter()
            .map(|name| aggregate_value(scope.get(name)))
            .collect();
        if values.iter().all(Option::is_none) {
            return;
        }
        let values: Vec<f64> = values.into_iter().map(|v| v.unwrap_or(0.0)).collect();
        observations.push(quorix_plugins::EntityObservation {
            key,
            display,
            values,
        });
    };
    if categorized {
        let buckets = aggregations
            .pointer("/__entities/buckets")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        for bucket in buckets {
            let (key, display) = bucket
                .get("key")
                .and_then(Value::as_object)
                .map(|object| {
                    let typed_values: Vec<Value> = object.values().cloned().collect();
                    let key =
                        serde_json::to_string(&Value::Array(typed_values)).unwrap_or_default();
                    let display = object
                        .values()
                        .map(|value| match value {
                            Value::String(text) => text.clone(),
                            other => other.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(",");
                    (key, display)
                })
                .unwrap_or_else(|| ("[]".to_owned(), String::new()));
            collect(key, Some(display), bucket);
        }
    } else {
        collect("__single_entity__".to_owned(), None, &aggregations);
    }
    Ok(observations)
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
fn deterministic_result_id(record: &quorix_plugins::AnomalyResultRecord) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 = h2
                .rotate_left(7)
                .wrapping_add(u64::from(b))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        // Separator prevents boundary collisions across fields.
        h1 ^= 0xff;
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 = h2
            .rotate_left(13)
            .wrapping_add(0xff)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    };
    mix(record.detector_id.as_bytes());
    mix(record.task_id.as_deref().unwrap_or("rt").as_bytes());
    mix(record
        .entity_key
        .as_deref()
        .or(record.entity.as_deref())
        .unwrap_or("")
        .as_bytes());
    mix(&record.data_start_time_ms.to_be_bytes());
    mix(&record.data_end_time_ms.to_be_bytes());
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&h1.to_be_bytes());
    bytes[8..].copy_from_slice(&h2.to_be_bytes());
    let mut out = String::with_capacity(22);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        let symbols = chunk.len() + 1;
        for i in 0..symbols {
            out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
        }
    }
    out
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
        let id = deterministic_result_id(record);
        let _ = engine.index_doc(
            &record.result_index,
            Some(&id),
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
        Some(crate::job_access::search_raw(
            &engine, expression, body, &sec,
        ))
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
                entity_key: None,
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
