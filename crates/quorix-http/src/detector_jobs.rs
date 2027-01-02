//! Runs anomaly detectors with one prepare -> score -> write -> commit pipeline, best-effort
//! model checkpoints, paged `composite` replay on miss/unreadable checkpoint, `create_only`
//! results, and OpenSearch 3.10 TTL (`plugins.anomaly_detection.checkpoint_ttl` = `7d`) cleanup.

#![cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
#![deny(unsafe_code)]

#[cfg(not(any(feature = "all-plugins", feature = "plugin-ad")))]
pub(crate) fn run_due(_engine: &std::sync::Arc<crate::engine::SingleNodeEngine>, _now_ms: u64) {}

#[cfg(not(any(feature = "all-plugins", feature = "plugin-ad")))]
pub fn flush_checkpoints_for_shutdown(
    _engine: &std::sync::Arc<crate::engine::SingleNodeEngine>,
    _deadline: std::time::Instant,
) {
}

#[cfg(not(any(feature = "all-plugins", feature = "plugin-ad")))]
pub fn cleanup_old_checkpoints(
    _engine: &std::sync::Arc<crate::engine::SingleNodeEngine>,
    _now_ms: u64,
) {
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
pub(crate) use enabled::{IndexCheckpointStore, IndexResultStore, run_due};
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
pub use enabled::{cleanup_old_checkpoints, flush_checkpoints_for_shutdown};
#[cfg(all(test, any(feature = "all-plugins", feature = "plugin-ad")))]
pub(crate) use enabled::{
    collect_window_observations, deterministic_result_id, replay_missing_entities, run_historical,
    run_realtime, search_partial_error,
};

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
mod enabled {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    use std::time::{Duration, Instant};

    use crate::alerting_jobs::JobHooks;
    use crate::engine::SingleNodeEngine;
    use quorix_plugins::CommitGate;
    use serde_json::{Map, Value, json};

    const DEFAULT_RESULT_INDEX: &str = ".opendistro-anomaly-results";
    const CHECKPOINT_INDEX: &str = ".opendistro-anomaly-checkpoints";
    const MAX_ENTITIES: usize = 1000;
    const MAX_HISTORICAL_WINDOWS: u64 = 100;
    const RESULT_RETENTION_MS: u64 = 30 * 24 * 60 * 60 * 1000;
    const CHECKPOINT_TTL_MS: u64 = 7 * 24 * 60 * 60 * 1000;
    const PURGE_EVERY_MS: u64 = 10 * 60 * 1000;
    const PURGE_BATCH: usize = 1000;
    const MAX_WRITE_RETRIES: u32 = 3;
    const WRITE_RETRY_PAUSE: Duration = Duration::from_millis(50);
    const REPLAY_PAGE_SIZE: usize = 2000;
    const MAX_REPLAY_PAGES: usize = 64;
    const MAX_BAD_LOGS: usize = 256;
    const MAX_AD_SERVED_KEYS: usize = 4096;

    type JobEntry = (String, Box<dyn FnOnce() + Send>);

    fn log_once(key: &str, msg: &str) {
        static SEEN: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
        let mut seen = SEEN
            .get_or_init(|| Mutex::new(BTreeSet::new()))
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if seen.len() >= MAX_BAD_LOGS {
            seen.clear();
        }
        if seen.insert(key.to_owned()) {
            eprintln!("quorix: warning: {msg}");
        }
    }

    fn order_ad_jobs(hooks: &JobHooks, jobs: &mut [JobEntry]) {
        let mut served = hooks
            .ad_last_served_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if served.len() > MAX_AD_SERVED_KEYS {
            let active: BTreeSet<&str> = jobs.iter().map(|(k, _)| k.as_str()).collect();
            served.retain(|k, _| active.contains(k.as_str()));
        }
        jobs.sort_by_key(|(k, _)| served.get(k).copied().unwrap_or(0));
    }

    fn mark_ad_served(hooks: &JobHooks, key: &str, now_ms: u64) {
        hooks
            .ad_last_served_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.to_owned(), now_ms);
    }

    /// Runs due detectors, result retention purge, and checkpoint TTL cleanup.
    pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
        use crate::alerting_jobs::{is_leader, run_bounded};
        let Some(hooks) = crate::alerting_jobs::job_hooks(engine) else {
            return;
        };
        let hooks = &hooks;
        let Some(ad) = hooks.ad() else {
            return;
        };
        let (realtime, historical) = (ad.realtime_job_snapshots(), ad.historical_job_snapshots());
        if !is_leader(engine) {
            return;
        }
        let mut jobs: Vec<JobEntry> = Vec::new();
        let wrap = |hooks: &Arc<JobHooks>, key: String, f: Box<dyn FnOnce() + Send>| {
            let h = Arc::clone(hooks);
            let k = key.clone();
            (
                key,
                Box::new(move || {
                    mark_ad_served(&h, &k, now_ms);
                    f();
                }) as Box<dyn FnOnce() + Send>,
            )
        };
        if now_ms.saturating_sub(hooks.last_purge_ms.load(Ordering::Acquire)) >= PURGE_EVERY_MS {
            hooks.last_purge_ms.store(now_ms, Ordering::Release);
            let e = Arc::clone(engine);
            jobs.push(wrap(
                hooks,
                "ad:purge".to_owned(),
                Box::new(move || purge_old_results(&e, now_ms)),
            ));
        }
        if now_ms.saturating_sub(hooks.last_sweep_ms.load(Ordering::Acquire)) >= PURGE_EVERY_MS {
            hooks.last_sweep_ms.store(now_ms, Ordering::Release);
            let e = Arc::clone(engine);
            jobs.push(wrap(
                hooks,
                "ad:ttl".to_owned(),
                Box::new(move || cleanup_old_checkpoints(&e, now_ms)),
            ));
        }
        for snapshot in realtime {
            let (e, a) = (Arc::clone(engine), Arc::clone(ad));
            let key = format!("ad:{}", snapshot.job.detector.detector_id);
            jobs.push(wrap(
                hooks,
                key,
                Box::new(move || {
                    let _ = run_realtime(&e, &a, &snapshot, now_ms);
                }),
            ));
        }
        for snapshot in historical {
            let (e, a) = (Arc::clone(engine), Arc::clone(ad));
            let key = format!("adh:{}", snapshot.task.task_id);
            jobs.push(wrap(
                hooks,
                key,
                Box::new(move || run_historical(&e, &a, &snapshot)),
            ));
        }
        order_ad_jobs(hooks, &mut jobs);
        run_bounded(hooks, jobs);
    }

    /// Best-effort bounded checkpoint flush before shutdown index flush.
    pub fn flush_checkpoints_for_shutdown(engine: &Arc<SingleNodeEngine>, deadline: Instant) {
        if let Some(ad) = crate::alerting_jobs::job_hooks(engine).and_then(|h| h.ad().cloned()) {
            ad.flush_checkpoints(None, MAX_REPLAY_PAGES, deadline);
        }
    }

    fn delete_older_than(engine: &Arc<SingleNodeEngine>, index: &str, field: &str, cutoff: u64) {
        let body = json!({"query": {"range": {field: {"lt": cutoff}}}}).to_string();
        if let Err(err) = crate::job_access::delete_by_query(
            engine,
            index,
            &body,
            PURGE_BATCH,
            &quorix_common::SecurityContext::unrestricted(),
        ) {
            log_once(
                &format!("cleanup:{index}:{field}"),
                &format!("ad cleanup on [{index}] failed ({err})"),
            );
        }
    }

    fn purge_old_results(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
        delete_older_than(
            engine,
            DEFAULT_RESULT_INDEX,
            "execution_end_time",
            now_ms.saturating_sub(RESULT_RETENTION_MS),
        );
    }

    /// Deletes checkpoints older than `max(checkpoint_ttl (7d), 3 * slowest detector interval)`.
    pub fn cleanup_old_checkpoints(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
        let slowest_ms = crate::alerting_jobs::job_hooks(engine)
            .and_then(|h| h.ad().map(|ad| ad.max_detection_interval_ms()))
            .unwrap_or(0);
        let ttl_ms = CHECKPOINT_TTL_MS.max(slowest_ms.saturating_mul(3));
        delete_older_than(
            engine,
            CHECKPOINT_INDEX,
            "updated_time_ms",
            now_ms.saturating_sub(ttl_ms),
        );
    }

    fn persist_missing_identities(
        engine: &Arc<SingleNodeEngine>,
        ad: &quorix_plugins::AdEngine,
    ) -> Result<(), String> {
        let missing = ad.missing_persisted_identities();
        if missing.is_empty() {
            return Ok(());
        }
        match engine
            .plugin_registry()
            .persist_plugin_state_with_timeout("anomaly-detection", Duration::from_secs(5))
        {
            Ok(()) => {
                ad.mark_identities_persisted(&missing);
                Ok(())
            }
            Err(err) => Err(format!("identity persist failed: {err}")),
        }
    }

    /// Returns a reason if a search response is partial (`_shards.failed`, `timed_out`, or
    /// `terminated_early`). Callers accept partial aggregations and keep the warning for `_profile`.
    pub(crate) fn search_partial_error(resp: &Value) -> Option<String> {
        if resp
            .pointer("/_shards/failed")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
        {
            Some("search response has failed shards".to_owned())
        } else if resp
            .get("timed_out")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            Some("search response timed out".to_owned())
        } else if resp
            .get("terminated_early")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            Some("search response terminated early".to_owned())
        } else {
            None
        }
    }

    fn write_records_with_retry(
        engine: &Arc<SingleNodeEngine>,
        ad: &Arc<quorix_plugins::AdEngine>,
        records: &[quorix_plugins::AnomalyResultRecord],
    ) -> Option<String> {
        if records.is_empty() {
            return None;
        }
        let store = ad.result_store().unwrap_or_else(|| {
            let hooks = crate::alerting_jobs::job_hooks(engine).expect("job hooks");
            Arc::new(IndexResultStore::new(Arc::downgrade(&hooks)))
        });
        let mut last_err = String::new();
        for attempt in 0..MAX_WRITE_RETRIES {
            match store.store_batch(records) {
                Ok(()) => return None,
                Err(err) => {
                    last_err = err;
                    if attempt + 1 < MAX_WRITE_RETRIES {
                        std::thread::sleep(WRITE_RETRY_PAUSE);
                    }
                }
            }
        }
        Some(last_err)
    }

    pub(crate) fn run_realtime(
        engine: &Arc<SingleNodeEngine>,
        ad: &Arc<quorix_plugins::AdEngine>,
        snapshot: &quorix_plugins::RealtimeJobSnapshot,
        now_ms: u64,
    ) -> bool {
        let detector = &snapshot.job.detector;
        let interval = detector.detection_interval_minutes.max(1) * 60_000;
        let delay = detector.window_delay_minutes * 60_000;
        let anchor = detector.enabled_time_ms.unwrap_or(now_ms);
        let reference = now_ms.saturating_sub(delay);
        if reference < anchor + interval {
            return true;
        }
        let end = anchor + (reference - anchor) / interval * interval;
        if let Some(last) = snapshot.job.last_window_end_ms {
            if last >= end {
                return true;
            }
            if (end - last) / interval > quorix_plugins::MAX_REALTIME_LAG_WINDOWS {
                ad.reset_realtime_stream_on_lag(&detector.detector_id, &snapshot.stamp);
                return true;
            }
        }
        if let Err(err) = persist_missing_identities(engine, ad) {
            ad.record_checkpoint_error(&detector.detector_id, err.clone());
            ad.note_task_error(&detector.detector_id, false, Some(err));
            return false;
        }
        let (observations, mut partial_err) =
            match collect_window_observations(engine, detector, end - interval, end) {
                Ok(res) => res,
                Err(err) => {
                    ad.note_task_error(&detector.detector_id, false, Some(err));
                    return false;
                }
            };
        let obs_keys: Vec<String> = observations.iter().map(|o| o.key.clone()).collect();
        let Some((meta, mut prepared, missing_keys, mut skipped)) = ad.prepare_batch_models(
            &detector.detector_id,
            None,
            false,
            &snapshot.stamp,
            &obs_keys,
        ) else {
            return false;
        };
        if !missing_keys.is_empty() {
            let loaded = match (
                ad.checkpoint_store(),
                ad.is_identity_persisted(&meta.detector_id),
            ) {
                (Some(store), true) => {
                    let ids: Vec<String> = missing_keys
                        .iter()
                        .map(|k| {
                            quorix_plugins::deterministic_checkpoint_id(
                                &meta.detector_id,
                                &meta.instance_id,
                                &meta.stream_id,
                                k,
                            )
                        })
                        .collect();
                    match store.mget(&ids) {
                        Ok(docs) if docs.len() == ids.len() => {
                            missing_keys.iter().cloned().zip(docs).collect()
                        }
                        Ok(_) => {
                            log_once(
                                &format!("mget_len:{}", meta.detector_id),
                                &format!(
                                    "ad checkpoint _mget length mismatch for [{}]; replaying",
                                    meta.detector_id
                                ),
                            );
                            missing_keys.iter().cloned().map(|k| (k, None)).collect()
                        }
                        Err(err) => {
                            log_once(
                                &format!("mget_err:{}", meta.detector_id),
                                &format!(
                                    "ad checkpoint _mget failed for [{}] ({err}); replaying",
                                    meta.detector_id
                                ),
                            );
                            missing_keys.iter().cloned().map(|k| (k, None)).collect()
                        }
                    }
                }
                _ => missing_keys.iter().cloned().map(|k| (k, None)).collect(),
            };
            let (mut missing_prep, bad, refused) =
                ad.prepare_entities_from_checkpoints(&meta, loaded, |s| {
                    quorix_security::base64_decode(s).map_err(str::to_owned)
                });
            for (k, reason) in bad {
                log_once(
                    &format!("bad_cp:{}:{k}", meta.detector_id),
                    &format!(
                        "ad checkpoint [{}:{k}] treated as missing ({reason})",
                        meta.detector_id
                    ),
                );
            }
            skipped = skipped.saturating_add(refused.len() as u64);
            match replay_missing_entities(
                engine,
                detector,
                anchor,
                interval,
                end,
                &mut missing_prep,
                REPLAY_PAGE_SIZE,
                MAX_REPLAY_PAGES,
            ) {
                Ok((replay_refused, p_err)) => {
                    skipped = skipped.saturating_add(replay_refused as u64);
                    if partial_err.is_none() {
                        partial_err = p_err;
                    }
                }
                Err(err) => {
                    ad.note_task_error(&detector.detector_id, false, Some(err));
                    return false;
                }
            }
            prepared.extend(missing_prep);
        }
        let batch = ad.score_owned_batch(
            meta,
            prepared,
            None,
            end,
            0,
            &[(end - interval, end, observations)],
            skipped,
            partial_err,
        );
        let write_err = write_records_with_retry(engine, ad, &batch.records);
        let write_ok = write_err.is_none();
        let detector_id = batch.meta.detector_id.clone();
        let committed = engine
            .plugin_registry()
            .commit_gate("anomaly-detection")
            .commit(Box::new(move || ad.commit_owned_batch(batch, write_err)));
        let Ok(true) = committed else {
            return false;
        };
        if write_ok
            && let Some(ad) = crate::alerting_jobs::job_hooks(engine).and_then(|h| h.ad().cloned())
            && let Some(store) = ad.checkpoint_store()
        {
            let items = ad.collect_due_checkpoints(
                Some(&detector_id),
                quorix_plugins::CHECKPOINT_WRITE_BATCH,
                quorix_plugins::DEFAULT_CHECKPOINT_INTERVAL_MS,
                now_ms,
                false,
            );
            if !items.is_empty() {
                let outcomes = store.save_batch(&items);
                ad.apply_checkpoint_outcomes(&items, &outcomes, now_ms);
            }
        }
        write_ok
    }

    pub(crate) fn run_historical(
        engine: &Arc<SingleNodeEngine>,
        ad: &Arc<quorix_plugins::AdEngine>,
        snapshot: &quorix_plugins::HistoricalJobSnapshot,
    ) {
        let (task, detector) = (&snapshot.task, &snapshot.detector);
        let Some(range) = task.detection_date_range else {
            return;
        };
        let start_cursor = task.current_piece_ms;
        let interval = detector.detection_interval_minutes.max(1) * 60_000;
        let mut cursor = start_cursor.unwrap_or(range.start_time_ms);
        let (mut windows, mut first_partial) = (Vec::new(), None);
        for _ in 0..MAX_HISTORICAL_WINDOWS {
            if cursor >= range.end_time_ms {
                break;
            }
            let end = (cursor + interval).min(range.end_time_ms);
            match collect_window_observations(engine, detector, cursor, end) {
                Ok((obs, partial_err)) => {
                    if first_partial.is_none() {
                        first_partial = partial_err;
                    }
                    windows.push((cursor, end, obs));
                    cursor = end;
                }
                Err(err) => {
                    let ad_c = Arc::clone(ad);
                    let det_id = detector.detector_id.clone();
                    let task_id = task.task_id.clone();
                    let stamp = snapshot.stamp.clone();
                    let _ = engine
                        .plugin_registry()
                        .commit_gate("anomaly-detection")
                        .commit(Box::new(move || {
                            ad_c.fail_historical_if_matches(
                                &det_id,
                                &task_id,
                                &stamp,
                                start_cursor,
                                err,
                            )
                        }));
                    return;
                }
            }
        }
        let mut seen = BTreeSet::new();
        let obs_keys: Vec<String> = windows
            .iter()
            .flat_map(|(_, _, obs)| obs.iter())
            .filter(|o| seen.insert(o.key.as_str()))
            .map(|o| o.key.clone())
            .collect();
        let Some((meta, models, _missing, skipped)) = ad.prepare_batch_models(
            &detector.detector_id,
            Some(&task.task_id),
            true,
            &snapshot.stamp,
            &obs_keys,
        ) else {
            return;
        };
        let batch = ad.score_owned_batch(
            meta,
            models,
            start_cursor,
            cursor,
            range.end_time_ms,
            &windows,
            skipped,
            first_partial,
        );
        let write_err = write_records_with_retry(engine, ad, &batch.records);
        let ad_c = Arc::clone(ad);
        let _ = engine
            .plugin_registry()
            .commit_gate("anomaly-detection")
            .commit(Box::new(move || ad_c.commit_owned_batch(batch, write_err)));
    }

    fn write_bulk_action(ndjson: &mut String, meta: Value, source: Option<&str>) {
        ndjson.push_str(&meta.to_string());
        ndjson.push('\n');
        if let Some(src) = source {
            ndjson.push_str(src);
            ndjson.push('\n');
        }
    }

    fn feature_aggs(
        detector: &quorix_plugins::AnomalyDetector,
    ) -> Result<(Map<String, Value>, Vec<String>), String> {
        let features: Vec<_> = detector
            .features
            .iter()
            .filter(|f| f.feature_enabled)
            .collect();
        if features.is_empty() {
            return Err("the detector has no enabled feature".to_owned());
        }
        let (mut aggs, mut names) = (Map::new(), Vec::with_capacity(features.len()));
        for feature in features {
            let map = feature
                .aggregation_query
                .as_ref()
                .and_then(|q| serde_json::from_str::<Value>(&q.to_json_string()).ok())
                .and_then(|v| match v {
                    Value::Object(m) if !m.is_empty() => Some(m),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    let mut fb = Map::new();
                    fb.insert(
                        feature.feature_id.clone(),
                        json!({"avg": {"field": feature.field}}),
                    );
                    fb
                });
            if let Some(name) = map.keys().next() {
                names.push(name.clone());
            }
            aggs.extend(map);
        }
        Ok((aggs, names))
    }

    fn extract_entity(bucket_key: &Map<String, Value>, cat_count: usize) -> (String, String) {
        let vals: Vec<Value> = (0..cat_count)
            .filter_map(|i| bucket_key.get(&format!("c{i}")).cloned())
            .collect();
        let key = serde_json::to_string(&Value::Array(vals.clone())).unwrap_or_default();
        let display = vals
            .iter()
            .map(|v| match v {
                Value::String(s) => s.clone(),
                o => o.to_string(),
            })
            .collect::<Vec<_>>()
            .join(",");
        (key, display)
    }

    fn extract_obs(
        key: String,
        display: Option<String>,
        names: &[String],
        scope: &Value,
    ) -> Option<quorix_plugins::EntityObservation> {
        let vals: Vec<Option<f64>> = names
            .iter()
            .map(|n| aggregate_value(scope.get(n)))
            .collect();
        if vals.iter().all(Option::is_none) {
            return None;
        }
        Some(quorix_plugins::EntityObservation {
            key,
            display,
            values: vals.into_iter().map(|v| v.unwrap_or(0.0)).collect(),
        })
    }

    fn detector_security(
        engine: &SingleNodeEngine,
        detector: &quorix_plugins::AnomalyDetector,
    ) -> quorix_common::SecurityContext {
        match detector.creator.as_ref() {
            Some(c) => crate::alerting_jobs::job_security(engine, c),
            None => crate::alerting_jobs::missing_creator_security(engine),
        }
    }

    /// Aggregates features for one window `[start_ms, end_ms)`. Partial responses are used (as in
    /// OpenSearch 3.10.1 and Quorix 1.1.1) and the partial reason is returned for `_profile`.
    pub(crate) fn collect_window_observations(
        engine: &Arc<SingleNodeEngine>,
        detector: &quorix_plugins::AnomalyDetector,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<(Vec<quorix_plugins::EntityObservation>, Option<String>), String> {
        let (aggs, names) = feature_aggs(detector)?;
        let filter = detector
            .filter_query
            .as_ref()
            .and_then(|q| serde_json::from_str::<Value>(&q.to_json_string()).ok())
            .unwrap_or_else(|| json!({"match_all": {}}));
        let cat_count = detector.category_field.len();
        let agg_body = if cat_count > 0 {
            let sources: Vec<Value> = detector
                .category_field
                .iter()
                .enumerate()
                .map(|(i, f)| json!({format!("c{i}"): {"terms": {"field": f}}}))
                .collect();
            json!({"__entities": {"composite": {"size": MAX_ENTITIES, "sources": sources}, "aggs": Value::Object(aggs)}})
        } else {
            Value::Object(aggs)
        };
        let body = json!({"size": 0, "query": {"bool": {"filter": [filter, {"range": {detector.time_field.clone(): {"gte": start_ms, "lt": end_ms}}}]}}, "aggs": agg_body});
        let resp = crate::alerting_jobs::search_value(
            engine,
            &detector.indices.join(","),
            &body.to_string(),
            &detector_security(engine, detector),
        )?;
        let partial_err = search_partial_error(&resp);
        let aggr = resp.get("aggregations").cloned().unwrap_or(Value::Null);
        let mut out = Vec::new();
        if cat_count > 0 {
            for b in aggr
                .pointer("/__entities/buckets")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
            {
                if let Some(obj) = b.get("key").and_then(Value::as_object) {
                    let (k, d) = extract_entity(obj, cat_count);
                    if let Some(o) = extract_obs(k, Some(d), &names, b) {
                        out.push(o);
                    }
                }
            }
        } else if let Some(o) = extract_obs("__single_entity__".to_owned(), None, &names, &aggr) {
            out.push(o);
        }
        Ok((out, partial_err))
    }

    /// One paged `composite` replay (`date_histogram` first, then entity `terms`) using a single
    /// per-field `terms` filter for all entity counts. Refused entities are dropped immediately.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_missing_entities(
        engine: &Arc<SingleNodeEngine>,
        detector: &quorix_plugins::AnomalyDetector,
        anchor: u64,
        interval: u64,
        end: u64,
        prepared: &mut Vec<quorix_plugins::PreparedEntity>,
        page_size: usize,
        max_pages: usize,
    ) -> Result<(usize, Option<String>), String> {
        let range_end = end.saturating_sub(interval);
        let orig_k = quorix_plugins::replay_window_count(detector) as u64;
        if orig_k == 0
            || anchor >= range_end
            || !prepared
                .iter()
                .any(|p| p.last_window_end_ms().is_none_or(|t| t < range_end))
        {
            return Ok((0, None));
        }
        let (aggs, names) = feature_aggs(detector)?;
        let base_filter = detector
            .filter_query
            .as_ref()
            .and_then(|q| serde_json::from_str::<Value>(&q.to_json_string()).ok())
            .unwrap_or_else(|| json!({"match_all": {}}));
        let cat_count = detector.category_field.len();
        let mut entity_filters = Vec::new();
        if cat_count > 0 {
            let mut per_field: Vec<Vec<Value>> = vec![Vec::new(); cat_count];
            let mut seen_per_field: Vec<BTreeSet<String>> = vec![BTreeSet::new(); cat_count];
            for p in prepared.iter() {
                let Ok(arr) = serde_json::from_str::<Vec<Value>>(&p.entity_key) else {
                    continue;
                };
                for (i, v) in arr.into_iter().take(cat_count).enumerate() {
                    if seen_per_field[i].insert(v.to_string()) {
                        per_field[i].push(v);
                    }
                }
            }
            for (f, vals) in detector.category_field.iter().zip(per_field) {
                if !vals.is_empty() {
                    entity_filters.push(json!({"terms": {f: vals}}));
                }
            }
        }
        let mut sources = vec![json!({"__w": {"date_histogram": {
            "field": detector.time_field,
            "fixed_interval": format!("{interval}ms"),
            "offset": format!("{}ms", anchor % interval),
            "order": "asc",
            "missing_bucket": false,
        }}})];
        for (i, f) in detector.category_field.iter().enumerate() {
            sources.push(json!({format!("c{i}"): {"terms": {"field": f}}}));
        }
        let by_key: HashMap<String, usize> = prepared
            .iter()
            .enumerate()
            .map(|(i, p)| (p.entity_key.clone(), i))
            .collect();
        let sec = detector_security(engine, detector);
        let expr = detector.indices.join(",");
        let mut partial_err = None;
        let mut k = orig_k;
        loop {
            let range_start = anchor.max(end.saturating_sub((k + 1) * interval));
            if range_start >= range_end {
                return Ok((0, partial_err));
            }
            let mut filters = vec![
                base_filter.clone(),
                json!({"range": {detector.time_field.clone(): {"gte": range_start, "lt": range_end}}}),
            ];
            filters.extend(entity_filters.iter().cloned());
            let mut buffered: Vec<(usize, u64, Vec<f64>)> = Vec::new();
            let mut after: Option<Value> = None;
            let mut completed = false;
            for _ in 0..max_pages {
                let mut comp = json!({"size": page_size, "sources": sources});
                if let Some(a) = &after {
                    comp["after"] = a.clone();
                }
                let body = json!({"size": 0, "query": {"bool": {"filter": filters}}, "aggs": {"__replay": {"composite": comp, "aggs": Value::Object(aggs.clone())}}});
                let resp =
                    crate::alerting_jobs::search_value(engine, &expr, &body.to_string(), &sec)?;
                if partial_err.is_none() {
                    partial_err = search_partial_error(&resp);
                }
                let buckets = resp
                    .pointer("/aggregations/__replay/buckets")
                    .and_then(Value::as_array)
                    .map_or(&[][..], Vec::as_slice);
                if buckets.is_empty() {
                    completed = true;
                    break;
                }
                for b in buckets {
                    let Some(kobj) = b.get("key").and_then(Value::as_object) else {
                        continue;
                    };
                    let Some(w_start) = kobj.get("__w").and_then(Value::as_u64) else {
                        continue;
                    };
                    let w_end = w_start.saturating_add(interval);
                    let ekey = if cat_count > 0 {
                        extract_entity(kobj, cat_count).0
                    } else {
                        "__single_entity__".to_owned()
                    };
                    if let Some(&idx) = by_key.get(ekey.as_str())
                        && let Some(obs) = extract_obs(ekey, None, &names, b)
                    {
                        buffered.push((idx, w_end, obs.values));
                    }
                }
                after = resp.pointer("/aggregations/__replay/after_key").cloned();
                if buckets.len() < page_size || after.is_none() {
                    completed = true;
                    break;
                }
            }
            if completed {
                let mut dropped = vec![false; prepared.len()];
                for (idx, w_end, values) in buffered {
                    if !dropped[idx] && prepared[idx].learn_replay_window(w_end, &values).is_err() {
                        dropped[idx] = true;
                    }
                }
                let (mut refused, mut i) = (0usize, 0usize);
                prepared.retain(|_| {
                    let keep = !dropped[i];
                    if !keep {
                        refused += 1;
                    }
                    i += 1;
                    keep
                });
                return Ok((refused, partial_err));
            }
            let avail = (range_end - range_start).div_ceil(interval);
            let eff_k = k.min(avail);
            if eff_k <= 1 {
                log_once(
                    &format!("replay_budget:{}", detector.detector_id),
                    &format!(
                        "ad replay for [{}] skipped after exceeding page budget at K=1; entities learn from new data",
                        detector.detector_id
                    ),
                );
                return Ok((0, partial_err));
            }
            let next_k = (eff_k / 2).max(1);
            eprintln!(
                "quorix: warning: ad replay for [{}] shortened window count from {eff_k} to {next_k} after hitting page budget",
                detector.detector_id
            );
            k = next_k;
        }
    }

    fn aggregate_value(result: Option<&Value>) -> Option<f64> {
        let r = result?;
        r.get("value")
            .and_then(Value::as_f64)
            .or_else(|| {
                r.get("values")
                    .and_then(Value::as_object)
                    .and_then(|m| m.values().find_map(Value::as_f64))
            })
            .or_else(|| r.get("doc_count").and_then(Value::as_f64))
    }

    pub(crate) struct IndexResultStore {
        hooks: Weak<JobHooks>,
    }

    impl IndexResultStore {
        pub(crate) fn new(hooks: Weak<JobHooks>) -> Self {
            Self { hooks }
        }
    }

    pub(crate) fn deterministic_result_id(record: &quorix_plugins::AnomalyResultRecord) -> String {
        quorix_plugins::hash_id_parts(&[
            record.detector_id.as_bytes(),
            record.stream_id.as_bytes(),
            record
                .entity_key
                .as_deref()
                .or(record.entity.as_deref())
                .unwrap_or("")
                .as_bytes(),
            &record.data_start_time_ms.to_be_bytes(),
            &record.data_end_time_ms.to_be_bytes(),
        ])
    }

    impl quorix_plugins::AdResultStore for IndexResultStore {
        fn store(&self, record: &quorix_plugins::AnomalyResultRecord) {
            let _ = self.store_batch(std::slice::from_ref(record));
        }

        fn store_batch(
            &self,
            records: &[quorix_plugins::AnomalyResultRecord],
        ) -> Result<(), String> {
            let Some(hooks) = self.hooks.upgrade() else {
                return Ok(());
            };
            let (Some(engine), Some(ad)) = (hooks.engine(), hooks.ad().cloned()) else {
                return Ok(());
            };
            if records.is_empty() {
                return Ok(());
            }
            let mut ndjson = String::new();
            for record in records {
                let id = deterministic_result_id(record);
                let src = ad.result_document(record).to_json_string();
                write_bulk_action(
                    &mut ndjson,
                    json!({"create": {"_index": record.result_index, "_id": id}}),
                    Some(&src),
                );
            }
            let sec = quorix_common::SecurityContext::unrestricted();
            for entry in crate::job_access::bulk(&engine, ndjson, records.len(), None, &sec)? {
                let status = entry.get("status").and_then(Value::as_u64).unwrap_or(500);
                if !matches!(status, 200 | 201 | 409) {
                    let reason = entry
                        .pointer("/error/reason")
                        .and_then(Value::as_str)
                        .unwrap_or("bulk item error");
                    return Err(format!("result _bulk item HTTP {status}: {reason}"));
                }
            }
            Ok(())
        }

        fn search_raw(
            &self,
            expression: &str,
            body: &str,
            sec: &quorix_common::SecurityContext,
        ) -> Option<Result<String, (u16, String)>> {
            let engine = self.hooks.upgrade()?.engine()?;
            Some(crate::job_access::search_raw(
                &engine,
                expression,
                body,
                &crate::alerting_jobs::job_security(&engine, sec),
            ))
        }
    }

    pub(crate) struct IndexCheckpointStore {
        hooks: Weak<JobHooks>,
    }

    impl IndexCheckpointStore {
        pub(crate) fn new(hooks: Weak<JobHooks>) -> Self {
            Self { hooks }
        }

        fn ensure_index(engine: &SingleNodeEngine) -> Result<(), String> {
            if engine
                .metadata_store()
                .current_state()
                .index_by_name(CHECKPOINT_INDEX)
                .is_some()
            {
                return Ok(());
            }
            let body = json!({
                "settings": {"index": {"hidden": true, "number_of_shards": 1, "auto_expand_replicas": "0-1"}},
                "mappings": {"dynamic": false, "properties": {
                    "detector_id": {"type": "keyword"},
                    "detector_instance_id": {"type": "keyword"},
                    "stream_id": {"type": "keyword"},
                    "entity_key": {"type": "keyword"},
                    "config_fingerprint": {"type": "keyword"},
                    "last_window_end_ms": {"type": "long"},
                    "updated_time_ms": {"type": "long"},
                    "schema_version": {"type": "integer"},
                    "model_b64": {"type": "keyword", "index": false}
                }}
            });
            match engine.create_index(CHECKPOINT_INDEX, body.to_string().as_bytes()) {
                Ok(_) | Err(quorix_common::QuorixError::ResourceAlreadyExists { .. }) => Ok(()),
                Err(err) => Err(err.to_string()),
            }
        }
    }

    fn parse_checkpoint_source(source: &Value) -> quorix_plugins::LoadedCheckpoint {
        let invalid = || quorix_plugins::LoadedCheckpoint {
            detector_id: String::new(),
            instance_id: String::new(),
            stream_id: String::new(),
            entity_key: String::new(),
            model_b64: String::new(),
            last_window_end_ms: 0,
            schema_version: 0,
            config_fingerprint: String::new(),
        };
        let (
            Some(det),
            Some(inst),
            Some(stream),
            Some(ekey),
            Some(b64),
            Some(end_ms),
            Some(ver),
            Some(fp),
        ) = (
            source.get("detector_id").and_then(Value::as_str),
            source.get("detector_instance_id").and_then(Value::as_str),
            source.get("stream_id").and_then(Value::as_str),
            source.get("entity_key").and_then(Value::as_str),
            source.get("model_b64").and_then(Value::as_str),
            source.get("last_window_end_ms").and_then(Value::as_u64),
            source.get("schema_version").and_then(Value::as_u64),
            source.get("config_fingerprint").and_then(Value::as_str),
        )
        else {
            return invalid();
        };
        if b64.len() > 8 * 1024 * 1024 {
            return invalid();
        }
        quorix_plugins::LoadedCheckpoint {
            detector_id: det.to_owned(),
            instance_id: inst.to_owned(),
            stream_id: stream.to_owned(),
            entity_key: ekey.to_owned(),
            model_b64: b64.to_owned(),
            last_window_end_ms: end_ms,
            schema_version: ver as u32,
            config_fingerprint: fp.to_owned(),
        }
    }

    impl quorix_plugins::AdCheckpointStore for IndexCheckpointStore {
        fn mget(
            &self,
            doc_ids: &[String],
        ) -> Result<Vec<Option<quorix_plugins::LoadedCheckpoint>>, String> {
            let engine = self
                .hooks
                .upgrade()
                .and_then(|h| h.engine())
                .ok_or("engine closed")?;
            let docs = crate::job_access::mget(&engine, CHECKPOINT_INDEX, doc_ids)?;
            Ok(docs
                .into_iter()
                .map(|opt| opt.map(|src| parse_checkpoint_source(&src)))
                .collect())
        }

        fn save_batch(
            &self,
            items: &[quorix_plugins::CheckpointWriteItem],
        ) -> Vec<quorix_plugins::CheckpointSaveOutcome> {
            self.save_batch_until(items, None)
        }

        fn save_batch_until(
            &self,
            items: &[quorix_plugins::CheckpointWriteItem],
            deadline: Option<Instant>,
        ) -> Vec<quorix_plugins::CheckpointSaveOutcome> {
            use quorix_plugins::CheckpointSaveOutcome;
            let Some(engine) = self.hooks.upgrade().and_then(|h| h.engine()) else {
                return vec![
                    CheckpointSaveOutcome::Failed("engine closed".to_owned());
                    items.len()
                ];
            };
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return vec![
                    CheckpointSaveOutcome::Failed(
                        "checkpoint flush deadline expired".to_owned()
                    );
                    items.len()
                ];
            }
            if let Err(err) = Self::ensure_index(&engine) {
                return vec![CheckpointSaveOutcome::Failed(err); items.len()];
            }
            // Use strict external versioning with version = last_window_end_ms so a late flush
            // from a former manager cannot overwrite a newer or equal cursor (first model stays;
            // 409 counts as saved). Config/instance changes rotate stream_id/instance_id and use
            // a new document ID.
            let mut ndjson = String::new();
            for item in items {
                let src = json!({
                    "detector_id": item.detector_id,
                    "detector_instance_id": item.instance_id,
                    "stream_id": item.stream_id,
                    "entity_key": item.entity_key,
                    "config_fingerprint": item.config_fingerprint,
                    "last_window_end_ms": item.last_window_end_ms,
                    "updated_time_ms": item.updated_time_ms,
                    "schema_version": quorix_plugins::CHECKPOINT_SCHEMA_VERSION,
                    "model_b64": quorix_security::base64_encode(&item.model_bytes),
                });
                write_bulk_action(
                    &mut ndjson,
                    json!({"index": {
                        "_index": CHECKPOINT_INDEX,
                        "_id": item.doc_id,
                        "version_type": "external",
                        "version": item.last_window_end_ms.max(1),
                    }}),
                    Some(&src.to_string()),
                );
            }
            let timeout = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            let sec = quorix_common::SecurityContext::unrestricted();
            let entries = match crate::job_access::bulk(&engine, ndjson, items.len(), timeout, &sec)
            {
                Ok(v) => v,
                Err(err) => return vec![CheckpointSaveOutcome::Failed(err); items.len()],
            };
            entries
                .into_iter()
                .map(
                    |e| match e.get("status").and_then(Value::as_u64).unwrap_or(500) {
                        200 | 201 | 409 => CheckpointSaveOutcome::Saved,
                        s => CheckpointSaveOutcome::Failed(format!(
                            "HTTP {s}: {}",
                            e.pointer("/error/reason")
                                .and_then(Value::as_str)
                                .unwrap_or("bulk item error")
                        )),
                    },
                )
                .collect()
        }

        fn delete_for_detector(&self, detector_id: &str) {
            let Some(engine) = self.hooks.upgrade().and_then(|h| h.engine()) else {
                return;
            };
            let body = json!({"query": {"term": {"detector_id": detector_id}}}).to_string();
            if let Err(err) = crate::job_access::delete_by_query(
                &engine,
                CHECKPOINT_INDEX,
                &body,
                PURGE_BATCH,
                &quorix_common::SecurityContext::unrestricted(),
            ) {
                log_once(
                    &format!("delete_cp:{detector_id}"),
                    &format!("ad checkpoint delete for [{detector_id}] failed ({err})"),
                );
            }
        }
    }
}
