//! Durable form of the anomaly detection definitions: detectors and their task records.

use super::{
    AdEngine, AdTask, AnomalyDetector, DetectionDateRange, DetectorState, FeatureAttribute,
    MultiEntityCache, TaskState, detector_job_id,
};
use crate::ad::json::{AdJson, parse_json};
use crate::ad::rcf::ImputationMethod;
use crate::scheduler::JobSpec;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn imputation_name(method: ImputationMethod) -> &'static str {
    match method {
        ImputationMethod::ForwardFill => "forward_fill",
        ImputationMethod::Linear => "linear",
        ImputationMethod::Zero => "zero",
    }
}

fn imputation_from_name(name: &str) -> Result<ImputationMethod, String> {
    match name {
        "forward_fill" => Ok(ImputationMethod::ForwardFill),
        "linear" => Ok(ImputationMethod::Linear),
        "zero" => Ok(ImputationMethod::Zero),
        other => Err(format!("unknown imputation method [{other}]")),
    }
}

fn task_state_from_name(name: &str) -> Result<TaskState, String> {
    [
        TaskState::Created,
        TaskState::Running,
        TaskState::Finished,
        TaskState::Stopped,
        TaskState::Failed,
    ]
    .into_iter()
    .find(|state| state.as_str() == name)
    .ok_or_else(|| format!("unknown task state [{name}]"))
}

fn strings(values: &[String]) -> AdJson {
    AdJson::Array(values.iter().map(AdJson::string).collect())
}

fn string_list(value: Option<&AdJson>) -> Vec<String> {
    value
        .and_then(AdJson::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(AdJson::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn range_from_json(value: Option<&AdJson>) -> Option<DetectionDateRange> {
    let value = value?;
    Some(DetectionDateRange {
        start_time_ms: value.get("start_time")?.as_u64()?,
        end_time_ms: value.get("end_time")?.as_u64()?,
    })
}

fn detector_json(detector: &AnomalyDetector) -> AdJson {
    let mut obj = AdJson::object();
    obj.insert("detector_id", AdJson::string(&detector.detector_id));
    obj.insert("name", AdJson::string(&detector.name));
    obj.insert("description", AdJson::string(&detector.description));
    obj.insert("indices", strings(&detector.indices));
    obj.insert("time_field", AdJson::string(&detector.time_field));
    obj.insert("category_field", strings(&detector.category_field));
    obj.insert(
        "features",
        AdJson::Array(
            detector
                .features
                .iter()
                .map(FeatureAttribute::to_json)
                .collect(),
        ),
    );
    obj.insert(
        "detection_interval_minutes",
        AdJson::u64(detector.detection_interval_minutes),
    );
    obj.insert(
        "window_delay_minutes",
        AdJson::u64(detector.window_delay_minutes),
    );
    obj.insert("shingle_size", AdJson::u64(detector.shingle_size as u64));
    obj.insert(
        "imputation",
        AdJson::string(imputation_name(detector.imputation)),
    );
    if let Some(index) = &detector.result_index {
        obj.insert("result_index", AdJson::string(index));
    }
    if let Some(range) = detector.detection_date_range {
        obj.insert("detection_date_range", range.to_json());
    }
    obj.insert(
        "last_update_time_ms",
        AdJson::u64(detector.last_update_time_ms),
    );
    obj.insert("schema_version", AdJson::u64(detector.schema_version));
    obj.insert("seq_no", AdJson::u64(detector.seq_no));
    obj.insert("primary_term", AdJson::u64(detector.primary_term));
    obj.insert("running", AdJson::Bool(detector.running));
    if let Some(filter) = &detector.filter_query {
        obj.insert("filter_query", filter.clone());
    }
    if let Some(enabled) = detector.enabled_time_ms {
        obj.insert("enabled_time_ms", AdJson::u64(enabled));
    }
    if let Some(creator) = &detector.creator {
        obj.insert(
            "creator",
            AdJson::string(crate::creator_state::creator_to_text(creator)),
        );
    }
    obj
}

fn detector_from_json(value: &AdJson) -> Result<AnomalyDetector, String> {
    let text = |key: &str| {
        value
            .get_str(key)
            .map(str::to_owned)
            .ok_or_else(|| format!("detector without [{key}]"))
    };
    let number = |key: &str| {
        value
            .get(key)
            .and_then(AdJson::as_u64)
            .ok_or_else(|| format!("detector without [{key}]"))
    };
    let mut features = Vec::new();
    for item in value
        .get("features")
        .and_then(AdJson::as_array)
        .ok_or("detector without [features]")?
    {
        features.push(FeatureAttribute {
            feature_id: item.get_str("feature_id").unwrap_or_default().to_owned(),
            feature_name: item.get_str("feature_name").unwrap_or_default().to_owned(),
            feature_enabled: item
                .get("feature_enabled")
                .and_then(AdJson::as_bool)
                .unwrap_or(true),
            field: item.get_str("field").unwrap_or_default().to_owned(),
            aggregation_query: item.get("aggregation_query").cloned(),
        });
    }
    Ok(AnomalyDetector {
        detector_id: text("detector_id")?,
        name: text("name")?,
        description: value.get_str("description").unwrap_or_default().to_owned(),
        indices: string_list(value.get("indices")),
        time_field: text("time_field")?,
        category_field: string_list(value.get("category_field")),
        features,
        detection_interval_minutes: number("detection_interval_minutes")?,
        window_delay_minutes: number("window_delay_minutes")?,
        shingle_size: usize::try_from(number("shingle_size")?)
            .map_err(|_| "invalid [shingle_size]".to_owned())?,
        imputation: imputation_from_name(value.get_str("imputation").unwrap_or("forward_fill"))?,
        result_index: value.get_str("result_index").map(str::to_owned),
        detection_date_range: range_from_json(value.get("detection_date_range")),
        last_update_time_ms: number("last_update_time_ms")?,
        schema_version: number("schema_version")?,
        seq_no: number("seq_no")?,
        primary_term: number("primary_term")?,
        running: value
            .get("running")
            .and_then(AdJson::as_bool)
            .unwrap_or(false),
        filter_query: value.get("filter_query").cloned(),
        enabled_time_ms: value.get("enabled_time_ms").and_then(AdJson::as_u64),
        creator: match value.get("creator") {
            None | Some(AdJson::Null) => None,
            Some(AdJson::String(text)) => Some(crate::creator_state::creator_from_text(text)?),
            Some(_) => return Err("invalid [creator]".to_owned()),
        },
    })
}

fn task_from_json(value: &AdJson) -> Result<AdTask, String> {
    let text = |key: &str| {
        value
            .get_str(key)
            .map(str::to_owned)
            .ok_or_else(|| format!("task without [{key}]"))
    };
    Ok(AdTask {
        task_id: text("task_id")?,
        detector_id: text("detector_id")?,
        state: task_state_from_name(value.get_str("state").unwrap_or_default())?,
        task_type: text("task_type")?,
        is_latest: value
            .get("is_latest")
            .and_then(AdJson::as_bool)
            .unwrap_or(false),
        execution_start_time_ms: value
            .get("execution_start_time")
            .and_then(AdJson::as_u64)
            .unwrap_or(0),
        execution_end_time_ms: value.get("execution_end_time").and_then(AdJson::as_u64),
        detection_date_range: range_from_json(value.get("detection_date_range")),
        results_written: value
            .get("results_written")
            .and_then(AdJson::as_u64)
            .unwrap_or(0),
        current_piece_ms: value.get("current_piece").and_then(AdJson::as_u64),
        error: value.get_str("error").map(str::to_owned),
    })
}

impl AdEngine {
    /// Serializes detector definitions, their running flags and the task records as JSON text
    /// for durable storage. Results and forest contents are not part of it.
    #[must_use]
    pub fn export_state(&self) -> String {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut root = AdJson::object();
        root.insert("next_id", AdJson::u64(self.next_id.load(Ordering::Relaxed)));
        root.insert(
            "detectors",
            AdJson::Array(
                inner
                    .detectors
                    .values()
                    .map(|state| detector_json(&state.detector))
                    .collect(),
            ),
        );
        root.insert(
            "tasks",
            AdJson::Array(inner.tasks.values().map(AdTask::to_json).collect()),
        );
        let mut instances = AdJson::object();
        for (k, v) in &inner.detector_instances {
            instances.insert(k, AdJson::string(v));
        }
        root.insert("detector_instances", instances);
        let mut streams = AdJson::object();
        for (k, v) in &inner.detector_streams {
            streams.insert(k, AdJson::string(v));
        }
        root.insert("detector_streams", streams);
        root.to_json_string()
    }

    /// Replaces detectors and tasks with state produced by [`Self::export_state`] and
    /// registers the running real-time detectors with the scheduler again. Nothing is changed
    /// when the input is invalid.
    ///
    /// # Errors
    ///
    /// Returns a description of the first invalid entry.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root = parse_json(raw)?;
        let mut detectors = BTreeMap::new();
        for item in root
            .get("detectors")
            .and_then(AdJson::as_array)
            .ok_or("missing [detectors]")?
        {
            let detector = detector_from_json(item)?;
            detectors.insert(detector.detector_id.clone(), detector);
        }
        let mut tasks = BTreeMap::new();
        for item in root
            .get("tasks")
            .and_then(AdJson::as_array)
            .ok_or("missing [tasks]")?
        {
            let task = task_from_json(item)?;
            tasks.insert(task.task_id.clone(), task);
        }
        let mut detector_instances = BTreeMap::new();
        if let Some(AdJson::Object(map)) = root.get("detector_instances") {
            for (k, v) in map {
                if detectors.contains_key(k)
                    && let Some(s) = v.as_str()
                {
                    detector_instances.insert(k.clone(), s.to_owned());
                }
            }
        }
        let mut detector_streams = BTreeMap::new();
        if let Some(AdJson::Object(map)) = root.get("detector_streams") {
            for (k, v) in map {
                if detectors.contains_key(k)
                    && let Some(s) = v.as_str()
                {
                    detector_streams.insert(k.clone(), s.to_owned());
                }
            }
        }
        let persisted_identities: BTreeSet<String> = detector_instances
            .keys()
            .filter(|id| detector_streams.contains_key(*id))
            .cloned()
            .collect();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous_jobs: Vec<(String, u64)> = inner
            .detectors
            .iter()
            .map(|(id, s)| {
                (
                    id.clone(),
                    s.detector.detection_interval_minutes.max(1) * 60_000,
                )
            })
            .collect();
        let mut generations = BTreeMap::new();
        for (id, detector) in &detectors {
            let keep = inner.detectors.get(id).is_some_and(|old| {
                old.detector.enabled_time_ms == detector.enabled_time_ms
                    && detector.seq_no >= old.detector.seq_no
            });
            let generation =
                if keep && let Some(gen_id) = inner.detector_generations.get(id).copied() {
                    gen_id
                } else {
                    inner.next_generation = inner.next_generation.wrapping_add(1).max(1);
                    inner.next_generation
                };
            generations.insert(id.clone(), generation);
        }
        inner.detectors = detectors
            .into_values()
            .map(|detector| {
                let cache = MultiEntityCache::new(
                    self.max_memory_bytes,
                    self.max_hot_entities,
                    Arc::clone(&self.breaker),
                );
                (
                    detector.detector_id.clone(),
                    DetectorState {
                        detector,
                        cache,
                        historical_caches: BTreeMap::new(),
                        shared_access_tick: 0,
                        last_window_end_ms: None,
                        last_checkpoint_time_ms: None,
                        last_checkpoint_error: None,
                        breaker_refused_count: 0,
                    },
                )
            })
            .collect();
        let now = self.now_ms();
        for task in tasks.values_mut() {
            if task.detection_date_range.is_some()
                && task.state == TaskState::Running
                && !inner.active_historical.contains(&task.task_id)
            {
                task.state = TaskState::Stopped;
                task.execution_end_time_ms = Some(now);
                task.error = Some("Interrupted by restart or manager change".to_owned());
            }
        }
        inner.active_historical.retain(|id| {
            tasks
                .get(id)
                .is_some_and(|t| t.state == TaskState::Running && t.detection_date_range.is_some())
        });
        inner.detector_generations = generations;
        inner.detector_instances = detector_instances;
        inner.detector_streams = detector_streams;
        inner.persisted_identities = persisted_identities;
        inner.tasks = tasks;
        if let Some(scheduler) = &self.scheduler {
            // Jobs registered for detectors that are no longer running (a rolled back start or
            // delete) must not keep firing.
            for (id, minutes) in previous_jobs {
                let keeps_running = inner.detectors.get(&id).is_some_and(|s| {
                    s.detector.running && s.detector.detection_date_range.is_none()
                });
                if !keeps_running {
                    let mut disabled = JobSpec::new(
                        detector_job_id(&id),
                        "opensearch-anomaly-detection",
                        minutes,
                    );
                    disabled.enabled = false;
                    let _ = scheduler.register_job(disabled);
                }
            }
            for state in inner.detectors.values() {
                let detector = &state.detector;
                if detector.running && detector.detection_date_range.is_none() {
                    let _ = scheduler.register_job(JobSpec::new(
                        detector_job_id(&detector.detector_id),
                        "opensearch-anomaly-detection",
                        detector.detection_interval_minutes.max(1) * 60_000,
                    ));
                }
            }
        }
        self.next_id.fetch_max(
            root.get("next_id").and_then(AdJson::as_u64).unwrap_or(1),
            Ordering::Relaxed,
        );
        Ok(())
    }
}
