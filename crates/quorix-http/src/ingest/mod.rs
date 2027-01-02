//! OpenSearch 3.10.1 Ingest Pipelines engine, 23 core processors, built-in ECS/syslog Grok
//! pattern library, `_simulate` verbose tracer, and `_reindex` transform helper.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero `sonic_rs::Value` /
//! `serde_json::Value` DOM allocations.

#![deny(unsafe_code)]

pub mod config;
pub mod doc;
pub mod extra;
pub mod geoip;
pub mod grok;
pub mod hash;
pub mod mmdb;
pub mod node_info;
pub mod processors;
pub mod user_agent;

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{ClusterState, MetadataStore, QuorixError, QuorixResult};
use quorix_search::{DocTransformFn, NeuralInferenceProvider};

pub use doc::{IngestDoc, IngestValue, MAX_INGEST_JSON_DEPTH, parse_ingest_value};
pub use grok::{CompiledGrok, GrokFieldType, builtin_grok_patterns, compile_grok};
pub use hash::{md5, murmur3_bytes, sha1, sha256, sha512, to_hex};
pub use processors::{
    MAX_PIPELINE_DEPTH, PipelineDef, PipelineLookup, ProcessorConfig, ProcessorTraceEntry,
    SUPPORTED_PROCESSORS, execute_pipeline, execute_pipeline_batch_with_neural,
    execute_pipeline_batch_with_neural_into, execute_pipeline_traced, execute_pipeline_with_neural,
    is_supported_processor,
};

/// Result of running a pipeline over a single document in `_simulate`.
#[derive(Debug, Clone)]
pub struct SimulateDocOutcome {
    pub doc: Option<IngestDoc>,
    pub error: Option<QuorixError>,
    pub processor_results: Vec<ProcessorTraceEntry>,
}

static INGEST_DOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INGEST_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INGEST_MILLIS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Documents run through pipelines, failures among them, and the time spent, in milliseconds.
#[must_use]
pub fn ingest_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        INGEST_DOCS.load(Relaxed),
        INGEST_FAILED.load(Relaxed),
        INGEST_MILLIS.load(Relaxed),
    )
}

type PipelineCounters = std::sync::Mutex<BTreeMap<String, (u64, u64, u64)>>;
static PIPELINE_COUNTERS: PipelineCounters = std::sync::Mutex::new(BTreeMap::new());
/// Pipelines tracked individually; further ones are counted in the total only.
const MAX_TRACKED_PIPELINES: usize = 1024;

/// Per pipeline id: documents, failures and milliseconds.
#[must_use]
pub fn pipeline_counters() -> BTreeMap<String, (u64, u64, u64)> {
    PIPELINE_COUNTERS
        .lock()
        .map(|m| m.clone())
        .unwrap_or_default()
}

fn count_pipeline(id: &str, docs: usize, failed: usize, started: std::time::Instant) {
    if let Ok(mut map) = PIPELINE_COUNTERS.lock() {
        if !map.contains_key(id) && map.len() >= MAX_TRACKED_PIPELINES {
            return;
        }
        let e = map.entry(id.to_owned()).or_insert((0, 0, 0));
        e.0 += docs as u64;
        e.1 += failed as u64;
        e.2 += u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    }
}

fn count_ingest(docs: usize, failed: usize, started: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    INGEST_DOCS.fetch_add(docs as u64, Relaxed);
    INGEST_FAILED.fetch_add(failed as u64, Relaxed);
    INGEST_MILLIS.fetch_add(
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        Relaxed,
    );
}

/// High-level pipeline executor backed by a [`ClusterState`] snapshot.
pub struct PipelineExecutor;

impl PipelineExecutor {
    /// Looks up and parses a stored pipeline by ID from `state`.
    #[must_use]
    pub fn load_pipeline(state: &ClusterState, id: &str) -> Option<PipelineDef> {
        let meta = state.ingest_pipeline(id)?;
        PipelineDef::parse(&meta.id, meta.definition_json.as_bytes()).ok()
    }

    /// Executes a stored pipeline chain (`initial` + optional `final_pipeline`) against a
    /// canonical JSON document. Returns `Ok(true)` when a `drop` processor discarded the document.
    pub fn execute_chain(
        state: &ClusterState,
        initial_id: Option<&str>,
        final_id: Option<&str>,
        doc: &mut IngestDoc,
    ) -> QuorixResult<bool> {
        Self::execute_chain_with_neural(state, initial_id, final_id, doc, None)
    }

    /// Executes a stored pipeline chain (`initial` + optional `final_pipeline`) with an optional
    /// [`NeuralInferenceProvider`] backing `text_embedding`, `text_image_embedding`, and
    /// `sparse_encoding`.
    pub fn execute_chain_with_neural(
        state: &ClusterState,
        initial_id: Option<&str>,
        final_id: Option<&str>,
        doc: &mut IngestDoc,
        neural: Option<&dyn NeuralInferenceProvider>,
    ) -> QuorixResult<bool> {
        let started = std::time::Instant::now();
        let result = Self::execute_chain_inner(state, initial_id, final_id, doc, neural);
        count_ingest(1, usize::from(result.is_err()), started);
        result
    }

    fn execute_chain_inner(
        state: &ClusterState,
        initial_id: Option<&str>,
        final_id: Option<&str>,
        doc: &mut IngestDoc,
        neural: Option<&dyn NeuralInferenceProvider>,
    ) -> QuorixResult<bool> {
        let lookup = |id: &str| Self::load_pipeline(state, id);
        if let Some(pid) = initial_id
            && pid != "_none"
        {
            let pipeline =
                state
                    .ingest_pipeline(pid)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("pipeline with id [{pid}] does not exist"),
                    })?;
            let def = PipelineDef::parse(&pipeline.id, pipeline.definition_json.as_bytes())?;
            let at = std::time::Instant::now();
            let run = execute_pipeline_with_neural(&def, doc, &lookup, neural, false, 0);
            count_pipeline(&pipeline.id, 1, usize::from(run.is_err()), at);
            let _ = run?;
            if doc.dropped {
                return Ok(true);
            }
        }
        if let Some(fid) = final_id
            && fid != "_none"
        {
            let pipeline =
                state
                    .ingest_pipeline(fid)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("pipeline with id [{fid}] does not exist"),
                    })?;
            let def = PipelineDef::parse(&pipeline.id, pipeline.definition_json.as_bytes())?;
            let at = std::time::Instant::now();
            let run = execute_pipeline_with_neural(&def, doc, &lookup, neural, false, 0);
            count_pipeline(&pipeline.id, 1, usize::from(run.is_err()), at);
            let _ = run?;
            if doc.dropped {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Executes a stored pipeline chain across a batch of documents, coalescing `text_embedding`
    /// and `sparse_encoding` steps into batched provider invocations.
    pub fn execute_batch_chain_with_neural(
        state: &ClusterState,
        initial_id: Option<&str>,
        final_id: Option<&str>,
        docs: &mut [IngestDoc],
        neural: Option<&dyn NeuralInferenceProvider>,
    ) -> QuorixResult<Vec<Option<QuorixError>>> {
        let started = std::time::Instant::now();
        let result = Self::execute_batch_inner(state, initial_id, final_id, docs, neural);
        let failed = match &result {
            Ok(errs) => errs.iter().filter(|e| e.is_some()).count(),
            Err(_) => docs.len(),
        };
        count_ingest(docs.len(), failed, started);
        result
    }

    fn execute_batch_inner(
        state: &ClusterState,
        initial_id: Option<&str>,
        final_id: Option<&str>,
        docs: &mut [IngestDoc],
        neural: Option<&dyn NeuralInferenceProvider>,
    ) -> QuorixResult<Vec<Option<QuorixError>>> {
        let lookup = |id: &str| Self::load_pipeline(state, id);
        let mut errors: Vec<Option<QuorixError>> = vec![None; docs.len()];
        for pid_opt in [initial_id, final_id] {
            let Some(pid) = pid_opt.filter(|p| *p != "_none") else {
                continue;
            };
            let pipeline =
                state
                    .ingest_pipeline(pid)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("pipeline with id [{pid}] does not exist"),
                    })?;
            let def = PipelineDef::parse(&pipeline.id, pipeline.definition_json.as_bytes())?;
            let at = std::time::Instant::now();
            let before_failed = errors.iter().filter(|x| x.is_some()).count();
            let stage = execute_pipeline_batch_with_neural_into(
                &def,
                docs,
                &mut errors,
                &lookup,
                neural,
                0,
            );
            let failed = if stage.is_ok() {
                errors
                    .iter()
                    .filter(|x| x.is_some())
                    .count()
                    .saturating_sub(before_failed)
            } else {
                docs.len().saturating_sub(before_failed)
            };
            count_pipeline(&pipeline.id, docs.len(), failed, at);
            stage?;
        }
        Ok(errors)
    }

    /// Simulates `pipeline` over `docs`, returning per-document outcomes and optional verbose trace.
    #[must_use]
    pub fn simulate(
        state: &ClusterState,
        pipeline: &PipelineDef,
        mut docs: Vec<IngestDoc>,
        verbose: bool,
    ) -> Vec<SimulateDocOutcome> {
        let lookup = |id: &str| Self::load_pipeline(state, id);
        let mut results = Vec::with_capacity(docs.len());
        for doc in &mut docs {
            let (traces, result) =
                execute_pipeline_traced(pipeline, doc, &lookup, None, verbose, 0);
            match result {
                Ok(()) => results.push(SimulateDocOutcome {
                    doc: if doc.dropped { None } else { Some(doc.clone()) },
                    error: None,
                    processor_results: traces,
                }),
                Err(err) => results.push(SimulateDocOutcome {
                    doc: None,
                    error: Some(err),
                    processor_results: traces,
                }),
            }
        }
        results
    }
}

/// Extracts `default_pipeline` and `final_pipeline` from a create-index request body into
/// `extra` under canonical `index.default_pipeline` / `index.final_pipeline` keys without
/// allocating a JSON DOM (`sonic_rs::Value` / `serde_json::Value`).
pub fn extract_pipeline_settings(body: &[u8], extra: &mut BTreeMap<String, String>) {
    if body.iter().all(u8::is_ascii_whitespace) {
        return;
    }
    let Ok(IngestValue::Object(root)) = parse_ingest_value(body, true) else {
        return;
    };
    let Some(IngestValue::Object(settings)) = root.get("settings") else {
        return;
    };
    for (raw_key, canon_key) in [
        ("default_pipeline", "index.default_pipeline"),
        ("index.default_pipeline", "index.default_pipeline"),
        ("final_pipeline", "index.final_pipeline"),
        ("index.final_pipeline", "index.final_pipeline"),
    ] {
        if let Some(IngestValue::Str(val)) = settings.get(raw_key) {
            extra.insert(canon_key.to_owned(), val.clone());
        }
    }
    if let Some(IngestValue::Object(index_obj)) = settings.get("index") {
        for (raw_key, canon_key) in [
            ("default_pipeline", "index.default_pipeline"),
            ("final_pipeline", "index.final_pipeline"),
        ] {
            if let Some(IngestValue::Str(val)) = index_obj.get(raw_key) {
                extra.insert(canon_key.to_owned(), val.clone());
            }
        }
    }
}

/// Builds a [`quorix_search::DocTransformFn`] closure applying an ingest pipeline during
/// `_reindex`. Returns `Ok(false)` when a `drop` processor drops the document.
#[must_use]
pub fn make_reindex_doc_transform(
    store: Arc<dyn MetadataStore>,
    pipeline_id: String,
) -> DocTransformFn {
    Arc::new(move |source_doc| {
        let state = store.current_state();
        let mut ingest_doc = IngestDoc::from_json_source(
            source_doc.index.clone(),
            Some(source_doc.id.clone()),
            source_doc.routing.clone(),
            source_doc.source_json.as_bytes(),
        )?;
        let dropped =
            PipelineExecutor::execute_chain(&state, Some(&pipeline_id), None, &mut ingest_doc)?;
        if dropped {
            return Ok(false);
        }
        let new_json = String::from_utf8(ingest_doc.source_to_json_bytes()).map_err(|_| {
            QuorixError::Internal {
                reason: "ingest output was not valid UTF-8".to_owned(),
                caused_by: None,
            }
        })?;
        source_doc.index = ingest_doc.index;
        if let Some(new_id) = ingest_doc.id {
            source_doc.id = new_id;
        }
        source_doc.routing = ingest_doc.routing;
        source_doc.source_json = new_json;
        Ok(true)
    })
}
