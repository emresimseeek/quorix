//! Search pipeline definitions and request/phase-results/response processor execution chain
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero generic JSON DOM (`Value`)
//! allocations on hot execution paths.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use bytes::Bytes;
use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{
    BoolQuery, BoundMode, CombinationTechnique, DEFAULT_LOWER_BOUND_SCORE,
    DEFAULT_RRF_RANK_CONSTANT, DEFAULT_UPPER_BOUND_SCORE, HYBRID_MAX_QUERIES, HybridFusionConfig,
    NormalizationTechnique, Query, RrfParams, ScoreBound, parse_query_dsl_bytes,
    validate_rank_constant, validate_weights,
};
use serde::{Deserialize, Serialize};
use sonic_rs::{JsonContainerTrait, JsonValueMutTrait, JsonValueTrait, LazyValue};

use crate::neural::NeuralInferenceProvider;
use crate::request::{SearchRequest, SortField, SortOrder, SortSpec};
use crate::response::{FieldValue, SearchHitDocument, SearchResponse};

/// Stage of the search pipeline where a processor executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    /// Runs before query execution on [`SearchRequest`].
    RequestProcessors,
    /// Configures phase-level result fusion (e.g. `normalization-processor`, `score-ranker-processor`).
    PhaseResultsProcessors,
    /// Runs after query execution on [`SearchResponse`].
    ResponseProcessors,
}

impl PipelineStage {
    /// Canonical OpenSearch JSON key for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RequestProcessors => "request_processors",
            Self::PhaseResultsProcessors => "phase_results_processors",
            Self::ResponseProcessors => "response_processors",
        }
    }
}

/// Common metadata and failure-handling flags shared across all search processors.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessorCommon {
    /// Optional human-readable processor tag echoed in telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// Optional description of the processor's intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// If `true`, errors thrown by this processor are recorded and skipped.
    #[serde(default)]
    pub ignore_failure: bool,
}

/// Built-in request processors executed before shard query execution.
#[derive(Debug, Clone)]
pub enum RequestProcessor {
    /// Injects/wraps an additional filter clause into `SearchRequest.query`.
    FilterQuery {
        common: ProcessorCommon,
        filter_json: String,
        filter: Box<Query>,
    },
    /// Injects a default sort specification (optionally overriding caller sort).
    Sort {
        common: ProcessorCommon,
        sort: Vec<SortSpec>,
        /// Original JSON of `sort`, so the coordinator can forward it to data nodes.
        sort_json: String,
        override_existing: bool,
    },
    /// Scales `SearchRequest.size` by a factor or overrides it explicitly.
    Oversample {
        common: ProcessorCommon,
        factor: Option<f64>,
        size: Option<usize>,
    },
    /// Explicitly sets `SearchRequest.size`.
    SetSize {
        common: ProcessorCommon,
        size: usize,
    },
    /// Runs a script over the fields of the search source.
    Script {
        common: ProcessorCommon,
        script: crate::pipeline_script::RequestScript,
    },
}

impl RequestProcessor {
    /// OpenSearch processor type identifier.
    #[must_use]
    pub const fn processor_type(&self) -> &'static str {
        match self {
            Self::FilterQuery { .. } => "filter_query",
            Self::Sort { .. } => "sort",
            Self::Oversample { .. } => "oversample",
            Self::SetSize { .. } => "set_size",
            Self::Script { .. } => "script",
        }
    }

    /// Common flags (`tag`, `description`, `ignore_failure`).
    #[must_use]
    pub const fn common(&self) -> &ProcessorCommon {
        match self {
            Self::FilterQuery { common, .. }
            | Self::Sort { common, .. }
            | Self::Oversample { common, .. }
            | Self::SetSize { common, .. }
            | Self::Script { common, .. } => common,
        }
    }
}

/// Built-in phase-results processors configuring hybrid score fusion.
#[derive(Debug, Clone, PartialEq)]
pub enum PhaseResultsProcessor {
    /// OpenSearch `normalization-processor`: per-sub-query normalization + weighted combination.
    NormalizationProcessor {
        common: ProcessorCommon,
        normalization: NormalizationTechnique,
        combination: CombinationTechnique,
        lower_bounds: Option<Vec<ScoreBound>>,
        upper_bounds: Option<Vec<ScoreBound>>,
        rrf_rank_constant: Option<u32>,
    },
    /// OpenSearch `score-ranker-processor`: rank-based Reciprocal Rank Fusion (`rrf`).
    ScoreRankerProcessor {
        common: ProcessorCommon,
        params: RrfParams,
    },
}

impl PhaseResultsProcessor {
    /// OpenSearch processor type identifier.
    #[must_use]
    pub const fn processor_type(&self) -> &'static str {
        match self {
            Self::NormalizationProcessor { .. } => "normalization-processor",
            Self::ScoreRankerProcessor { .. } => "score-ranker-processor",
        }
    }

    /// Common flags (`tag`, `description`, `ignore_failure`).
    #[must_use]
    pub const fn common(&self) -> &ProcessorCommon {
        match self {
            Self::NormalizationProcessor { common, .. }
            | Self::ScoreRankerProcessor { common, .. } => common,
        }
    }

    /// Converts this processor into a [`HybridFusionConfig`] consumed by `LocalSearchCoordinator`.
    #[must_use]
    pub fn to_hybrid_fusion_config(&self) -> HybridFusionConfig {
        match self {
            Self::NormalizationProcessor {
                normalization,
                combination,
                lower_bounds,
                upper_bounds,
                rrf_rank_constant,
                ..
            } => HybridFusionConfig::NormalizationAndCombination {
                normalization: *normalization,
                combination: combination.clone(),
                lower_bounds: lower_bounds.clone(),
                upper_bounds: upper_bounds.clone(),
                rrf_rank_constant: *rrf_rank_constant,
            },
            Self::ScoreRankerProcessor { params, .. } => HybridFusionConfig::Rrf(params.clone()),
        }
    }
}

/// Configuration variants for OpenSearch 3.10 Neural Search `rerank` response processor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RerankKind {
    /// Text-similarity reranking via an ML Commons model (`ml_opensearch`).
    MlOpenSearch {
        model_id: String,
        /// `None` when `context: {}` was supplied (accepted at creation, rejected at search time).
        document_fields: Option<Vec<String>>,
    },
    /// Document-field reranking (`by_field`).
    ByField {
        target_field: String,
        remove_target_field: bool,
        keep_previous_score: bool,
        previous_score_field: String,
    },
}

/// Built-in response processors executed after search hits are collected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseProcessor {
    /// Renames a top-level field inside each hit's `_source` JSON object.
    RenameField {
        common: ProcessorCommon,
        field: String,
        target_field: String,
        ignore_missing: bool,
    },
    /// Truncates `response.hits` to at most `size` documents.
    TruncateHits {
        common: ProcessorCommon,
        /// `None` takes the size the request had before `oversample` enlarged it.
        size: Option<usize>,
        /// Prefix of the `<prefix>.original_size` entry of the request context to read.
        context_prefix: Option<String>,
    },
    /// Sorts an array field of each hit's `_source`.
    Sort {
        common: ProcessorCommon,
        field: String,
        target_field: String,
        descending: bool,
    },
    /// Collapses hits sharing the same field value, keeping the highest-scoring hit per group.
    Collapse {
        common: ProcessorCommon,
        field: String,
    },
    /// OpenSearch 3.10 Neural Search `rerank` response processor.
    Rerank {
        common: ProcessorCommon,
        kind: RerankKind,
    },
    /// OpenSearch 3.10 `retrieval_augmented_generation` response processor.
    RetrievalAugmentedGeneration {
        common: ProcessorCommon,
        model_id: String,
        context_field_list: Vec<String>,
        user_instructions: Option<String>,
        message_limit: Option<usize>,
    },
}

impl ResponseProcessor {
    /// OpenSearch processor type identifier.
    #[must_use]
    pub const fn processor_type(&self) -> &'static str {
        match self {
            Self::RenameField { .. } => "rename_field",
            Self::TruncateHits { .. } => "truncate_hits",
            Self::Sort { .. } => "sort",
            Self::Collapse { .. } => "collapse",
            Self::Rerank { .. } => "rerank",
            Self::RetrievalAugmentedGeneration { .. } => "retrieval_augmented_generation",
        }
    }

    /// Common flags (`tag`, `description`, `ignore_failure`).
    #[must_use]
    pub const fn common(&self) -> &ProcessorCommon {
        match self {
            Self::RenameField { common, .. }
            | Self::TruncateHits { common, .. }
            | Self::Sort { common, .. }
            | Self::Collapse { common, .. }
            | Self::Rerank { common, .. }
            | Self::RetrievalAugmentedGeneration { common, .. } => common,
        }
    }
}

/// Execution telemetry recorded for a single processor invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProcessorTelemetry {
    /// Pipeline stage (`request_processors`, `phase_results_processors`, `response_processors`).
    pub stage: PipelineStage,
    /// Processor type identifier (e.g. `normalization-processor`, `rename_field`).
    pub processor_type: String,
    /// Optional user-defined tag.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// Optional description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Elapsed wall-clock time in nanoseconds.
    pub took_nanos: u64,
    /// Outcome status: `"success"`, `"ignored_failure"`, or `"failed"`.
    pub status: &'static str,
    /// Error message when `status != "success"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregated execution telemetry emitted when `verbose_pipeline=true` or `profile=true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineExecutionTelemetry {
    /// ID of the executed search pipeline.
    pub pipeline_id: String,
    /// Total elapsed time across all processors in nanoseconds.
    pub total_took_nanos: u64,
    /// Per-processor execution results in execution order.
    pub processor_results: Vec<ProcessorTelemetry>,
}

impl PipelineExecutionTelemetry {
    /// Creates an empty telemetry collector for `pipeline_id`.
    #[must_use]
    pub fn new(pipeline_id: impl Into<String>) -> Self {
        Self {
            pipeline_id: pipeline_id.into(),
            total_took_nanos: 0,
            processor_results: Vec::new(),
        }
    }

    fn record(
        &mut self,
        stage: PipelineStage,
        processor_type: &str,
        common: &ProcessorCommon,
        took_nanos: u64,
        status: &'static str,
        error: Option<String>,
    ) {
        self.total_took_nanos = self.total_took_nanos.saturating_add(took_nanos);
        self.processor_results.push(ProcessorTelemetry {
            stage,
            processor_type: processor_type.to_owned(),
            tag: common.tag.clone(),
            description: common.description.clone(),
            took_nanos,
            status,
            error,
        });
    }
}

/// Compiled OpenSearch 3.10.1 search pipeline definition.
#[derive(Debug, Clone)]
pub struct SearchPipelineDefinition {
    /// Unique pipeline identifier.
    pub id: String,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Optional user-specified pipeline version.
    pub version: Option<u32>,
    /// Processors run before query execution.
    pub request_processors: Vec<RequestProcessor>,
    /// Processors configuring hybrid fusion between search phases.
    pub phase_results_processors: Vec<PhaseResultsProcessor>,
    /// Processors run after hits are collected.
    pub response_processors: Vec<ResponseProcessor>,
    /// Canonical raw JSON definition echoed by `GET /_search/pipeline`.
    pub definition_json: String,
}

impl SearchPipelineDefinition {
    /// Parses and validates a search pipeline definition from UTF-8 JSON bytes without
    /// allocating a generic JSON DOM (`sonic_rs::Value` / `serde_json::Value`).
    pub fn parse(id: impl Into<String>, body: &[u8]) -> QuorixResult<Self> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(illegal("search pipeline id must not be empty"));
        }
        let trimmed = body.trim_ascii();
        if trimmed.is_empty() {
            return Err(illegal("search pipeline body must be a JSON object"));
        }
        let definition_json = std::str::from_utf8(trimmed)
            .map_err(|_| parse_err("search pipeline body must be valid UTF-8"))?
            .to_owned();

        let raw: RawPipelineDef<'_> = sonic_rs::serde::from_slice(trimmed)
            .map_err(|e| {
                let text = e.to_string();
                match text
                    .split_once("unknown field `")
                    .and_then(|(_, rest)| rest.split_once('`'))
                {
                    Some((key, _)) => parse_err(format!(
                        "pipeline [{id}] doesn't support one or more provided configuration parameters [{key}]"
                    )),
                    None => parse_err(format!("failed to parse search pipeline [{id}]: {text}")),
                }
            })?;

        let mut request_processors = Vec::with_capacity(raw.request_processors.len());
        for entry in raw.request_processors {
            request_processors.push(parse_request_processor(entry)?);
        }

        let mut phase_results_processors = Vec::with_capacity(raw.phase_results_processors.len());
        for entry in raw.phase_results_processors {
            phase_results_processors.push(parse_phase_results_processor(entry)?);
        }

        let mut response_processors = Vec::with_capacity(raw.response_processors.len());
        for entry in raw.response_processors {
            response_processors.push(parse_response_processor(entry)?);
        }

        Ok(Self {
            id,
            description: raw.description,
            version: raw.version,
            request_processors,
            phase_results_processors,
            response_processors,
            definition_json,
        })
    }

    /// Rewrites safe 1.0.8 defaults and stringified numbers into the explicit form that 1.0.7
    /// parses without changing behavior. Only replaces `definition_json` when a rewrite applies.
    pub fn canonicalize_for_107(&mut self) {
        let Ok(mut root) = sonic_rs::from_str::<sonic_rs::Value>(&self.definition_json) else {
            return;
        };
        let Some(phase_arr) = root
            .as_object_mut()
            .and_then(|obj| obj.get_mut(&"phase_results_processors"))
            .and_then(sonic_rs::Value::as_array_mut)
        else {
            return;
        };
        let mut changed = false;
        for entry in phase_arr.iter_mut() {
            let Some(entry_obj) = entry.as_object_mut() else {
                continue;
            };
            if let Some(cfg) = entry_obj
                .get_mut(&"normalization-processor")
                .and_then(sonic_rs::Value::as_object_mut)
            {
                if let Some(norm) = cfg
                    .get_mut(&"normalization")
                    .and_then(sonic_rs::Value::as_object_mut)
                {
                    if norm.get(&"technique").is_none_or(sonic_rs::Value::is_null) {
                        norm.insert("technique", sonic_rs::Value::from("min_max"));
                        changed = true;
                    }
                    let is_min_max = norm
                        .get(&"technique")
                        .and_then(sonic_rs::Value::as_str)
                        .is_none_or(|t| t == "min_max");
                    if is_min_max
                        && let Some(lbs) = norm
                            .get_mut(&"parameters")
                            .and_then(sonic_rs::Value::as_object_mut)
                            .and_then(|p| p.get_mut(&"lower_bounds"))
                            .and_then(sonic_rs::Value::as_array_mut)
                    {
                        for lb in lbs.iter_mut() {
                            if let Some(lb_obj) = lb.as_object_mut()
                                && let Some(ms) = lb_obj.get(&"min_score")
                            {
                                let replacement = if ms.is_null() {
                                    Some(f64::from(DEFAULT_LOWER_BOUND_SCORE))
                                } else if let Some(s) = ms.as_str() {
                                    if s.trim().is_empty() {
                                        Some(f64::from(DEFAULT_LOWER_BOUND_SCORE))
                                    } else {
                                        s.trim().parse::<f32>().ok().map(f64::from)
                                    }
                                } else {
                                    None
                                };
                                if let Some(num) = replacement
                                    && let Some(val) = sonic_rs::Value::new_f64(num)
                                {
                                    lb_obj.insert("min_score", val);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if let Some(comb) = cfg
                    .get_mut(&"combination")
                    .and_then(sonic_rs::Value::as_object_mut)
                    && comb.get(&"technique").is_none_or(sonic_rs::Value::is_null)
                {
                    comb.insert("technique", sonic_rs::Value::from("arithmetic_mean"));
                    changed = true;
                }
            } else if let Some(cfg) = entry_obj
                .get_mut(&"score-ranker-processor")
                .and_then(sonic_rs::Value::as_object_mut)
            {
                if cfg.get(&"combination").is_none_or(sonic_rs::Value::is_null) {
                    let mut comb = sonic_rs::Object::new();
                    comb.insert("technique", sonic_rs::Value::from("rrf"));
                    cfg.insert("combination", sonic_rs::Value::from(comb));
                    changed = true;
                } else if let Some(comb) = cfg
                    .get_mut(&"combination")
                    .and_then(sonic_rs::Value::as_object_mut)
                {
                    if comb.get(&"technique").is_none_or(sonic_rs::Value::is_null) {
                        comb.insert("technique", sonic_rs::Value::from("rrf"));
                        changed = true;
                    }
                    if let Some(s) = comb.get(&"rank_constant").and_then(sonic_rs::Value::as_str)
                        && let Ok(n) = s.trim().parse::<u64>()
                    {
                        comb.insert("rank_constant", sonic_rs::Value::from(n));
                        changed = true;
                    }
                }
            }
        }
        if changed && let Ok(serialized) = sonic_rs::to_string(&root) {
            self.definition_json = serialized;
        }
    }

    /// Returns a short description if this pipeline uses a 1.0.8-only form that 1.0.7 cannot
    /// parse on startup or state replication.
    #[must_use]
    pub fn requires_108_reason(&self) -> Option<&'static str> {
        for proc in &self.response_processors {
            if let ResponseProcessor::Rerank { kind, .. } = proc {
                match kind {
                    RerankKind::ByField { .. } => {
                        return Some("[rerank] with [by_field]");
                    }
                    RerankKind::MlOpenSearch { model_id, .. } if model_id.trim().is_empty() => {
                        return Some("[rerank] with empty [ml_opensearch.model_id]");
                    }
                    RerankKind::MlOpenSearch { .. } => {}
                }
            }
        }
        let has_zscore = self.phase_results_processors.iter().any(|proc| {
            matches!(
                proc,
                PhaseResultsProcessor::NormalizationProcessor {
                    normalization: NormalizationTechnique::ZScore,
                    ..
                }
            )
        });
        for proc in &self.phase_results_processors {
            if let PhaseResultsProcessor::NormalizationProcessor {
                normalization: NormalizationTechnique::Rrf,
                ..
            } = proc
            {
                return Some("[normalization-processor] with normalization technique [rrf]");
            }
        }
        if has_zscore && zscore_has_107_incompatible_lower_bounds(&self.definition_json) {
            return Some(
                "[normalization-processor] with [z_score] and incompatible [parameters.lower_bounds]",
            );
        }
        None
    }

    /// Executes all `request_processors` in order against `request`.
    pub fn execute_request_processors(
        &self,
        request: &mut SearchRequest,
        mut telemetry: Option<&mut PipelineExecutionTelemetry>,
    ) -> QuorixResult<()> {
        for proc in &self.request_processors {
            let started = Instant::now();
            let res = apply_request_processor(proc, request);
            let elapsed = elapsed_nanos(started);
            match res {
                Ok(()) => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::RequestProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "success",
                            None,
                        );
                    }
                }
                Err(err) if proc.common().ignore_failure => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::RequestProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "ignored_failure",
                            Some(err.to_string()),
                        );
                    }
                }
                Err(err) => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::RequestProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "failed",
                            Some(err.to_string()),
                        );
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Executes all `phase_results_processors` in order against `request`.
    pub fn execute_phase_results_processors(
        &self,
        request: &mut SearchRequest,
        mut telemetry: Option<&mut PipelineExecutionTelemetry>,
    ) -> QuorixResult<()> {
        for proc in &self.phase_results_processors {
            let started = Instant::now();
            request.hybrid_fusion = Some(proc.to_hybrid_fusion_config());
            let elapsed = elapsed_nanos(started);
            if let Some(tel) = telemetry.as_deref_mut() {
                tel.record(
                    PipelineStage::PhaseResultsProcessors,
                    proc.processor_type(),
                    proc.common(),
                    elapsed,
                    "success",
                    None,
                );
            }
        }
        Ok(())
    }

    /// Executes all `response_processors` in order against `response`.
    pub fn execute_response_processors(
        &self,
        response: &mut SearchResponse,
        telemetry: Option<&mut PipelineExecutionTelemetry>,
    ) -> QuorixResult<()> {
        self.execute_response_processors_with_neural(response, None, None, telemetry)
    }

    /// Executes all `response_processors` in order against `response`, supplying optional
    /// `request` context and a [`NeuralInferenceProvider`] for `rerank` and
    /// `retrieval_augmented_generation` processors.
    pub fn execute_response_processors_with_neural(
        &self,
        response: &mut SearchResponse,
        request: Option<&SearchRequest>,
        neural_provider: Option<&dyn NeuralInferenceProvider>,
        mut telemetry: Option<&mut PipelineExecutionTelemetry>,
    ) -> QuorixResult<()> {
        for proc in &self.response_processors {
            let started = Instant::now();
            let res = apply_response_processor(proc, response, request, neural_provider);
            let elapsed = elapsed_nanos(started);
            match res {
                Ok(()) => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::ResponseProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "success",
                            None,
                        );
                    }
                }
                Err(err) if proc.common().ignore_failure => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::ResponseProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "ignored_failure",
                            Some(err.to_string()),
                        );
                    }
                }
                Err(err) => {
                    if let Some(tel) = telemetry.as_deref_mut() {
                        tel.record(
                            PipelineStage::ResponseProcessors,
                            proc.processor_type(),
                            proc.common(),
                            elapsed,
                            "failed",
                            Some(err.to_string()),
                        );
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }
}

fn elapsed_nanos(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

// ---------------------------------------------------------------------------------------------
// Raw deserialization schemas (zero generic JSON DOM)
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPipelineDef<'a> {
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default, borrow)]
    request_processors: Vec<BTreeMap<String, LazyValue<'a>>>,
    #[serde(default, borrow)]
    phase_results_processors: Vec<BTreeMap<String, LazyValue<'a>>>,
    #[serde(default, borrow)]
    response_processors: Vec<BTreeMap<String, LazyValue<'a>>>,
    #[serde(default, rename = "_meta", borrow)]
    _meta: Option<LazyValue<'a>>,
}

fn extract_single_processor<'a>(
    map: &'a BTreeMap<String, LazyValue<'a>>,
    stage: &str,
) -> QuorixResult<(&'a str, &'a str)> {
    if map.len() != 1 {
        return Err(illegal(format!(
            "each entry in [{stage}] must contain exactly one processor object, found {}",
            map.len()
        )));
    }
    let (name, raw) = map.iter().next().expect("len == 1");
    Ok((name.as_str(), raw.as_raw_str()))
}

#[derive(Deserialize)]
struct RawFilterQuery<'a> {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default, borrow)]
    filter: Option<LazyValue<'a>>,
    #[serde(default, borrow)]
    query: Option<LazyValue<'a>>,
}

#[derive(Deserialize)]
struct RawSort<'a> {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(borrow)]
    sort: LazyValue<'a>,
    #[serde(default, rename = "override")]
    override_existing: bool,
}

#[derive(Deserialize)]
struct RawOversample {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default)]
    factor: Option<f64>,
    #[serde(default)]
    sample_factor: Option<f64>,
    #[serde(default)]
    size: Option<usize>,
}

#[derive(Deserialize)]
struct RawScriptProcessor {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    params: BTreeMap<String, quorix_query::ScriptParam>,
}

#[derive(Deserialize)]
struct RawSetSize {
    #[serde(flatten)]
    common: ProcessorCommon,
    size: usize,
}

fn parse_request_processor(
    entry: BTreeMap<String, LazyValue<'_>>,
) -> QuorixResult<RequestProcessor> {
    let (name, cfg_json) = extract_single_processor(&entry, "request_processors")?;
    match name {
        "filter_query" => {
            let raw: RawFilterQuery<'_> = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [filter_query] processor: {e}")))?;
            let filter_raw = raw
                .filter
                .or(raw.query)
                .ok_or_else(|| illegal("[filter_query] requires a [filter] query object"))?;
            let filter_json = filter_raw.as_raw_str().to_owned();
            let filter = Box::new(parse_query_dsl_bytes(filter_json.as_bytes())?);
            Ok(RequestProcessor::FilterQuery {
                common: raw.common,
                filter_json,
                filter,
            })
        }
        "sort" => {
            let raw: RawSort<'_> = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [sort] processor: {e}")))?;
            let sort_json = raw.sort.as_raw_str().to_owned();
            let sort = parse_sort_specs_from_raw(&sort_json)?;
            Ok(RequestProcessor::Sort {
                common: raw.common,
                sort,
                sort_json,
                override_existing: raw.override_existing,
            })
        }
        "oversample" => {
            let raw: RawOversample = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [oversample] processor: {e}")))?;
            let factor = raw.sample_factor.or(raw.factor);
            if let Some(f) = factor
                && (!f.is_finite() || f <= 0.0)
            {
                return Err(illegal(format!(
                    "[oversample.sample_factor] must be finite and > 0.0, got [{f}]"
                )));
            }
            if factor.is_none() && raw.size.is_none() {
                return Err(illegal("[oversample] requires [sample_factor] or [size]"));
            }
            Ok(RequestProcessor::Oversample {
                common: raw.common,
                factor,
                size: raw.size,
            })
        }
        "set_size" => {
            let raw: RawSetSize = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [set_size] processor: {e}")))?;
            Ok(RequestProcessor::SetSize {
                common: raw.common,
                size: raw.size,
            })
        }
        "script" => {
            let raw: RawScriptProcessor = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [script] processor: {e}")))?;
            let Some(source) = raw.source else {
                return Err(illegal(
                    "[script] requires an inline [source]; stored scripts are not available",
                ));
            };
            let mut spec = quorix_query::ScriptSpec::painless(source);
            if let Some(lang) = raw.lang {
                spec.lang = lang;
            }
            for (name, value) in raw.params {
                spec.params.insert(name, value);
            }
            let script = crate::pipeline_script::RequestScript::new(spec)?;
            Ok(RequestProcessor::Script {
                common: raw.common,
                script,
            })
        }
        other => Err(illegal(format!("Invalid processor type {other}"))),
    }
}

fn parse_sort_specs_from_raw(raw_json: &str) -> QuorixResult<Vec<SortSpec>> {
    let trimmed = raw_json.trim_ascii();
    if trimmed.starts_with('[') {
        let items: Vec<LazyValue<'_>> = sonic_rs::serde::from_str(trimmed)
            .map_err(|e| parse_err(format!("invalid [sort] array: {e}")))?;
        let mut specs = Vec::with_capacity(items.len());
        for item in items {
            specs.push(parse_single_sort_spec(item.as_raw_str())?);
        }
        Ok(specs)
    } else {
        Ok(vec![parse_single_sort_spec(trimmed)?])
    }
}

fn parse_single_sort_spec(raw_json: &str) -> QuorixResult<SortSpec> {
    let trimmed = raw_json.trim_ascii();
    if trimmed.starts_with('"') {
        let field: String = sonic_rs::serde::from_str(trimmed)
            .map_err(|e| parse_err(format!("invalid sort field: {e}")))?;
        return Ok(sort_spec_from_name(&field, None));
    }
    let map: BTreeMap<String, LazyValue<'_>> = sonic_rs::serde::from_str(trimmed)
        .map_err(|e| parse_err(format!("invalid sort object: {e}")))?;
    if map.len() != 1 {
        return Err(illegal("each sort object must contain exactly one field"));
    }
    let (field, val) = map.iter().next().expect("len == 1");
    let vtrim = val.as_raw_str().trim_ascii();
    let order = if vtrim.starts_with('"') {
        let dir: String = sonic_rs::serde::from_str(vtrim)
            .map_err(|e| parse_err(format!("invalid sort order: {e}")))?;
        Some(parse_sort_order(&dir)?)
    } else {
        #[derive(Deserialize)]
        struct SortObj {
            #[serde(default)]
            order: Option<String>,
        }
        let obj: SortObj = sonic_rs::serde::from_str(vtrim)
            .map_err(|e| parse_err(format!("invalid sort field options: {e}")))?;
        match obj.order {
            Some(dir) => Some(parse_sort_order(&dir)?),
            None => None,
        }
    };
    Ok(sort_spec_from_name(field, order))
}

fn sort_spec_from_name(name: &str, order: Option<SortOrder>) -> SortSpec {
    let field = match name {
        "_score" => SortField::Score,
        "_doc" => SortField::Doc,
        "_shard_doc" => SortField::ShardDoc,
        other => SortField::Field(other.to_owned()),
    };
    let spec = SortSpec::new(field);
    match order {
        Some(o) => spec.with_order(o),
        None => spec,
    }
}

fn parse_sort_order(dir: &str) -> QuorixResult<SortOrder> {
    if dir.eq_ignore_ascii_case("asc") {
        Ok(SortOrder::Asc)
    } else if dir.eq_ignore_ascii_case("desc") {
        Ok(SortOrder::Desc)
    } else {
        Err(illegal(format!(
            "invalid sort order [{dir}], expected [asc] or [desc]"
        )))
    }
}

#[derive(Deserialize)]
struct RawNormalizationSection<'a> {
    #[serde(default)]
    technique: Option<String>,
    #[serde(default, borrow)]
    parameters: Option<LazyValue<'a>>,
}

#[derive(Deserialize)]
struct RawCombinationSection<'a> {
    #[serde(default)]
    technique: Option<String>,
    #[serde(default, borrow)]
    rank_constant: Option<LazyValue<'a>>,
    #[serde(default, borrow)]
    parameters: Option<LazyValue<'a>>,
}

#[derive(Deserialize)]
struct RawNormalizationProcessor<'a> {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default, borrow)]
    normalization: Option<RawNormalizationSection<'a>>,
    #[serde(default, borrow)]
    combination: Option<RawCombinationSection<'a>>,
}

#[derive(Deserialize)]
struct RawScoreRankerProcessor<'a> {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default, borrow)]
    combination: Option<RawCombinationSection<'a>>,
}

fn zscore_has_107_incompatible_lower_bounds(definition_json: &str) -> bool {
    let Ok(root) = sonic_rs::from_str::<sonic_rs::Value>(definition_json) else {
        return false;
    };
    let Some(arr) = root
        .as_object()
        .and_then(|o| o.get(&"phase_results_processors"))
        .and_then(sonic_rs::Value::as_array)
    else {
        return false;
    };
    for entry in arr.iter() {
        let Some(cfg) = entry
            .as_object()
            .and_then(|o| o.get(&"normalization-processor"))
            .and_then(sonic_rs::Value::as_object)
        else {
            continue;
        };
        let Some(norm) = cfg
            .get(&"normalization")
            .and_then(sonic_rs::Value::as_object)
        else {
            continue;
        };
        if norm.get(&"technique").and_then(sonic_rs::Value::as_str) != Some("z_score") {
            continue;
        }
        let Some(params) = norm.get(&"parameters").and_then(sonic_rs::Value::as_object) else {
            if norm.get(&"parameters").is_some_and(|p| !p.is_null()) {
                return true;
            }
            continue;
        };
        let Some(lbs) = params.get(&"lower_bounds") else {
            continue;
        };
        if lbs.is_null() {
            continue;
        }
        let Some(lb_arr) = lbs.as_array() else {
            return true;
        };
        for item in lb_arr.iter() {
            let Some(item_obj) = item.as_object() else {
                return true;
            };
            if let Some(ms) = item_obj.get(&"min_score")
                && !ms.is_null()
            {
                let Some(n) = ms.as_f64() else {
                    return true;
                };
                if !n.is_finite() {
                    return true;
                }
            }
        }
    }
    false
}

fn parse_raw_json_object<'a>(
    raw: &'a str,
    err_msg: &str,
) -> QuorixResult<BTreeMap<String, LazyValue<'a>>> {
    sonic_rs::serde::from_str(raw.trim_ascii()).map_err(|_| illegal(err_msg))
}

fn parse_bound_score(raw: &str, param_name: &str) -> QuorixResult<f32> {
    let trimmed = raw.trim_ascii();
    let parsed_str: std::borrow::Cow<'_, str> = if trimmed.starts_with('"') {
        let s: String = sonic_rs::serde::from_str(trimmed).map_err(|_| {
            illegal(format!(
                "invalid format for {param_name}: must be a valid float value"
            ))
        })?;
        std::borrow::Cow::Owned(s)
    } else if trimmed == "null" {
        return Ok(if param_name == "min_score" {
            DEFAULT_LOWER_BOUND_SCORE
        } else {
            DEFAULT_UPPER_BOUND_SCORE
        });
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    };
    if parsed_str.is_empty() {
        return Ok(if param_name == "min_score" {
            DEFAULT_LOWER_BOUND_SCORE
        } else {
            DEFAULT_UPPER_BOUND_SCORE
        });
    }
    let val: f32 = parsed_str.parse().map_err(|_| {
        illegal(format!(
            "invalid format for {param_name}: must be a valid float value"
        ))
    })?;
    ScoreBound::validate_score(val, param_name)?;
    Ok(val)
}

fn parse_min_max_bounds(
    raw_val: &str,
    param_name: &str,
    score_param_name: &str,
    default_score: f32,
) -> QuorixResult<Vec<ScoreBound>> {
    let trimmed = raw_val.trim_ascii();
    if !trimmed.starts_with('[') {
        return Err(illegal(format!("{param_name} must be a List")));
    }
    let items: Vec<LazyValue<'_>> = sonic_rs::serde::from_str(trimmed)
        .map_err(|_| illegal(format!("{param_name} must be a List")))?;
    if items.len() > HYBRID_MAX_QUERIES {
        return Err(illegal(format!(
            "{param_name} size {} should be less than or equal to {HYBRID_MAX_QUERIES}",
            items.len()
        )));
    }
    let mut bounds = Vec::with_capacity(items.len());
    for item in items {
        let item_str = item.as_raw_str().trim_ascii();
        if !item_str.starts_with('{') {
            return Err(illegal("each bound must be a map"));
        }
        let map = parse_raw_json_object(item_str, "each bound must be a map")?;
        for k in map.keys() {
            if k != "mode" && k != score_param_name {
                return Err(illegal(
                    "unrecognized parameters in normalization technique",
                ));
            }
        }
        let mode = match map.get("mode") {
            None => BoundMode::Apply,
            Some(v) => {
                let vt = v.as_raw_str().trim_ascii();
                if vt == "null" {
                    BoundMode::Apply
                } else if vt.starts_with('"') {
                    let s: String = sonic_rs::serde::from_str(vt).map_err(|_| {
                        illegal("unrecognized parameters in normalization technique")
                    })?;
                    BoundMode::parse(&s)?
                } else {
                    BoundMode::parse(vt)?
                }
            }
        };
        let score = match map.get(score_param_name) {
            None => default_score,
            Some(v) => parse_bound_score(v.as_raw_str(), score_param_name)?,
        };
        bounds.push(ScoreBound { mode, score });
    }
    Ok(bounds)
}

fn parse_rrf_rank_constant_value(raw: &str) -> QuorixResult<u32> {
    let trimmed = raw.trim_ascii();
    let val_str: std::borrow::Cow<'_, str> = if trimmed.starts_with('"') {
        let s: String = sonic_rs::serde::from_str(trimmed)
            .map_err(|_| illegal("parameter [rank_constant] must be an integer"))?;
        std::borrow::Cow::Owned(s)
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    };
    let parsed: i64 = val_str
        .parse()
        .map_err(|_| illegal("parameter [rank_constant] must be an integer"))?;
    validate_rank_constant(parsed)
}

fn parse_combination_weights(raw_params: Option<&str>) -> QuorixResult<Option<Vec<f64>>> {
    let Some(params_str) = raw_params else {
        return Ok(None);
    };
    let trimmed = params_str.trim_ascii();
    if trimmed == "null" {
        return Ok(None);
    }
    let map = parse_raw_json_object(
        trimmed,
        "provided parameter for combination technique is not supported. supported parameters are [weights]",
    )?;
    if map.is_empty() {
        return Ok(None);
    }
    for k in map.keys() {
        if k != "weights" {
            return Err(illegal(
                "provided parameter for combination technique is not supported. supported parameters are [weights]",
            ));
        }
    }
    let Some(raw_weights) = map.get("weights") else {
        return Ok(None);
    };
    let wt = raw_weights.as_raw_str().trim_ascii();
    if !wt.starts_with('[') {
        return Err(illegal(
            "parameter [weights] must be a collection of numbers",
        ));
    }
    let items: Vec<LazyValue<'_>> = sonic_rs::serde::from_str(wt)
        .map_err(|_| illegal("parameter [weights] must be a collection of numbers"))?;
    let mut weights_f32 = Vec::with_capacity(items.len());
    let mut weights_f64 = Vec::with_capacity(items.len());
    for item in items {
        let s = item.as_raw_str().trim_ascii();
        if s.starts_with('"')
            || s.starts_with('{')
            || s.starts_with('[')
            || s == "true"
            || s == "false"
            || s == "null"
        {
            return Err(illegal(
                "parameter [weights] must be a collection of numbers",
            ));
        }
        let val_f64: f64 = s
            .parse()
            .map_err(|_| illegal("parameter [weights] must be a collection of numbers"))?;
        weights_f32.push(val_f64 as f32);
        weights_f64.push(val_f64);
    }
    validate_weights(&weights_f32)?;
    Ok(Some(weights_f64))
}

fn parse_phase_results_processor(
    entry: BTreeMap<String, LazyValue<'_>>,
) -> QuorixResult<PhaseResultsProcessor> {
    let (name, cfg_json) = extract_single_processor(&entry, "phase_results_processors")?;
    match name {
        "normalization-processor" => {
            let raw: RawNormalizationProcessor<'_> = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [normalization-processor] config: {e}")))?;
            let (normalization, lower_bounds, upper_bounds, rrf_rank_constant) = match raw
                .normalization
            {
                None => (NormalizationTechnique::MinMax, None, None, None),
                Some(norm) => {
                    let tech_name = norm.technique.as_deref().unwrap_or("min_max");
                    let params_str = norm
                        .parameters
                        .as_ref()
                        .map(|p| p.as_raw_str().trim_ascii())
                        .filter(|s| *s != "null");
                    match tech_name {
                        "min_max" => {
                            let mut lbs = None;
                            let mut ubs = None;
                            if let Some(p_str) = params_str {
                                let pmap = parse_raw_json_object(
                                    p_str,
                                    "unrecognized parameters in normalization technique",
                                )?;
                                for (k, v) in &pmap {
                                    match k.as_str() {
                                        "lower_bounds" => {
                                            let vs = v.as_raw_str().trim_ascii();
                                            if vs == "null" {
                                                return Err(illegal("lower_bounds must be a List"));
                                            }
                                            lbs = Some(parse_min_max_bounds(
                                                vs,
                                                "lower_bounds",
                                                "min_score",
                                                DEFAULT_LOWER_BOUND_SCORE,
                                            )?);
                                        }
                                        "upper_bounds" => {
                                            let vs = v.as_raw_str().trim_ascii();
                                            if vs == "null" {
                                                return Err(illegal("upper_bounds must be a List"));
                                            }
                                            ubs = Some(parse_min_max_bounds(
                                                vs,
                                                "upper_bounds",
                                                "max_score",
                                                DEFAULT_UPPER_BOUND_SCORE,
                                            )?);
                                        }
                                        _ => {
                                            return Err(illegal(
                                                "unrecognized parameters in normalization technique",
                                            ));
                                        }
                                    }
                                }
                            }
                            (NormalizationTechnique::MinMax, lbs, ubs, None)
                        }
                        "l2" => {
                            if let Some(p_str) = params_str {
                                let pmap = parse_raw_json_object(
                                    p_str,
                                    "unrecognized parameters in normalization technique",
                                )?;
                                if !pmap.is_empty() {
                                    return Err(illegal(
                                        "unrecognized parameters in normalization technique",
                                    ));
                                }
                            }
                            (NormalizationTechnique::L2, None, None, None)
                        }
                        "z_score" => {
                            // `ScoreNormalizationFactory` ignores parameters for `z_score`.
                            (NormalizationTechnique::ZScore, None, None, None)
                        }
                        "rrf" => {
                            let mut rk = DEFAULT_RRF_RANK_CONSTANT;
                            if let Some(p_str) = params_str {
                                let pmap = parse_raw_json_object(
                                    p_str,
                                    "unrecognized parameters in normalization technique",
                                )?;
                                for (k, v) in &pmap {
                                    if k == "rank_constant" {
                                        rk = parse_rrf_rank_constant_value(v.as_raw_str())?;
                                    } else {
                                        return Err(illegal(
                                            "unrecognized parameters in normalization technique",
                                        ));
                                    }
                                }
                            }
                            (NormalizationTechnique::Rrf, None, None, Some(rk))
                        }
                        _ => {
                            return Err(illegal(
                                "provided normalization technique is not supported",
                            ));
                        }
                    }
                }
            };
            let combination = match raw.combination {
                None => CombinationTechnique::ArithmeticMean { weights: None },
                Some(comb) => {
                    let comb_name = comb.technique.as_deref().unwrap_or("arithmetic_mean");
                    let params_str = comb.parameters.as_ref().map(|p| p.as_raw_str());
                    let weights = match comb_name {
                        "arithmetic_mean" | "geometric_mean" | "harmonic_mean" => {
                            parse_combination_weights(params_str)?
                        }
                        _ => {
                            return Err(illegal("provided combination technique is not supported"));
                        }
                    };
                    if normalization == NormalizationTechnique::ZScore
                        && comb_name != "arithmetic_mean"
                    {
                        return Err(illegal(format!(
                            "provided combination technique {comb_name} is not supported for normalization technique z_score. Supported techniques are: arithmetic_mean"
                        )));
                    }
                    match comb_name {
                        "arithmetic_mean" => CombinationTechnique::ArithmeticMean { weights },
                        "geometric_mean" => CombinationTechnique::GeometricMean { weights },
                        "harmonic_mean" => CombinationTechnique::HarmonicMean { weights },
                        _ => unreachable!(),
                    }
                }
            };
            Ok(PhaseResultsProcessor::NormalizationProcessor {
                common: raw.common,
                normalization,
                combination,
                lower_bounds,
                upper_bounds,
                rrf_rank_constant,
            })
        }
        "score-ranker-processor" => {
            let raw: RawScoreRankerProcessor<'_> = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [score-ranker-processor] config: {e}")))?;
            let (rank_constant, weights) = match raw.combination {
                None => (DEFAULT_RRF_RANK_CONSTANT, None),
                Some(comb) => {
                    let comb_name = comb.technique.as_deref().unwrap_or("rrf");
                    if comb_name != "rrf" {
                        return Err(illegal(format!(
                            "provided combination technique is not supported by [score-ranker-processor], supported technique is [rrf], got [{comb_name}]"
                        )));
                    }
                    let rc = match comb.rank_constant {
                        None => DEFAULT_RRF_RANK_CONSTANT,
                        Some(v) => parse_rrf_rank_constant_value(v.as_raw_str())?,
                    };
                    let weights = parse_combination_weights(
                        comb.parameters.as_ref().map(|p| p.as_raw_str()),
                    )?;
                    (rc, weights)
                }
            };
            Ok(PhaseResultsProcessor::ScoreRankerProcessor {
                common: raw.common,
                params: RrfParams {
                    rank_constant,
                    window_size: None,
                    weights,
                },
            })
        }
        other => Err(illegal(format!("Invalid processor type {other}"))),
    }
}

#[derive(Deserialize)]
struct RawRenameField {
    #[serde(flatten)]
    common: ProcessorCommon,
    field: String,
    target_field: String,
    #[serde(default)]
    ignore_missing: bool,
}

#[derive(Deserialize)]
struct RawTruncateHits {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default)]
    size: Option<usize>,
    #[serde(default)]
    target_size: Option<usize>,
    #[serde(default)]
    max_hits: Option<usize>,
    #[serde(default)]
    context_prefix: Option<String>,
}

#[derive(Deserialize)]
struct RawSortResponse {
    #[serde(flatten)]
    common: ProcessorCommon,
    field: String,
    #[serde(default)]
    target_field: Option<String>,
    #[serde(default)]
    order: Option<String>,
}

#[derive(Deserialize)]
struct RawCollapse {
    #[serde(flatten)]
    common: ProcessorCommon,
    field: String,
}

const DEFAULT_RERANK_MAX_DOC_FIELDS: usize = 50;
const RERANK_MAX_QUERY_PATH_STRLEN: usize = 1000;
const DEFAULT_MAPPING_DEPTH_LIMIT: usize = 20;
const MISSING_RERANK_EXT_REASON: &str = "Cannot invoke \"org.opensearch.neuralsearch.query.ext.RerankSearchExtBuilder.getParams()\" because the return value of \"org.opensearch.neuralsearch.query.ext.RerankSearchExtBuilder.fromExtBuilderList(java.util.List)\" is null";
const MISSING_DOC_CONTEXT_REASON: &str = "No document context found! Perhaps \"context.document_fields\" is missing from the pipeline definition?";

fn typed_err(status: u16, error_type: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::Typed {
        status,
        error_type: error_type.to_owned(),
        reason: reason.into(),
        caused_by: None,
    }
}

fn java_value_type(val: &sonic_rs::Value) -> &'static str {
    if val.is_str() {
        "java.lang.String"
    } else if val.is_i64() || val.is_u64() {
        "java.lang.Integer"
    } else if val.is_f64() {
        "java.lang.Double"
    } else if val.is_boolean() {
        "java.lang.Boolean"
    } else if val.is_array() {
        "java.util.ArrayList"
    } else if val.is_object() {
        "java.util.LinkedHashMap"
    } else {
        "null"
    }
}

fn java_simple_type(val: &sonic_rs::Value) -> &'static str {
    if val.is_str() {
        "String"
    } else if val.is_i64() || val.is_u64() {
        "Integer"
    } else if val.is_f64() {
        "Double"
    } else if val.is_boolean() {
        "Boolean"
    } else if val.is_array() {
        "ArrayList"
    } else if val.is_object() {
        "HashMap"
    } else {
        "Null"
    }
}

fn read_rerank_string_prop(
    map: &sonic_rs::Object,
    field: &str,
    default: Option<&str>,
) -> QuorixResult<String> {
    match map.get(&field) {
        None => match default {
            Some(d) => Ok(d.to_owned()),
            None => Err(parse_err(format!("[{field}] required property is missing"))),
        },
        Some(v) if v.is_null() => match default {
            Some(d) => Ok(d.to_owned()),
            None => Err(parse_err(format!("[{field}] required property is missing"))),
        },
        Some(v) => v.as_str().map(str::to_owned).ok_or_else(|| {
            parse_err(format!(
                "[{field}] property isn't a string, but of type [{}]",
                java_value_type(v)
            ))
        }),
    }
}

fn read_rerank_bool_prop(map: &sonic_rs::Object, field: &str, default: bool) -> QuorixResult<bool> {
    match map.get(&field) {
        None => Ok(default),
        Some(v) if v.is_null() => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| {
            parse_err(format!(
                "[{field}] property isn't a boolean, but of type [{}]",
                java_value_type(v)
            ))
        }),
    }
}

fn parse_rerank_processor(cfg_json: &str) -> QuorixResult<ResponseProcessor> {
    let val: sonic_rs::Value = sonic_rs::from_str(cfg_json)
        .map_err(|e| parse_err(format!("invalid [rerank] processor: {e}")))?;
    let Some(obj) = val.as_object() else {
        return Err(parse_err(
            "[rerank] processor configuration must be an object",
        ));
    };

    let mut common = ProcessorCommon::default();
    if let Some(v) = obj.get(&"tag")
        && !v.is_null()
    {
        common.tag = Some(
            v.as_str()
                .ok_or_else(|| {
                    parse_err(format!(
                        "[tag] property isn't a string, but of type [{}]",
                        java_value_type(v)
                    ))
                })?
                .to_owned(),
        );
    }
    if let Some(v) = obj.get(&"description")
        && !v.is_null()
    {
        common.description = Some(
            v.as_str()
                .ok_or_else(|| {
                    parse_err(format!(
                        "[description] property isn't a string, but of type [{}]",
                        java_value_type(v)
                    ))
                })?
                .to_owned(),
        );
    }
    if let Some(v) = obj.get(&"ignore_failure")
        && !v.is_null()
    {
        common.ignore_failure = v.as_bool().ok_or_else(|| {
            parse_err(format!(
                "[ignore_failure] property isn't a boolean, but of type [{}]",
                java_value_type(v)
            ))
        })?;
    }

    let mut found_types: std::collections::BTreeSet<&'static str> =
        std::collections::BTreeSet::new();
    if obj.get(&"ml_opensearch").is_some() {
        found_types.insert("ml_opensearch");
    }
    if obj.get(&"by_field").is_some() {
        found_types.insert("by_field");
    }
    if found_types.is_empty() {
        return Err(illegal(
            "No rerank type found. Possible rerank types are: [ml_opensearch, by_field]",
        ));
    }
    if found_types.len() > 1 {
        let joined = found_types.into_iter().collect::<Vec<_>>().join(", ");
        return Err(illegal(format!(
            "Multiple rerank types found: [{joined}]. Only one is permitted."
        )));
    }
    let rerank_type = *found_types.iter().next().expect("len == 1");

    // Reject unsupported keys (matching OpenSearch processor config validation).
    let mut unsupported: Vec<String> = Vec::new();
    for (k, _) in obj.iter() {
        let allowed = match rerank_type {
            "ml_opensearch" => matches!(
                k,
                "ml_opensearch" | "context" | "tag" | "description" | "ignore_failure"
            ),
            "by_field" => matches!(k, "by_field" | "tag" | "description" | "ignore_failure"),
            _ => false,
        };
        if !allowed {
            unsupported.push(k.to_owned());
        }
    }

    let kind = match rerank_type {
        "ml_opensearch" => {
            let ctx_val = obj
                .get(&"context")
                .ok_or_else(|| parse_err("[context] required property is missing"))?;
            let Some(ctx_obj) = ctx_val.as_object() else {
                return Err(parse_err(format!(
                    "[context] property isn't a map, but of type [{}]",
                    java_value_type(ctx_val)
                )));
            };
            let mut document_fields: Option<Vec<String>> = None;
            for (k, v) in ctx_obj.iter() {
                if k != "document_fields" {
                    return Err(illegal(format!("unrecognized context field: {k}")));
                }
                let Some(arr) = v.as_array() else {
                    return Err(illegal("document_fields must be a list of field names"));
                };
                if arr.is_empty() {
                    return Err(illegal("document_fields must be nonempty"));
                }
                if arr.len() > DEFAULT_RERANK_MAX_DOC_FIELDS {
                    return Err(illegal(format!(
                        "document_fields must not contain more than {DEFAULT_RERANK_MAX_DOC_FIELDS} fields. Configure by setting plugins.neural_search.reranker_max_document_fields"
                    )));
                }
                let mut fields = Vec::with_capacity(arr.len());
                for item in arr.iter() {
                    if item.is_null() {
                        return Err(typed_err(
                            500,
                            "null_pointer_exception",
                            "document_fields element cannot be null",
                        ));
                    }
                    let Some(s) = item.as_str() else {
                        return Err(typed_err(
                            500,
                            "class_cast_exception",
                            format!(
                                "class {} cannot be cast to class java.lang.String ({} and java.lang.String are in module java.base of loader 'bootstrap')",
                                java_value_type(item),
                                java_value_type(item)
                            ),
                        ));
                    };
                    fields.push(s.to_owned());
                }
                document_fields = Some(fields);
            }
            let ml_val = obj
                .get(&"ml_opensearch")
                .ok_or_else(|| parse_err("[ml_opensearch] required property is missing"))?;
            let Some(ml_obj) = ml_val.as_object() else {
                return Err(parse_err(format!(
                    "[ml_opensearch] property isn't a map, but of type [{}]",
                    java_value_type(ml_val)
                )));
            };
            let model_id = read_rerank_string_prop(ml_obj, "model_id", None)?;
            RerankKind::MlOpenSearch {
                model_id,
                document_fields,
            }
        }
        "by_field" => {
            let bf_val = obj
                .get(&"by_field")
                .ok_or_else(|| parse_err("[by_field] required property is missing"))?;
            let Some(bf_obj) = bf_val.as_object() else {
                return Err(parse_err(format!(
                    "[by_field] property isn't a map, but of type [{}]",
                    java_value_type(bf_val)
                )));
            };
            let target_field = read_rerank_string_prop(bf_obj, "target_field", None)?;
            let remove_target_field = read_rerank_bool_prop(bf_obj, "remove_target_field", false)?;
            let keep_previous_score = read_rerank_bool_prop(bf_obj, "keep_previous_score", false)?;
            let previous_score_field =
                read_rerank_string_prop(bf_obj, "previous_score_field", Some("previous_score"))?;
            RerankKind::ByField {
                target_field,
                remove_target_field,
                keep_previous_score,
                previous_score_field,
            }
        }
        _ => unreachable!(),
    };

    if !unsupported.is_empty() {
        return Err(parse_err(format!(
            "processor [rerank] doesn't support one or more provided configuration parameters: [{}]",
            unsupported.join(", ")
        )));
    }

    Ok(ResponseProcessor::Rerank { common, kind })
}

#[derive(Deserialize)]
struct RawRag {
    #[serde(flatten)]
    common: ProcessorCommon,
    model_id: String,
    #[serde(default)]
    context_field_list: Vec<String>,
    #[serde(default)]
    user_instructions: Option<String>,
    #[serde(default)]
    message_limit: Option<usize>,
}

fn parse_response_processor(
    entry: BTreeMap<String, LazyValue<'_>>,
) -> QuorixResult<ResponseProcessor> {
    let (name, cfg_json) = extract_single_processor(&entry, "response_processors")?;
    match name {
        "rename_field" => {
            let raw: RawRenameField = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [rename_field] processor: {e}")))?;
            if raw.field.is_empty() || raw.target_field.is_empty() {
                return Err(illegal(
                    "[rename_field] requires non-empty [field] and [target_field]",
                ));
            }
            Ok(ResponseProcessor::RenameField {
                common: raw.common,
                field: raw.field,
                target_field: raw.target_field,
                ignore_missing: raw.ignore_missing,
            })
        }
        "truncate_hits" => {
            let raw: RawTruncateHits = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [truncate_hits] processor: {e}")))?;
            Ok(ResponseProcessor::TruncateHits {
                common: raw.common,
                size: raw.target_size.or(raw.size).or(raw.max_hits),
                context_prefix: raw.context_prefix,
            })
        }
        "sort" => {
            let raw: RawSortResponse = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [sort] processor: {e}")))?;
            if raw.field.is_empty() {
                return Err(illegal("[sort] requires a non-empty [field]"));
            }
            let descending = match raw.order.as_deref().map(str::to_ascii_lowercase).as_deref() {
                None | Some("asc") => false,
                Some("desc") => true,
                Some(other) => {
                    return Err(illegal(format!(
                        "Sort direction [{other}] not recognized. Please use [asc] or [desc]"
                    )));
                }
            };
            Ok(ResponseProcessor::Sort {
                target_field: raw.target_field.unwrap_or_else(|| raw.field.clone()),
                field: raw.field,
                common: raw.common,
                descending,
            })
        }
        "collapse" => {
            let raw: RawCollapse = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [collapse] processor: {e}")))?;
            if raw.field.is_empty() {
                return Err(illegal("[collapse] requires non-empty [field]"));
            }
            Ok(ResponseProcessor::Collapse {
                common: raw.common,
                field: raw.field,
            })
        }
        "rerank" => parse_rerank_processor(cfg_json),
        "retrieval_augmented_generation" => {
            let raw: RawRag = sonic_rs::serde::from_str(cfg_json).map_err(|e| {
                parse_err(format!(
                    "invalid [retrieval_augmented_generation] processor: {e}"
                ))
            })?;
            if raw.model_id.trim().is_empty() {
                return Err(illegal(
                    "[retrieval_augmented_generation] requires non-empty [model_id]",
                ));
            }
            Ok(ResponseProcessor::RetrievalAugmentedGeneration {
                common: raw.common,
                model_id: raw.model_id,
                context_field_list: raw.context_field_list,
                user_instructions: raw.user_instructions,
                message_limit: raw.message_limit,
            })
        }
        other => Err(illegal(format!("Invalid processor type {other}"))),
    }
}

// ---------------------------------------------------------------------------------------------
// Processor execution
// ---------------------------------------------------------------------------------------------

fn apply_request_processor(
    proc: &RequestProcessor,
    request: &mut SearchRequest,
) -> QuorixResult<()> {
    match proc {
        RequestProcessor::FilterQuery { filter, .. } => {
            let original = std::mem::replace(
                &mut request.query,
                Query::Bool(BoolQuery {
                    must: Vec::new(),
                    filter: Vec::new(),
                    should: Vec::new(),
                    must_not: Vec::new(),
                    minimum_should_match: None,
                    boost: 1.0,
                }),
            );
            request.query = Query::Bool(BoolQuery {
                must: vec![original],
                filter: vec![(**filter).clone()],
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
            Ok(())
        }
        RequestProcessor::Sort {
            sort,
            override_existing,
            ..
        } => {
            if *override_existing || request.sort.is_empty() {
                request.sort.clone_from(sort);
            }
            Ok(())
        }
        RequestProcessor::Oversample { factor, size, .. } => {
            request.pipeline_original_size.get_or_insert(request.size);
            let new_size = if let Some(s) = size {
                *s
            } else if let Some(f) = factor {
                let scaled = (request.size as f64 * f).ceil();
                if scaled.is_finite() && scaled >= 0.0 {
                    scaled as usize
                } else {
                    request.size
                }
            } else {
                request.size
            };
            request.size = new_size.min(request.max_result_window);
            Ok(())
        }
        RequestProcessor::SetSize { size, .. } => {
            request.size = (*size).min(request.max_result_window);
            Ok(())
        }
        RequestProcessor::Script { script, .. } => script.run(request),
    }
}

fn apply_response_processor(
    proc: &ResponseProcessor,
    response: &mut SearchResponse,
    request: Option<&SearchRequest>,
    neural_provider: Option<&dyn NeuralInferenceProvider>,
) -> QuorixResult<()> {
    match proc {
        ResponseProcessor::RenameField {
            field,
            target_field,
            ignore_missing,
            ..
        } => {
            for hit in &mut response.hits {
                let Some(ref src) = hit.source else {
                    if let Some(values) = hit.fields.remove(field.as_str()) {
                        hit.fields.insert(target_field.clone(), values);
                    } else if !ignore_missing {
                        return Err(illegal(format!(
                            "field [{field}] not present as part of path [{field}]"
                        )));
                    }
                    continue;
                };
                let (updated, found) = rename_top_level_json_field(src, field, target_field)?;
                if !found && !ignore_missing {
                    return Err(illegal(format!(
                        "field [{field}] not present as part of path [{field}]"
                    )));
                }
                if found {
                    hit.source = Some(updated);
                }
            }
            Ok(())
        }
        ResponseProcessor::TruncateHits {
            size,
            context_prefix,
            ..
        } => {
            let target = size
                .or_else(|| {
                    let prefix = context_prefix.as_deref()?;
                    request?.pipeline_source.original_size(prefix)
                })
                .or_else(|| request.and_then(|r| r.pipeline_original_size));
            if let Some(target) = target
                && response.hits.len() > target
            {
                response.hits.truncate(target);
            }
            Ok(())
        }
        ResponseProcessor::Sort {
            field,
            target_field,
            descending,
            ..
        } => {
            for hit in &mut response.hits {
                let Some(ref src) = hit.source else {
                    let Some(values) = hit.fields.get(field.as_str()) else {
                        return Err(illegal(format!("field [{field}] doesn't exist")));
                    };
                    let sorted = sort_field_values(values, *descending, field)?;
                    hit.fields.insert(target_field.clone(), sorted);
                    continue;
                };
                hit.source = Some(sort_source_field(src, field, target_field, *descending)?);
            }
            Ok(())
        }
        ResponseProcessor::Collapse { field, .. } => {
            // Keep the highest-scoring hit per field value (preserving order of the winning hit).
            let hits = std::mem::take(&mut response.hits);
            let mut best_by_key: HashMap<String, (usize, f32)> = HashMap::new();
            let mut kept: Vec<Option<SearchHitDocument>> = Vec::with_capacity(hits.len());

            for hit in hits {
                let key = extract_collapse_key(&hit, field);
                let idx = kept.len();
                let score = hit.score.unwrap_or(f32::NEG_INFINITY);
                if let Some(k) = key {
                    if let Some((prev_idx, prev_score)) = best_by_key.get_mut(&k) {
                        if score > *prev_score {
                            kept[*prev_idx] = None;
                            *prev_idx = idx;
                            *prev_score = score;
                            kept.push(Some(hit));
                        } else {
                            kept.push(None);
                        }
                    } else {
                        best_by_key.insert(k, (idx, score));
                        kept.push(Some(hit));
                    }
                } else {
                    kept.push(Some(hit));
                }
            }

            response.hits = kept.into_iter().flatten().collect();
            Ok(())
        }
        ResponseProcessor::Rerank { kind, .. } => match kind {
            RerankKind::MlOpenSearch {
                model_id,
                document_fields,
            } => {
                // Match RerankProcessor.processResponseAsync: fetch query_context BEFORE checking
                // total_hits == 0, and return early on total_hits == 0 BEFORE document_fields /
                // TextSimilarityInputDataSet validation.
                let resolved_query = resolve_rerank_query_text(request)?;
                if response.total_hits.value == 0 {
                    return Ok(());
                }
                let Some(fields) = document_fields.as_deref() else {
                    return Err(typed_err(
                        500,
                        "illegal_state_exception",
                        MISSING_DOC_CONTEXT_REASON,
                    ));
                };
                if response.hits.is_empty() {
                    return Err(illegal("No text documents were provided"));
                }
                let provider = neural_provider
                    .ok_or_else(|| crate::neural::model_unavailable_error(model_id))?;
                let docs: Vec<String> = response
                    .hits
                    .iter()
                    .map(|hit| collect_document_context(hit, fields))
                    .collect();
                let scores = provider.rerank(model_id, &resolved_query, &docs)?;
                if scores.len() != response.hits.len() {
                    return Err(typed_err(
                        500,
                        "illegal_state_exception",
                        "scores and hits are not the same length",
                    ));
                }
                for (hit, score) in response.hits.iter_mut().zip(scores) {
                    hit.score = Some(score);
                }
                response.hits.sort_by(|a, b| {
                    let sa = a.score.unwrap_or(f32::NEG_INFINITY);
                    let sb = b.score.unwrap_or(f32::NEG_INFINITY);
                    sb.total_cmp(&sa)
                });
                response.max_score = response.hits.first().and_then(|h| h.score);
                Ok(())
            }
            RerankKind::ByField {
                target_field,
                remove_target_field,
                keep_previous_score,
                previous_score_field,
            } => apply_by_field_rerank(
                response,
                target_field,
                *remove_target_field,
                *keep_previous_score,
                previous_score_field,
            ),
        },
        ResponseProcessor::RetrievalAugmentedGeneration {
            model_id,
            context_field_list,
            user_instructions,
            message_limit,
            ..
        } => {
            let provider =
                neural_provider.ok_or_else(|| crate::neural::model_unavailable_error(model_id))?;
            let limit = message_limit.unwrap_or(response.hits.len());
            let context_docs: Vec<String> = response
                .hits
                .iter()
                .take(limit)
                .map(|hit| collect_hit_text(hit, context_field_list))
                .collect();
            let query_text = request
                .and_then(|r| extract_query_text(&r.query))
                .unwrap_or_default();
            let prompt = match user_instructions.as_deref() {
                Some(instr) if !instr.trim().is_empty() && !query_text.is_empty() => {
                    format!("{instr}\nQuestion: {query_text}")
                }
                Some(instr) if !instr.trim().is_empty() => instr.to_owned(),
                _ => query_text,
            };
            let answer = provider.generate_rag(model_id, &prompt, &context_docs)?;
            response.rag_answer = Some(answer);
            Ok(())
        }
    }
}

/// Extracts query text for `ml_opensearch` reranking strictly from `ext.rerank.query_context`,
/// matching OpenSearch `QueryContextSourceFetcher`.
fn resolve_rerank_query_text(request: Option<&SearchRequest>) -> QuorixResult<String> {
    let Some(ext_json) = request.and_then(|r| r.pipeline_source.rerank_ext_json.as_deref()) else {
        return Err(typed_err(
            500,
            "null_pointer_exception",
            MISSING_RERANK_EXT_REASON,
        ));
    };
    let ext_val: sonic_rs::Value = sonic_rs::from_str(ext_json)
        .map_err(|e| parse_err(format!("invalid [ext.rerank]: {e}")))?;
    let Some(params) = ext_val.as_object() else {
        return Err(typed_err(
            500,
            "null_pointer_exception",
            MISSING_RERANK_EXT_REASON,
        ));
    };
    let Some(ctx_val) = params.get(&"query_context") else {
        return Err(illegal("must specify query_context"));
    };
    let Some(ctx_map) = ctx_val.as_object() else {
        return Err(illegal("query_context must be a map"));
    };
    let has_text = ctx_map.get(&"query_text").is_some();
    let has_path = ctx_map.get(&"query_text_path").is_some();
    if has_text {
        if has_path {
            return Err(illegal(
                "Cannot specify both \"query_text\" and \"query_text_path\"",
            ));
        }
        let v = ctx_map.get(&"query_text").expect("checked");
        if v.is_null() {
            return Err(typed_err(
                500,
                "null_pointer_exception",
                "query_text cannot be null",
            ));
        }
        return v.as_str().map(str::to_owned).ok_or_else(|| {
            typed_err(
                500,
                "class_cast_exception",
                format!(
                    "class {} cannot be cast to class java.lang.String ({} and java.lang.String are in module java.base of loader 'bootstrap')",
                    java_value_type(v),
                    java_value_type(v)
                ),
            )
        });
    }
    if has_path {
        let v = ctx_map.get(&"query_text_path").expect("checked");
        let path = if v.is_null() {
            return Err(illegal("query_text_path must point to a string field"));
        } else {
            v.as_str().ok_or_else(|| {
                typed_err(
                    500,
                    "class_cast_exception",
                    format!(
                        "class {} cannot be cast to class java.lang.String ({} and java.lang.String are in module java.base of loader 'bootstrap')",
                        java_value_type(v),
                        java_value_type(v)
                    ),
                )
            })?
        };
        validate_query_text_path(path)?;
        if path.is_empty() {
            return Err(illegal("query_text_path must point to a string field"));
        }
        let source_json = request
            .and_then(|r| r.pipeline_source.search_source_json.as_deref())
            .ok_or_else(|| illegal("query_text_path must point to a string field"))?;
        let mut source_val: sonic_rs::Value = sonic_rs::from_str(source_json)
            .map_err(|_| illegal("query_text_path must point to a string field"))?;
        // Match QueryContextSourceFetcher: params.remove("query_context") runs before requestToMap.
        remove_query_context_from_source(&mut source_val);
        if let Some(q) = source_val.as_object_mut().and_then(|o| o.get_mut(&"query")) {
            normalize_query_shorthand_for_path(q);
        }
        let Some(target) = eval_object_path(&source_val, path) else {
            return Err(illegal("query_text_path must point to a string field"));
        };
        return target
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| illegal("query_text_path must point to a string field"));
    }
    Err(illegal(
        "Must specify either \"query_text\" or \"query_text_path\"",
    ))
}

fn validate_query_text_path(path: &str) -> QuorixResult<()> {
    if path.is_empty() {
        return Ok(());
    }
    if path.len() > RERANK_MAX_QUERY_PATH_STRLEN {
        return Err(illegal(format!(
            "query_text_path exceeded the maximum path length of {RERANK_MAX_QUERY_PATH_STRLEN} characters"
        )));
    }
    let mut parts: Vec<&str> = path.split('.').collect();
    while parts.last() == Some(&"") {
        parts.pop();
    }
    if parts.len() > DEFAULT_MAPPING_DEPTH_LIMIT {
        return Err(illegal(format!(
            "query_text_path exceeded the maximum path length of {DEFAULT_MAPPING_DEPTH_LIMIT} nested fields"
        )));
    }
    Ok(())
}

fn remove_query_context_from_source(root: &mut sonic_rs::Value) {
    if let Some(ext) = root.as_object_mut().and_then(|o| o.get_mut(&"ext"))
        && let Some(rerank) = ext.as_object_mut().and_then(|o| o.get_mut(&"rerank"))
        && let Some(rr_obj) = rerank.as_object_mut()
    {
        rr_obj.remove(&"query_context");
    }
}

/// Normalizes shorthand query clauses (`{"match":{"field":"text"}}`) to OpenSearch's
/// `toXContent` form (`{"match":{"field":{"query":"text"}}}`) so `query_text_path` matches
/// OpenSearch 3.10.1.
fn normalize_query_shorthand_for_path(query: &mut sonic_rs::Value) {
    let Some(obj) = query.as_object_mut() else {
        return;
    };
    for clause in [
        "match",
        "match_phrase",
        "match_phrase_prefix",
        "match_bool_prefix",
    ] {
        if let Some(inner) = obj
            .get_mut(&clause)
            .and_then(JsonValueMutTrait::as_object_mut)
        {
            let string_keys: Vec<(String, String)> = inner
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.to_owned(), s.to_owned())))
                .collect();
            for (k, text) in string_keys {
                let mut wrapped = sonic_rs::Object::new();
                wrapped.insert(&"query", sonic_rs::Value::from(text.as_str()));
                inner.insert(&k, wrapped.into_value());
            }
        }
    }
    if let Some(b) = obj
        .get_mut(&"bool")
        .and_then(JsonValueMutTrait::as_object_mut)
    {
        for part in ["must", "should", "filter", "must_not"] {
            if let Some(v) = b.get_mut(&part) {
                if let Some(arr) = v.as_array_mut() {
                    for item in arr.iter_mut() {
                        normalize_query_shorthand_for_path(item);
                    }
                } else {
                    normalize_query_shorthand_for_path(v);
                }
            }
        }
    }
    if let Some(dm) = obj
        .get_mut(&"dis_max")
        .and_then(JsonValueMutTrait::as_object_mut)
        && let Some(arr) = dm
            .get_mut(&"queries")
            .and_then(JsonValueMutTrait::as_array_mut)
    {
        for item in arr.iter_mut() {
            normalize_query_shorthand_for_path(item);
        }
    }
    if let Some(cs) = obj
        .get_mut(&"constant_score")
        .and_then(JsonValueMutTrait::as_object_mut)
        && let Some(f) = cs.get_mut(&"filter")
    {
        normalize_query_shorthand_for_path(f);
    }
    if let Some(bs) = obj
        .get_mut(&"boosting")
        .and_then(JsonValueMutTrait::as_object_mut)
    {
        if let Some(p) = bs.get_mut(&"positive") {
            normalize_query_shorthand_for_path(p);
        }
        if let Some(n) = bs.get_mut(&"negative") {
            normalize_query_shorthand_for_path(n);
        }
    }
    if let Some(fs) = obj
        .get_mut(&"function_score")
        .and_then(JsonValueMutTrait::as_object_mut)
        && let Some(q) = fs.get_mut(&"query")
    {
        normalize_query_shorthand_for_path(q);
    }
    if let Some(n) = obj
        .get_mut(&"nested")
        .and_then(JsonValueMutTrait::as_object_mut)
        && let Some(q) = n.get_mut(&"query")
    {
        normalize_query_shorthand_for_path(q);
    }
    if let Some(h) = obj
        .get_mut(&"hybrid")
        .and_then(JsonValueMutTrait::as_object_mut)
        && let Some(arr) = h
            .get_mut(&"queries")
            .and_then(JsonValueMutTrait::as_array_mut)
    {
        for item in arr.iter_mut() {
            normalize_query_shorthand_for_path(item);
        }
    }
}

fn eval_object_path<'a>(root: &'a sonic_rs::Value, path: &str) -> Option<&'a sonic_rs::Value> {
    let mut current = root;
    for seg in path.split('.') {
        if let Some(obj) = current.as_object() {
            current = obj.get(&seg)?;
        } else {
            let arr = current.as_array()?;
            let idx = seg.parse::<usize>().ok()?;
            current = arr.get(idx)?;
        }
    }
    Some(current)
}

/// Concatenates configured `document_fields` for a single hit with no separator, matching
/// OpenSearch `DocumentContextSourceFetcher` and `ProcessorUtils.getValueFromSource`.
fn collect_document_context(hit: &SearchHitDocument, fields: &[String]) -> String {
    let mut ctx = String::new();
    let parsed_source: Option<sonic_rs::Value> = hit
        .source
        .as_ref()
        .and_then(|src| sonic_rs::from_slice(src.as_ref()).ok());
    for field in fields {
        if let Some(vals) = hit.fields.get(field.as_str())
            && let Some(first) = vals.first()
        {
            ctx.push_str(&format_field_value_java(first));
            continue;
        }
        if let Some(ref src) = parsed_source
            && let Some(val) = get_value_from_source(src, field)
        {
            ctx.push_str(&format_rerank_doc_value(&val));
        }
    }
    ctx
}

fn format_field_value_java(v: &FieldValue) -> String {
    match v {
        FieldValue::I64(n) => n.to_string(),
        FieldValue::U64(n) => n.to_string(),
        FieldValue::F64(n) => n.to_string(),
        FieldValue::Bool(b) => b.to_string(),
        FieldValue::Keyword(s) => s.clone(),
        FieldValue::GeoPoint { lat, lon } => format!("{{lat={lat}, lon={lon}}}"),
        FieldValue::XyPoint { x, y } => format!("{{x={x}, y={y}}}"),
        FieldValue::Array(_) | FieldValue::Object(_) | FieldValue::Map(_) => {
            sonic_rs::to_string(v).unwrap_or_default()
        }
    }
}

/// Traverses `target_field` using OpenSearch `ProcessorUtils.getValueFromSource` semantics
/// (dot-separated keys, array-of-object projection, and double-wrapping a trailing non-empty
/// list whose first item is a string).
fn get_value_from_source(source: &sonic_rs::Value, target_field: &str) -> Option<sonic_rs::Value> {
    let keys: Vec<&str> = target_field.split('.').collect();
    let mut current = source.clone();
    for (i, key) in keys.iter().enumerate() {
        if let Some(obj) = current.as_object() {
            let next = obj.get(key)?;
            if next.is_null() {
                return None;
            }
            if i == keys.len() - 1
                && let Some(arr) = next.as_array()
                && arr.first().is_some_and(JsonValueTrait::is_str)
            {
                let mut outer = sonic_rs::Array::new();
                outer.push(next.clone());
                return Some(outer.into_value());
            }
            current = next.clone();
        } else {
            let arr = current.as_array()?;
            let mut results = sonic_rs::Array::new();
            for item in arr.iter() {
                if let Some(item_obj) = item.as_object()
                    && let Some(val) = item_obj.get(key)
                    && !val.is_null()
                {
                    results.push(val.clone());
                }
            }
            if results.is_empty() {
                return None;
            }
            current = results.into_value();
        }
    }
    if current.is_null() {
        None
    } else {
        Some(current)
    }
}

fn format_java_value(val: &sonic_rs::Value) -> String {
    if let Some(s) = val.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = val.as_array() {
        let mut out = String::from("[");
        for (i, item) in arr.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format_java_value(item));
        }
        out.push(']');
        return out;
    }
    if let Some(obj) = val.as_object() {
        let mut out = String::from("{");
        for (i, (k, v)) in obj.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(k);
            out.push('=');
            out.push_str(&format_java_value(v));
        }
        out.push('}');
        return out;
    }
    sonic_rs::to_string(val).unwrap_or_default()
}

fn format_rerank_doc_value(val: &sonic_rs::Value) -> String {
    if let Some(arr) = val.as_array() {
        let mut out = String::new();
        for (i, item) in arr.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&format_java_value(item));
        }
        return out;
    }
    format_java_value(val)
}

fn apply_by_field_rerank(
    response: &mut SearchResponse,
    target_field: &str,
    remove_target_field: bool,
    keep_previous_score: bool,
    previous_score_field: &str,
) -> QuorixResult<()> {
    if response.hits.is_empty() {
        return Ok(());
    }
    // Phase 1: validate every hit before mutating any hit (matching validateRerankCriteria).
    let mut parsed_hits: Vec<(sonic_rs::Value, f32)> = Vec::with_capacity(response.hits.len());
    for hit in &response.hits {
        let Some(ref src) = hit.source else {
            return Err(illegal(format!(
                "There is no source field to be able to perform rerank on hit [{}]",
                hit.id
            )));
        };
        let src_val: sonic_rs::Value = sonic_rs::from_slice(src.as_ref())
            .map_err(|e| parse_err(format!("invalid hit _source JSON: {e}")))?;
        if !src_val.is_object() {
            return Err(illegal(format!(
                "The field to rerank by is not found at hit [{}]",
                hit.id
            )));
        }
        let Some(val) = get_value_from_source(&src_val, target_field) else {
            return Err(illegal(format!(
                "The field to rerank by is not found at hit [{}]",
                hit.id
            )));
        };
        let score = parse_rerank_numeric(&val).ok_or_else(|| {
            illegal(format!(
                "The field mapping to rerank by [{}] is not Numerical, instead of type [{}]",
                format_java_value(&val),
                java_simple_type(&val)
            ))
        })?;
        parsed_hits.push((src_val, score));
    }

    // Phase 2: apply keep_previous_score, remove_target_field, and assign new scores.
    for (hit, (mut src_val, score)) in response.hits.iter_mut().zip(parsed_hits) {
        if keep_previous_score && let Some(obj) = src_val.as_object_mut() {
            let prev = match hit.score {
                Some(s) if s.is_finite() => {
                    sonic_rs::Value::new_f64(f64::from(s)).unwrap_or_else(sonic_rs::Value::new_null)
                }
                _ => sonic_rs::Value::new_null(),
            };
            obj.insert(previous_score_field, prev);
        }
        if remove_target_field {
            remove_target_field_from_source(&mut src_val, target_field);
        }
        if keep_previous_score || remove_target_field {
            let bytes = sonic_rs::to_vec(&src_val)
                .map_err(|e| parse_err(format!("cannot serialize hit _source JSON: {e}")))?;
            hit.source = Some(Bytes::from(bytes));
        }
        hit.score = Some(score);
    }

    response.hits.sort_by(|a, b| {
        let sa = a.score.unwrap_or(f32::NEG_INFINITY);
        let sb = b.score.unwrap_or(f32::NEG_INFINITY);
        sb.total_cmp(&sa)
    });
    response.max_score = response.hits.first().and_then(|h| h.score);
    Ok(())
}

fn parse_rerank_numeric(val: &sonic_rs::Value) -> Option<f32> {
    if let Some(n) = val.as_f64() {
        let f = n as f32;
        return f.is_finite().then_some(f);
    }
    if let Some(s) = val.as_str() {
        let n = s.parse::<f64>().ok()?;
        let f = n as f32;
        return f.is_finite().then_some(f);
    }
    None
}

fn remove_target_field_from_source(val: &mut sonic_rs::Value, target_field: &str) {
    let keys: Vec<&str> = target_field.split('.').collect();
    remove_nested_key(val, &keys);
}

fn remove_nested_key(val: &mut sonic_rs::Value, keys: &[&str]) -> bool {
    let Some((&first, rest)) = keys.split_first() else {
        return false;
    };
    let Some(obj) = val.as_object_mut() else {
        return false;
    };
    if rest.is_empty() {
        obj.remove(&first);
        return obj.is_empty();
    }
    let child_empty = obj
        .get_mut(&first)
        .is_some_and(|child| remove_nested_key(child, rest));
    if child_empty {
        obj.remove(&first);
    }
    obj.is_empty()
}

/// Extracts plain text for a hit by concatenating the specified JSON `_source` fields
/// (or the raw `_source` UTF-8 JSON when `fields` is empty).
fn collect_hit_text(hit: &SearchHitDocument, fields: &[String]) -> String {
    let Some(ref src) = hit.source else {
        return String::new();
    };
    if fields.is_empty() {
        return std::str::from_utf8(src.as_ref())
            .unwrap_or_default()
            .to_owned();
    }
    let mut parts = Vec::with_capacity(fields.len());
    for field in fields {
        if let Some(val) = extract_json_field_key(src.as_ref(), field)
            && !val.is_empty()
        {
            parts.push(val);
        }
    }
    parts.join(" ")
}

/// Best-effort extraction of human-readable query text from a parsed [`Query`] AST for the
/// `retrieval_augmented_generation` response processor.
fn extract_query_text(query: &Query) -> Option<String> {
    match query {
        Query::Match(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::MultiMatch(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::MatchPhrase(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::MatchPhrasePrefix(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::QueryString(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::SimpleQueryString(q) if !q.query.is_empty() => Some(q.query.clone()),
        Query::Neural(q) => q.query_text.clone(),
        Query::NeuralSparse(q) => q.query_text.clone(),
        Query::Hybrid(q) => q.queries.iter().find_map(extract_query_text),
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.should)
            .chain(&b.filter)
            .find_map(extract_query_text),
        Query::ConstantScore(cs) => extract_query_text(&cs.filter),
        Query::Boosting(b) => extract_query_text(&b.positive),
        Query::DisMax(dm) => dm.queries.iter().find_map(extract_query_text),
        Query::FunctionScore(fs) => extract_query_text(&fs.query),
        Query::Pinned(p) => extract_query_text(&p.organic),
        Query::Nested(n) => extract_query_text(&n.query),
        Query::Term(t) => match &t.value {
            quorix_query::TermValue::String(s) => Some(s.clone()),
            quorix_query::TermValue::Int(v) => Some(v.to_string()),
            quorix_query::TermValue::Uint(v) => Some(v.to_string()),
            quorix_query::TermValue::Float(v) => Some(v.to_string()),
            quorix_query::TermValue::Bool(v) => Some(v.to_string()),
        },
        _ => None,
    }
}

/// Renames a top-level field in UTF-8 JSON `_source` bytes without allocating a DOM `Value`.
fn rename_top_level_json_field(
    source: &Bytes,
    field: &str,
    target_field: &str,
) -> QuorixResult<(Bytes, bool)> {
    let iter = sonic_rs::to_object_iter(source.as_ref());
    let mut out = Vec::with_capacity(source.len() + target_field.len());
    out.push(b'{');
    let mut first = true;
    let mut found = false;
    for item in iter {
        let (k, v) = item.map_err(|e| parse_err(format!("invalid hit _source JSON: {e}")))?;
        if !first {
            out.push(b',');
        }
        first = false;
        let emit_key = if k.as_ref() == field {
            found = true;
            target_field
        } else {
            k.as_ref()
        };
        write_escaped_json_string(&mut out, emit_key);
        out.push(b':');
        out.extend_from_slice(v.as_raw_str().as_bytes());
    }
    out.push(b'}');
    if !found {
        return Ok((source.clone(), false));
    }
    Ok((Bytes::from(out), true))
}

/// Sorts the values of a stored or doc-value field.
fn sort_field_values(
    values: &[FieldValue],
    descending: bool,
    field: &str,
) -> QuorixResult<Vec<FieldValue>> {
    fn num(v: &FieldValue) -> Option<f64> {
        match v {
            FieldValue::I64(n) => Some(*n as f64),
            FieldValue::U64(n) => Some(*n as f64),
            FieldValue::F64(n) => Some(*n),
            _ => None,
        }
    }
    let mut out = values.to_vec();
    let mut mixed = false;
    out.sort_by(|a, b| {
        let ord = match (num(a), num(b)) {
            (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            _ => match (a, b) {
                (FieldValue::Keyword(x), FieldValue::Keyword(y)) => x.cmp(y),
                _ => {
                    mixed = true;
                    std::cmp::Ordering::Equal
                }
            },
        };
        if descending { ord.reverse() } else { ord }
    });
    if mixed {
        return Err(illegal(format!(
            "field [{field}] contains values that cannot be compared"
        )));
    }
    Ok(out)
}

/// Sorts the array `field` of a `_source` object into `target_field`.
fn sort_source_field(
    source: &Bytes,
    field: &str,
    target_field: &str,
    descending: bool,
) -> QuorixResult<Bytes> {
    let mut entries: Vec<(String, String)> = Vec::new();
    for item in sonic_rs::to_object_iter(source.as_ref()) {
        let (k, v) = item.map_err(|e| parse_err(format!("invalid hit _source JSON: {e}")))?;
        entries.push((k.as_ref().to_owned(), v.as_raw_str().to_owned()));
    }
    let raw = entries
        .iter()
        .find(|(k, _)| k == field)
        .map(|(_, v)| v.as_str())
        .ok_or_else(|| illegal(format!("field [{field}] doesn't exist")))?;
    let mut items: Vec<sonic_rs::Value> =
        sonic_rs::from_str(raw).map_err(|_| illegal(format!("field [{field}] is not a list")))?;
    let mut mixed = false;
    items.sort_by(|a, b| {
        let ord = match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            _ => match (a.as_str(), b.as_str()) {
                (Some(x), Some(y)) => x.cmp(y),
                _ => {
                    mixed = true;
                    std::cmp::Ordering::Equal
                }
            },
        };
        if descending { ord.reverse() } else { ord }
    });
    if mixed {
        return Err(illegal(format!(
            "field [{field}] contains values that cannot be compared"
        )));
    }
    let sorted = sonic_rs::to_string(&items)
        .map_err(|e| parse_err(format!("cannot write the sorted list: {e}")))?;
    match entries.iter_mut().find(|(k, _)| k == target_field) {
        Some(slot) => slot.1 = sorted,
        None => entries.push((target_field.to_owned(), sorted)),
    }
    let mut out = Vec::with_capacity(source.len() + 16);
    out.push(b'{');
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_escaped_json_string(&mut out, k);
        out.push(b':');
        out.extend_from_slice(v.as_bytes());
    }
    out.push(b'}');
    Ok(Bytes::from(out))
}

fn extract_collapse_key(hit: &SearchHitDocument, field: &str) -> Option<String> {
    if let Some(vals) = hit.fields.get(field)
        && let Some(first) = vals.first()
    {
        return Some(match first {
            FieldValue::I64(v) => v.to_string(),
            FieldValue::U64(v) => v.to_string(),
            FieldValue::F64(v) => v.to_string(),
            FieldValue::Bool(v) => v.to_string(),
            FieldValue::Keyword(v) => v.clone(),
            FieldValue::GeoPoint { lat, lon } => format!("{lat},{lon}"),
            FieldValue::XyPoint { x, y } => format!("{x},{y}"),
            FieldValue::Array(_) | FieldValue::Object(_) | FieldValue::Map(_) => {
                sonic_rs::to_string(first).unwrap_or_default()
            }
        });
    }
    let source = hit.source.as_ref()?;
    extract_json_field_key(source.as_ref(), field)
}

fn extract_json_field_key(source: &[u8], field: &str) -> Option<String> {
    let (head, tail) = match field.split_once('.') {
        Some((h, t)) => (h, Some(t)),
        None => (field, None),
    };
    for item in sonic_rs::to_object_iter(source) {
        let (k, v) = item.ok()?;
        if k.as_ref() != head {
            continue;
        }
        if let Some(rest) = tail {
            return extract_json_field_key(v.as_raw_str().as_bytes(), rest);
        }
        if let Some(s) = v.as_str() {
            return Some(s.to_owned());
        }
        let raw = v.as_raw_str();
        if raw == "null" {
            return None;
        }
        return Some(raw.to_owned());
    }
    None
}

fn write_escaped_json_string(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    for b in s.bytes() {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            c if c < 0x20 => {
                out.extend_from_slice(b"\\u00");
                let hex = b"0123456789abcdef";
                out.push(hex[(c >> 4) as usize]);
                out.push(hex[(c & 0x0f) as usize]);
            }
            c => out.push(c),
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod sort_tests {
    use super::*;

    #[test]
    fn sorting_a_source_list_writes_the_target_field() {
        let src = Bytes::from_static(br#"{"a":[3,1,4]}"#);
        let asc = sort_source_field(&src, "a", "b", false).unwrap();
        assert_eq!(asc.as_ref(), br#"{"a":[3,1,4],"b":[1,3,4]}"#);
        let desc = sort_source_field(&src, "a", "a", true).unwrap();
        assert_eq!(desc.as_ref(), br#"{"a":[4,3,1]}"#);
        assert!(sort_source_field(&src, "missing", "b", false).is_err());
        let text = Bytes::from_static(br#"{"a":"x"}"#);
        assert!(sort_source_field(&text, "a", "b", false).is_err());
    }
}
