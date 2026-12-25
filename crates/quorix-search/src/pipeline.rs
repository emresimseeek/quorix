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
    BoolQuery, CombinationTechnique, DEFAULT_RRF_RANK_CONSTANT, HybridFusionConfig,
    NormalizationTechnique, Query, RrfParams, parse_query_dsl_bytes,
};
use serde::{Deserialize, Serialize};
use sonic_rs::{JsonValueTrait, LazyValue};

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
        lower_bound: Option<f64>,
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
                lower_bound,
                ..
            } => HybridFusionConfig::NormalizationAndCombination {
                normalization: *normalization,
                combination: combination.clone(),
                lower_bound: *lower_bound,
            },
            Self::ScoreRankerProcessor { params, .. } => HybridFusionConfig::Rrf(params.clone()),
        }
    }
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
    /// OpenSearch 3.10 Neural Search cross-encoder `rerank` response processor.
    Rerank {
        common: ProcessorCommon,
        model_id: String,
        document_fields: Vec<String>,
        query_text: Option<String>,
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
struct RawNormalizationSection {
    technique: String,
    #[serde(default)]
    parameters: Option<RawNormalizationParams>,
}

#[derive(Deserialize)]
struct RawNormalizationParams {
    #[serde(default)]
    lower_bounds: Option<Vec<RawLowerBound>>,
}

#[derive(Deserialize)]
struct RawLowerBound {
    #[serde(default)]
    min_score: Option<f64>,
}

#[derive(Deserialize)]
struct RawCombinationParams {
    #[serde(default)]
    weights: Option<Vec<f64>>,
    #[serde(default)]
    rank_constant: Option<u32>,
    #[serde(default)]
    window_size: Option<usize>,
}

#[derive(Deserialize)]
struct RawCombinationSection {
    technique: String,
    #[serde(default)]
    parameters: Option<RawCombinationParams>,
}

#[derive(Deserialize)]
struct RawNormalizationProcessor {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default)]
    normalization: Option<RawNormalizationSection>,
    #[serde(default)]
    combination: Option<RawCombinationSection>,
}

#[derive(Deserialize)]
struct RawScoreRankerProcessor {
    #[serde(flatten)]
    common: ProcessorCommon,
    combination: RawCombinationSection,
}

fn validate_weights(weights: Option<&[f64]>) -> QuorixResult<()> {
    let Some(w) = weights else {
        return Ok(());
    };
    if w.is_empty() {
        return Err(illegal(
            "hybrid fusion [weights] must not be empty when specified",
        ));
    }
    let mut sum = 0.0_f64;
    for &val in w {
        if !val.is_finite() || val < 0.0 {
            return Err(illegal(format!(
                "hybrid fusion weights must be finite and non-negative, got [{val}]"
            )));
        }
        sum += val;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(illegal(
            "hybrid fusion weights must sum to a positive finite number",
        ));
    }
    Ok(())
}

fn parse_phase_results_processor(
    entry: BTreeMap<String, LazyValue<'_>>,
) -> QuorixResult<PhaseResultsProcessor> {
    let (name, cfg_json) = extract_single_processor(&entry, "phase_results_processors")?;
    match name {
        "normalization-processor" => {
            let raw: RawNormalizationProcessor = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [normalization-processor] config: {e}")))?;
            let (normalization, lower_bound) = match raw.normalization {
                None => (NormalizationTechnique::MinMax, None),
                Some(norm) => {
                    let tech = match norm.technique.as_str() {
                        "min_max" => NormalizationTechnique::MinMax,
                        "l2" => NormalizationTechnique::L2,
                        "z_score" => NormalizationTechnique::ZScore,
                        other => {
                            return Err(illegal(format!(
                                "unsupported normalization technique [{other}], \
                                 expected one of [min_max, l2, z_score]"
                            )));
                        }
                    };
                    let lb = norm
                        .parameters
                        .and_then(|p| p.lower_bounds)
                        .and_then(|lbs| lbs.into_iter().filter_map(|l| l.min_score).next());
                    if let Some(v) = lb
                        && !v.is_finite()
                    {
                        return Err(illegal(format!(
                            "normalization lower bound [min_score] must be finite, got [{v}]"
                        )));
                    }
                    (tech, lb)
                }
            };
            let combination = match raw.combination {
                None => CombinationTechnique::ArithmeticMean { weights: None },
                Some(comb) => {
                    let weights = comb.parameters.and_then(|p| p.weights);
                    validate_weights(weights.as_deref())?;
                    match comb.technique.as_str() {
                        "arithmetic_mean" => CombinationTechnique::ArithmeticMean { weights },
                        "geometric_mean" => CombinationTechnique::GeometricMean { weights },
                        "harmonic_mean" => CombinationTechnique::HarmonicMean { weights },
                        other => {
                            return Err(illegal(format!(
                                "unsupported combination technique [{other}] in \
                                 [normalization-processor], expected one of \
                                 [arithmetic_mean, geometric_mean, harmonic_mean]"
                            )));
                        }
                    }
                }
            };
            Ok(PhaseResultsProcessor::NormalizationProcessor {
                common: raw.common,
                normalization,
                combination,
                lower_bound,
            })
        }
        "score-ranker-processor" => {
            let raw: RawScoreRankerProcessor = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [score-ranker-processor] config: {e}")))?;
            if raw.combination.technique != "rrf" {
                return Err(illegal(format!(
                    "unsupported combination technique [{}] in [score-ranker-processor], \
                     expected [rrf]",
                    raw.combination.technique
                )));
            }
            let params_raw = raw.combination.parameters.unwrap_or(RawCombinationParams {
                weights: None,
                rank_constant: None,
                window_size: None,
            });
            validate_weights(params_raw.weights.as_deref())?;
            let rank_constant = params_raw
                .rank_constant
                .unwrap_or(DEFAULT_RRF_RANK_CONSTANT);
            if rank_constant == 0 {
                return Err(illegal("RRF [rank_constant] must be >= 1"));
            }
            Ok(PhaseResultsProcessor::ScoreRankerProcessor {
                common: raw.common,
                params: RrfParams {
                    rank_constant,
                    window_size: params_raw.window_size,
                    weights: params_raw.weights,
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

#[derive(Deserialize)]
struct RawRerankMlOpenSearch {
    model_id: String,
}

#[derive(Deserialize)]
struct RawRerankContext {
    #[serde(default)]
    document_fields: Vec<String>,
}

#[derive(Deserialize)]
struct RawRerank {
    #[serde(flatten)]
    common: ProcessorCommon,
    #[serde(default)]
    ml_opensearch: Option<RawRerankMlOpenSearch>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    context: Option<RawRerankContext>,
    #[serde(default)]
    query_text: Option<String>,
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
        "rerank" => {
            let raw: RawRerank = sonic_rs::serde::from_str(cfg_json)
                .map_err(|e| parse_err(format!("invalid [rerank] processor: {e}")))?;
            let model_id = raw
                .ml_opensearch
                .map(|m| m.model_id)
                .or(raw.model_id)
                .ok_or_else(|| {
                    illegal("[rerank] requires [ml_opensearch.model_id] or [model_id]")
                })?;
            if model_id.trim().is_empty() {
                return Err(illegal("[rerank] requires non-empty [model_id]"));
            }
            let document_fields = raw.context.map(|c| c.document_fields).unwrap_or_default();
            Ok(ResponseProcessor::Rerank {
                common: raw.common,
                model_id,
                document_fields,
                query_text: raw.query_text,
            })
        }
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
        ResponseProcessor::Rerank {
            model_id,
            document_fields,
            query_text,
            ..
        } => {
            if response.hits.is_empty() {
                return Ok(());
            }
            let provider = neural_provider.ok_or_else(|| {
                illegal("[rerank] processor requires a configured NeuralInferenceProvider")
            })?;
            let resolved_query = query_text
                .clone()
                .or_else(|| request.and_then(|r| extract_query_text(&r.query)))
                .unwrap_or_default();
            let docs: Vec<String> = response
                .hits
                .iter()
                .map(|hit| collect_hit_text(hit, document_fields))
                .collect();
            let scores = provider.rerank(model_id, &resolved_query, &docs)?;
            if scores.len() != response.hits.len() {
                return Err(illegal(format!(
                    "[rerank] provider returned {} scores for {} hits",
                    scores.len(),
                    response.hits.len()
                )));
            }
            for (hit, score) in response.hits.iter_mut().zip(scores) {
                hit.score = Some(score);
            }
            response.hits.sort_by(|a, b| {
                let sa = a.score.unwrap_or(f32::NEG_INFINITY);
                let sb = b.score.unwrap_or(f32::NEG_INFINITY);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            response.max_score = response.hits.first().and_then(|h| h.score);
            Ok(())
        }
        ResponseProcessor::RetrievalAugmentedGeneration {
            model_id,
            context_field_list,
            user_instructions,
            message_limit,
            ..
        } => {
            let provider = neural_provider.ok_or_else(|| {
                illegal(
                    "[retrieval_augmented_generation] processor requires a configured NeuralInferenceProvider",
                )
            })?;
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

/// Best-effort extraction of human-readable query text from a parsed [`Query`] AST for
/// `rerank` and `retrieval_augmented_generation` response processors.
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
    use sonic_rs::JsonValueTrait;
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
