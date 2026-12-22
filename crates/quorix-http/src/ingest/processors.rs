//! Ingest pipeline model, all 23 core OpenSearch 3.10.1 processors, safe `if` expression
//! evaluator, `ignore_failure`, and `on_failure` handling.
//!
//! Zero `unsafe` and zero `sonic_rs::Value` / `serde_json::Value` DOM allocations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use jiff::Timestamp;
use jiff::civil::{Date, DateTime};
use jiff::tz::TimeZone;
use quorix_common::{QuorixError, QuorixResult};
use quorix_search::NeuralInferenceProvider;
use regex::Regex;

use crate::ingest::doc::{IngestDoc, IngestValue, parse_ingest_value};
use crate::ingest::grok::{GrokFieldType, compile_grok};
use crate::ingest::hash::{md5, murmur3_bytes, sha1, sha256, sha512, to_hex};
use crate::xcontent::base64::encode_base64;

/// Maximum recursive `pipeline` processor nesting depth.
pub const MAX_PIPELINE_DEPTH: usize = 16;

/// Parsed ingest pipeline definition.
#[derive(Debug, Clone)]
pub struct PipelineDef {
    pub id: String,
    pub description: Option<String>,
    pub version: Option<u64>,
    pub processors: Vec<ProcessorConfig>,
    pub on_failure: Vec<ProcessorConfig>,
}

/// Wrapper around a single processor step with common OpenSearch metadata & error handlers.
#[derive(Debug, Clone)]
pub struct ProcessorConfig {
    pub kind_name: String,
    pub tag: Option<String>,
    pub description: Option<String>,
    pub condition: Option<String>,
    pub ignore_failure: bool,
    pub on_failure: Vec<ProcessorConfig>,
    pub raw_params: BTreeMap<String, IngestValue>,
}

impl PipelineDef {
    /// Parses and validates a pipeline definition JSON object.
    pub fn parse(id: impl Into<String>, body: &[u8]) -> QuorixResult<Self> {
        let val = parse_ingest_value(body, false)?;
        let IngestValue::Object(map) = val else {
            return Err(illegal("ingest pipeline body must be a JSON object"));
        };
        let description = match map.get("description") {
            Some(IngestValue::Str(s)) => Some(s.clone()),
            Some(IngestValue::Null) | None => None,
            Some(_) => return Err(illegal("pipeline [description] must be a string")),
        };
        let version = match map.get("version") {
            Some(IngestValue::Int(i)) if *i >= 0 => Some(*i as u64),
            Some(IngestValue::Null) | None => None,
            Some(_) => return Err(illegal("pipeline [version] must be a non-negative integer")),
        };
        let processors = parse_processor_list(map.get("processors"), true)?;
        let on_failure = parse_processor_list(map.get("on_failure"), false)?;

        Ok(Self {
            id: id.into(),
            description,
            version,
            processors,
            on_failure,
        })
    }
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn error_message(err: &QuorixError) -> String {
    match err {
        QuorixError::IllegalArgument { reason } | QuorixError::Parsing { reason, .. } => {
            reason.clone()
        }
        other => other.to_string(),
    }
}

fn parse_processor_list(
    val: Option<&IngestValue>,
    required: bool,
) -> QuorixResult<Vec<ProcessorConfig>> {
    let Some(val) = val else {
        if required {
            return Err(illegal("[processors] property isn't defined"));
        }
        return Ok(Vec::new());
    };
    let IngestValue::Array(items) = val else {
        return Err(illegal("[processors] must be an array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_processor_config(item)?);
    }
    Ok(out)
}

fn parse_processor_config(val: &IngestValue) -> QuorixResult<ProcessorConfig> {
    let IngestValue::Object(outer) = val else {
        return Err(illegal("each processor definition must be a JSON object"));
    };
    if outer.len() != 1 {
        return Err(illegal(
            "each processor object must contain exactly one processor type key",
        ));
    }
    let (kind_name, inner_val) = outer.iter().next().unwrap();
    if !is_supported_processor(kind_name) {
        return Err(illegal(format!(
            "No processor type exists with name [{kind_name}]"
        )));
    }
    let IngestValue::Object(params) = inner_val else {
        return Err(illegal(format!(
            "processor [{kind_name}] configuration must be a JSON object"
        )));
    };
    let tag = params
        .get("tag")
        .and_then(IngestValue::as_str)
        .map(str::to_owned);
    let description = params
        .get("description")
        .and_then(IngestValue::as_str)
        .map(str::to_owned);
    let condition = params
        .get("if")
        .and_then(IngestValue::as_str)
        .map(str::to_owned);
    let ignore_failure = match params.get("ignore_failure") {
        Some(IngestValue::Bool(b)) => *b,
        Some(IngestValue::Null) | None => false,
        Some(_) => return Err(illegal("[ignore_failure] must be a boolean")),
    };
    let on_failure = parse_processor_list(params.get("on_failure"), false)?;
    validate_processor_params(kind_name, params)?;

    Ok(ProcessorConfig {
        kind_name: kind_name.clone(),
        tag,
        description,
        condition,
        ignore_failure,
        on_failure,
        raw_params: params.clone(),
    })
}

/// Returns `true` for all 23 supported core processors.
#[must_use]
pub fn is_supported_processor(name: &str) -> bool {
    matches!(
        name,
        "set"
            | "remove"
            | "rename"
            | "append"
            | "convert"
            | "lowercase"
            | "uppercase"
            | "trim"
            | "split"
            | "join"
            | "gsub"
            | "kv"
            | "dissect"
            | "grok"
            | "date"
            | "json"
            | "dot_expander"
            | "drop"
            | "fail"
            | "foreach"
            | "pipeline"
            | "urldecode"
            | "fingerprint"
            | "script"
            | "text_chunking"
            | "text_embedding"
            | "text_image_embedding"
            | "sparse_encoding"
            | "ip2geo"
    )
}

fn validate_processor_params(
    kind: &str,
    params: &BTreeMap<String, IngestValue>,
) -> QuorixResult<()> {
    match kind {
        "set" => {
            require_str(params, "field", kind)?;
            if !params.contains_key("value") && !params.contains_key("copy_from") {
                return Err(illegal("[set] requires either [value] or [copy_from]"));
            }
        }
        "remove" => {
            if !params.contains_key("field") {
                return Err(illegal("[remove] requires [field]"));
            }
        }
        "rename" => {
            require_str(params, "field", kind)?;
            require_str(params, "target_field", kind)?;
        }
        "append" => {
            require_str(params, "field", kind)?;
            if !params.contains_key("value") {
                return Err(illegal("[append] requires [value]"));
            }
        }
        "convert" => {
            require_str(params, "field", kind)?;
            let ty = require_str(params, "type", kind)?;
            if !matches!(
                ty,
                "integer" | "long" | "float" | "double" | "string" | "boolean" | "auto"
            ) {
                return Err(illegal(format!("unsupported convert type [{ty}]")));
            }
        }
        "lowercase" | "uppercase" | "trim" | "json" | "dot_expander" | "urldecode" => {
            require_str(params, "field", kind)?;
        }
        "split" | "join" => {
            require_str(params, "field", kind)?;
            require_str(params, "separator", kind)?;
        }
        "gsub" => {
            require_str(params, "field", kind)?;
            let pat = require_str(params, "pattern", kind)?;
            let _ = Regex::new(pat)
                .map_err(|e| illegal(format!("[gsub] invalid regex [{pat}]: {e}")))?;
            require_str(params, "replacement", kind)?;
        }
        "kv" => {
            require_str(params, "field", kind)?;
            require_str(params, "field_split", kind)?;
            require_str(params, "value_split", kind)?;
        }
        "dissect" => {
            require_str(params, "field", kind)?;
            require_str(params, "pattern", kind)?;
        }
        "grok" => {
            require_str(params, "field", kind)?;
            let custom = parse_string_map(params.get("pattern_definitions"));
            let patterns = string_list(params.get("patterns"));
            if patterns.is_empty() {
                return Err(illegal("[grok] requires non-empty [patterns] array"));
            }
            for pat in &patterns {
                let _ = compile_grok(pat, &custom)?;
            }
        }
        "date" => {
            require_str(params, "field", kind)?;
            let formats = string_list(params.get("formats"));
            if formats.is_empty() {
                return Err(illegal("[date] requires non-empty [formats] array"));
            }
        }
        "drop" => {}
        "fail" => {
            require_str(params, "message", kind)?;
        }
        "foreach" => {
            require_str(params, "field", kind)?;
            let Some(nested) = params.get("processor") else {
                return Err(illegal("[foreach] requires [processor]"));
            };
            let _ = parse_processor_config(nested)?;
        }
        "pipeline" => {
            require_str(params, "name", kind)?;
        }
        "fingerprint" => {
            if string_list(params.get("fields")).is_empty() {
                return Err(illegal("[fingerprint] requires non-empty [fields] array"));
            }
            if let Some(m) = params.get("method").and_then(IngestValue::as_str) {
                let upper = m.to_ascii_uppercase();
                if !matches!(
                    upper.as_str(),
                    "MD5"
                        | "SHA-1"
                        | "SHA1"
                        | "SHA-256"
                        | "SHA256"
                        | "SHA-512"
                        | "SHA512"
                        | "MURMUR3"
                ) {
                    return Err(illegal(format!("unsupported fingerprint method [{m}]")));
                }
            }
        }
        "script" => {
            let source = require_str(params, "source", kind)?;
            if source.trim().is_empty() {
                return Err(illegal("[script] requires non-empty [source]"));
            }
            if let Some(lang) = params.get("lang").and_then(IngestValue::as_str)
                && !lang.eq_ignore_ascii_case("painless")
            {
                return Err(illegal(format!(
                    "script_lang not supported [{lang}]; only [painless] is supported"
                )));
            }
        }
        "text_chunking" => {
            let fm = parse_string_map(params.get("field_map"));
            if fm.is_empty() {
                return Err(illegal("[text_chunking] requires non-empty [field_map]"));
            }
            if let Some(IngestValue::Object(alg)) = params.get("algorithm") {
                if let Some(IngestValue::Object(fixed)) = alg.get("fixed_token_length") {
                    if let Some(lim) = fixed.get("token_limit").and_then(|v| v.as_f64())
                        && lim < 1.0
                    {
                        return Err(illegal("[text_chunking] token_limit must be >= 1"));
                    }
                    if let Some(ov) = fixed.get("overlap_rate").and_then(|v| v.as_f64())
                        && !(0.0..=0.5).contains(&ov)
                    {
                        return Err(illegal(
                            "[text_chunking] overlap_rate must be in [0.0, 0.5]",
                        ));
                    }
                } else if !alg.contains_key("delimiter") && !alg.is_empty() {
                    let key = alg.keys().next().map(String::as_str).unwrap_or("");
                    return Err(illegal(format!(
                        "unsupported [text_chunking] algorithm [{key}]"
                    )));
                }
            }
        }
        "text_embedding" | "sparse_encoding" => {
            let model_id = require_str(params, "model_id", kind)?;
            if model_id.trim().is_empty() {
                return Err(illegal(format!("[{kind}] requires non-empty [model_id]")));
            }
            let fm = parse_string_map(params.get("field_map"));
            if fm.is_empty() {
                return Err(illegal(format!("[{kind}] requires non-empty [field_map]")));
            }
        }
        "text_image_embedding" => {
            let model_id = require_str(params, "model_id", kind)?;
            if model_id.trim().is_empty() {
                return Err(illegal(
                    "[text_image_embedding] requires non-empty [model_id]",
                ));
            }
            let embedding_field = require_str(params, "embedding", kind)?;
            if embedding_field.trim().is_empty() {
                return Err(illegal(
                    "[text_image_embedding] requires non-empty [embedding] target field",
                ));
            }
            let fm = parse_string_map(params.get("field_map"));
            if !fm.contains_key("text") && !fm.contains_key("image") {
                return Err(illegal(
                    "[text_image_embedding] field_map must contain [text] and/or [image]",
                ));
            }
        }
        "ip2geo" => {
            require_str(params, "field", kind)?;
        }
        _ => {}
    }
    Ok(())
}

fn require_str<'a>(
    params: &'a BTreeMap<String, IngestValue>,
    key: &str,
    proc_name: &str,
) -> QuorixResult<&'a str> {
    params
        .get(key)
        .and_then(IngestValue::as_str)
        .ok_or_else(|| illegal(format!("[{proc_name}] requires string property [{key}]")))
}

fn opt_str<'a>(params: &'a BTreeMap<String, IngestValue>, key: &str) -> Option<&'a str> {
    params.get(key).and_then(IngestValue::as_str)
}

fn opt_bool(params: &BTreeMap<String, IngestValue>, key: &str, default: bool) -> bool {
    params
        .get(key)
        .and_then(|v| match v {
            IngestValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(default)
}

fn string_list(val: Option<&IngestValue>) -> Vec<String> {
    match val {
        Some(IngestValue::Str(s)) => vec![s.clone()],
        Some(IngestValue::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_string_map(val: Option<&IngestValue>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if let Some(IngestValue::Object(map)) = val {
        for (k, v) in map {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_owned());
            }
        }
    }
    out
}

/// Trace entry produced for each executed processor during `_simulate?verbose=true`.
#[derive(Debug, Clone)]
pub struct ProcessorTraceEntry {
    pub processor_type: String,
    pub tag: Option<String>,
    pub description: Option<String>,
    pub doc: Option<IngestDoc>,
    pub error: Option<String>,
    pub status: &'static str,
}

/// Resolver lookup callback for the `pipeline` processor (enables nested pipeline chaining).
pub type PipelineLookup<'a> = &'a dyn Fn(&str) -> Option<PipelineDef>;

/// Executes a parsed [`PipelineDef`] on `doc`, returning optional verbose trace entries.
pub fn execute_pipeline(
    pipeline: &PipelineDef,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    verbose: bool,
    depth: usize,
) -> QuorixResult<Vec<ProcessorTraceEntry>> {
    execute_pipeline_with_neural(pipeline, doc, lookup, None, verbose, depth)
}

/// Executes a parsed [`PipelineDef`] on `doc` with an optional [`NeuralInferenceProvider`]
/// backing `text_embedding`, `text_image_embedding`, and `sparse_encoding`.
pub fn execute_pipeline_with_neural(
    pipeline: &PipelineDef,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    neural: Option<&dyn NeuralInferenceProvider>,
    verbose: bool,
    depth: usize,
) -> QuorixResult<Vec<ProcessorTraceEntry>> {
    if depth > MAX_PIPELINE_DEPTH {
        return Err(illegal(format!(
            "pipeline recursion exceeded maximum depth ({MAX_PIPELINE_DEPTH})"
        )));
    }
    let mut traces = Vec::new();
    for proc_cfg in &pipeline.processors {
        if doc.dropped {
            break;
        }
        if let Some(ref cond) = proc_cfg.condition
            && !eval_if_condition(cond, doc)
        {
            if verbose {
                traces.push(ProcessorTraceEntry {
                    processor_type: proc_cfg.kind_name.clone(),
                    tag: proc_cfg.tag.clone(),
                    description: proc_cfg.description.clone(),
                    doc: Some(doc.clone()),
                    error: None,
                    status: "skipped",
                });
            }
            continue;
        }
        match execute_single_processor(proc_cfg, doc, lookup, neural, depth) {
            Ok(()) => {
                if verbose {
                    traces.push(ProcessorTraceEntry {
                        processor_type: proc_cfg.kind_name.clone(),
                        tag: proc_cfg.tag.clone(),
                        description: proc_cfg.description.clone(),
                        doc: if doc.dropped { None } else { Some(doc.clone()) },
                        error: None,
                        status: "success",
                    });
                }
            }
            Err(err) => {
                let msg = error_message(&err);
                if verbose {
                    traces.push(ProcessorTraceEntry {
                        processor_type: proc_cfg.kind_name.clone(),
                        tag: proc_cfg.tag.clone(),
                        description: proc_cfg.description.clone(),
                        doc: Some(doc.clone()),
                        error: Some(msg.clone()),
                        status: "error",
                    });
                }
                if proc_cfg.ignore_failure {
                    continue;
                }
                if !proc_cfg.on_failure.is_empty() {
                    populate_on_failure_meta(doc, &pipeline.id, proc_cfg, &msg);
                    run_on_failure(
                        &proc_cfg.on_failure,
                        pipeline,
                        doc,
                        lookup,
                        neural,
                        &mut traces,
                        verbose,
                        depth,
                    )?;
                    continue;
                }
                if !pipeline.on_failure.is_empty() {
                    populate_on_failure_meta(doc, &pipeline.id, proc_cfg, &msg);
                    run_on_failure(
                        &pipeline.on_failure,
                        pipeline,
                        doc,
                        lookup,
                        neural,
                        &mut traces,
                        verbose,
                        depth,
                    )?;
                    return Ok(traces);
                }
                return Err(err);
            }
        }
    }
    Ok(traces)
}

/// Executes a parsed [`PipelineDef`] across a batch of documents, coalescing `text_embedding`
/// and `sparse_encoding` processor calls into single batched provider invocations so local
/// `MicroBatchScheduler` queues and remote batch endpoints achieve maximum throughput.
pub fn execute_pipeline_batch_with_neural(
    pipeline: &PipelineDef,
    docs: &mut [IngestDoc],
    lookup: PipelineLookup<'_>,
    neural: Option<&dyn NeuralInferenceProvider>,
    depth: usize,
) -> QuorixResult<Vec<Option<QuorixError>>> {
    if depth > MAX_PIPELINE_DEPTH {
        return Err(illegal(format!(
            "pipeline recursion exceeded maximum depth ({MAX_PIPELINE_DEPTH})"
        )));
    }
    let mut errors: Vec<Option<QuorixError>> = vec![None; docs.len()];
    for proc_cfg in &pipeline.processors {
        match proc_cfg.kind_name.as_str() {
            "text_embedding" if neural.is_some() => {
                let provider = neural.expect("checked is_some");
                if let Err(err) = exec_batch_text_embedding(proc_cfg, docs, &mut errors, provider)
                    && !proc_cfg.ignore_failure
                {
                    for e in &mut errors {
                        if e.is_none() {
                            *e = Some(err.clone());
                        }
                    }
                }
                continue;
            }
            "sparse_encoding" if neural.is_some() => {
                let provider = neural.expect("checked is_some");
                if let Err(err) = exec_batch_sparse_encoding(proc_cfg, docs, &mut errors, provider)
                    && !proc_cfg.ignore_failure
                {
                    for e in &mut errors {
                        if e.is_none() {
                            *e = Some(err.clone());
                        }
                    }
                }
                continue;
            }
            _ => {}
        }

        for (idx, doc) in docs.iter_mut().enumerate() {
            if doc.dropped || errors[idx].is_some() {
                continue;
            }
            if let Some(ref cond) = proc_cfg.condition
                && !eval_if_condition(cond, doc)
            {
                continue;
            }
            if let Err(err) = execute_single_processor(proc_cfg, doc, lookup, neural, depth) {
                let msg = error_message(&err);
                if proc_cfg.ignore_failure {
                    continue;
                }
                let mut dummy_traces = Vec::new();
                if !proc_cfg.on_failure.is_empty() {
                    populate_on_failure_meta(doc, &pipeline.id, proc_cfg, &msg);
                    if let Err(fe) = run_on_failure(
                        &proc_cfg.on_failure,
                        pipeline,
                        doc,
                        lookup,
                        neural,
                        &mut dummy_traces,
                        false,
                        depth,
                    ) {
                        errors[idx] = Some(fe);
                    }
                    continue;
                }
                if !pipeline.on_failure.is_empty() {
                    populate_on_failure_meta(doc, &pipeline.id, proc_cfg, &msg);
                    if let Err(fe) = run_on_failure(
                        &pipeline.on_failure,
                        pipeline,
                        doc,
                        lookup,
                        neural,
                        &mut dummy_traces,
                        false,
                        depth,
                    ) {
                        errors[idx] = Some(fe);
                    }
                    continue;
                }
                errors[idx] = Some(err);
            }
        }
    }
    Ok(errors)
}

fn populate_on_failure_meta(
    doc: &mut IngestDoc,
    pipeline_id: &str,
    proc_cfg: &ProcessorConfig,
    message: &str,
) {
    doc.ingest_meta.insert(
        "on_failure_message".to_owned(),
        IngestValue::Str(message.to_owned()),
    );
    doc.ingest_meta.insert(
        "on_failure_processor_type".to_owned(),
        IngestValue::Str(proc_cfg.kind_name.clone()),
    );
    if let Some(ref tag) = proc_cfg.tag {
        doc.ingest_meta.insert(
            "on_failure_processor_tag".to_owned(),
            IngestValue::Str(tag.clone()),
        );
    }
    doc.ingest_meta.insert(
        "on_failure_pipeline".to_owned(),
        IngestValue::Str(pipeline_id.to_owned()),
    );
}

#[allow(clippy::too_many_arguments)]
fn run_on_failure(
    handlers: &[ProcessorConfig],
    pipeline: &PipelineDef,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    neural: Option<&dyn NeuralInferenceProvider>,
    traces: &mut Vec<ProcessorTraceEntry>,
    verbose: bool,
    depth: usize,
) -> QuorixResult<()> {
    for handler in handlers {
        if doc.dropped {
            break;
        }
        if let Some(ref cond) = handler.condition
            && !eval_if_condition(cond, doc)
        {
            continue;
        }
        match execute_single_processor(handler, doc, lookup, neural, depth) {
            Ok(()) => {
                if verbose {
                    traces.push(ProcessorTraceEntry {
                        processor_type: handler.kind_name.clone(),
                        tag: handler.tag.clone(),
                        description: handler.description.clone(),
                        doc: if doc.dropped { None } else { Some(doc.clone()) },
                        error: None,
                        status: "success",
                    });
                }
            }
            Err(err) => {
                if handler.ignore_failure {
                    continue;
                }
                if !handler.on_failure.is_empty() {
                    let msg = err.to_string();
                    populate_on_failure_meta(doc, &pipeline.id, handler, &msg);
                    run_on_failure(
                        &handler.on_failure,
                        pipeline,
                        doc,
                        lookup,
                        neural,
                        traces,
                        verbose,
                        depth,
                    )?;
                    continue;
                }
                return Err(err);
            }
        }
    }
    Ok(())
}

fn execute_single_processor(
    cfg: &ProcessorConfig,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    neural: Option<&dyn NeuralInferenceProvider>,
    depth: usize,
) -> QuorixResult<()> {
    let p = &cfg.raw_params;
    match cfg.kind_name.as_str() {
        "set" => proc_set(p, doc),
        "remove" => proc_remove(p, doc),
        "rename" => proc_rename(p, doc),
        "append" => proc_append(p, doc),
        "convert" => proc_convert(p, doc),
        "lowercase" => proc_case(p, doc, CaseOp::Lower),
        "uppercase" => proc_case(p, doc, CaseOp::Upper),
        "trim" => proc_case(p, doc, CaseOp::Trim),
        "split" => proc_split(p, doc),
        "join" => proc_join(p, doc),
        "gsub" => proc_gsub(p, doc),
        "kv" => proc_kv(p, doc),
        "dissect" => proc_dissect(p, doc),
        "grok" => proc_grok(p, doc),
        "date" => proc_date(p, doc),
        "json" => proc_json(p, doc),
        "dot_expander" => proc_dot_expander(p, doc),
        "drop" => {
            doc.dropped = true;
            Ok(())
        }
        "fail" => {
            let msg = doc.render_template(require_str(p, "message", "fail")?);
            Err(illegal(msg))
        }
        "foreach" => proc_foreach(p, doc, lookup, depth),
        "pipeline" => proc_pipeline(p, doc, lookup, depth),
        "urldecode" => proc_urldecode(p, doc),
        "fingerprint" => proc_fingerprint(p, doc),
        "script" => proc_script(p, doc),
        "text_chunking" => proc_text_chunking(p, doc),
        "text_embedding" => proc_text_embedding(p, doc, neural),
        "text_image_embedding" => proc_text_image_embedding(p, doc, neural),
        "sparse_encoding" => proc_sparse_encoding(p, doc, neural),
        "ip2geo" => proc_ip2geo(p, doc),
        other => Err(illegal(format!(
            "No processor type exists with name [{other}]"
        ))),
    }
}

fn proc_ip2geo(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = require_str(p, "field", "ip2geo")?;
    let target_field = opt_str(p, "target_field").unwrap_or("ip2geo");
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let _datasource = opt_str(p, "datasource").unwrap_or("default");
    let properties = string_list(p.get("properties"));

    let Some(val) = doc.get_field_owned(field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!(
            "field [{field}] not present as part of path"
        )));
    };
    let Some(ip_str) = val.as_str() else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!(
            "[ip2geo] field [{field}] must be a string IP address"
        )));
    };

    #[cfg(feature = "plugin-geo")]
    {
        static DEFAULT_IP2GEO: std::sync::OnceLock<quorix_plugins::Ip2GeoTable> =
            std::sync::OnceLock::new();
        let table = DEFAULT_IP2GEO.get_or_init(quorix_plugins::Ip2GeoTable::with_builtin_sample);
        if let Some(rec) = table.lookup_str(ip_str) {
            let include =
                |name: &str| properties.is_empty() || properties.iter().any(|x| x == name);
            let mut out = BTreeMap::new();
            if include("country_iso_code")
                && let Some(ref v) = rec.country_iso_code
            {
                out.insert("country_iso_code".to_owned(), IngestValue::Str(v.clone()));
            }
            if include("country_name")
                && let Some(ref v) = rec.country_name
            {
                out.insert("country_name".to_owned(), IngestValue::Str(v.clone()));
            }
            if include("city_name")
                && let Some(ref v) = rec.city_name
            {
                out.insert("city_name".to_owned(), IngestValue::Str(v.clone()));
            }
            if include("continent_name")
                && let Some(ref v) = rec.continent_name
            {
                out.insert("continent_name".to_owned(), IngestValue::Str(v.clone()));
            }
            if include("location")
                && let Some((lat, lon)) = rec.location
            {
                let mut loc = BTreeMap::new();
                loc.insert("lat".to_owned(), IngestValue::Float(lat));
                loc.insert("lon".to_owned(), IngestValue::Float(lon));
                out.insert("location".to_owned(), IngestValue::Object(loc));
            }
            if include("time_zone")
                && let Some(ref v) = rec.time_zone
            {
                out.insert("time_zone".to_owned(), IngestValue::Str(v.clone()));
            }
            if include("asn")
                && let Some(asn) = rec.asn
            {
                out.insert("asn".to_owned(), IngestValue::Int(i64::from(asn)));
            }
            if include("org")
                && let Some(ref v) = rec.org
            {
                out.insert("org".to_owned(), IngestValue::Str(v.clone()));
            }
            if !out.is_empty() {
                doc.set_field(target_field, IngestValue::Object(out))?;
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "plugin-geo"))]
    {
        let _ = (target_field, properties, ip_str);
        Ok(())
    }
}

fn proc_text_chunking(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field_map = parse_string_map(p.get("field_map"));
    let (token_limit, overlap_rate, delimiter) = parse_chunking_algorithm(p.get("algorithm"));
    for (src_field, dst_field) in field_map {
        let Some(val) = doc.get_field_owned(&src_field) else {
            continue;
        };
        let Some(text) = val.as_str() else {
            continue;
        };
        let chunks = if let Some(ref delim) = delimiter {
            text.split(delim.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| IngestValue::Str(s.to_owned()))
                .collect()
        } else {
            chunk_fixed_tokens(text, token_limit, overlap_rate)
                .into_iter()
                .map(IngestValue::Str)
                .collect()
        };
        doc.set_field(&dst_field, IngestValue::Array(chunks))?;
    }
    Ok(())
}

fn parse_chunking_algorithm(val: Option<&IngestValue>) -> (usize, f64, Option<String>) {
    let Some(IngestValue::Object(alg)) = val else {
        return (100, 0.0, None);
    };
    if let Some(IngestValue::Object(fixed)) = alg.get("fixed_token_length") {
        let limit = fixed
            .get("token_limit")
            .and_then(|v| v.as_f64())
            .map_or(100, |f| (f as usize).max(1));
        let overlap = fixed
            .get("overlap_rate")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .clamp(0.0, 0.5);
        return (limit, overlap, None);
    }
    if let Some(IngestValue::Object(delim_obj)) = alg.get("delimiter") {
        let delim = delim_obj
            .get("delimiter")
            .and_then(IngestValue::as_str)
            .unwrap_or("\n\n")
            .to_owned();
        return (0, 0.0, Some(delim));
    }
    (100, 0.0, None)
}

fn chunk_fixed_tokens(text: &str, token_limit: usize, overlap_rate: f64) -> Vec<String> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let limit = token_limit.max(1);
    if tokens.len() <= limit {
        return vec![tokens.join(" ")];
    }
    let overlap = ((limit as f64) * overlap_rate).floor() as usize;
    let step = limit.saturating_sub(overlap).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < tokens.len() {
        let end = (start + limit).min(tokens.len());
        chunks.push(tokens[start..end].join(" "));
        if end == tokens.len() {
            break;
        }
        start += step;
    }
    chunks
}

fn proc_text_embedding(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    neural: Option<&dyn NeuralInferenceProvider>,
) -> QuorixResult<()> {
    let provider = neural.ok_or_else(|| {
        illegal("[text_embedding] processor requires a configured NeuralInferenceProvider")
    })?;
    let model_id = require_str(p, "model_id", "text_embedding")?;
    let field_map = parse_string_map(p.get("field_map"));
    for (src_field, dst_field) in field_map {
        let Some(val) = doc.get_field_owned(&src_field) else {
            continue;
        };
        match val {
            IngestValue::Str(s) => {
                let mut vecs = provider.embed_dense(model_id, &[s])?;
                let vec = vecs.pop().ok_or_else(|| {
                    illegal("[text_embedding] provider returned empty embedding batch")
                })?;
                doc.set_field(&dst_field, float_vec_to_ingest(vec))?;
            }
            IngestValue::Array(items) => {
                let texts: Vec<String> = items
                    .into_iter()
                    .filter_map(|it| match it {
                        IngestValue::Str(s) => Some(s),
                        _ => None,
                    })
                    .collect();
                if texts.is_empty() {
                    continue;
                }
                let vecs = provider.embed_dense(model_id, &texts)?;
                let arr: Vec<IngestValue> = vecs.into_iter().map(float_vec_to_ingest).collect();
                doc.set_field(&dst_field, IngestValue::Array(arr))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn exec_batch_text_embedding(
    cfg: &ProcessorConfig,
    docs: &mut [IngestDoc],
    errors: &mut [Option<QuorixError>],
    provider: &dyn NeuralInferenceProvider,
) -> QuorixResult<()> {
    let p = &cfg.raw_params;
    let model_id = require_str(p, "model_id", "text_embedding")?;
    let field_map = parse_string_map(p.get("field_map"));

    struct Slot {
        doc_idx: usize,
        dst_field: String,
        start: usize,
        count: usize,
        is_array: bool,
    }

    let mut texts: Vec<String> = Vec::new();
    let mut slots: Vec<Slot> = Vec::new();

    for (doc_idx, doc) in docs.iter().enumerate() {
        if doc.dropped || errors[doc_idx].is_some() {
            continue;
        }
        if let Some(ref cond) = cfg.condition
            && !eval_if_condition(cond, doc)
        {
            continue;
        }
        for (src_field, dst_field) in &field_map {
            let Some(val) = doc.get_field_owned(src_field) else {
                continue;
            };
            match val {
                IngestValue::Str(s) => {
                    let start = texts.len();
                    texts.push(s);
                    slots.push(Slot {
                        doc_idx,
                        dst_field: dst_field.clone(),
                        start,
                        count: 1,
                        is_array: false,
                    });
                }
                IngestValue::Array(items) => {
                    let start = texts.len();
                    for it in items {
                        if let IngestValue::Str(s) = it {
                            texts.push(s);
                        }
                    }
                    let count = texts.len() - start;
                    if count > 0 {
                        slots.push(Slot {
                            doc_idx,
                            dst_field: dst_field.clone(),
                            start,
                            count,
                            is_array: true,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    if texts.is_empty() {
        return Ok(());
    }

    let all_vecs = provider.embed_dense(model_id, &texts)?;
    if all_vecs.len() != texts.len() {
        return Err(illegal(format!(
            "[text_embedding] provider returned {} embeddings for {} inputs",
            all_vecs.len(),
            texts.len()
        )));
    }
    let mut opt_vecs: Vec<Option<Vec<f32>>> = all_vecs.into_iter().map(Some).collect();

    for slot in slots {
        let doc = &mut docs[slot.doc_idx];
        if slot.is_array {
            let mut arr = Vec::with_capacity(slot.count);
            for slot_vec in opt_vecs.iter_mut().skip(slot.start).take(slot.count) {
                if let Some(v) = slot_vec.take() {
                    arr.push(float_vec_to_ingest(v));
                }
            }
            if let Err(err) = doc.set_field(&slot.dst_field, IngestValue::Array(arr))
                && !cfg.ignore_failure
            {
                errors[slot.doc_idx] = Some(err);
            }
        } else if let Some(v) = opt_vecs[slot.start].take()
            && let Err(err) = doc.set_field(&slot.dst_field, float_vec_to_ingest(v))
            && !cfg.ignore_failure
        {
            errors[slot.doc_idx] = Some(err);
        }
    }
    Ok(())
}

fn proc_text_image_embedding(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    neural: Option<&dyn NeuralInferenceProvider>,
) -> QuorixResult<()> {
    let provider = neural.ok_or_else(|| {
        illegal("[text_image_embedding] processor requires a configured NeuralInferenceProvider")
    })?;
    let model_id = require_str(p, "model_id", "text_image_embedding")?;
    let target_field = require_str(p, "embedding", "text_image_embedding")?;
    let field_map = parse_string_map(p.get("field_map"));
    let text_val = field_map
        .get("text")
        .and_then(|f| doc.get_field_owned(f))
        .and_then(|v| v.as_str().map(str::to_owned));
    let image_val = field_map
        .get("image")
        .and_then(|f| doc.get_field_owned(f))
        .and_then(|v| v.as_str().map(str::to_owned));
    if text_val.is_none() && image_val.is_none() {
        return Err(illegal(
            "[text_image_embedding] document missing mapped [text] and [image] fields",
        ));
    }
    let vec = provider.embed_text_image(model_id, text_val.as_deref(), image_val.as_deref())?;
    doc.set_field(target_field, float_vec_to_ingest(vec))
}

fn proc_sparse_encoding(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    neural: Option<&dyn NeuralInferenceProvider>,
) -> QuorixResult<()> {
    let provider = neural.ok_or_else(|| {
        illegal("[sparse_encoding] processor requires a configured NeuralInferenceProvider")
    })?;
    let model_id = require_str(p, "model_id", "sparse_encoding")?;
    let field_map = parse_string_map(p.get("field_map"));
    let prune_type = opt_str(p, "prune_type");
    let prune_ratio = p.get("prune_ratio").and_then(|v| v.as_f64());

    for (src_field, dst_field) in field_map {
        let Some(val) = doc.get_field_owned(&src_field) else {
            continue;
        };
        match val {
            IngestValue::Str(s) => {
                let mut maps = provider.encode_sparse(model_id, &[s])?;
                let map = maps.pop().ok_or_else(|| {
                    illegal("[sparse_encoding] provider returned empty sparse batch")
                })?;
                let pruned = prune_sparse_map(map, prune_type, prune_ratio);
                doc.set_field(&dst_field, sparse_map_to_ingest(pruned))?;
            }
            IngestValue::Array(items) => {
                let texts: Vec<String> = items
                    .into_iter()
                    .filter_map(|it| match it {
                        IngestValue::Str(s) => Some(s),
                        _ => None,
                    })
                    .collect();
                if texts.is_empty() {
                    continue;
                }
                let maps = provider.encode_sparse(model_id, &texts)?;
                let arr: Vec<IngestValue> = maps
                    .into_iter()
                    .map(|m| sparse_map_to_ingest(prune_sparse_map(m, prune_type, prune_ratio)))
                    .collect();
                doc.set_field(&dst_field, IngestValue::Array(arr))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn exec_batch_sparse_encoding(
    cfg: &ProcessorConfig,
    docs: &mut [IngestDoc],
    errors: &mut [Option<QuorixError>],
    provider: &dyn NeuralInferenceProvider,
) -> QuorixResult<()> {
    let p = &cfg.raw_params;
    let model_id = require_str(p, "model_id", "sparse_encoding")?;
    let field_map = parse_string_map(p.get("field_map"));
    let prune_type = opt_str(p, "prune_type");
    let prune_ratio = p.get("prune_ratio").and_then(|v| v.as_f64());

    struct Slot {
        doc_idx: usize,
        dst_field: String,
        start: usize,
        count: usize,
        is_array: bool,
    }

    let mut texts: Vec<String> = Vec::new();
    let mut slots: Vec<Slot> = Vec::new();

    for (doc_idx, doc) in docs.iter().enumerate() {
        if doc.dropped || errors[doc_idx].is_some() {
            continue;
        }
        if let Some(ref cond) = cfg.condition
            && !eval_if_condition(cond, doc)
        {
            continue;
        }
        for (src_field, dst_field) in &field_map {
            let Some(val) = doc.get_field_owned(src_field) else {
                continue;
            };
            match val {
                IngestValue::Str(s) => {
                    let start = texts.len();
                    texts.push(s);
                    slots.push(Slot {
                        doc_idx,
                        dst_field: dst_field.clone(),
                        start,
                        count: 1,
                        is_array: false,
                    });
                }
                IngestValue::Array(items) => {
                    let start = texts.len();
                    for it in items {
                        if let IngestValue::Str(s) = it {
                            texts.push(s);
                        }
                    }
                    let count = texts.len() - start;
                    if count > 0 {
                        slots.push(Slot {
                            doc_idx,
                            dst_field: dst_field.clone(),
                            start,
                            count,
                            is_array: true,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    if texts.is_empty() {
        return Ok(());
    }

    let all_maps = provider.encode_sparse(model_id, &texts)?;
    if all_maps.len() != texts.len() {
        return Err(illegal(format!(
            "[sparse_encoding] provider returned {} sparse maps for {} inputs",
            all_maps.len(),
            texts.len()
        )));
    }
    let mut opt_maps: Vec<Option<std::collections::HashMap<String, f32>>> =
        all_maps.into_iter().map(Some).collect();

    for slot in slots {
        let doc = &mut docs[slot.doc_idx];
        if slot.is_array {
            let mut arr = Vec::with_capacity(slot.count);
            for slot_map in opt_maps.iter_mut().skip(slot.start).take(slot.count) {
                if let Some(m) = slot_map.take() {
                    arr.push(sparse_map_to_ingest(prune_sparse_map(
                        m,
                        prune_type,
                        prune_ratio,
                    )));
                }
            }
            if let Err(err) = doc.set_field(&slot.dst_field, IngestValue::Array(arr))
                && !cfg.ignore_failure
            {
                errors[slot.doc_idx] = Some(err);
            }
        } else if let Some(m) = opt_maps[slot.start].take() {
            let pruned = prune_sparse_map(m, prune_type, prune_ratio);
            if let Err(err) = doc.set_field(&slot.dst_field, sparse_map_to_ingest(pruned))
                && !cfg.ignore_failure
            {
                errors[slot.doc_idx] = Some(err);
            }
        }
    }
    Ok(())
}

fn float_vec_to_ingest(vec: Vec<f32>) -> IngestValue {
    IngestValue::Array(
        vec.into_iter()
            .map(|f| IngestValue::Float(f64::from(f)))
            .collect(),
    )
}

fn sparse_map_to_ingest(map: std::collections::HashMap<String, f32>) -> IngestValue {
    let mut out = BTreeMap::new();
    for (k, v) in map {
        if v.is_finite() && v > 0.0 {
            out.insert(k, IngestValue::Float(f64::from(v)));
        }
    }
    IngestValue::Object(out)
}

fn prune_sparse_map(
    mut map: std::collections::HashMap<String, f32>,
    prune_type: Option<&str>,
    prune_ratio: Option<f64>,
) -> std::collections::HashMap<String, f32> {
    let (Some(pt), Some(ratio)) = (prune_type, prune_ratio) else {
        return map;
    };
    if ratio <= 0.0 || !ratio.is_finite() || map.is_empty() {
        return map;
    }
    match pt {
        "max_ratio" => {
            let max_w = map.values().copied().fold(0.0_f32, f32::max);
            let thresh = max_w * (ratio as f32);
            map.retain(|_, w| *w >= thresh);
        }
        "top_k" => {
            let k = (ratio.ceil() as usize).max(1);
            if map.len() > k {
                let mut entries: Vec<(String, f32)> = map.into_iter().collect();
                entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                entries.truncate(k);
                return entries.into_iter().collect();
            }
        }
        "alpha_mass" => {
            let total: f32 = map.values().sum();
            let target = total * (ratio.clamp(0.0, 1.0) as f32);
            let mut entries: Vec<(String, f32)> = map.into_iter().collect();
            entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut acc = 0.0_f32;
            let mut kept = std::collections::HashMap::new();
            for (k, v) in entries {
                if acc >= target && !kept.is_empty() {
                    break;
                }
                acc += v;
                kept.insert(k, v);
            }
            return kept;
        }
        _ => {}
    }
    map
}

fn ingest_value_to_script_param(val: &IngestValue) -> quorix_query::ScriptParam {
    match val {
        IngestValue::Null => quorix_query::ScriptParam::Null,
        IngestValue::Bool(b) => quorix_query::ScriptParam::Bool(*b),
        IngestValue::Int(i) => quorix_query::ScriptParam::Int(*i),
        IngestValue::Float(f) => quorix_query::ScriptParam::Float(*f),
        IngestValue::Str(s) => quorix_query::ScriptParam::String(s.clone()),
        IngestValue::Array(items) => quorix_query::ScriptParam::Array(
            items.iter().map(ingest_value_to_script_param).collect(),
        ),
        IngestValue::Object(map) => quorix_query::ScriptParam::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), ingest_value_to_script_param(v)))
                .collect(),
        ),
    }
}

fn proc_script(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let source = require_str(p, "source", "script")?;
    let lang = p
        .get("lang")
        .and_then(IngestValue::as_str)
        .unwrap_or(quorix_query::DEFAULT_SCRIPT_LANG);
    let mut params = BTreeMap::new();
    if let Some(IngestValue::Object(raw_params)) = p.get("params") {
        for (k, v) in raw_params {
            params.insert(k.clone(), ingest_value_to_script_param(v));
        }
    }
    let spec = quorix_query::ScriptSpec {
        source: source.to_owned(),
        lang: lang.to_owned(),
        params,
    };
    let mut mutator = quorix_query::CompiledSourceMutator::compile_ingest(&spec)?;
    let source_bytes = doc.source_to_json_bytes();
    let id = doc.id.as_deref().unwrap_or("");
    let now_millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
    let mutation = mutator.apply(&quorix_query::SourceMutationInput {
        source_json: &source_bytes,
        id,
        index: &doc.index,
        now_millis,
    })?;
    match mutation.op {
        quorix_query::CtxOp::Noop => Ok(()),
        quorix_query::CtxOp::Delete => {
            doc.dropped = true;
            Ok(())
        }
        quorix_query::CtxOp::Index => {
            if let Some(updated_bytes) = mutation.updated_source
                && let IngestValue::Object(map) =
                    crate::ingest::doc::parse_ingest_value(&updated_bytes, true)?
            {
                doc.source = map;
            }
            Ok(())
        }
    }
}

fn proc_set(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "set")?);
    let override_existing = opt_bool(p, "override", true);
    let ignore_empty = opt_bool(p, "ignore_empty_value", false);
    if !override_existing && doc.has_field(&field) {
        return Ok(());
    }
    let val = if let Some(copy_from) = opt_str(p, "copy_from") {
        let Some(copied) = doc.get_field_owned(copy_from) else {
            return Err(illegal(format!("field [{copy_from}] doesn't exist")));
        };
        copied
    } else {
        match p.get("value").cloned().unwrap_or(IngestValue::Null) {
            IngestValue::Str(s) => IngestValue::Str(doc.render_template(&s)),
            other => other,
        }
    };
    if ignore_empty && val.is_empty_value() {
        return Ok(());
    }
    doc.set_field(&field, val)
}

fn proc_remove(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let fields = string_list(p.get("field"));
    for raw in fields {
        let f = doc.render_template(&raw);
        if doc.remove_field(&f).is_none() && !ignore_missing {
            return Err(illegal(format!("field [{f}] doesn't exist")));
        }
    }
    Ok(())
}

fn proc_rename(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "rename")?);
    let target = doc.render_template(require_str(p, "target_field", "rename")?);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.remove_field(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    doc.set_field(&target, val)
}

fn proc_append(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "append")?);
    let allow_dups = opt_bool(p, "allow_duplicates", true);
    let to_append: Vec<IngestValue> = match p.get("value").cloned().unwrap_or(IngestValue::Null) {
        IngestValue::Array(items) => items
            .into_iter()
            .map(|v| match v {
                IngestValue::Str(s) => IngestValue::Str(doc.render_template(&s)),
                other => other,
            })
            .collect(),
        IngestValue::Str(s) => vec![IngestValue::Str(doc.render_template(&s))],
        other => vec![other],
    };
    let mut arr = match doc.remove_field(&field) {
        Some(IngestValue::Array(existing)) => existing,
        Some(single) => vec![single],
        None => Vec::new(),
    };
    for v in to_append {
        if allow_dups || !arr.contains(&v) {
            arr.push(v);
        }
    }
    doc.set_field(&field, IngestValue::Array(arr))
}

fn proc_convert(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "convert")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let ty = require_str(p, "type", "convert")?;
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let converted = convert_value(val, ty)?;
    doc.set_field(&target, converted)
}

fn convert_value(val: IngestValue, ty: &str) -> QuorixResult<IngestValue> {
    match ty {
        "integer" | "long" => match val {
            IngestValue::Int(i) => Ok(IngestValue::Int(i)),
            IngestValue::Float(f) if f.is_finite() => Ok(IngestValue::Int(f as i64)),
            IngestValue::Bool(b) => Ok(IngestValue::Int(i64::from(b))),
            IngestValue::Str(s) => s
                .trim()
                .parse::<i64>()
                .map(IngestValue::Int)
                .map_err(|_| illegal(format!("unable to convert [{s}] to {ty}"))),
            other => Err(illegal(format!("unable to convert [{other:?}] to {ty}"))),
        },
        "float" | "double" => match val {
            IngestValue::Int(i) => Ok(IngestValue::Float(i as f64)),
            IngestValue::Float(f) => Ok(IngestValue::Float(f)),
            IngestValue::Str(s) => s
                .trim()
                .parse::<f64>()
                .map(IngestValue::Float)
                .map_err(|_| illegal(format!("unable to convert [{s}] to {ty}"))),
            other => Err(illegal(format!("unable to convert [{other:?}] to {ty}"))),
        },
        "string" => Ok(IngestValue::Str(val.to_string_value())),
        "boolean" => match val {
            IngestValue::Bool(b) => Ok(IngestValue::Bool(b)),
            IngestValue::Int(i) => Ok(IngestValue::Bool(i != 0)),
            IngestValue::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" => Ok(IngestValue::Bool(true)),
                "false" => Ok(IngestValue::Bool(false)),
                _ => Err(illegal(format!("unable to convert [{s}] to boolean"))),
            },
            other => Err(illegal(format!("unable to convert [{other:?}] to boolean"))),
        },
        "auto" => match val {
            IngestValue::Str(s) => {
                let t = s.trim();
                if t.eq_ignore_ascii_case("true") {
                    Ok(IngestValue::Bool(true))
                } else if t.eq_ignore_ascii_case("false") {
                    Ok(IngestValue::Bool(false))
                } else if let Ok(i) = t.parse::<i64>() {
                    Ok(IngestValue::Int(i))
                } else if let Ok(f) = t.parse::<f64>() {
                    Ok(IngestValue::Float(f))
                } else {
                    Ok(IngestValue::Str(s))
                }
            }
            other => Ok(other),
        },
        _ => Err(illegal(format!("unsupported convert type [{ty}]"))),
    }
}

#[derive(Clone, Copy)]
enum CaseOp {
    Lower,
    Upper,
    Trim,
}

fn proc_case(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    op: CaseOp,
) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "string")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(s) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let out = match op {
        CaseOp::Lower => s.to_lowercase(),
        CaseOp::Upper => s.to_uppercase(),
        CaseOp::Trim => s.trim().to_owned(),
    };
    doc.set_field(&target, IngestValue::Str(out))
}

fn proc_split(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "split")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let sep = require_str(p, "separator", "split")?;
    let preserve_trailing = opt_bool(p, "preserve_trailing", false);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(s) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let re = Regex::new(sep).map_err(|e| illegal(format!("[split] invalid regex [{sep}]: {e}")))?;
    let mut parts: Vec<String> = re.split(&s).map(str::to_owned).collect();
    if !preserve_trailing {
        while parts.last().is_some_and(String::is_empty) && parts.len() > 1 {
            parts.pop();
        }
    }
    doc.set_field(
        &target,
        IngestValue::Array(parts.into_iter().map(IngestValue::Str).collect()),
    )
}

fn proc_join(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "join")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let sep = require_str(p, "separator", "join")?;
    let Some(val) = doc.get_field_owned(&field) else {
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Array(items) = val else {
        return Err(illegal(format!("field [{field}] is not an array")));
    };
    let joined = items
        .iter()
        .map(IngestValue::to_string_value)
        .collect::<Vec<_>>()
        .join(sep);
    doc.set_field(&target, IngestValue::Str(joined))
}

fn proc_gsub(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "gsub")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let pattern = require_str(p, "pattern", "gsub")?;
    let replacement = require_str(p, "replacement", "gsub")?;
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(s) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let re = Regex::new(pattern)
        .map_err(|e| illegal(format!("[gsub] invalid regex [{pattern}]: {e}")))?;
    let replaced = re.replace_all(&s, replacement).into_owned();
    doc.set_field(&target, IngestValue::Str(replaced))
}

fn proc_kv(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "kv")?);
    let target = opt_str(p, "target_field").map(|s| doc.render_template(s));
    let field_split = require_str(p, "field_split", "kv")?;
    let value_split = require_str(p, "value_split", "kv")?;
    let prefix = opt_str(p, "prefix").unwrap_or("");
    let include_keys = string_list(p.get("include_keys"));
    let exclude_keys = string_list(p.get("exclude_keys"));
    let trim_key = opt_str(p, "trim_key");
    let trim_value = opt_str(p, "trim_value");
    let strip_brackets = opt_bool(p, "strip_brackets", false);
    let ignore_missing = opt_bool(p, "ignore_missing", false);

    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(raw) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let fs_re = Regex::new(field_split).map_err(|e| illegal(format!("[kv] field_split: {e}")))?;
    let vs_re = Regex::new(value_split).map_err(|e| illegal(format!("[kv] value_split: {e}")))?;

    let mut extracted = BTreeMap::new();
    for pair in fs_re.split(&raw) {
        if pair.is_empty() {
            continue;
        }
        let mut iter = vs_re.splitn(pair, 2);
        let Some(k_raw) = iter.next() else { continue };
        let Some(v_raw) = iter.next() else { continue };
        let mut k = k_raw.trim();
        if let Some(tk) = trim_key {
            k = k.trim_matches(|c| tk.contains(c));
        }
        let mut v = v_raw.trim();
        if strip_brackets && v.len() >= 2 {
            let bytes = v.as_bytes();
            let paired = matches!(
                (bytes[0], bytes[bytes.len() - 1]),
                (b'"', b'"') | (b'\'', b'\'') | (b'(', b')') | (b'[', b']') | (b'<', b'>')
            );
            if paired {
                v = &v[1..v.len() - 1];
            }
        }
        if let Some(tv) = trim_value {
            v = v.trim_matches(|c| tv.contains(c));
        }
        if !include_keys.is_empty() && !include_keys.iter().any(|x| x == k) {
            continue;
        }
        if exclude_keys.iter().any(|x| x == k) {
            continue;
        }
        extracted.insert(format!("{prefix}{k}"), IngestValue::Str(v.to_owned()));
    }
    if let Some(t) = target {
        doc.set_field(&t, IngestValue::Object(extracted))
    } else {
        for (k, v) in extracted {
            doc.set_field(&k, v)?;
        }
        Ok(())
    }
}

fn proc_dissect(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "dissect")?);
    let pattern = require_str(p, "pattern", "dissect")?;
    let append_sep = opt_str(p, "append_separator").unwrap_or("");
    let ignore_missing = opt_bool(p, "ignore_missing", false);

    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(input) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };

    // Tokenize dissect pattern into alternating literals and `%{spec}` keys.
    enum Part {
        Lit(String),
        Key {
            name: String,
            append: bool,
            skip: bool,
            right_pad: bool,
        },
    }
    let mut parts = Vec::new();
    let mut rest = pattern;
    while let Some(s) = rest.find("%{") {
        if s > 0 {
            parts.push(Part::Lit(rest[..s].to_owned()));
        }
        let after = &rest[s + 2..];
        let Some(e) = after.find('}') else {
            return Err(illegal(format!("unclosed dissect token in [{pattern}]")));
        };
        let raw_key = &after[..e];
        let right_pad = raw_key.starts_with("->") || raw_key.ends_with("->");
        let cleaned = raw_key.trim_start_matches("->").trim_end_matches("->");
        let skip = cleaned.is_empty() || cleaned.starts_with('?');
        let (append, name) = if let Some(n) = cleaned.strip_prefix('+') {
            (true, n.split('/').next().unwrap_or(n).to_owned())
        } else {
            (false, cleaned.to_owned())
        };
        parts.push(Part::Key {
            name,
            append,
            skip,
            right_pad,
        });
        rest = &after[e + 1..];
    }
    if !rest.is_empty() {
        parts.push(Part::Lit(rest.to_owned()));
    }

    let mut pos = 0usize;
    let mut i = 0usize;
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    while i < parts.len() {
        match &parts[i] {
            Part::Lit(lit) => {
                if !input[pos..].starts_with(lit.as_str()) {
                    return Err(illegal(format!(
                        "unable to dissect [{input}] with pattern [{pattern}]"
                    )));
                }
                pos += lit.len();
            }
            Part::Key {
                name,
                append,
                skip,
                right_pad,
            } => {
                let captured = if let Some(Part::Lit(delim)) = parts.get(i + 1) {
                    let Some(rel) = input[pos..].find(delim.as_str()) else {
                        return Err(illegal(format!(
                            "unable to dissect [{input}] with pattern [{pattern}]"
                        )));
                    };
                    let slice = &input[pos..pos + rel];
                    pos += rel;
                    if *right_pad && delim == " " {
                        while input[pos..].starts_with(' ') {
                            pos += 1;
                        }
                        slice
                    } else {
                        slice
                    }
                } else {
                    let slice = &input[pos..];
                    pos = input.len();
                    slice
                };
                if !*skip {
                    if *append {
                        let entry = values.entry(name.clone()).or_default();
                        if !entry.is_empty() {
                            entry.push_str(append_sep);
                        }
                        entry.push_str(captured);
                    } else {
                        values.insert(name.clone(), captured.to_owned());
                    }
                }
            }
        }
        i += 1;
    }

    for (k, v) in values {
        doc.set_field(&k, IngestValue::Str(v))?;
    }
    Ok(())
}

fn proc_grok(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "grok")?);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let keep_empty = opt_bool(p, "keep_empty_captures", false);
    let custom_defs = parse_string_map(p.get("pattern_definitions"));
    let patterns = string_list(p.get("patterns"));

    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(text) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };

    for pat in &patterns {
        let compiled = compile_grok(pat, &custom_defs)?;
        if let Some(caps) = compiled.regex.captures(&text) {
            for name in compiled.regex.capture_names().flatten() {
                let semantic = name.replace("__dot__", ".");
                let Some(m) = caps.name(name) else { continue };
                let raw = m.as_str();
                if raw.is_empty() && !keep_empty {
                    continue;
                }
                let ty = compiled
                    .field_types
                    .get(&semantic)
                    .copied()
                    .unwrap_or(GrokFieldType::String);
                let val = match ty {
                    GrokFieldType::Int => raw
                        .parse::<i64>()
                        .map(IngestValue::Int)
                        .unwrap_or_else(|_| IngestValue::Str(raw.to_owned())),
                    GrokFieldType::Float => raw
                        .parse::<f64>()
                        .map(IngestValue::Float)
                        .unwrap_or_else(|_| IngestValue::Str(raw.to_owned())),
                    GrokFieldType::String => IngestValue::Str(raw.to_owned()),
                };
                doc.set_field(&semantic, val)?;
            }
            return Ok(());
        }
    }
    Err(illegal(format!(
        "provided Grok expressions do not match field value: [{text}]"
    )))
}

fn proc_date(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "date")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| "@timestamp".to_owned());
    let formats = string_list(p.get("formats"));
    let tz_name = opt_str(p, "timezone").unwrap_or("UTC");
    let tz = TimeZone::get(tz_name)
        .map_err(|e| illegal(format!("[date] invalid timezone [{tz_name}]: {e}")))?;
    let output_format = opt_str(p, "output_format").unwrap_or("ISO8601");

    let Some(val) = doc.get_field_owned(&field) else {
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let raw = val.to_string_value();

    let mut parsed_ts: Option<Timestamp> = None;
    for fmt in &formats {
        if let Some(ts) = parse_date_with_format(&raw, fmt, &tz) {
            parsed_ts = Some(ts);
            break;
        }
    }
    let Some(ts) = parsed_ts else {
        return Err(illegal(format!(
            "unable to parse date [{raw}] with formats {formats:?}"
        )));
    };
    let formatted = match output_format {
        "UNIX_MS" => IngestValue::Int(ts.as_millisecond()),
        "UNIX" => IngestValue::Int(ts.as_second()),
        _ => IngestValue::Str(ts.to_string()),
    };
    doc.set_field(&target, formatted)
}

fn parse_date_with_format(raw: &str, fmt: &str, tz: &TimeZone) -> Option<Timestamp> {
    let trimmed = raw.trim();
    match fmt {
        "UNIX_MS" => {
            let ms = trimmed.parse::<i64>().ok()?;
            Timestamp::from_millisecond(ms).ok()
        }
        "UNIX" => {
            let secs = trimmed.parse::<f64>().ok()?;
            let ms = (secs * 1000.0).round() as i64;
            Timestamp::from_millisecond(ms).ok()
        }
        "ISO8601" | "strict_date_optional_time" | "date_optional_time" => {
            if let Ok(ts) = trimmed.parse::<Timestamp>() {
                return Some(ts);
            }
            if let Ok(dt) = trimmed.parse::<DateTime>() {
                return tz
                    .to_ambiguous_zoned_datetime(dt)
                    .compatible()
                    .ok()
                    .map(|z| z.timestamp());
            }
            if let Ok(d) = trimmed.parse::<Date>() {
                return tz
                    .to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                    .compatible()
                    .ok()
                    .map(|z| z.timestamp());
            }
            None
        }
        "yyyy-MM-dd HH:mm:ss" | "yyyy-MM-dd HH:mm:ss.SSS" => {
            let normalized = trimmed.replace(' ', "T");
            let dt = normalized.parse::<DateTime>().ok()?;
            tz.to_ambiguous_zoned_datetime(dt)
                .compatible()
                .ok()
                .map(|z| z.timestamp())
        }
        "yyyy-MM-dd" => {
            let d = trimmed.parse::<Date>().ok()?;
            tz.to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                .compatible()
                .ok()
                .map(|z| z.timestamp())
        }
        "dd/MMM/yyyy:HH:mm:ss Z" => {
            // Apache HTTP log timestamp e.g. `10/Oct/2000:13:55:36 -0700`
            let (date_time_part, offset_part) = trimmed.split_once(' ')?;
            let mut parts = date_time_part.splitn(4, [':', '/']);
            let day: i8 = parts.next()?.parse().ok()?;
            let mon_str = parts.next()?;
            let month: i8 = match mon_str.to_ascii_lowercase().as_str() {
                "jan" => 1,
                "feb" => 2,
                "mar" => 3,
                "apr" => 4,
                "may" => 5,
                "jun" => 6,
                "jul" => 7,
                "aug" => 8,
                "sep" => 9,
                "oct" => 10,
                "nov" => 11,
                "dec" => 12,
                _ => return None,
            };
            let year: i16 = parts.next()?.parse().ok()?;
            let time_rest = parts.next()?;
            let iso_offset = if offset_part.len() == 5
                && (offset_part.starts_with('+') || offset_part.starts_with('-'))
            {
                format!("{}:{}", &offset_part[..3], &offset_part[3..])
            } else {
                offset_part.to_owned()
            };
            let iso = format!("{year:04}-{month:02}-{day:02}T{time_rest}{iso_offset}");
            iso.parse::<Timestamp>().ok()
        }
        _ => {
            // Best-effort fallback for ISO-like inputs.
            trimmed.parse::<Timestamp>().ok()
        }
    }
}

fn proc_json(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "json")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let add_to_root = opt_bool(p, "add_to_root", false);
    let allow_dups = opt_bool(p, "allow_duplicate_keys", true);
    let Some(val) = doc.get_field_owned(&field) else {
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(raw) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let parsed = parse_ingest_value(raw.as_bytes(), allow_dups)?;
    if add_to_root {
        let IngestValue::Object(map) = parsed else {
            return Err(illegal("[json] add_to_root requires a JSON object string"));
        };
        for (k, v) in map {
            doc.set_field(&k, v)?;
        }
        Ok(())
    } else {
        doc.set_field(&target, parsed)
    }
}

fn proc_dot_expander(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "dot_expander")?);
    let path = opt_str(p, "path").map(|s| doc.render_template(s));
    let override_existing = opt_bool(p, "override", false);

    if field == "*" {
        let keys: Vec<String> = if let Some(ref base) = path {
            match doc.get_field(base) {
                Some(IngestValue::Object(map)) => {
                    map.keys().filter(|k| k.contains('.')).cloned().collect()
                }
                _ => return Ok(()),
            }
        } else {
            doc.source
                .keys()
                .filter(|k| k.contains('.'))
                .cloned()
                .collect()
        };
        for k in keys {
            expand_one_dotted_key(doc, path.as_deref(), &k, override_existing)?;
        }
        return Ok(());
    }
    expand_one_dotted_key(doc, path.as_deref(), &field, override_existing)
}

fn expand_one_dotted_key(
    doc: &mut IngestDoc,
    base_path: Option<&str>,
    dotted_key: &str,
    override_existing: bool,
) -> QuorixResult<()> {
    let val = if let Some(base) = base_path {
        match doc.get_field(base).cloned() {
            Some(IngestValue::Object(mut map)) => {
                let Some(v) = map.remove(dotted_key) else {
                    return Ok(());
                };
                doc.set_field(base, IngestValue::Object(map))?;
                v
            }
            _ => return Ok(()),
        }
    } else {
        let Some(v) = doc.source.remove(dotted_key) else {
            return Ok(());
        };
        v
    };
    let full_target = match base_path {
        Some(base) => format!("{base}.{dotted_key}"),
        None => dotted_key.to_owned(),
    };
    if !override_existing && doc.has_field(&full_target) {
        return Ok(());
    }
    doc.set_field(&full_target, val)
}

fn proc_foreach(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    depth: usize,
) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "foreach")?);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(nested_val) = p.get("processor") else {
        return Err(illegal("[foreach] requires [processor]"));
    };
    let nested_cfg = parse_processor_config(nested_val)?;
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Array(items) = val else {
        return Err(illegal(format!("field [{field}] is not an array")));
    };
    let prev = doc.ingest_meta.remove("_value");
    let mut updated = Vec::with_capacity(items.len());
    for item in items {
        doc.ingest_meta.insert("_value".to_owned(), item);
        if let Some(ref cond) = nested_cfg.condition
            && !eval_if_condition(cond, doc)
        {
            if let Some(v) = doc.ingest_meta.remove("_value") {
                updated.push(v);
            }
            continue;
        }
        execute_single_processor(&nested_cfg, doc, lookup, None, depth)?;
        if let Some(v) = doc.ingest_meta.remove("_value") {
            updated.push(v);
        }
    }
    if let Some(old) = prev {
        doc.ingest_meta.insert("_value".to_owned(), old);
    }
    doc.set_field(&field, IngestValue::Array(updated))
}

fn proc_pipeline(
    p: &BTreeMap<String, IngestValue>,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    depth: usize,
) -> QuorixResult<()> {
    let name = doc.render_template(require_str(p, "name", "pipeline")?);
    let ignore_missing = opt_bool(p, "ignore_missing_pipeline", false);
    let Some(sub) = lookup(&name) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("pipeline with id [{name}] does not exist")));
    };
    let _ = execute_pipeline(&sub, doc, lookup, false, depth + 1)?;
    Ok(())
}

fn proc_urldecode(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "urldecode")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let Some(val) = doc.get_field_owned(&field) else {
        if ignore_missing {
            return Ok(());
        }
        return Err(illegal(format!("field [{field}] doesn't exist")));
    };
    let IngestValue::Str(s) = val else {
        return Err(illegal(format!("field [{field}] is not a string")));
    };
    let decoded = percent_decode(&s)?;
    doc.set_field(&target, IngestValue::Str(decoded))
}

fn percent_decode(input: &str) -> QuorixResult<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = hex_nibble(bytes[i + 1])
                    .ok_or_else(|| illegal(format!("invalid percent encoding in [{input}]")))?;
                let lo = hex_nibble(bytes[i + 2])
                    .ok_or_else(|| illegal(format!("invalid percent encoding in [{input}]")))?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out)
        .map_err(|_| illegal(format!("decoded URL is not valid UTF-8: [{input}]")))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn proc_fingerprint(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let mut fields = string_list(p.get("fields"));
    fields.sort();
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| "fingerprint".to_owned());
    let method = opt_str(p, "method").unwrap_or("SHA-1").to_ascii_uppercase();
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let encoding = opt_str(p, "encoding").unwrap_or("hex").to_ascii_lowercase();

    let mut payload = String::new();
    let mut any_present = false;
    for f in &fields {
        if let Some(val) = doc.get_field_owned(f) {
            any_present = true;
            payload.push('|');
            payload.push_str(f);
            payload.push('|');
            payload.push_str(&val.to_string_value());
        } else if !ignore_missing {
            return Err(illegal(format!("field [{f}] doesn't exist")));
        }
    }
    if !any_present {
        return Ok(());
    }
    payload.push('|');

    let digest: Vec<u8> = match method.as_str() {
        "MD5" => md5(payload.as_bytes()).to_vec(),
        "SHA-1" | "SHA1" => sha1(payload.as_bytes()).to_vec(),
        "SHA-256" | "SHA256" => sha256(payload.as_bytes()).to_vec(),
        "SHA-512" | "SHA512" => sha512(payload.as_bytes()).to_vec(),
        "MURMUR3" => murmur3_bytes(payload.as_bytes()).to_vec(),
        _ => {
            return Err(illegal(format!(
                "unsupported fingerprint method [{method}]"
            )));
        }
    };

    let encoded = if encoding == "base64" {
        encode_base64(&digest)
    } else {
        to_hex(&digest)
    };
    doc.set_field(&target, IngestValue::Str(encoded))
}

// ---------------------------------------------------------------------------------------------
// Safe minimal `if` expression evaluator (no Painless required)
// ---------------------------------------------------------------------------------------------

fn eval_if_condition(expr: &str, doc: &IngestDoc) -> bool {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return true;
    }
    // Split on top-level `||` first (lowest precedence).
    if let Some(idx) = find_top_level_op(trimmed, "||") {
        return eval_if_condition(&trimmed[..idx], doc)
            || eval_if_condition(&trimmed[idx + 2..], doc);
    }
    if let Some(idx) = find_top_level_op(trimmed, "&&") {
        return eval_if_condition(&trimmed[..idx], doc)
            && eval_if_condition(&trimmed[idx + 2..], doc);
    }
    if let Some(inner) = trimmed.strip_prefix('!') {
        return !eval_if_condition(inner, doc);
    }
    if trimmed.starts_with('(') && trimmed.ends_with(')') {
        return eval_if_condition(&trimmed[1..trimmed.len() - 1], doc);
    }
    for op in ["==", "!=", ">=", "<=", ">", "<"] {
        if let Some(idx) = find_top_level_op(trimmed, op) {
            let lhs = resolve_if_operand(&trimmed[..idx], doc);
            let rhs = resolve_if_operand(&trimmed[idx + op.len()..], doc);
            return compare_if_operands(&lhs, &rhs, op);
        }
    }
    if let Some((lhs_raw, rest)) = trimmed.split_once(".contains(")
        && let Some(arg_raw) = rest.strip_suffix(')')
    {
        let lhs = resolve_if_operand(lhs_raw, doc);
        let rhs = resolve_if_operand(arg_raw, doc);
        return match (lhs, rhs) {
            (IngestValue::Str(a), IngestValue::Str(b)) => a.contains(&b),
            (IngestValue::Array(items), needle) => items.contains(&needle),
            _ => false,
        };
    }
    match resolve_if_operand(trimmed, doc) {
        IngestValue::Bool(b) => b,
        IngestValue::Null => false,
        _ => true,
    }
}

fn find_top_level_op(expr: &str, op: &str) -> Option<usize> {
    let bytes = expr.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut i = 0usize;
    while i + op_bytes.len() <= bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == q && (i == 0 || bytes[i - 1] != b'\\') {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => in_quote = Some(b),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ if depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes => {
                // Avoid matching `=` inside `==` or `!=` or `>=` or `<=`.
                if op == ">" && bytes.get(i + 1) == Some(&b'=') {
                    i += 2;
                    continue;
                }
                if op == "<" && bytes.get(i + 1) == Some(&b'=') {
                    i += 2;
                    continue;
                }
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn resolve_if_operand(raw: &str, doc: &IngestDoc) -> IngestValue {
    let t = raw.trim();
    if t == "null" {
        return IngestValue::Null;
    }
    if t == "true" {
        return IngestValue::Bool(true);
    }
    if t == "false" {
        return IngestValue::Bool(false);
    }
    if ((t.starts_with('\'') && t.ends_with('\'')) || (t.starts_with('"') && t.ends_with('"')))
        && t.len() >= 2
    {
        return IngestValue::Str(t[1..t.len() - 1].to_owned());
    }
    if let Ok(i) = t.parse::<i64>() {
        return IngestValue::Int(i);
    }
    if let Ok(f) = t.parse::<f64>() {
        return IngestValue::Float(f);
    }
    if let Some(rest) = t.strip_prefix("ctx.") {
        return doc.get_field_owned(rest).unwrap_or(IngestValue::Null);
    }
    if let Some(rest) = t.strip_prefix("ctx[")
        && let Some(inner) = rest.strip_suffix(']')
    {
        let key = inner.trim().trim_matches(['\'', '"']);
        return doc.get_field_owned(key).unwrap_or(IngestValue::Null);
    }
    if t == "ctx" {
        return IngestValue::Object(doc.source.clone());
    }
    doc.get_field_owned(t).unwrap_or(IngestValue::Null)
}

fn compare_if_operands(lhs: &IngestValue, rhs: &IngestValue, op: &str) -> bool {
    match op {
        "==" => match (lhs.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() < f64::EPSILON,
            _ => lhs == rhs,
        },
        "!=" => !compare_if_operands(lhs, rhs, "=="),
        ">" => match (lhs.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => a > b,
            _ => false,
        },
        "<" => match (lhs.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => a < b,
            _ => false,
        },
        ">=" => match (lhs.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => a >= b,
            _ => false,
        },
        "<=" => match (lhs.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => a <= b,
            _ => false,
        },
        _ => false,
    }
}
