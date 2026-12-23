//! Ingest pipeline model, all 23 core OpenSearch 3.10.1 processors, safe `if` expression
//! evaluator, `ignore_failure`, and `on_failure` handling.
//!
//! Zero `unsafe` and zero `sonic_rs::Value` / `serde_json::Value` DOM allocations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};
use quorix_search::NeuralInferenceProvider;
use regex::Regex;

use crate::ingest::config::{self, ConfigError};
use crate::ingest::doc::{IngestDoc, IngestValue, parse_ingest_value};
use crate::ingest::extra;
use crate::ingest::grok::{GrokFieldType, compile_grok};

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
        Self::parse_config(id, body).map_err(QuorixError::from)
    }

    /// Like [`PipelineDef::parse`], with the structured error of a bad configuration.
    pub fn parse_config(id: impl Into<String>, body: &[u8]) -> Result<Self, ConfigError> {
        let id = id.into();
        let val =
            parse_ingest_value(body, false).map_err(|e| ConfigError::plain(error_message(&e)))?;
        let IngestValue::Object(map) = val else {
            return Err(ConfigError::plain(
                "ingest pipeline body must be a JSON object",
            ));
        };
        let description = match map.get("description") {
            Some(IngestValue::Str(s)) => Some(s.clone()),
            Some(IngestValue::Null) | None => None,
            Some(_) => {
                return Err(ConfigError::plain(
                    "pipeline [description] must be a string",
                ));
            }
        };
        let version = match map.get("version") {
            Some(IngestValue::Int(i)) if *i >= 0 => Some(*i as u64),
            Some(IngestValue::Null) | None => None,
            Some(_) => {
                return Err(ConfigError::plain(
                    "pipeline [version] must be a non-negative integer",
                ));
            }
        };
        let processors = parse_processor_list(map.get("processors"), true)?;
        let on_failure = parse_processor_list(map.get("on_failure"), false)?;
        if matches!(map.get("on_failure"), Some(IngestValue::Array(items)) if items.is_empty()) {
            return Err(ConfigError::plain(format!(
                "pipeline [{id}] cannot have an empty on_failure option defined"
            )));
        }
        let unknown: Vec<&str> = map
            .keys()
            .map(String::as_str)
            .filter(|k| {
                !matches!(
                    *k,
                    "description" | "version" | "processors" | "on_failure" | "_meta"
                )
            })
            .collect();
        if !unknown.is_empty() {
            return Err(ConfigError::plain(format!(
                "pipeline [{id}] doesn't support one or more provided configuration parameters [{}]",
                unknown.join(", ")
            )));
        }

        Ok(Self {
            id,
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
) -> Result<Vec<ProcessorConfig>, ConfigError> {
    let Some(val) = val else {
        if required {
            return Err(ConfigError::property(
                "",
                None,
                "processors",
                "required property is missing",
            ));
        }
        return Ok(Vec::new());
    };
    let IngestValue::Array(items) = val else {
        return Err(ConfigError::plain("[processors] must be an array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_processor_config(item)?);
    }
    Ok(out)
}

fn parse_processor_config(val: &IngestValue) -> Result<ProcessorConfig, ConfigError> {
    let IngestValue::Object(outer) = val else {
        return Err(ConfigError::plain(
            "each processor definition must be a JSON object",
        ));
    };
    if outer.len() != 1 {
        return Err(ConfigError::plain(
            "each processor object must contain exactly one processor type key",
        ));
    }
    let (kind_name, inner_val) = outer.iter().next().unwrap();
    let params_owned;
    let params = match inner_val {
        IngestValue::Object(params) => params,
        IngestValue::Str(src) if kind_name == "script" => {
            params_owned = BTreeMap::from([("source".to_owned(), IngestValue::Str(src.clone()))]);
            &params_owned
        }
        IngestValue::Null => {
            return Err(ConfigError::processor(
                kind_name,
                None,
                format!("the config of processor [{kind_name}] cannot be null"),
            ));
        }
        other => {
            return Err(ConfigError::processor(
                kind_name,
                None,
                format!(
                    "property isn't a map, but of type [{}]",
                    config::java_type_name(other)
                ),
            ));
        }
    };
    let tag = match params.get("tag") {
        Some(IngestValue::Str(s)) => Some(s.clone()),
        Some(IngestValue::Null) | None => None,
        Some(other) => {
            return Err(ConfigError::processor(
                kind_name,
                None,
                format!(
                    "[tag] property isn't a string, but of type [{}]",
                    config::java_type_name(other)
                ),
            ));
        }
    };
    let description = params
        .get("description")
        .and_then(IngestValue::as_str)
        .map(str::to_owned);
    let condition = match params.get("if") {
        Some(IngestValue::Str(s)) => Some(s.clone()),
        Some(IngestValue::Object(o)) => o
            .get("source")
            .and_then(IngestValue::as_str)
            .map(str::to_owned),
        _ => None,
    };
    let ignore_failure = match params.get("ignore_failure") {
        Some(IngestValue::Bool(b)) => *b,
        Some(IngestValue::Null) | None => false,
        Some(other) => {
            return Err(ConfigError::processor(
                kind_name,
                tag.as_deref(),
                format!(
                    "[ignore_failure] property isn't a boolean, but of type [{}]",
                    config::java_type_name(other)
                ),
            ));
        }
    };
    if !is_supported_processor(kind_name) {
        return Err(ConfigError::processor(
            kind_name,
            tag.as_deref(),
            format!("No processor type exists with name [{kind_name}]"),
        ));
    }
    let on_failure = parse_processor_list(params.get("on_failure"), false)?;
    if matches!(params.get("on_failure"), Some(IngestValue::Array(items)) if items.is_empty()) {
        return Err(ConfigError::property(
            kind_name,
            tag.as_deref(),
            "on_failure",
            "processors list cannot be empty",
        ));
    }
    config::check_params(kind_name, tag.as_deref(), params)?;
    validate_processor_params(kind_name, tag.as_deref(), params)?;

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

/// Every processor type a pipeline can use.
pub const SUPPORTED_PROCESSORS: &[&str] = &[
    "set",
    "remove",
    "rename",
    "append",
    "convert",
    "lowercase",
    "uppercase",
    "trim",
    "split",
    "join",
    "gsub",
    "kv",
    "dissect",
    "grok",
    "date",
    "json",
    "dot_expander",
    "drop",
    "fail",
    "foreach",
    "pipeline",
    "urldecode",
    "fingerprint",
    "script",
    "text_chunking",
    "text_embedding",
    "text_image_embedding",
    "sparse_encoding",
    "ip2geo",
    "date_index_name",
    "csv",
    "copy",
    "remove_by_pattern",
    "sort",
    "bytes",
    "html_strip",
    "community_id",
    "split_to_fields",
    "hierarchical_routing",
    "acl_routing",
    "temporal_routing",
    "geoip",
    "user_agent",
];

/// Returns `true` for the supported processors.
#[must_use]
pub fn is_supported_processor(name: &str) -> bool {
    SUPPORTED_PROCESSORS.contains(&name)
}

fn validate_processor_params(
    kind: &str,
    tag: Option<&str>,
    params: &BTreeMap<String, IngestValue>,
) -> Result<(), ConfigError> {
    let prop = |name: &str, reason: &str| ConfigError::property(kind, tag, name, reason);
    match kind {
        "remove" => {
            let field = params
                .get("field")
                .filter(|v| !matches!(v, IngestValue::Null));
            let exclude = params
                .get("exclude_field")
                .filter(|v| !matches!(v, IngestValue::Null));
            if field.is_some() == exclude.is_some() {
                return Err(prop("field", "either field or exclude_field must be set"));
            }
        }
        "convert" => {
            let ty = opt_str(params, "type").unwrap_or_default();
            if !matches!(
                ty,
                "integer" | "long" | "float" | "double" | "string" | "boolean" | "ip" | "auto"
            ) {
                return Err(prop(
                    "type",
                    &format!("type [{ty}] not supported, cannot convert field."),
                ));
            }
        }
        "gsub" => {
            let pat = opt_str(params, "pattern").unwrap_or_default();
            if let Err(e) = Regex::new(&crate::ingest::extra::java_regex_to_rust(pat)) {
                return Err(prop("pattern", &format!("Invalid regex pattern. {e}")));
            }
        }
        "dissect" => {
            let pat = opt_str(params, "pattern").unwrap_or_default();
            crate::ingest::extra::check_dissect_pattern(pat)
                .map_err(|m| ConfigError::processor(kind, tag, m))?;
        }
        "grok" => {
            let custom = parse_string_map(params.get("pattern_definitions"));
            let patterns = string_list(params.get("patterns"));
            if patterns.is_empty() {
                return Err(prop("patterns", "List of patterns must not be empty"));
            }
            for pat in &patterns {
                compile_grok(pat, &custom).map_err(|e| {
                    prop(
                        "patterns",
                        &format!(
                            "Invalid regex pattern found in: [{pat}]. {}",
                            error_message(&e)
                        ),
                    )
                })?;
            }
        }
        "date" => {
            if string_list(params.get("formats")).is_empty() {
                return Err(prop("formats", "required property is missing"));
            }
        }
        "foreach" => match params.get("processor") {
            Some(IngestValue::Object(o)) if o.len() == 1 => {
                parse_processor_config(&IngestValue::Object(o.clone()))?;
            }
            _ => return Err(prop("processor", "Must specify exactly one processor type")),
        },
        "fingerprint" => {
            let fields = string_list_opt(params.get("fields"));
            let exclude = string_list_opt(params.get("exclude_fields"));
            if list_has_blank(params.get("fields")) {
                return Err(prop("fields", "field name cannot be null nor empty"));
            }
            if !fields.is_empty() && !exclude.is_empty() {
                return Err(prop("fields", "either fields or exclude_fields can be set"));
            }
            if list_has_blank(params.get("exclude_fields")) {
                return Err(prop(
                    "exclude_fields",
                    "field name cannot be null nor empty",
                ));
            }
            let method = opt_str(params, "hash_method").unwrap_or("SHA-1@2.16.0");
            if crate::ingest::extra::hash_method_name(method).is_none() {
                return Err(prop(
                    "hash_method",
                    "hash method must be MD5@2.16.0, SHA-1@2.16.0, SHA-256@2.16.0 or SHA3-256@2.16.0",
                ));
            }
        }
        "script" => {
            if opt_str(params, "source").is_none() && opt_str(params, "id").is_none() {
                return Err(ConfigError::property(
                    kind,
                    tag,
                    "source",
                    "required property is missing",
                ));
            }
            if let Some(lang) = opt_str(params, "lang")
                && !lang.eq_ignore_ascii_case("painless")
            {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    format!("script_lang not supported [{lang}]; only [painless] is supported"),
                ));
            }
        }
        "sort" => {
            let order = opt_str(params, "order").unwrap_or("asc");
            if order != "asc" && order != "desc" {
                return Err(prop(
                    "order",
                    &format!(
                        "Sort direction [{order}] not recognized. Valid values are: [asc, desc]"
                    ),
                ));
            }
        }
        "csv" => {
            if opt_str(params, "quote").is_some_and(|q| q.chars().count() != 1) {
                return Err(prop(
                    "quote",
                    "quote has to be single character like \" or '",
                ));
            }
            if opt_str(params, "separator").is_some_and(|q| q.chars().count() != 1) {
                return Err(prop(
                    "separator",
                    "separator has to be single character like , or ;",
                ));
            }
            if string_list_opt(params.get("target_fields")).is_empty() {
                return Err(prop("target_fields", "target fields list can't be empty"));
            }
        }
        "remove_by_pattern" => {
            let fp = params
                .get("field_pattern")
                .filter(|v| !matches!(v, IngestValue::Null));
            let ep = params
                .get("exclude_field_pattern")
                .filter(|v| !matches!(v, IngestValue::Null));
            if fp.is_some() == ep.is_some() {
                return Err(prop(
                    "field_pattern",
                    "either field_pattern or exclude_field_pattern must be set",
                ));
            }
            let (key, patterns) = if fp.is_some() {
                ("field_pattern", string_list(fp))
            } else {
                ("exclude_field_pattern", string_list(ep))
            };
            let mut errors = Vec::new();
            for pat in &patterns {
                if pat.contains('#') {
                    errors.push(format!("{key} [{pat}] must not contain a '#'"));
                }
                if pat.contains(':') {
                    errors.push(format!("{key} [{pat}] must not contain a ':'"));
                }
                if pat.starts_with('_') {
                    errors.push(format!("{key} [{pat}] must not start with '_'"));
                }
                if pat.contains(['\\', '/', '?', '"', '<', '>', '|', ' ', ',']) {
                    errors.push(format!(
                        "{key} [{pat}] must not contain the following characters [ , \", \\, /, ?, |, <, >]"
                    ));
                }
            }
            if !errors.is_empty() {
                return Err(prop(
                    key,
                    &format!(
                        "Validation Failed: {}",
                        errors
                            .iter()
                            .enumerate()
                            .map(|(i, e)| format!("{}: {e};", i + 1))
                            .collect::<String>()
                    ),
                ));
            }
        }
        "community_id" => {
            if let Some(IngestValue::Int(seed)) = params.get("seed")
                && !(0..=65535).contains(seed)
            {
                return Err(prop("seed", "seed must be between 0 and 65535"));
            }
        }
        "dot_expander" => {
            let field = opt_str(params, "field").unwrap_or_default();
            if !field.contains('.') {
                return Err(prop("field", "field does not contain a dot"));
            }
            if field.starts_with('.') || field.ends_with('.') {
                return Err(prop("field", "Field can't start or end with a dot"));
            }
            if field.contains("..") {
                return Err(prop("field", "No space between dots"));
            }
        }
        "json" => {
            if opt_bool(params, "add_to_root", false) && opt_str(params, "target_field").is_some() {
                return Err(prop(
                    "target_field",
                    "Cannot set a target field while also setting `add_to_root` to true",
                ));
            }
        }
        "text_chunking" => {
            let fm = parse_string_map(params.get("field_map"));
            if fm.is_empty() {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    "[text_chunking] requires non-empty [field_map]",
                ));
            }
            if let Some(IngestValue::Object(alg)) = params.get("algorithm") {
                if let Some(IngestValue::Object(fixed)) = alg.get("fixed_token_length") {
                    if let Some(lim) = fixed.get("token_limit").and_then(|v| v.as_f64())
                        && lim < 1.0
                    {
                        return Err(ConfigError::processor(
                            kind,
                            tag,
                            "[text_chunking] token_limit must be >= 1",
                        ));
                    }
                    if let Some(ov) = fixed.get("overlap_rate").and_then(|v| v.as_f64())
                        && !(0.0..=0.5).contains(&ov)
                    {
                        return Err(ConfigError::processor(
                            kind,
                            tag,
                            "[text_chunking] overlap_rate must be in [0.0, 0.5]",
                        ));
                    }
                } else if !alg.contains_key("delimiter") && !alg.is_empty() {
                    let key = alg.keys().next().map(String::as_str).unwrap_or("");
                    return Err(ConfigError::processor(
                        kind,
                        tag,
                        format!("unsupported [text_chunking] algorithm [{key}]"),
                    ));
                }
            }
        }
        "text_embedding" | "sparse_encoding" => {
            let model_id = require_str(params, "model_id", kind)
                .map_err(|e| ConfigError::processor(kind, tag, error_message(&e)))?;
            if model_id.trim().is_empty() {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    format!("[{kind}] requires non-empty [model_id]"),
                ));
            }
            let fm = parse_string_map(params.get("field_map"));
            if fm.is_empty() {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    format!("[{kind}] requires non-empty [field_map]"),
                ));
            }
        }
        "text_image_embedding" => {
            let model_id = require_str(params, "model_id", kind)
                .map_err(|e| ConfigError::processor(kind, tag, error_message(&e)))?;
            if model_id.trim().is_empty() {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    "[text_image_embedding] requires non-empty [model_id]",
                ));
            }
            let embedding_field = require_str(params, "embedding", kind)
                .map_err(|e| ConfigError::processor(kind, tag, error_message(&e)))?;
            if embedding_field.trim().is_empty() {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    "[text_image_embedding] requires non-empty [embedding] target field",
                ));
            }
            let fm = parse_string_map(params.get("field_map"));
            if !fm.contains_key("text") && !fm.contains_key("image") {
                return Err(ConfigError::processor(
                    kind,
                    tag,
                    "[text_image_embedding] field_map must contain [text] and/or [image]",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn string_list_opt(val: Option<&IngestValue>) -> Vec<String> {
    string_list(val)
}

fn list_has_blank(val: Option<&IngestValue>) -> bool {
    match val {
        Some(IngestValue::Array(items)) => items
            .iter()
            .any(|v| matches!(v, IngestValue::Null) || v.as_str().is_some_and(str::is_empty)),
        _ => false,
    }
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
    pub error: Option<QuorixError>,
    /// The `if` condition and whether it held.
    pub condition: Option<(String, bool)>,
    /// `success`, `error`, `error_ignored`, `dropped` or `skipped`.
    pub status: &'static str,
}

/// Resolver lookup callback for the `pipeline` processor (enables nested pipeline chaining).
pub type PipelineLookup<'a> = &'a dyn Fn(&str) -> Option<PipelineDef>;

/// A failure with the processor and pipeline it came from.
struct ExecError {
    err: QuorixError,
    processor_type: String,
    tag: Option<String>,
    pipeline: String,
}

struct Exec<'a> {
    lookup: PipelineLookup<'a>,
    neural: Option<&'a dyn NeuralInferenceProvider>,
    verbose: bool,
    traces: Vec<ProcessorTraceEntry>,
}

impl Exec<'_> {
    fn trace(
        &mut self,
        cfg: &ProcessorConfig,
        condition: Option<(String, bool)>,
        status: &'static str,
        doc: Option<&IngestDoc>,
        error: Option<&QuorixError>,
    ) {
        if self.verbose {
            self.traces.push(ProcessorTraceEntry {
                processor_type: cfg.kind_name.clone(),
                tag: cfg.tag.clone(),
                description: cfg.description.clone(),
                doc: doc.cloned(),
                error: error.cloned(),
                condition,
                status,
            });
        }
    }

    fn run_pipeline(
        &mut self,
        pipeline: &PipelineDef,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), Box<ExecError>> {
        if doc.executed.contains(&pipeline.id) {
            return Err(Box::new(ExecError {
                err: QuorixError::IllegalState {
                    reason: format!("Cycle detected for pipeline: {}", pipeline.id),
                },
                processor_type: "pipeline".to_owned(),
                tag: None,
                pipeline: pipeline.id.clone(),
            }));
        }
        if depth > MAX_PIPELINE_DEPTH {
            return Err(Box::new(ExecError {
                err: illegal(format!(
                    "pipeline recursion exceeded maximum depth ({MAX_PIPELINE_DEPTH})"
                )),
                processor_type: "pipeline".to_owned(),
                tag: None,
                pipeline: pipeline.id.clone(),
            }));
        }
        doc.executed.push(pipeline.id.clone());
        let previous = doc
            .ingest_meta
            .insert("pipeline".to_owned(), IngestValue::Str(pipeline.id.clone()));
        let result = self.run_processors(pipeline, doc, depth);
        doc.executed.pop();
        match previous {
            Some(prev) => {
                doc.ingest_meta.insert("pipeline".to_owned(), prev);
            }
            None => {
                doc.ingest_meta.remove("pipeline");
            }
        }
        result
    }

    fn run_processors(
        &mut self,
        pipeline: &PipelineDef,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), Box<ExecError>> {
        for cfg in &pipeline.processors {
            if doc.dropped {
                break;
            }
            if let Err(failure) = self.run_one(cfg, pipeline, doc, depth) {
                if pipeline.on_failure.is_empty() {
                    return Err(failure);
                }
                self.run_failure_handlers(&pipeline.on_failure, pipeline, &failure, doc, depth)?;
                return Ok(());
            }
        }
        Ok(())
    }

    fn run_one(
        &mut self,
        cfg: &ProcessorConfig,
        pipeline: &PipelineDef,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), Box<ExecError>> {
        let condition = match &cfg.condition {
            Some(src) => {
                let held = eval_if_condition(src, doc);
                if !held {
                    self.trace(cfg, Some((src.clone(), false)), "skipped", None, None);
                    return Ok(());
                }
                Some((src.clone(), true))
            }
            None => None,
        };
        let result = if cfg.kind_name == "pipeline" {
            self.run_pipeline_processor(cfg, condition.clone(), doc, depth)
        } else {
            execute_single_processor(cfg, doc, self.lookup, self.neural, depth)
                .map_err(|err| (err, true))
        };
        match result {
            Ok(()) => {
                if cfg.kind_name != "pipeline" {
                    if doc.dropped {
                        self.trace(cfg, condition, "dropped", None, None);
                    } else {
                        self.trace(cfg, condition, "success", Some(&*doc), None);
                    }
                }
                Ok(())
            }
            Err((err, own)) => {
                if cfg.ignore_failure {
                    if own {
                        self.trace(cfg, condition, "error_ignored", Some(&*doc), Some(&err));
                    }
                    return Ok(());
                }
                if own {
                    self.trace(cfg, condition, "error", None, Some(&err));
                }
                let failure = Box::new(ExecError {
                    err,
                    processor_type: cfg.kind_name.clone(),
                    tag: cfg.tag.clone(),
                    pipeline: pipeline.id.clone(),
                });
                self.finish_failure(cfg, pipeline, failure, doc, depth)
            }
        }
    }

    /// Handlers of a processor that failed; errors of nested pipelines keep their origin.
    fn finish_failure(
        &mut self,
        cfg: &ProcessorConfig,
        pipeline: &PipelineDef,
        failure: Box<ExecError>,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), Box<ExecError>> {
        if cfg.on_failure.is_empty() {
            return Err(failure);
        }
        self.run_failure_handlers(&cfg.on_failure, pipeline, &failure, doc, depth)
    }

    fn run_failure_handlers(
        &mut self,
        handlers: &[ProcessorConfig],
        pipeline: &PipelineDef,
        failure: &ExecError,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), Box<ExecError>> {
        let meta = &mut doc.ingest_meta;
        meta.insert(
            "on_failure_message".to_owned(),
            IngestValue::Str(error_message(&failure.err)),
        );
        meta.insert(
            "on_failure_processor_type".to_owned(),
            IngestValue::Str(failure.processor_type.clone()),
        );
        meta.insert(
            "on_failure_processor_tag".to_owned(),
            failure
                .tag
                .clone()
                .map_or(IngestValue::Null, IngestValue::Str),
        );
        meta.insert(
            "on_failure_pipeline".to_owned(),
            IngestValue::Str(failure.pipeline.clone()),
        );
        let mut outcome = Ok(());
        for handler in handlers {
            if doc.dropped {
                break;
            }
            if let Err(e) = self.run_one(handler, pipeline, doc, depth) {
                outcome = Err(e);
                break;
            }
        }
        for key in [
            "on_failure_message",
            "on_failure_processor_type",
            "on_failure_processor_tag",
            "on_failure_pipeline",
        ] {
            doc.ingest_meta.remove(key);
        }
        outcome
    }

    /// The `pipeline` processor: its entry comes before the entries of the pipeline it calls.
    fn run_pipeline_processor(
        &mut self,
        cfg: &ProcessorConfig,
        condition: Option<(String, bool)>,
        doc: &mut IngestDoc,
        depth: usize,
    ) -> Result<(), (QuorixError, bool)> {
        let name = doc.render_template(opt_str(&cfg.raw_params, "name").unwrap_or_default());
        let Some(sub) = (self.lookup)(&name) else {
            let err = if self.verbose {
                illegal(format!(
                    "Pipeline processor configured for non-existent pipeline [{name}]"
                ))
            } else {
                QuorixError::IllegalState {
                    reason: format!(
                        "Pipeline processor configured for non-existent pipeline [{name}]"
                    ),
                }
            };
            return Err((err, true));
        };
        if doc.executed.contains(&sub.id) {
            let err = QuorixError::IllegalState {
                reason: format!("Cycle detected for pipeline: {}", sub.id),
            };
            return Err((err, true));
        }
        if self.verbose {
            // Dry run on a copy, so a cycle is reported before any entry is recorded.
            let mut copy = doc.clone();
            let mut dry = Exec {
                lookup: self.lookup,
                neural: None,
                verbose: false,
                traces: Vec::new(),
            };
            if let Err(f) = dry.run_pipeline(&sub, &mut copy, depth + 1)
                && let QuorixError::IllegalState { reason } = &f.err
                && reason.starts_with("Cycle detected")
            {
                return Err((f.err, true));
            }
        }
        self.trace(cfg, condition, "success", None, None);
        match self.run_pipeline(&sub, doc, depth + 1) {
            Ok(()) => Ok(()),
            Err(failure) => Err((failure.err, false)),
        }
    }
}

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
    let (traces, result) = execute_pipeline_traced(pipeline, doc, lookup, neural, verbose, depth);
    result.map(|()| traces)
}

/// Runs a pipeline and returns the trace entries of the processors that ran, also when it fails.
pub fn execute_pipeline_traced(
    pipeline: &PipelineDef,
    doc: &mut IngestDoc,
    lookup: PipelineLookup<'_>,
    neural: Option<&dyn NeuralInferenceProvider>,
    verbose: bool,
    depth: usize,
) -> (Vec<ProcessorTraceEntry>, QuorixResult<()>) {
    let mut exec = Exec {
        lookup,
        neural,
        verbose,
        traces: Vec::new(),
    };
    let result = exec.run_pipeline(pipeline, doc, depth);
    (exec.traces, result.map_err(|f| f.err))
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
    let mut errors: Vec<Option<QuorixError>> = vec![None; docs.len()];
    let batched = neural.is_some()
        && pipeline
            .processors
            .iter()
            .any(|c| matches!(c.kind_name.as_str(), "text_embedding" | "sparse_encoding"));
    if !batched {
        for (doc, slot) in docs.iter_mut().zip(errors.iter_mut()) {
            let (_, result) = execute_pipeline_traced(pipeline, doc, lookup, neural, false, depth);
            *slot = result.err();
        }
        return Ok(errors);
    }
    let mut exec = Exec {
        lookup,
        neural,
        verbose: false,
        traces: Vec::new(),
    };
    let mut finished = vec![false; docs.len()];
    for proc_cfg in &pipeline.processors {
        let provider = neural.expect("batched implies a provider");
        match proc_cfg.kind_name.as_str() {
            "text_embedding" => {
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
            "sparse_encoding" => {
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
            if doc.dropped || errors[idx].is_some() || finished[idx] {
                continue;
            }
            if let Err(failure) = exec.run_one(proc_cfg, pipeline, doc, depth) {
                if pipeline.on_failure.is_empty() {
                    errors[idx] = Some(failure.err);
                } else {
                    finished[idx] = true;
                    if let Err(f2) = exec.run_failure_handlers(
                        &pipeline.on_failure,
                        pipeline,
                        &failure,
                        doc,
                        depth,
                    ) {
                        errors[idx] = Some(f2.err);
                    }
                }
            }
        }
    }
    Ok(errors)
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
        "dissect" => extra::proc_dissect(p, doc),
        "grok" => proc_grok(p, doc),
        "date" => extra::proc_date(p, doc),
        "date_index_name" => extra::proc_date_index_name(p, doc),
        "csv" => extra::proc_csv(p, doc),
        "copy" => extra::proc_copy(p, doc),
        "remove_by_pattern" => extra::proc_remove_by_pattern(p, doc),
        "sort" => extra::proc_sort(p, doc),
        "bytes" => extra::proc_bytes(p, doc),
        "html_strip" => extra::proc_html_strip(p, doc),
        "community_id" => extra::proc_community_id(p, doc),
        "split_to_fields" => extra::proc_split_to_fields(p, doc),
        "hierarchical_routing" => extra::proc_hierarchical_routing(p, doc),
        "acl_routing" => extra::proc_acl_routing(p, doc),
        "temporal_routing" => extra::proc_temporal_routing(p, doc),
        "json" => proc_json(p, doc),
        "dot_expander" => proc_dot_expander(p, doc),
        "drop" => {
            doc.dropped = true;
            Ok(())
        }
        "fail" => {
            let msg = doc.render_template(require_str(p, "message", "fail")?);
            Err(QuorixError::Generic { reason: msg })
        }
        "foreach" => proc_foreach(p, doc, lookup, depth),
        "pipeline" => Ok(()),
        "urldecode" => proc_urldecode(p, doc),
        "fingerprint" => extra::proc_fingerprint(p, doc),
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
    let mut ingest_json = Vec::new();
    IngestValue::Object(doc.ingest_meta.clone()).write_json(&mut ingest_json);
    let result = mutator.apply_ingest(&quorix_query::IngestScriptDoc {
        source_json: &source_bytes,
        index: &doc.index,
        id: doc.id.as_deref(),
        routing: doc.routing.as_deref(),
        version: doc.version,
        version_type: doc.version_type.as_deref(),
        ingest_json: &ingest_json,
    })?;
    if let IngestValue::Object(map) = crate::ingest::doc::parse_ingest_value(&result.source, true)?
    {
        doc.source = map;
    }
    if let Some(index) = result.index {
        doc.index = index;
    }
    doc.id = result.id;
    doc.routing = result.routing;
    doc.version = result.version;
    doc.version_type = result.version_type;
    Ok(())
}

fn proc_set(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "set")?);
    let override_existing = opt_bool(p, "override", true);
    let ignore_empty = opt_bool(p, "ignore_empty_value", false);
    if !override_existing
        && doc
            .get_field_owned(&field)
            .is_some_and(|v| !matches!(v, IngestValue::Null))
    {
        return Ok(());
    }
    let val = render_value(p.get("value").unwrap_or(&IngestValue::Null), doc);
    if ignore_empty && matches!(&val, IngestValue::Str(s) if s.is_empty()) {
        return Ok(());
    }
    doc.set_field(&field, val)
}

/// A configured value with the templates in its strings rendered.
fn render_value(val: &IngestValue, doc: &IngestDoc) -> IngestValue {
    match val {
        IngestValue::Str(s) => IngestValue::Str(doc.render_template(s)),
        IngestValue::Array(items) => {
            IngestValue::Array(items.iter().map(|v| render_value(v, doc)).collect())
        }
        IngestValue::Object(map) => IngestValue::Object(
            map.iter()
                .map(|(k, v)| (doc.render_template(k), render_value(v, doc)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn proc_remove(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let has_field = !matches!(p.get("field"), None | Some(IngestValue::Null));
    if has_field {
        for raw in string_list(p.get("field")) {
            let path = doc.render_template(&raw);
            if matches!(path.as_str(), "_index" | "_version" | "_version_type") {
                return Err(illegal(format!("cannot remove metadata field [{path}]")));
            }
            if path.is_empty() || !doc.has_field(&path) {
                if ignore_missing {
                    continue;
                }
                return Err(extra::missing_field(&path));
            }
            if path == "_id"
                && let Some(vt) = doc.version_type.as_deref()
                && vt != "internal"
            {
                return Err(illegal(format!(
                    "cannot remove metadata field [_id] when specifying external version for the document, version: {}, version_type: {vt}",
                    doc.version.unwrap_or(0)
                )));
            }
            doc.remove_field(&path);
        }
    } else {
        let keep: Vec<String> = string_list(p.get("exclude_field"))
            .iter()
            .map(|f| doc.render_template(f))
            .filter(|f| !f.is_empty())
            .collect();
        if !keep.is_empty() {
            doc.source.retain(|k, _| keep.contains(k));
        }
    }
    Ok(())
}

fn proc_rename(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "rename")?);
    let target = doc.render_template(require_str(p, "target_field", "rename")?);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    if field.is_empty() || !doc.has_field(&field) {
        if ignore_missing {
            return Ok(());
        }
        return Err(extra::missing_field(&field));
    }
    if doc.has_field(&target) && !opt_bool(p, "override_target", false) {
        return Err(illegal(format!("field [{target}] already exists")));
    }
    let Some(val) = doc.remove_field(&field) else {
        return Ok(());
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
    let old = match doc.get_field_owned(&field) {
        Some(IngestValue::Null) | None if ignore_missing => return Ok(()),
        None if field.is_empty() => return Err(extra::missing_field(&field)),
        None => return Err(extra::missing_field(&field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "Field [{field}] is null, cannot be converted to type [{ty}]"
            )));
        }
        Some(v) => v,
    };
    let converted = match old {
        IngestValue::Array(items) => IngestValue::Array(
            items
                .into_iter()
                .map(|v| convert_value(v, ty))
                .collect::<QuorixResult<Vec<_>>>()?,
        ),
        other => convert_value(other, ty)?,
    };
    doc.set_field(&target, converted)
}

fn convert_value(val: IngestValue, ty: &str) -> QuorixResult<IngestValue> {
    let text = val.to_string_value();
    let whole = |long: bool| -> QuorixResult<IngestValue> {
        let (neg, body) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.strip_prefix('+').unwrap_or(&text)),
        };
        let parsed = if let Some(hex) = body.strip_prefix("0x") {
            i64::from_str_radix(hex, 16).ok()
        } else {
            body.parse::<i64>().ok().filter(|_| !body.is_empty())
        };
        let n = parsed.map(|n| if neg { -n } else { n });
        let fits = n.filter(|n| long || i32::try_from(*n).is_ok());
        fits.map(IngestValue::Int).ok_or_else(|| {
            illegal(format!(
                "unable to convert [{text}] to {}",
                if long { "long" } else { "integer" }
            ))
        })
    };
    match ty {
        "integer" => whole(false),
        "long" => whole(true),
        "float" => text
            .trim()
            .parse::<f32>()
            .map(|f| IngestValue::Float(f64::from(f)))
            .map_err(|_| illegal(format!("unable to convert [{text}] to float"))),
        "double" => text
            .trim()
            .parse::<f64>()
            .map(IngestValue::Float)
            .map_err(|_| illegal(format!("unable to convert [{text}] to double"))),
        "string" => Ok(IngestValue::Str(text)),
        "boolean" => match text.to_ascii_lowercase().as_str() {
            "true" => Ok(IngestValue::Bool(true)),
            "false" => Ok(IngestValue::Bool(false)),
            _ => Err(illegal(format!(
                "[{text}] is not a boolean value, cannot convert to boolean"
            ))),
        },
        "ip" => match &val {
            IngestValue::Str(s) if s.parse::<std::net::IpAddr>().is_ok() => Ok(val),
            _ => Err(illegal(format!(
                "[{text}] is not a valid ipv4/ipv6 address"
            ))),
        },
        "auto" => match val {
            IngestValue::Str(_) => {
                for candidate in ["boolean", "integer", "long", "float", "double"] {
                    if let Ok(v) = convert_value(IngestValue::Str(text.clone()), candidate) {
                        return Ok(v);
                    }
                }
                Ok(IngestValue::Str(text))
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
        return Err(extra::missing_field(&field));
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
        return Err(extra::missing_field(&field));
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
        return Err(extra::missing_field(&field));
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
        return Err(extra::missing_field(&field));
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
        return Err(extra::missing_field(&field));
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

fn proc_grok(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "grok")?);
    let ignore_missing = opt_bool(p, "ignore_missing", false);
    let all_matches = opt_bool(p, "capture_all_matches", false);
    let trace_match = opt_bool(p, "trace_match", false);
    let custom_defs = parse_string_map(p.get("pattern_definitions"));
    let patterns = string_list(p.get("patterns"));

    let text = match doc.get_field_owned(&field) {
        Some(IngestValue::Str(s)) => s,
        Some(IngestValue::Null) | None if ignore_missing => return Ok(()),
        None => return Err(extra::missing_field(&field)),
        Some(IngestValue::Null) => {
            return Err(illegal(format!(
                "field [{field}] is null, cannot process it."
            )));
        }
        Some(other) => {
            return Err(illegal(format!(
                "field [{field}] of type [{}] cannot be cast to [java.lang.String]",
                config::java_type_name(&other)
            )));
        }
    };

    for (index, pat) in patterns.iter().enumerate() {
        let compiled = compile_grok(pat, &custom_defs)?;
        let caps = compiled
            .regex
            .captures(&text)
            .map_err(|e| illegal(format!("grok match failed: {e}")))?;
        let Some(caps) = caps else { continue };
        let mut found: Vec<(String, IngestValue)> = Vec::new();
        for cap in &compiled.captures {
            let Some(m) = caps.name(&cap.group) else {
                continue;
            };
            let raw = m.as_str();
            let val = match cap.ty {
                GrokFieldType::Int => raw
                    .parse::<i64>()
                    .map(IngestValue::Int)
                    .map_err(|_| illegal(format!("unable to convert [{raw}] to integer")))?,
                GrokFieldType::Float => raw
                    .parse::<f64>()
                    .map(IngestValue::Float)
                    .map_err(|_| illegal(format!("unable to convert [{raw}] to float")))?,
                GrokFieldType::Bool => IngestValue::Bool(raw.eq_ignore_ascii_case("true")),
                GrokFieldType::String => IngestValue::Str(raw.to_owned()),
            };
            found.push((cap.semantic.clone(), val));
        }
        let mut done: Vec<String> = Vec::new();
        for (name, val) in found {
            if done.contains(&name) {
                if all_matches {
                    match doc.get_field_owned(&name) {
                        Some(IngestValue::Array(mut items)) => {
                            items.push(val);
                            doc.set_field(&name, IngestValue::Array(items))?;
                        }
                        Some(first) => {
                            doc.set_field(&name, IngestValue::Array(vec![first, val]))?;
                        }
                        None => doc.set_field(&name, val)?,
                    }
                }
            } else {
                done.push(name.clone());
                doc.set_field(&name, val)?;
            }
        }
        if trace_match {
            doc.ingest_meta.insert(
                "_grok_match_index".to_owned(),
                IngestValue::Str(index.to_string()),
            );
        }
        return Ok(());
    }
    Err(illegal(format!(
        "Provided Grok expressions do not match field value: [{text}]"
    )))
}

fn proc_json(p: &BTreeMap<String, IngestValue>, doc: &mut IngestDoc) -> QuorixResult<()> {
    let field = doc.render_template(require_str(p, "field", "json")?);
    let target = opt_str(p, "target_field")
        .map(|s| doc.render_template(s))
        .unwrap_or_else(|| field.clone());
    let add_to_root = opt_bool(p, "add_to_root", false);
    let raw = match doc.get_field_owned(&field) {
        None => {
            return Err(illegal(format!(
                "field [{field}] not present as part of path [{field}]"
            )));
        }
        Some(IngestValue::Null) => "null".to_owned(),
        Some(v) => v.to_string_value(),
    };
    let parsed = parse_ingest_value(raw.as_bytes(), true)?;
    if add_to_root {
        let IngestValue::Object(map) = parsed else {
            return Err(illegal("cannot add non-map fields to root of document"));
        };
        for (k, v) in map {
            doc.source.insert(k, v);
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
        return Err(extra::missing_field(&field));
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
        return Err(extra::missing_field(&field));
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
