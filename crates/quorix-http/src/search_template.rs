//! `_search/template`, `_msearch/template` and `_render/template`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::StatusCode;
use quorix_common::{QuorixError, QuorixResult};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::mustache::{self, Encoder, Template};
use crate::sax::parser::XCONTENT_PARSE_PREFIX;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};
use hyper::body::Bytes;
use quorix_common::SecurityContext;

type Resp = hyper::Response<FullBytesBody>;

/// What a search template or ranking evaluation needs of a request; owned so the work can run on a
/// blocking thread.
pub(crate) struct SearchInput {
    pub body: Bytes,
    pub extra: BTreeMap<String, String>,
    pub index: Option<String>,
    pub id: Option<String>,
    pub sec: SecurityContext,
}

impl SearchInput {
    pub(crate) fn from_ctx(ctx: &HttpRequestContext) -> Self {
        Self {
            body: ctx.effective_body.clone(),
            extra: ctx.query.extra.clone(),
            index: ctx.matched.param("index").map(str::to_owned),
            id: ctx.matched.param("id").map(str::to_owned),
            sec: ctx.security_context.clone(),
        }
    }
}

const MUSTACHE: &str = "mustache";
const MAX_TEMPLATE_BATCH_SIZE: usize = 1024;
/// URL parameters that belong to the search request itself; the others describe the
/// search source, which a template replaces.
const REQUEST_PARAMS: &[&str] = &[
    "ignore_unavailable",
    "allow_no_indices",
    "expand_wildcards",
    "typed_keys",
    "rest_total_hits_as_int",
    "scroll",
    "preference",
    "routing",
    "search_type",
    "request_cache",
    "batched_reduce_size",
    "max_concurrent_shard_requests",
    "pre_filter_shard_size",
    "allow_partial_search_results",
    "search_pipeline",
    "verbose_pipeline",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScriptType {
    Inline,
    Stored,
}

/// A parsed search template request body.
#[derive(Debug, Default)]
pub(crate) struct TemplateRequest {
    pub script_type: Option<ScriptType>,
    pub script: Option<String>,
    pub params: Option<Map<String, Value>>,
    pub explain: bool,
    pub profile: bool,
    pub search_pipeline: Option<String>,
}

/// A failure of a template: a normal error, or a failed template compilation.
pub(crate) enum TemplateError {
    Failure(QuorixError),
    Script { message: String, source: String },
}

impl From<QuorixError> for TemplateError {
    fn from(err: QuorixError) -> Self {
        Self::Failure(err)
    }
}

impl TemplateError {
    /// The `error` object and the status of the failure.
    pub(crate) fn error_value(&self) -> (Value, u16) {
        match self {
            Self::Failure(err) => {
                let mut envelope = crate::server::err_to_http_envelope(err);
                if matches!(err, QuorixError::ResourceNotFound { .. }) {
                    envelope.error.resource_type = None;
                    envelope.error.resource_id = None;
                    for cause in &mut envelope.error.root_cause {
                        cause.resource_type = None;
                        cause.resource_id = None;
                    }
                }
                (
                    serde_json::to_value(&envelope.error).unwrap_or(Value::Null),
                    envelope.status,
                )
            }
            Self::Script { message, source } => {
                let detail = |with_cause: bool| {
                    let mut error = json!({
                        "type": "script_exception",
                        "reason": message,
                        "script_stack": [],
                        "script": source,
                        "lang": MUSTACHE,
                    });
                    if with_cause {
                        error["caused_by"] =
                            json!({"type": "mustache_exception", "reason": message});
                    }
                    error
                };
                let mut error = detail(true);
                error["root_cause"] = json!([detail(false)]);
                (error, 400)
            }
        }
    }

    pub(crate) fn into_response(self) -> QuorixResult<Resp> {
        match self {
            Self::Failure(err) if !matches!(err, QuorixError::ResourceNotFound { .. }) => Err(err),
            other => {
                let (error, status) = other.error_value();
                let body = serde_json::to_vec(&json!({"error": error, "status": status})).map_err(
                    |err| QuorixError::Internal {
                        reason: format!("failed to serialize error: {err}"),
                        caused_by: None,
                    },
                )?;
                Ok(json_response(
                    StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                    body,
                ))
            }
        }
    }
}

fn token_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "VALUE_NULL",
        Value::Bool(_) => "VALUE_BOOLEAN",
        Value::Number(_) => "VALUE_NUMBER",
        Value::String(_) => "VALUE_STRING",
        Value::Array(_) => "START_ARRAY",
        Value::Object(_) => "START_OBJECT",
    }
}

fn x_content_error(reason: String) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{XCONTENT_PARSE_PREFIX}{reason}"),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn unsupported(field: &str, value: &Value) -> QuorixError {
    x_content_error(format!(
        "[search_template] {field} doesn't support values of type: {}",
        token_name(value)
    ))
}

fn parse_flag(field: &str, value: &Value) -> QuorixResult<bool> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) if text == "true" => Ok(true),
        Value::String(text) if text == "false" => Ok(false),
        Value::String(_) => Err(x_content_error(format!(
            "[search_template] failed to parse field [{field}]"
        ))),
        other => Err(unsupported(field, other)),
    }
}

/// Parses the body of a search template request.
pub(crate) fn parse_template_request(root: &Value) -> QuorixResult<TemplateRequest> {
    let Value::Object(members) = root else {
        return Err(x_content_error(format!(
            "[search_template] Expected START_OBJECT but was: {}",
            token_name(root)
        )));
    };
    let mut request = TemplateRequest::default();
    for (field, value) in members {
        match field.as_str() {
            "params" => match value {
                Value::Object(params) => request.params = Some(params.clone()),
                other => return Err(unsupported(field, other)),
            },
            "id" => match value {
                Value::String(id) => {
                    request.script_type = Some(ScriptType::Stored);
                    request.script = Some(id.clone());
                }
                other => return Err(unsupported(field, other)),
            },
            "source" | "inline" | "template" => match value {
                Value::String(source) => {
                    request.script_type = Some(ScriptType::Inline);
                    request.script = Some(source.clone());
                }
                Value::Object(_) => {
                    request.script_type = Some(ScriptType::Inline);
                    request.script = Some(value.to_string());
                }
                other => return Err(unsupported(field, other)),
            },
            "explain" => request.explain = parse_flag(field, value)?,
            "profile" => request.profile = parse_flag(field, value)?,
            "search_pipeline" => match value {
                Value::Null => request.search_pipeline = None,
                Value::String(name) => request.search_pipeline = Some(name.clone()),
                other => return Err(unsupported(field, other)),
            },
            other => {
                return Err(x_content_error(format!(
                    "[search_template] unknown field [{other}]"
                )));
            }
        }
    }
    Ok(request)
}

/// Parses a body that is required to be a JSON document.
pub(crate) fn parse_body(body: &[u8]) -> QuorixResult<Value> {
    if body.trim_ascii().is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body or source parameter is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
        reason: format!("Failed to parse request body: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })
}

/// Validation of the template requests, reported like the transport layer does.
fn validate(requests: &[&TemplateRequest]) -> QuorixResult<()> {
    let mut errors = Vec::new();
    if requests.is_empty() {
        errors.push("no requests added".to_owned());
    }
    for request in requests {
        if request.script.as_deref().is_none_or(str::is_empty) {
            errors.push("template is missing".to_owned());
        }
        if request.script_type.is_none() {
            errors.push("template's script type is missing".to_owned());
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let numbered: String = errors
        .iter()
        .enumerate()
        .map(|(index, error)| format!("{}: {error};", index + 1))
        .collect();
    Err(QuorixError::ActionRequestValidation {
        reason: format!("Validation Failed: {numbered}"),
    })
}

/// A template ready to render.
pub(crate) struct CompiledTemplate {
    template: Template,
    encoder: Encoder,
}

impl CompiledTemplate {
    pub(crate) fn render(&self, params: Option<&Map<String, Value>>) -> QuorixResult<String> {
        let empty = Map::new();
        self.template
            .render(params.unwrap_or(&empty), self.encoder)
            .map_err(|reason| QuorixError::IllegalArgument { reason })
    }
}

/// Looks up (stored) and compiles a mustache template. `content_type` is the compiler option of an
/// inline template.
pub(crate) fn compile_template(
    engine: &SingleNodeEngine,
    script_type: ScriptType,
    script: &str,
    content_type: Option<&str>,
) -> Result<CompiledTemplate, TemplateError> {
    let (source, content_type) = match script_type {
        ScriptType::Stored => {
            let record =
                engine
                    .get_stored_script(script)
                    .ok_or_else(|| QuorixError::ResourceNotFound {
                        resource_type: "script".to_owned(),
                        resource_id: script.to_owned(),
                        reason: format!("unable to find script [{script}] in cluster state"),
                    })?;
            if record.lang != MUSTACHE {
                return Err(QuorixError::IllegalArgument {
                    reason: "script context [template] not supported".to_owned(),
                }
                .into());
            }
            let content_type = record.options.get("content_type").cloned();
            (record.source, content_type)
        }
        ScriptType::Inline => (script.to_owned(), content_type.map(str::to_owned)),
    };
    let encoder = match content_type {
        Some(mime) => {
            Encoder::for_mime(&mime).map_err(|reason| QuorixError::IllegalArgument { reason })?
        }
        None => Encoder::Json,
    };
    match mustache::compile(&source) {
        Ok(template) => Ok(CompiledTemplate { template, encoder }),
        Err(message) => Err(TemplateError::Script { message, source }),
    }
}

/// Renders the template of a request.
fn render_request(
    engine: &SingleNodeEngine,
    request: &TemplateRequest,
) -> Result<String, TemplateError> {
    let script_type = request.script_type.unwrap_or(ScriptType::Inline);
    let compiled = compile_template(
        engine,
        script_type,
        request.script.as_deref().unwrap_or_default(),
        None,
    )?;
    Ok(compiled.render(request.params.as_ref())?)
}

/// The search body for a rendered template: `explain` and `profile` come from the template request.
fn search_body(rendered: &str, request: &TemplateRequest) -> String {
    match serde_json::from_str::<Value>(rendered) {
        Ok(Value::Object(mut members))
            if request.explain
                || request.profile
                || members.contains_key("explain")
                || members.contains_key("profile") =>
        {
            for (key, enabled) in [("explain", request.explain), ("profile", request.profile)] {
                if enabled {
                    members.insert(key.to_owned(), Value::Bool(true));
                } else {
                    members.remove(key);
                }
            }
            Value::Object(members).to_string()
        }
        _ => rendered.to_owned(),
    }
}

fn request_params(
    params: &BTreeMap<String, String>,
    request: &TemplateRequest,
) -> BTreeMap<String, String> {
    let mut kept: BTreeMap<String, String> = params
        .iter()
        .filter(|(key, _)| REQUEST_PARAMS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    if let Some(pipeline) = request.search_pipeline.as_deref().filter(|p| !p.is_empty()) {
        kept.insert("search_pipeline".to_owned(), pipeline.to_owned());
    }
    kept
}

/// A rendered `_search/template` request ready to dispatch through `_search`.
pub struct RenderedSearch {
    /// Rendered JSON search body.
    pub body: String,
    /// Search URL parameters kept from the request and template `search_pipeline`.
    pub params: BTreeMap<String, String>,
}

/// One rendered item of an `_msearch/template` request.
pub enum RenderedMsearchItem {
    /// Valid rendered search ready to execute.
    Search {
        /// Optional target index expression for this item.
        expr: Option<String>,
        /// URL parameters for this item.
        params: BTreeMap<String, String>,
        /// Rendered JSON search body.
        body: String,
    },
    /// Template-level failure rendered as a JSON response entry.
    Error(Vec<u8>),
}

/// Parses, validates, and renders a `_search/template` request on the receiving node so the
/// caller can run the resulting body through the normal cluster search steps.
///
/// `Ok(Err(resp))` carries a template/script error response matching [`op_search_template`].
pub fn prepare_search_template(
    engine: &SingleNodeEngine,
    body: &[u8],
    extra: &BTreeMap<String, String>,
) -> QuorixResult<Result<RenderedSearch, Resp>> {
    let request = parse_template_request(&parse_body(body)?)?;
    validate(&[&request])?;
    let rendered = match render_request(engine, &request) {
        Ok(rendered) => rendered,
        Err(err) => return Ok(Err(err.into_response()?)),
    };
    Ok(Ok(RenderedSearch {
        body: search_body(&rendered, &request),
        params: request_params(extra, &request),
    }))
}

/// Parses, validates, and renders every item of an `_msearch/template` request on the receiving
/// node so valid items can run through the cluster search steps.
pub fn prepare_msearch_template(
    engine: &SingleNodeEngine,
    default_expr: Option<&str>,
    body: &[u8],
    extra: &BTreeMap<String, String>,
) -> QuorixResult<Vec<RenderedMsearchItem>> {
    if body.trim_ascii().is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body or source parameter is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if let Some(raw) = extra.get("max_concurrent_searches") {
        let parsed: i32 = raw.parse().map_err(|_| QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse int parameter [max_concurrent_searches] with value [{raw}]"
            ),
        })?;
        if parsed < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: "maxConcurrentSearchRequests must be positive".to_owned(),
            });
        }
    }
    let items = crate::search_dsl::parse_msearch_items(body)?;
    let mut requests = Vec::with_capacity(items.len());
    for item in &items {
        let val: Value =
            serde_json::from_slice(&item.body).map_err(|err| QuorixError::Parsing {
                reason: format!("Failed to parse request body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let request = parse_template_request(&val)?;
        if request.script.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "Malformed search template".to_owned(),
            });
        }
        requests.push(request);
    }
    validate(&requests.iter().collect::<Vec<_>>())?;
    if requests.len() > MAX_TEMPLATE_BATCH_SIZE {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Batch size {} exceeds search.max_multi_search_template_requests limit of {MAX_TEMPLATE_BATCH_SIZE}. Reduce the number of templates per request or raise the limit.",
                requests.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(requests.len());
    let mut any_valid = false;
    for (item, request) in items.iter().zip(&requests) {
        match render_request(engine, request) {
            Ok(rendered) if serde_json::from_str::<Value>(&rendered).is_err() => {
                let at_end = serde_json::from_str::<Value>(&rendered).is_err_and(|e| e.is_eof());
                let entry = match at_end
                    .then(|| unknown_query_before_end(&rendered))
                    .flatten()
                {
                    Some(err) => {
                        let (error, status) = TemplateError::Failure(err).error_value();
                        json!({"error": error, "status": status})
                    }
                    None => invalid_json_error(&rendered, at_end),
                };
                out.push(RenderedMsearchItem::Error(
                    serde_json::to_vec(&entry).unwrap_or_default(),
                ));
            }
            Ok(rendered) => {
                any_valid = true;
                let mut item_params = extra.clone();
                item_params.extend(item.params.iter().map(|(k, v)| (k.clone(), v.clone())));
                out.push(RenderedMsearchItem::Search {
                    expr: item.index.as_deref().or(default_expr).map(str::to_owned),
                    params: request_params(&item_params, request),
                    body: search_body(&rendered, request),
                });
            }
            Err(err) => {
                let (error, status) = err.error_value();
                out.push(RenderedMsearchItem::Error(
                    serde_json::to_vec(&json!({"error": error, "status": status}))
                        .unwrap_or_default(),
                ));
            }
        }
    }
    if !any_valid {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: no requests added;".to_owned(),
        });
    }
    Ok(out)
}

/// `GET|POST [/{index}]/_search/template`.
pub(crate) fn op_search_template(
    engine: &Arc<SingleNodeEngine>,
    input: &SearchInput,
) -> QuorixResult<Resp> {
    let request = parse_template_request(&parse_body(&input.body)?)?;
    validate(&[&request])?;
    let rendered = match render_request(engine, &request) {
        Ok(rendered) => rendered,
        Err(err) => return err.into_response(),
    };
    let body = search_body(&rendered, &request);
    let params = request_params(&input.extra, &request);
    let mut out = Vec::with_capacity(512);
    crate::core_handler::run_search(
        engine,
        input.index.as_deref(),
        body.as_bytes(),
        &params,
        &input.sec,
        &mut out,
        Some(200),
    )?;
    Ok(json_response(StatusCode::OK, out))
}

/// `GET|POST [/_render]/template[/{id}]`.
pub(crate) fn op_render_search_template(
    engine: &Arc<SingleNodeEngine>,
    input: &SearchInput,
) -> QuorixResult<Resp> {
    let mut request = parse_template_request(&parse_body(&input.body)?)?;
    if let Some(id) = input.id.as_deref() {
        request.script_type = Some(ScriptType::Stored);
        request.script = Some(id.to_owned());
    }
    validate(&[&request])?;
    let rendered = match render_request(engine, &request) {
        Ok(rendered) => rendered,
        Err(err) => return err.into_response(),
    };
    // Output that is JSON is passed on as it was rendered; other output is returned as text.
    let body = if serde_json::from_str::<Value>(&rendered).is_ok() {
        format!("{{\"template_output\":{rendered}}}").into_bytes()
    } else {
        serde_json::to_vec(&json!({"template_output": rendered})).map_err(|err| {
            QuorixError::Internal {
                reason: format!("failed to serialize response JSON: {err}"),
                caused_by: None,
            }
        })?
    };
    Ok(json_response(StatusCode::OK, body))
}

/// A streaming parser reaches an unknown query type before the end of a truncated body; this
/// closes the open objects and arrays of `rendered` and returns that error, if there is one.
fn unknown_query_before_end(rendered: &str) -> Option<QuorixError> {
    let mut stack = Vec::new();
    let (mut in_string, mut escaped) = (false, false);
    for c in rendered.chars() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' => {
                stack.pop();
            }
            _ => {}
        }
    }
    if in_string || stack.is_empty() {
        return None;
    }
    let mut completed = rendered.to_owned();
    completed.extend(stack.iter().rev());
    let err =
        crate::search_dsl::parse_search_request(completed.as_bytes(), &BTreeMap::new()).err()?;
    err.to_string().contains("unknown query [").then_some(err)
}

/// `GET|POST [/{index}]/_msearch/template`.
/// The answer for a template that rendered to text that is not JSON.
fn invalid_json_error(rendered: &str, at_end: bool) -> serde_json::Value {
    if at_end {
        let reason = "Unexpected end-of-input: expected close marker for Object (start marker at [Source: REDACTED (`StreamReadFeature.INCLUDE_SOURCE_IN_LOCATION` disabled); byte offset: #UNKNOWN])\n at [Source: REDACTED (`StreamReadFeature.INCLUDE_SOURCE_IN_LOCATION` disabled); byte offset: #UNKNOWN]";
        return json!({
            "error": {
                "root_cause": [{"type": "unexpected_end_of_input_exception", "reason": reason}],
                "type": "unexpected_end_of_input_exception",
                "reason": reason
            },
            "status": 400
        });
    }
    let token: String = rendered
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .find(|word| {
            !word.is_empty()
                && !matches!(*word, "true" | "false" | "null")
                && word.parse::<f64>().is_err()
        })
        .unwrap_or_default()
        .to_owned();
    let reason = format!(
        "Unrecognized token '{token}': was expecting (JSON String, Number, Array, Object or token 'null', 'true' or 'false')\n at [Source: REDACTED (`StreamReadFeature.INCLUDE_SOURCE_IN_LOCATION` disabled); byte offset: #UNKNOWN]"
    );
    json!({
        "error": {
            "root_cause": [{"type": "json_parse_exception", "reason": reason}],
            "type": "json_parse_exception",
            "reason": reason
        },
        "status": 400
    })
}

pub(crate) fn op_msearch_template(
    engine: &Arc<SingleNodeEngine>,
    input: &SearchInput,
) -> QuorixResult<Resp> {
    if input.body.trim_ascii().is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body or source parameter is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if let Some(raw) = input.extra.get("max_concurrent_searches") {
        let parsed: i32 = raw.parse().map_err(|_| QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse int parameter [max_concurrent_searches] with value [{raw}]"
            ),
        })?;
        if parsed < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: "maxConcurrentSearchRequests must be positive".to_owned(),
            });
        }
    }
    let default_expr = input.index.as_deref();
    let items = crate::search_dsl::parse_msearch_items(&input.body)?;
    let mut requests = Vec::with_capacity(items.len());
    for item in &items {
        let body: Value =
            serde_json::from_slice(&item.body).map_err(|err| QuorixError::Parsing {
                reason: format!("Failed to parse request body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let request = parse_template_request(&body)?;
        if request.script.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "Malformed search template".to_owned(),
            });
        }
        requests.push(request);
    }
    validate(&requests.iter().collect::<Vec<_>>())?;
    if requests.len() > MAX_TEMPLATE_BATCH_SIZE {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Batch size {} exceeds search.max_multi_search_template_requests limit of {MAX_TEMPLATE_BATCH_SIZE}. Reduce the number of templates per request or raise the limit.",
                requests.len()
            ),
        });
    }

    // Items whose template cannot be rendered into JSON fail on their own; when every item
    // fails nothing is left to run.
    let mut broken: Vec<Option<serde_json::Value>> = Vec::with_capacity(requests.len());
    for request in &requests {
        broken.push(match render_request(engine, request) {
            Ok(rendered) if serde_json::from_str::<Value>(&rendered).is_err() => {
                let at_end = serde_json::from_str::<Value>(&rendered).is_err_and(|e| e.is_eof());
                match at_end
                    .then(|| unknown_query_before_end(&rendered))
                    .flatten()
                {
                    Some(err) => {
                        let (error, status) = TemplateError::Failure(err).error_value();
                        Some(json!({"error": error, "status": status}))
                    }
                    None => Some(invalid_json_error(&rendered, at_end)),
                }
            }
            Err(err) => {
                let (error, status) = err.error_value();
                Some(json!({"error": error, "status": status}))
            }
            Ok(_) => None,
        });
    }
    if broken.iter().all(Option::is_some) {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: no requests added;".to_owned(),
        });
    }

    let started = std::time::Instant::now();
    let mut responses: Vec<Vec<u8>> = Vec::with_capacity(requests.len());
    for ((item, request), broken) in items.iter().zip(&requests).zip(broken) {
        if let Some(failure) = broken {
            responses.push(serde_json::to_vec(&failure).unwrap_or_default());
            continue;
        }
        let mut item_params = input.extra.clone();
        item_params.extend(item.params.iter().map(|(k, v)| (k.clone(), v.clone())));
        let params = request_params(&item_params, request);
        let expr = item.index.as_deref().or(default_expr);
        let outcome = render_request(engine, request).and_then(|rendered| {
            let body = search_body(&rendered, request);
            let mut out = Vec::with_capacity(512);
            crate::core_handler::run_search(
                engine,
                expr,
                body.as_bytes(),
                &params,
                &input.sec,
                &mut out,
                Some(200),
            )
            .map(|()| out)
            .map_err(TemplateError::from)
        });
        responses.push(match outcome {
            Ok(out) => out,
            Err(err) => {
                let (error, status) = err.error_value();
                serde_json::to_vec(&json!({"error": error, "status": status})).unwrap_or_default()
            }
        });
    }
    let took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut out = Vec::with_capacity(64 + responses.iter().map(Vec::len).sum::<usize>());
    out.extend_from_slice(format!("{{\"took\":{took},\"responses\":[").as_bytes());
    for (index, response) in responses.iter().enumerate() {
        if index > 0 {
            out.push(b',');
        }
        out.extend_from_slice(response);
    }
    out.extend_from_slice(b"]}");
    Ok(json_response(StatusCode::OK, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_object_and_stored_templates() {
        let inline = parse_template_request(&json!({
            "source": {"query": {"match": {"f": "{{q}}"}}},
            "params": {"q": "x"},
            "explain": true
        }))
        .expect("inline");
        assert_eq!(inline.script_type, Some(ScriptType::Inline));
        assert_eq!(
            inline.script.as_deref(),
            Some(r#"{"query":{"match":{"f":"{{q}}"}}}"#)
        );
        assert!(inline.explain);
        let stored = parse_template_request(&json!({"id": "t1"})).expect("stored");
        assert_eq!(stored.script_type, Some(ScriptType::Stored));
        assert!(parse_template_request(&json!({"bogus": 1})).is_err());
    }

    #[test]
    fn validation_lists_every_problem() {
        let empty = TemplateRequest::default();
        let err = validate(&[&empty]).expect_err("invalid");
        assert!(matches!(
            err,
            QuorixError::ActionRequestValidation { reason }
                if reason == "Validation Failed: 1: template is missing;2: template's script type is missing;"
        ));
    }

    #[test]
    fn compile_failures_are_script_exceptions() {
        let (error, status) = TemplateError::Script {
            message: "Failed to close 'a' tag @[query-template:1]".to_owned(),
            source: "{{#a}}".to_owned(),
        }
        .error_value();
        assert_eq!(status, 400);
        assert_eq!(error["type"], "script_exception");
        assert_eq!(error["lang"], "mustache");
        assert_eq!(error["caused_by"]["type"], "mustache_exception");
        assert_eq!(error["root_cause"][0]["script"], "{{#a}}");
    }

    #[test]
    fn search_body_takes_explain_from_the_request() {
        let request = TemplateRequest::default();
        assert_eq!(
            search_body(r#"{"explain":true,"size":1}"#, &request),
            r#"{"size":1}"#
        );
        assert_eq!(search_body("not json", &request), "not json");
    }
}
