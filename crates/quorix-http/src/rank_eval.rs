//! `_rank_eval`: ranking evaluation with the `precision`, `recall`, `mean_reciprocal_rank`,
//! `dcg` and `expected_reciprocal_rank` metrics.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use hyper::StatusCode;
use quorix_common::{CausedBy, QuorixError, QuorixResult};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::sax::parser::XCONTENT_PARSE_PREFIX;
use crate::search_template::{
    CompiledTemplate, ScriptType, SearchInput, TemplateError, compile_template, parse_body,
};
use crate::server::{FullBytesBody, json_response};

type Resp = hyper::Response<FullBytesBody>;

const DEFAULT_K: i64 = 10;
const DEFAULT_THRESHOLD: i64 = 1;
const DEFAULT_MAX_CONCURRENT_SEARCHES: i64 = 10;
const SEARCH_PARAMS: &[&str] = &[
    "ignore_unavailable",
    "allow_no_indices",
    "expand_wildcards",
    "search_type",
];

// ---------------------------------------------------------------------------------------------
// Parse errors: a chain of exceptions, the outermost first.
// ---------------------------------------------------------------------------------------------

struct ParseFailure {
    chain: Vec<(&'static str, String)>,
}

type Parsed<T> = Result<T, ParseFailure>;

impl ParseFailure {
    fn x_content(message: String) -> Self {
        Self {
            chain: vec![("x_content_parse_exception", message)],
        }
    }

    fn illegal_argument(message: impl Into<String>) -> Self {
        Self {
            chain: vec![("illegal_argument_exception", message.into())],
        }
    }

    fn parsing(message: String) -> Self {
        Self {
            chain: vec![("parsing_exception", message)],
        }
    }

    /// The failure of a field in the object parser `parser`.
    fn field(self, parser: &str, field: &str) -> Self {
        self.wrapped(format!("[{parser}] failed to parse field [{field}]"))
    }

    fn wrapped(mut self, message: String) -> Self {
        self.chain.insert(0, ("x_content_parse_exception", message));
        self
    }

    /// A constructor that rejected its arguments.
    fn build(parser: &str, cause: &'static str, message: &str) -> Self {
        Self {
            chain: vec![
                (
                    "x_content_parse_exception",
                    format!("Failed to build [{parser}] after last required field arrived"),
                ),
                (cause, message.to_owned()),
            ],
        }
    }

    fn into_error(self) -> QuorixError {
        let mut parts = self.chain.into_iter();
        let (kind, reason) = parts
            .next()
            .unwrap_or(("illegal_argument_exception", String::new()));
        let rest: Vec<(&str, String)> = parts.collect();
        let cause = rest
            .into_iter()
            .rev()
            .fold(None, |inner: Option<CausedBy>, (kind, reason)| {
                let node = CausedBy::new(kind, reason);
                Some(match inner {
                    Some(inner) => node.with_cause(inner),
                    None => node,
                })
            });
        match kind {
            "x_content_parse_exception" => QuorixError::Parsing {
                reason: format!("{XCONTENT_PARSE_PREFIX}{reason}"),
                line: None,
                col: None,
                caused_by: cause.map(Box::new),
            },
            "parsing_exception" => QuorixError::Parsing {
                reason,
                line: None,
                col: None,
                caused_by: cause.map(Box::new),
            },
            _ => QuorixError::IllegalArgument { reason },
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

fn unsupported(parser: &str, field: &str, value: &Value) -> ParseFailure {
    ParseFailure::x_content(format!(
        "[{parser}] {field} doesn't support values of type: {}",
        token_name(value)
    ))
}

fn object<'a>(parser: &str, value: &'a Value) -> Parsed<&'a Map<String, Value>> {
    value.as_object().ok_or_else(|| {
        ParseFailure::x_content(format!(
            "[{parser}] Expected START_OBJECT but was: {}",
            token_name(value)
        ))
    })
}

fn unknown_field(parser: &str, field: &str) -> ParseFailure {
    ParseFailure::x_content(format!("[{parser}] unknown field [{field}]"))
}

fn int_field(parser: &str, field: &str, value: &Value) -> Parsed<i64> {
    let number = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => match text.trim().parse::<f64>() {
            Ok(parsed) => Some(parsed),
            Err(_) => {
                let mut failure =
                    ParseFailure::x_content(format!("[{parser}] failed to parse field [{field}]"));
                failure.chain.push((
                    "number_format_exception",
                    format!("For input string: \"{text}\""),
                ));
                return Err(failure);
            }
        },
        other => return Err(unsupported(parser, field, other)),
    };
    #[allow(clippy::cast_possible_truncation)]
    Ok(number.unwrap_or(0.0).trunc() as i64)
}

fn bool_field(parser: &str, field: &str, value: &Value) -> Parsed<bool> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) if text == "true" => Ok(true),
        Value::String(text) if text == "false" => Ok(false),
        Value::String(text) => {
            let mut failure =
                ParseFailure::x_content(format!("[{parser}] failed to parse field [{field}]"));
            failure.chain.push((
                "illegal_argument_exception",
                format!("Failed to parse value [{text}] as only [true] or [false] are allowed."),
            ));
            Err(failure)
        }
        other => Err(unsupported(parser, field, other)),
    }
}

fn string_field(parser: &str, field: &str, value: &Value) -> Parsed<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        other => Err(unsupported(parser, field, other)),
    }
}

/// The elements of an object array field (a single object counts as one element).
fn elements<'a>(parser: &str, field: &str, value: &'a Value) -> Parsed<Vec<&'a Value>> {
    match value {
        Value::Array(items) => Ok(items.iter().collect()),
        Value::Object(_) => Ok(vec![value]),
        other => Err(unsupported(parser, field, other)),
    }
}

// ---------------------------------------------------------------------------------------------
// The specification of a ranking evaluation.
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
struct RatedDoc {
    index: String,
    id: String,
    rating: i64,
}

struct RatedRequest {
    id: String,
    request: Option<Value>,
    ratings: Vec<RatedDoc>,
    params: Map<String, Value>,
    template_id: Option<String>,
    summary_fields: Vec<String>,
}

enum Metric {
    Precision {
        threshold: i64,
        ignore_unlabeled: bool,
        k: i64,
    },
    Recall {
        threshold: i64,
        k: i64,
    },
    ReciprocalRank {
        threshold: i64,
        k: i64,
    },
    Dcg {
        normalize: bool,
        unknown_rating: Option<i64>,
        k: i64,
    },
    ExpectedReciprocalRank {
        max_relevance: i64,
        unknown_rating: Option<i64>,
        k: i64,
    },
}

struct TemplateDefinition {
    id: String,
    script_type: ScriptType,
    script: String,
    content_type: Option<String>,
}

struct Spec {
    requests: Vec<RatedRequest>,
    metric: Metric,
    templates: Vec<TemplateDefinition>,
    max_concurrent_searches: i64,
}

fn required(names: &[(&str, bool)]) -> Parsed<()> {
    let missing: Vec<&str> = names
        .iter()
        .filter(|(_, present)| !present)
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(ParseFailure::illegal_argument(format!(
            "Required [{}]",
            missing.join(", ")
        )))
    }
}

fn parse_rated_doc(value: &Value) -> Parsed<RatedDoc> {
    const PARSER: &str = "rated_document";
    let members = object(PARSER, value)?;
    let (mut index, mut id, mut rating) = (None, None, None);
    for (field, value) in members {
        match field.as_str() {
            "_index" => index = Some(string_field(PARSER, field, value)?),
            "_id" => id = Some(string_field(PARSER, field, value)?),
            "rating" => rating = Some(int_field(PARSER, field, value)?),
            other => return Err(unknown_field(PARSER, other)),
        }
    }
    required(&[
        ("_index", index.is_some()),
        ("_id", id.is_some()),
        ("rating", rating.is_some()),
    ])?;
    let (index, id) = (index.unwrap_or_default(), id.unwrap_or_default());
    if index.is_empty() {
        return Err(ParseFailure::build(
            PARSER,
            "illegal_argument_exception",
            "Index must be set for each rated document",
        ));
    }
    if id.is_empty() {
        return Err(ParseFailure::build(
            PARSER,
            "illegal_argument_exception",
            "DocId must be set for each rated document",
        ));
    }
    Ok(RatedDoc {
        index,
        id,
        rating: rating.unwrap_or_default(),
    })
}

/// A flag given as a boolean or as the text `true`.
fn is_true(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => text == "true",
        _ => false,
    }
}

/// Checks that an evaluated query holds nothing a ranking evaluation cannot use.
fn validate_evaluated_query(request: &Value) -> Result<(), String> {
    let present = |key: &str| request.get(key).is_some_and(|value| !value.is_null());
    if present("suggest") {
        return Err("Query in rated requests should not contain a suggest section.".to_owned());
    }
    if present("aggregations") || present("aggs") {
        return Err("Query in rated requests should not contain aggregations.".to_owned());
    }
    if present("highlight") {
        return Err("Query in rated requests should not contain a highlighter section.".to_owned());
    }
    if is_true(request.get("explain")) {
        return Err("Query in rated requests should not use explain.".to_owned());
    }
    if is_true(request.get("profile")) {
        return Err("Query in rated requests should not use profile.".to_owned());
    }
    Ok(())
}

fn parse_rated_request(value: &Value) -> Parsed<RatedRequest> {
    const PARSER: &str = "request";
    const AMBIGUOUS: &str = "Ambiguous rated request: Set both, verbatim test request and test request template parameters.";
    let members = object(PARSER, value)?;
    let mut id = None;
    let mut ratings = None;
    let mut request = None;
    let mut params: Option<Map<String, Value>> = None;
    let mut template_id = None;
    let mut summary_fields = Vec::new();
    for (field, value) in members {
        match field.as_str() {
            "id" => id = Some(string_field(PARSER, field, value)?),
            "ratings" => {
                let mut docs = Vec::new();
                for element in elements(PARSER, field, value)? {
                    docs.push(parse_rated_doc(element).map_err(|f| f.field(PARSER, field))?);
                }
                ratings = Some(docs);
            }
            "request" => match value {
                Value::Object(_) => request = Some(value.clone()),
                other => return Err(unsupported(PARSER, field, other)),
            },
            "params" => match value {
                Value::Object(map) => params = Some(map.clone()),
                other => return Err(unsupported(PARSER, field, other)),
            },
            "summary_fields" => match value {
                Value::String(name) => summary_fields.push(name.clone()),
                Value::Array(names) => {
                    for name in names {
                        summary_fields.push(string_field(PARSER, field, name)?);
                    }
                }
                other => return Err(unsupported(PARSER, field, other)),
            },
            "template_id" => template_id = Some(string_field(PARSER, field, value)?),
            other => return Err(unknown_field(PARSER, other)),
        }
    }
    required(&[("id", id.is_some()), ("ratings", ratings.is_some())])?;
    let (id, ratings) = (id.unwrap_or_default(), ratings.unwrap_or_default());
    let params = params.unwrap_or_default();
    let build = |message: &str| ParseFailure::build(PARSER, "illegal_argument_exception", message);
    if !params.is_empty() && request.is_some() {
        return Err(build(AMBIGUOUS));
    }
    if template_id.is_some() && request.is_some() {
        return Err(build(AMBIGUOUS));
    }
    if params.is_empty() && request.is_none() {
        return Err(build(
            "Need to set at least test request or test request template parameters.",
        ));
    }
    if !params.is_empty() && template_id.is_none() {
        return Err(build(
            "If template parameters are supplied need to set id of template to apply them to too.",
        ));
    }
    if let Some(request) = &request {
        validate_evaluated_query(request).map_err(|message| build(&message))?;
        if let Some(query) = request.get("query") {
            quorix_query::parse_query_dsl_bytes(query.to_string().as_bytes())
                .map_err(|err| ParseFailure::parsing(err.to_string()))?;
        }
    }
    let mut seen = std::collections::HashSet::new();
    for doc in &ratings {
        if !seen.insert((doc.index.as_str(), doc.id.as_str())) {
            return Err(build(&format!(
                "Found duplicate rated document key [{{\"_index\":\"{}\",\"_id\":\"{}\"}}] in evaluation request [{id}]",
                doc.index, doc.id
            )));
        }
    }
    Ok(RatedRequest {
        id,
        request,
        ratings,
        params,
        template_id,
        summary_fields,
    })
}

fn threshold_and_k(parser: &str, threshold: i64, k: i64) -> Parsed<()> {
    let build = |message: &str| ParseFailure::build(parser, "illegal_argument_exception", message);
    if threshold < 0 {
        return Err(build(
            "Relevant rating threshold for precision must be positive integer.",
        ));
    }
    if k <= 0 {
        return Err(build("Window size k must be positive."));
    }
    Ok(())
}

/// Reads the fields of a metric: each entry of `fields` is a name and its kind (`i`, `b`).
fn metric_fields<'a>(
    parser: &str,
    body: &'a Value,
    fields: &[(&str, char)],
) -> Parsed<HashMap<&'a str, Value>> {
    let members = object(parser, body)?;
    let mut found = HashMap::new();
    for (field, value) in members {
        let Some((_, kind)) = fields.iter().find(|(name, _)| name == field) else {
            return Err(unknown_field(parser, field));
        };
        let parsed = match kind {
            'b' => Value::Bool(bool_field(parser, field, value)?),
            _ => Value::from(int_field(parser, field, value)?),
        };
        found.insert(field.as_str(), parsed);
    }
    Ok(found)
}

fn parse_metric_body(name: &str, body: &Value) -> Parsed<Metric> {
    let int = |found: &HashMap<&str, Value>, field: &str, default: i64| {
        found.get(field).and_then(Value::as_i64).unwrap_or(default)
    };
    let optional_int =
        |found: &HashMap<&str, Value>, field: &str| found.get(field).and_then(Value::as_i64);
    match name {
        "precision" => {
            let found = metric_fields(
                "precision",
                body,
                &[
                    ("relevant_rating_threshold", 'i'),
                    ("ignore_unlabeled", 'b'),
                    ("k", 'i'),
                ],
            )?;
            let threshold = int(&found, "relevant_rating_threshold", DEFAULT_THRESHOLD);
            let k = int(&found, "k", DEFAULT_K);
            threshold_and_k("precision", threshold, k)?;
            Ok(Metric::Precision {
                threshold,
                ignore_unlabeled: found.get("ignore_unlabeled") == Some(&Value::Bool(true)),
                k,
            })
        }
        "recall" => {
            let found = metric_fields(
                "recall",
                body,
                &[("relevant_rating_threshold", 'i'), ("k", 'i')],
            )?;
            let threshold = int(&found, "relevant_rating_threshold", DEFAULT_THRESHOLD);
            let k = int(&found, "k", DEFAULT_K);
            threshold_and_k("recall", threshold, k)?;
            Ok(Metric::Recall { threshold, k })
        }
        "mean_reciprocal_rank" => {
            let found = metric_fields(
                "reciprocal_rank",
                body,
                &[("relevant_rating_threshold", 'i'), ("k", 'i')],
            )?;
            let threshold = int(&found, "relevant_rating_threshold", DEFAULT_THRESHOLD);
            let k = int(&found, "k", DEFAULT_K);
            threshold_and_k("reciprocal_rank", threshold, k)?;
            Ok(Metric::ReciprocalRank { threshold, k })
        }
        "dcg" => {
            let found = metric_fields(
                "dcg",
                body,
                &[("normalize", 'b'), ("unknown_doc_rating", 'i'), ("k", 'i')],
            )?;
            Ok(Metric::Dcg {
                normalize: found.get("normalize") == Some(&Value::Bool(true)),
                unknown_rating: optional_int(&found, "unknown_doc_rating"),
                k: int(&found, "k", DEFAULT_K),
            })
        }
        _ => {
            let found = metric_fields(
                "dcg",
                body,
                &[
                    ("maximum_relevance", 'i'),
                    ("unknown_doc_rating", 'i'),
                    ("k", 'i'),
                ],
            )?;
            required(&[("maximum_relevance", found.contains_key("maximum_relevance"))])?;
            Ok(Metric::ExpectedReciprocalRank {
                max_relevance: int(&found, "maximum_relevance", 0),
                unknown_rating: optional_int(&found, "unknown_doc_rating"),
                k: int(&found, "k", DEFAULT_K),
            })
        }
    }
}

fn parse_metric(value: &Value) -> Parsed<Metric> {
    let members = value
        .as_object()
        .ok_or_else(|| unsupported("rank_eval", "metric", value))?;
    let Some((name, body)) = members.iter().next() else {
        return Err(ParseFailure::parsing(
            "Failed to parse object: expecting token of type [FIELD_NAME] but found [END_OBJECT]"
                .to_owned(),
        )
        .field("rank_eval", "metric"));
    };
    if !matches!(
        name.as_str(),
        "precision" | "recall" | "mean_reciprocal_rank" | "dcg" | "expected_reciprocal_rank"
    ) {
        let mut failure =
            ParseFailure::x_content("[rank_eval] failed to parse field [metric]".to_owned());
        failure.chain.push((
            "named_object_not_found_exception",
            format!("unknown field [{name}]"),
        ));
        return Err(failure);
    }
    let metric = parse_metric_body(name, body).map_err(|f| f.field("rank_eval", "metric"))?;
    if members.len() > 1 {
        return Err(ParseFailure::parsing(
            "Failed to parse object: expecting token of type [END_OBJECT] but found [FIELD_NAME]"
                .to_owned(),
        )
        .field("rank_eval", "metric"));
    }
    Ok(metric)
}

fn parse_template(value: &Value) -> Parsed<TemplateDefinition> {
    const PARSER: &str = "script_with_id";
    let members = object(PARSER, value)?;
    let (mut id, mut script) = (None, None);
    for (field, value) in members {
        match field.as_str() {
            "id" => id = Some(string_field(PARSER, field, value)?),
            "template" => {
                let parsed = parse_script(value).map_err(|f| f.field(PARSER, field))?;
                script = Some(parsed);
            }
            other => return Err(unknown_field(PARSER, other)),
        }
    }
    required(&[("id", id.is_some()), ("template", script.is_some())])?;
    let (script_type, script, content_type) =
        script.unwrap_or((ScriptType::Inline, String::new(), None));
    Ok(TemplateDefinition {
        id: id.unwrap_or_default(),
        script_type,
        script,
        content_type,
    })
}

/// A script of a template: its type, its source or id, and its `content_type` option.
fn parse_script(value: &Value) -> Parsed<(ScriptType, String, Option<String>)> {
    const PARSER: &str = "script";
    let members = value
        .as_object()
        .ok_or_else(|| unsupported("script_with_id", "template", value))?;
    let mut script_type = None;
    let mut code = String::new();
    let mut lang = None;
    let mut options: BTreeMap<String, String> = BTreeMap::new();
    for (field, value) in members {
        match field.as_str() {
            "source" | "inline" => {
                if script_type.is_some() {
                    return Err(ParseFailure::illegal_argument(
                        "must only use one of [source, id] when specifying a script",
                    ));
                }
                script_type = Some(ScriptType::Inline);
                match value {
                    Value::String(text) => code.clone_from(text),
                    Value::Object(_) => {
                        code = value.to_string();
                        options.insert("content_type".to_owned(), "application/json".to_owned());
                    }
                    other => return Err(unsupported(PARSER, field, other)),
                }
            }
            "id" => {
                if script_type.is_some() {
                    return Err(ParseFailure::illegal_argument(
                        "must only use one of [source, id] when specifying a script",
                    ));
                }
                script_type = Some(ScriptType::Stored);
                code = string_field(PARSER, field, value)?;
            }
            "lang" => lang = Some(string_field(PARSER, field, value)?),
            "options" => match value {
                Value::Object(map) => {
                    for (key, option) in map {
                        options.insert(key.clone(), option.as_str().unwrap_or_default().to_owned());
                    }
                }
                other => return Err(unsupported(PARSER, field, other)),
            },
            "params" => {
                if !value.is_object() {
                    return Err(unsupported(PARSER, field, value));
                }
            }
            other => return Err(unknown_field(PARSER, other)),
        }
    }
    let Some(script_type) = script_type else {
        return Err(ParseFailure::illegal_argument(
            "must specify either [source] for an inline script or [id] for a stored script",
        ));
    };
    match script_type {
        ScriptType::Inline => {
            if options.len() > 1 || options.keys().any(|key| key != "content_type") {
                options.remove("content_type");
                let listed: Vec<String> = options.iter().map(|(k, v)| format!("{k}={v}")).collect();
                return Err(ParseFailure::illegal_argument(format!(
                    "illegal compiler options [{{{}}}] specified",
                    listed.join(", ")
                )));
            }
            if let Some(lang) = lang.as_deref().filter(|lang| *lang != "mustache") {
                return Err(ParseFailure::illegal_argument(format!(
                    "script_lang not supported [{lang}]"
                )));
            }
        }
        ScriptType::Stored => {
            if lang.is_some() {
                return Err(ParseFailure::illegal_argument(
                    "illegally specified <lang> for a stored script",
                ));
            }
            if !options.is_empty() {
                return Err(ParseFailure::illegal_argument(
                    "field [options] cannot be specified using a stored script",
                ));
            }
        }
    }
    Ok((script_type, code, options.get("content_type").cloned()))
}

fn parse_spec(root: &Value) -> Parsed<Spec> {
    const PARSER: &str = "rank_eval";
    let members = object(PARSER, root)?;
    let mut requests = None;
    let mut metric = None;
    let mut templates = None;
    let mut max_concurrent_searches = DEFAULT_MAX_CONCURRENT_SEARCHES;
    for (field, value) in members {
        match field.as_str() {
            "requests" => {
                let mut parsed = Vec::new();
                for element in elements(PARSER, field, value)? {
                    parsed.push(parse_rated_request(element).map_err(|f| f.field(PARSER, field))?);
                }
                requests = Some(parsed);
            }
            "metric" => metric = Some(parse_metric(value)?),
            "templates" => {
                let mut parsed = Vec::new();
                for element in elements(PARSER, field, value)? {
                    parsed.push(parse_template(element).map_err(|f| f.field(PARSER, field))?);
                }
                templates = Some(parsed);
            }
            "max_concurrent_searches" => {
                max_concurrent_searches = int_field(PARSER, field, value)?;
            }
            other => return Err(unknown_field(PARSER, other)),
        }
    }
    required(&[
        ("requests", requests.is_some()),
        ("metric", metric.is_some()),
    ])?;
    let (requests, metric) = (
        requests.unwrap_or_default(),
        metric.unwrap_or(Metric::Dcg {
            normalize: false,
            unknown_rating: None,
            k: DEFAULT_K,
        }),
    );
    let templates = templates.unwrap_or_default();
    if requests.is_empty() {
        return Err(ParseFailure::build(
            PARSER,
            "illegal_argument_exception",
            "Cannot evaluate ranking if no search requests with rated results are provided. Seen: []",
        ));
    }
    if templates.is_empty()
        && let Some(request) = requests.iter().find(|request| request.request.is_none())
    {
        return Err(ParseFailure::build(
            PARSER,
            "illegal_state_exception",
            &format!(
                "Cannot evaluate ranking if neither template nor evaluation request is provided. Seen for request id: {}",
                request.id
            ),
        ));
    }
    Ok(Spec {
        requests,
        metric,
        templates,
        max_concurrent_searches,
    })
}

// ---------------------------------------------------------------------------------------------
// Metrics.
// ---------------------------------------------------------------------------------------------

impl Metric {
    fn k(&self) -> i64 {
        match self {
            Self::Precision { k, .. }
            | Self::Recall { k, .. }
            | Self::ReciprocalRank { k, .. }
            | Self::Dcg { k, .. }
            | Self::ExpectedReciprocalRank { k, .. } => *k,
        }
    }
}

struct RatedHit {
    hit: Value,
    index: String,
    id: String,
    rating: Option<i64>,
}

struct Quality {
    score: f64,
    hits: Vec<RatedHit>,
    details: Value,
}

fn join_ratings(hits: &[Value], docs: &[RatedDoc]) -> Vec<RatedHit> {
    let ratings: HashMap<(&str, &str), i64> = docs
        .iter()
        .map(|doc| ((doc.index.as_str(), doc.id.as_str()), doc.rating))
        .collect();
    hits.iter()
        .map(|hit| {
            let text = |key: &str| {
                hit.get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned()
            };
            let (index, id) = (text("_index"), text("_id"));
            let rating = ratings.get(&(index.as_str(), id.as_str())).copied();
            RatedHit {
                hit: hit.clone(),
                index,
                id,
                rating,
            }
        })
        .collect()
}

fn power_of_two(exponent: i64) -> f64 {
    2f64.powi(i32::try_from(exponent).unwrap_or(i32::MAX))
}

fn dcg_of(ratings: &[Option<i64>]) -> f64 {
    let mut dcg = 0.0;
    let mut rank = 1.0_f64;
    for rating in ratings {
        if let Some(rating) = rating {
            dcg += (power_of_two(*rating) - 1.0) / ((rank + 1.0).ln() / 2.0_f64.ln());
        }
        rank += 1.0;
    }
    dcg
}

fn evaluate(metric: &Metric, hits: &[Value], docs: &[RatedDoc]) -> Quality {
    let mut rated = join_ratings(hits, docs);
    let (score, details) = match metric {
        Metric::Precision {
            threshold,
            ignore_unlabeled,
            ..
        } => {
            let (mut relevant, mut retrieved) = (0_i64, 0_i64);
            for hit in &rated {
                match hit.rating {
                    Some(rating) => {
                        retrieved += 1;
                        if rating >= *threshold {
                            relevant += 1;
                        }
                    }
                    None if !ignore_unlabeled => retrieved += 1,
                    None => {}
                }
            }
            let score = if retrieved > 0 {
                relevant as f64 / retrieved as f64
            } else {
                0.0
            };
            (
                score,
                json!({"precision": {"relevant_docs_retrieved": relevant, "docs_retrieved": retrieved}}),
            )
        }
        Metric::Recall { threshold, .. } => {
            let relevant_retrieved = rated
                .iter()
                .filter(|hit| hit.rating.is_some_and(|rating| rating >= *threshold))
                .count();
            let relevant = docs.iter().filter(|doc| doc.rating >= *threshold).count();
            let score = if relevant > 0 {
                relevant_retrieved as f64 / relevant as f64
            } else {
                0.0
            };
            (
                score,
                json!({"recall": {"relevant_docs_retrieved": relevant_retrieved, "relevant_docs": relevant}}),
            )
        }
        Metric::ReciprocalRank { threshold, .. } => {
            let first = rated
                .iter()
                .position(|hit| hit.rating.is_some_and(|rating| rating >= *threshold))
                .map_or(-1, |position| i64::try_from(position).unwrap_or(0) + 1);
            let score = if first == -1 { 0.0 } else { 1.0 / first as f64 };
            (
                score,
                json!({"mean_reciprocal_rank": {"first_relevant": first}}),
            )
        }
        Metric::Dcg {
            normalize,
            unknown_rating,
            ..
        } => {
            let in_hits: Vec<Option<i64>> = rated
                .iter()
                .map(|hit| hit.rating.or(*unknown_rating))
                .collect();
            let unrated = rated.iter().filter(|hit| hit.rating.is_none()).count();
            let dcg = dcg_of(&in_hits);
            let mut result = dcg;
            let mut idcg = 0.0;
            if *normalize {
                let mut all: Vec<Option<i64>> = docs.iter().map(|doc| Some(doc.rating)).collect();
                all.sort_by(|a, b| b.cmp(a));
                all.truncate(in_hits.len());
                idcg = dcg_of(&all);
                result = if idcg == 0.0 { 0.0 } else { dcg / idcg };
            }
            let mut detail = Map::new();
            detail.insert("dcg".to_owned(), number(dcg));
            if idcg != 0.0 {
                detail.insert("ideal_dcg".to_owned(), number(idcg));
                detail.insert("normalized_dcg".to_owned(), number(dcg / idcg));
            }
            detail.insert("unrated_docs".to_owned(), Value::from(unrated));
            (result, json!({"dcg": Value::Object(detail)}))
        }
        Metric::ExpectedReciprocalRank {
            max_relevance,
            unknown_rating,
            k,
        } => {
            rated.truncate(usize::try_from(*k).unwrap_or(usize::MAX));
            let unrated = rated.iter().filter(|hit| hit.rating.is_none()).count();
            let two_pow_max = power_of_two(*max_relevance);
            let (mut p, mut err, mut rank) = (1.0_f64, 0.0_f64, 1.0_f64);
            for hit in &rated {
                if let Some(rating) = hit.rating.or(*unknown_rating) {
                    let probability = (power_of_two(rating) - 1.0) / two_pow_max;
                    err += p * probability / rank;
                    p *= 1.0 - probability;
                }
                rank += 1.0;
            }
            (
                err,
                json!({"expected_reciprocal_rank": {"unrated_docs": unrated}}),
            )
        }
    };
    Quality {
        score,
        hits: rated,
        details,
    }
}

/// A JSON number; the values JSON cannot hold are written as strings like OpenSearch does.
fn number(value: f64) -> Value {
    match serde_json::Number::from_f64(value) {
        Some(number) => Value::Number(number),
        None if value.is_nan() => Value::String("NaN".to_owned()),
        None if value > 0.0 => Value::String("Infinity".to_owned()),
        None => Value::String("-Infinity".to_owned()),
    }
}

/// Sum with compensation, like a Java `DoubleStream`.
fn compensated_sum(values: &[f64]) -> f64 {
    let (mut sum, mut compensation, mut simple) = (0.0_f64, 0.0_f64, 0.0_f64);
    for value in values {
        simple += value;
        let adjusted = value - compensation;
        let total = sum + adjusted;
        compensation = (total - sum) - adjusted;
        sum = total;
    }
    let result = sum - compensation;
    if result.is_nan() && simple.is_infinite() {
        simple
    } else {
        result
    }
}

impl Quality {
    fn to_json(&self) -> Value {
        let unrated: Vec<Value> = self
            .hits
            .iter()
            .filter(|hit| hit.rating.is_none())
            .map(|hit| json!({"_index": hit.index, "_id": hit.id}))
            .collect();
        let hits: Vec<Value> = self
            .hits
            .iter()
            .map(|hit| json!({"hit": hit.hit, "rating": hit.rating}))
            .collect();
        json!({
            "metric_score": number(self.score),
            "unrated_docs": unrated,
            "hits": hits,
            "metric_details": self.details,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Execution.
// ---------------------------------------------------------------------------------------------

/// The body of the search of one rated request.
fn search_source(mut request: Value, k: i64, summary_fields: &[String]) -> Value {
    if let Value::Object(members) = &mut request {
        members.insert("size".to_owned(), Value::from(k));
        members.remove("_source");
        let source = if summary_fields.is_empty() {
            Value::Bool(false)
        } else {
            json!({"includes": summary_fields, "excludes": []})
        };
        members.insert("_source".to_owned(), source);
    }
    request
}

fn failure_entry(err: TemplateError) -> Value {
    json!({"error": err.error_value().0})
}

/// One rated request prepared for execution over single-node or distributed search.
pub enum RankEvalItem {
    /// Rendered search request to run through `_search`.
    Search {
        /// Request identifier from the `_rank_eval` body.
        id: String,
        /// Index into [`PreparedRankEval`]'s rating list.
        slot: usize,
        /// JSON search body (with `size` and `_source` applied).
        body: Vec<u8>,
        /// Filtered search query parameters.
        params: BTreeMap<String, String>,
    },
    /// Template rendering error recorded directly in `failures`.
    Failure {
        /// Request identifier from the `_rank_eval` body.
        id: String,
        /// Preformatted failure entry matching OpenSearch.
        value: Value,
    },
}

/// Prepared `_rank_eval` plan keeping the parsed metric private while exposing rendered searches.
pub struct PreparedRankEval {
    metric: Metric,
    ratings: Vec<Vec<RatedDoc>>,
    /// Prepared requests in input order.
    pub items: Vec<RankEvalItem>,
}

impl PreparedRankEval {
    /// Evaluates one search response body against the stored ratings of `slot` and returns the
    /// JSON detail entry.
    #[must_use]
    pub fn evaluate_response(&self, slot: usize, body: &[u8]) -> Value {
        let response: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let hits = response
            .pointer("/hits/hits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let ratings = self.ratings.get(slot).map_or(&[][..], Vec::as_slice);
        evaluate(&self.metric, &hits, ratings).to_json()
    }

    /// Evaluates one search error into the `_rank_eval` failure entry format.
    #[must_use]
    pub fn error_entry(err: QuorixError) -> Value {
        failure_entry(err.into())
    }

    /// Combines per-request scores and failures into the final `_rank_eval` HTTP JSON body.
    pub fn finish(
        &self,
        details: Vec<(String, Value)>,
        failures: Vec<(String, Value)>,
    ) -> QuorixResult<Vec<u8>> {
        let scores: Vec<f64> = details
            .iter()
            .map(|(_, detail)| {
                detail
                    .get("metric_score")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
            })
            .collect();
        let combined = compensated_sum(&scores) / scores.len() as f64;
        let mut detail_map = Map::new();
        for (id, detail) in details {
            detail_map.insert(id, detail);
        }
        let mut failure_map = Map::new();
        for (id, failure) in failures {
            failure_map.insert(id, failure);
        }
        serde_json::to_vec(&json!({
            "metric_score": number(combined),
            "details": Value::Object(detail_map),
            "failures": Value::Object(failure_map),
        }))
        .map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize response JSON: {err}"),
            caused_by: None,
        })
    }
}

/// Parses and renders all requests of a `_rank_eval` request so the cluster forwarder can run
/// each search through the normal search steps.
pub fn prepare_rank_eval(
    engine: &SingleNodeEngine,
    body: &[u8],
    extra: &BTreeMap<String, String>,
) -> QuorixResult<Result<PreparedRankEval, Resp>> {
    let root = parse_body(body)?;
    let spec = parse_spec(&root).map_err(ParseFailure::into_error)?;
    if let Some(search_type) = extra.get("search_type")
        && !matches!(
            search_type.as_str(),
            "query_then_fetch" | "dfs_query_then_fetch"
        )
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("No search type for [{search_type}]"),
        });
    }
    if spec.max_concurrent_searches < 1 {
        return Err(QuorixError::IllegalArgument {
            reason: "maxConcurrentSearchRequests must be positive".to_owned(),
        });
    }
    let mut templates: HashMap<&str, CompiledTemplate> = HashMap::new();
    for definition in &spec.templates {
        match compile_template(
            engine,
            definition.script_type,
            &definition.script,
            definition.content_type.as_deref(),
        ) {
            Ok(compiled) => {
                templates.insert(definition.id.as_str(), compiled);
            }
            Err(err) => return Ok(Err(err.into_response()?)),
        }
    }
    let params: BTreeMap<String, String> = extra
        .iter()
        .filter(|(key, _)| SEARCH_PARAMS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let k = spec.metric.k();
    let mut items = Vec::with_capacity(spec.requests.len());
    let mut ratings = Vec::with_capacity(spec.requests.len());
    for rated in &spec.requests {
        let source = match &rated.request {
            Some(request) => request.clone(),
            None => {
                let template = rated
                    .template_id
                    .as_deref()
                    .and_then(|id| templates.get(id))
                    .ok_or_else(|| QuorixError::Internal {
                        reason: "Cannot invoke \"org.opensearch.script.TemplateScript$Factory.newInstance(java.util.Map)\" because \"templateScript\" is null".to_owned(),
                        caused_by: None,
                    })?;
                let rendered = template.render(Some(&rated.params))?;
                match serde_json::from_str::<Value>(&rendered) {
                    Ok(source) if source.is_object() => {
                        validate_evaluated_query(&source)
                            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
                        source
                    }
                    Ok(other) => {
                        return Err(QuorixError::Parsing {
                            reason: format!(
                                "{XCONTENT_PARSE_PREFIX}Expected START_OBJECT but was: {}",
                                token_name(&other)
                            ),
                            line: None,
                            col: None,
                            caused_by: None,
                        });
                    }
                    Err(err) => {
                        items.push(RankEvalItem::Failure {
                            id: rated.id.clone(),
                            value: json!({"error": {
                                "root_cause": [{"type": "json_parse_exception", "reason": err.to_string()}],
                                "type": "json_parse_exception",
                                "reason": err.to_string(),
                            }}),
                        });
                        continue;
                    }
                }
            }
        };
        let search_body = search_source(source, k, &rated.summary_fields);
        let slot = ratings.len();
        ratings.push(rated.ratings.clone());
        items.push(RankEvalItem::Search {
            id: rated.id.clone(),
            slot,
            body: search_body.to_string().into_bytes(),
            params: params.clone(),
        });
    }
    Ok(Ok(PreparedRankEval {
        metric: spec.metric,
        ratings,
        items,
    }))
}

/// `GET|POST [/{index}]/_rank_eval`.
pub(crate) fn op_rank_eval(
    engine: &Arc<SingleNodeEngine>,
    input: &SearchInput,
) -> QuorixResult<Resp> {
    let root = parse_body(&input.body)?;
    let spec = parse_spec(&root).map_err(ParseFailure::into_error)?;
    if let Some(search_type) = input.extra.get("search_type")
        && !matches!(
            search_type.as_str(),
            "query_then_fetch" | "dfs_query_then_fetch"
        )
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("No search type for [{search_type}]"),
        });
    }
    if spec.max_concurrent_searches < 1 {
        return Err(QuorixError::IllegalArgument {
            reason: "maxConcurrentSearchRequests must be positive".to_owned(),
        });
    }
    let mut templates: HashMap<&str, CompiledTemplate> = HashMap::new();
    for definition in &spec.templates {
        match compile_template(
            engine,
            definition.script_type,
            &definition.script,
            definition.content_type.as_deref(),
        ) {
            Ok(compiled) => {
                templates.insert(definition.id.as_str(), compiled);
            }
            Err(err) => return err.into_response(),
        }
    }
    let params: BTreeMap<String, String> = input
        .extra
        .iter()
        .filter(|(key, _)| SEARCH_PARAMS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let expression = input.index.as_deref();
    let k = spec.metric.k();

    let mut details: Vec<(String, Quality)> = Vec::new();
    let mut failures: Vec<(String, Value)> = Vec::new();
    for rated in &spec.requests {
        let source = match &rated.request {
            Some(request) => request.clone(),
            None => {
                let template = rated
                    .template_id
                    .as_deref()
                    .and_then(|id| templates.get(id))
                    .ok_or_else(|| QuorixError::Internal {
                        reason: "Cannot invoke \"org.opensearch.script.TemplateScript$Factory.newInstance(java.util.Map)\" because \"templateScript\" is null".to_owned(),
                        caused_by: None,
                    })?;
                let rendered = template.render(Some(&rated.params))?;
                match serde_json::from_str::<Value>(&rendered) {
                    Ok(source) if source.is_object() => {
                        validate_evaluated_query(&source)
                            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
                        source
                    }
                    Ok(other) => {
                        return Err(QuorixError::Parsing {
                            reason: format!(
                                "{XCONTENT_PARSE_PREFIX}Expected START_OBJECT but was: {}",
                                token_name(&other)
                            ),
                            line: None,
                            col: None,
                            caused_by: None,
                        });
                    }
                    Err(err) => {
                        failures.push((
                            rated.id.clone(),
                            json!({"error": {
                                "root_cause": [{"type": "json_parse_exception", "reason": err.to_string()}],
                                "type": "json_parse_exception",
                                "reason": err.to_string(),
                            }}),
                        ));
                        continue;
                    }
                }
            }
        };
        let body = search_source(source, k, &rated.summary_fields);
        let mut out = Vec::with_capacity(1024);
        let outcome = crate::core_handler::run_search(
            engine,
            expression,
            body.to_string().as_bytes(),
            &params,
            &input.sec,
            &mut out,
            None,
        );
        match outcome {
            Ok(()) => {
                let response: Value = serde_json::from_slice(&out).unwrap_or(Value::Null);
                let hits = response
                    .pointer("/hits/hits")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                details.retain(|(id, _)| id != &rated.id);
                details.push((
                    rated.id.clone(),
                    evaluate(&spec.metric, &hits, &rated.ratings),
                ));
            }
            Err(err) => failures.push((rated.id.clone(), failure_entry(err.into()))),
        }
    }

    let scores: Vec<f64> = details.iter().map(|(_, quality)| quality.score).collect();
    let combined = compensated_sum(&scores) / scores.len() as f64;
    let mut detail_map = Map::new();
    for (id, quality) in &details {
        detail_map.insert(id.clone(), quality.to_json());
    }
    let mut failure_map = Map::new();
    for (id, failure) in failures {
        failure_map.insert(id, failure);
    }
    let body = serde_json::to_vec(&json!({
        "metric_score": number(combined),
        "details": Value::Object(detail_map),
        "failures": Value::Object(failure_map),
    }))
    .map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize response JSON: {err}"),
        caused_by: None,
    })?;
    Ok(json_response(StatusCode::OK, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(ratings: &[(&str, i64)]) -> Vec<RatedDoc> {
        ratings
            .iter()
            .map(|(id, rating)| RatedDoc {
                index: "idx".to_owned(),
                id: (*id).to_owned(),
                rating: *rating,
            })
            .collect()
    }

    fn hits(ids: &[&str]) -> Vec<Value> {
        ids.iter()
            .map(|id| json!({"_index": "idx", "_id": id, "_score": 1.0}))
            .collect()
    }

    #[test]
    fn precision_counts_unlabeled_hits_unless_ignored() {
        let rated = docs(&[("d1", 1), ("d2", 0)]);
        let found = hits(&["d1", "d2", "d3"]);
        let mut metric = Metric::Precision {
            threshold: 1,
            ignore_unlabeled: false,
            k: 10,
        };
        let quality = evaluate(&metric, &found, &rated);
        assert!((quality.score - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(
            quality.details,
            json!({"precision": {"relevant_docs_retrieved": 1, "docs_retrieved": 3}})
        );
        assert_eq!(
            quality.to_json()["unrated_docs"],
            json!([{"_index": "idx", "_id": "d3"}])
        );
        if let Metric::Precision {
            ignore_unlabeled, ..
        } = &mut metric
        {
            *ignore_unlabeled = true;
        }
        assert!((evaluate(&metric, &found, &rated).score - 0.5).abs() < 1e-12);
    }

    #[test]
    fn recall_and_reciprocal_rank() {
        let rated = docs(&[("d1", 1), ("d2", 2), ("d4", 0)]);
        let found = hits(&["d3", "d2", "d1"]);
        let recall = evaluate(
            &Metric::Recall {
                threshold: 1,
                k: 10,
            },
            &found,
            &rated,
        );
        assert!((recall.score - 1.0).abs() < 1e-12);
        assert_eq!(
            recall.details,
            json!({"recall": {"relevant_docs_retrieved": 2, "relevant_docs": 2}})
        );
        let reciprocal = evaluate(
            &Metric::ReciprocalRank {
                threshold: 1,
                k: 10,
            },
            &found,
            &rated,
        );
        assert!((reciprocal.score - 0.5).abs() < 1e-12);
        assert_eq!(
            reciprocal.details,
            json!({"mean_reciprocal_rank": {"first_relevant": 2}})
        );
    }

    #[test]
    fn dcg_matches_the_documented_example() {
        let rated = docs(&[
            ("d1", 3),
            ("d2", 2),
            ("d3", 3),
            ("d4", 0),
            ("d5", 1),
            ("d6", 2),
        ]);
        let found = hits(&["d1", "d2", "d3", "d4", "d5", "d6"]);
        let metric = Metric::Dcg {
            normalize: false,
            unknown_rating: None,
            k: 10,
        };
        assert!((evaluate(&metric, &found, &rated).score - 13.848_263_629_272_98).abs() < 1e-9);
        let normalized = Metric::Dcg {
            normalize: true,
            unknown_rating: None,
            k: 10,
        };
        let quality = evaluate(&normalized, &found, &rated);
        assert!((quality.score - 13.848_263_629_272_98 / 14.595_390_756_454_922).abs() < 1e-9);
        assert!(quality.details["dcg"].get("ideal_dcg").is_some());
    }

    #[test]
    fn expected_reciprocal_rank_uses_the_maximum_relevance() {
        let rated = docs(&[("d1", 3), ("d2", 2)]);
        let metric = Metric::ExpectedReciprocalRank {
            max_relevance: 3,
            unknown_rating: None,
            k: 10,
        };
        let quality = evaluate(&metric, &hits(&["d1", "d2", "d9"]), &rated);
        // p(d1) = 7/8, p(d2) = 3/8: 7/8 + (1/8 * 3/8) / 2
        assert!((quality.score - (0.875 + 0.125 * 0.375 / 2.0)).abs() < 1e-12);
        assert_eq!(
            quality.details,
            json!({"expected_reciprocal_rank": {"unrated_docs": 1}})
        );
    }

    #[test]
    fn invalid_specifications_fail_like_the_parsers() {
        let err = parse_spec(&json!({"requests": [], "metric": {"precision": {}}}))
            .err()
            .expect("empty requests")
            .into_error();
        match err {
            QuorixError::Parsing {
                reason, caused_by, ..
            } => {
                assert_eq!(
                    reason,
                    format!(
                        "{XCONTENT_PARSE_PREFIX}Failed to build [rank_eval] after last required field arrived"
                    )
                );
                assert_eq!(
                    caused_by.expect("cause").reason,
                    "Cannot evaluate ranking if no search requests with rated results are provided. Seen: []"
                );
            }
            other => panic!("unexpected error {other:?}"),
        }
        let err = parse_spec(&json!({"metric": {"precision": {"k": 0}}, "requests": []}))
            .err()
            .expect("bad k")
            .into_error();
        assert!(matches!(err, QuorixError::Parsing { .. }));
        let missing = parse_spec(&json!({"requests": [{"id": "a", "ratings": [], "request": {}}]}))
            .err()
            .expect("missing metric")
            .into_error();
        assert!(
            matches!(missing, QuorixError::IllegalArgument { reason } if reason == "Required [metric]")
        );
    }

    #[test]
    fn combined_score_is_the_average() {
        assert!((compensated_sum(&[0.1, 0.2, 0.3]) / 3.0 - 0.2).abs() < 1e-15);
        assert_eq!(number(f64::NAN), Value::String("NaN".to_owned()));
    }
}
