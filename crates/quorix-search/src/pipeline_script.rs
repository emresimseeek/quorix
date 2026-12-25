//! The `script` request processor: the script sees the scalar fields of the search source as
//! `ctx._source` and may leave state for response processors in `ctx.request_context`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{
    CompiledRequestScript, RequestScriptState, ScriptSpec, ScriptValue, TrackTotalHits,
};

use crate::request::SearchRequest;

/// Search source fields and processor state that live outside the typed [`SearchRequest`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipelineSource {
    /// `version`, `seq_no_primary_term`, `terminate_after` and `profile` of the request body,
    /// present only when the request set them.
    pub extras: BTreeMap<String, ScriptValue>,
    /// State request processors leave for response processors.
    pub request_context: BTreeMap<String, ScriptValue>,
    /// Raw JSON object of `ext.rerank` when present on the search request.
    pub rerank_ext_json: Option<String>,
    /// Raw JSON of the search request body (populated when `ext.rerank` is present, for
    /// `query_text_path` resolution).
    pub search_source_json: Option<String>,
}

impl PipelineSource {
    /// Original `size` that a processor stored under `<prefix>.original_size`.
    #[must_use]
    pub fn original_size(&self, prefix: &str) -> Option<usize> {
        match self
            .request_context
            .get(&format!("{prefix}.original_size"))?
        {
            ScriptValue::Int(n) => usize::try_from(*n).ok(),
            ScriptValue::Float(f) if *f >= 0.0 && f.fract() == 0.0 => Some(*f as usize),
            _ => None,
        }
    }
}

fn source_of(request: &SearchRequest) -> BTreeMap<String, ScriptValue> {
    let mut source = request.pipeline_source.extras.clone();
    source.insert("from".to_owned(), ScriptValue::Int(request.from as i64));
    source.insert("size".to_owned(), ScriptValue::Int(request.size as i64));
    if request.explain {
        source.insert("explain".to_owned(), ScriptValue::Bool(true));
    }
    if request.track_scores {
        source.insert("track_scores".to_owned(), ScriptValue::Bool(true));
    }
    source.insert(
        "track_total_hits".to_owned(),
        match request.track_total_hits {
            TrackTotalHits::Accurate => ScriptValue::Bool(true),
            TrackTotalHits::Count(n) => ScriptValue::Int(i64::try_from(n).unwrap_or(i64::MAX)),
        },
    );
    if let Some(min_score) = request.min_score {
        source.insert(
            "min_score".to_owned(),
            ScriptValue::Float(f64::from(min_score)),
        );
    }
    if let Some(timeout) = request.timeout {
        source.insert(
            "timeout".to_owned(),
            ScriptValue::String(format!("{}ms", timeout.as_millis())),
        );
    }
    source
}

fn bad(field: &str, expected: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("[{field}] of the search source must be {expected}"),
    }
}

fn as_count(field: &str, value: &ScriptValue) -> QuorixResult<usize> {
    let n = match value {
        ScriptValue::Int(n) => *n,
        ScriptValue::Float(f) if f.fract() == 0.0 => *f as i64,
        _ => return Err(bad(field, "a number")),
    };
    usize::try_from(n).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("[{field}] parameter cannot be negative, found [{n}]"),
    })
}

fn as_flag(field: &str, value: &ScriptValue) -> QuorixResult<bool> {
    match value {
        ScriptValue::Bool(b) => Ok(*b),
        _ => Err(bad(field, "a boolean")),
    }
}

/// Parses `60s`-style or `<n>ms` timeouts the processor itself printed or a script wrote.
fn parse_timeout(text: &str) -> Option<Duration> {
    let (digits, unit) = text.split_at(text.find(|c: char| !c.is_ascii_digit())?);
    let n: u64 = digits.parse().ok()?;
    match unit {
        "ms" => Some(Duration::from_millis(n)),
        "s" => Some(Duration::from_secs(n)),
        "m" => Some(Duration::from_secs(n.checked_mul(60)?)),
        _ => None,
    }
}

/// Runs `script` against `request` and writes the changed fields back.
pub fn apply_script(
    script: &mut CompiledRequestScript,
    request: &mut SearchRequest,
) -> QuorixResult<()> {
    let state = RequestScriptState {
        source: source_of(request),
        request_context: request.pipeline_source.request_context.clone(),
    };
    let RequestScriptState {
        mut source,
        request_context,
    } = script.apply(&state)?;
    request.pipeline_source.request_context = request_context;
    if let Some(v) = source.remove("from") {
        request.from = as_count("from", &v)?;
    }
    if let Some(v) = source.remove("size") {
        request.size = as_count("size", &v)?;
    }
    request.explain = source
        .remove("explain")
        .map(|v| as_flag("explain", &v))
        .transpose()?
        .unwrap_or(false);
    request.track_scores = source
        .remove("track_scores")
        .map(|v| as_flag("track_scores", &v))
        .transpose()?
        .unwrap_or(false);
    match source.remove("track_total_hits") {
        Some(ScriptValue::Bool(true)) => request.track_total_hits = TrackTotalHits::Accurate,
        Some(ScriptValue::Bool(false)) | None => {}
        Some(v) => {
            request.track_total_hits =
                TrackTotalHits::Count(as_count("track_total_hits", &v)? as u64);
        }
    }
    request.min_score = match source.remove("min_score") {
        Some(ScriptValue::Int(n)) => Some(n as f32),
        Some(ScriptValue::Float(f)) => Some(f as f32),
        Some(ScriptValue::Null) | None => None,
        Some(_) => return Err(bad("min_score", "a number")),
    };
    if let Some(ScriptValue::String(text)) = source.remove("timeout") {
        request.timeout = parse_timeout(&text);
    }
    request.pipeline_source.extras = source
        .into_iter()
        .filter(|(k, _)| {
            matches!(
                k.as_str(),
                "version" | "seq_no_primary_term" | "terminate_after" | "profile"
            )
        })
        .collect();
    Ok(())
}

/// The script of a `script` request processor, compiled when the pipeline is stored.
#[derive(Debug, Clone)]
pub struct RequestScript {
    /// Script as the pipeline wrote it.
    pub spec: ScriptSpec,
}

impl RequestScript {
    /// Compiles once to reject a script that cannot run.
    pub fn new(spec: ScriptSpec) -> QuorixResult<Self> {
        CompiledRequestScript::compile(&spec)?;
        Ok(Self { spec })
    }

    /// Runs the script over `request`.
    pub fn run(&self, request: &mut SearchRequest) -> QuorixResult<()> {
        let mut compiled = CompiledRequestScript::compile(&self.spec)?;
        apply_script(&mut compiled, request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_updates_the_request_and_its_context() {
        let mut request = SearchRequest::new(
            "t",
            quorix_query::Query::MatchAll(quorix_query::MatchAllQuery::default()),
        );
        request.size = 5;
        let script = RequestScript::new(ScriptSpec::painless(
            "ctx._source.size += 10; ctx.request_context['foo.original_size'] = 2",
        ))
        .expect("compiles");
        script.run(&mut request).expect("runs");
        assert_eq!(request.size, 15);
        assert_eq!(request.pipeline_source.original_size("foo"), Some(2));
    }

    #[test]
    fn negative_size_is_refused() {
        let mut request = SearchRequest::new(
            "t",
            quorix_query::Query::MatchAll(quorix_query::MatchAllQuery::default()),
        );
        let script =
            RequestScript::new(ScriptSpec::painless("ctx._source.size = -1")).expect("compiles");
        assert!(script.run(&mut request).is_err());
    }
}
