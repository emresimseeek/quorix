//! Request parsing of the `phrase`, `completion` and `term` suggesters with the validation and error texts of OpenSearch.

use std::collections::BTreeMap;

use quorix_common::{CausedBy, QuorixError, QuorixResult};
use quorix_search::{
    CollateOptions, CompletionFuzzy, CompletionSuggestSpec, DirectGeneratorSpec, PhraseSuggestSpec,
    RawContext, SmoothingModel, SpellDistance, SpellMode, SpellSort, SuggestHighlight,
    TermSuggestSpec,
};
use serde_json::{Map, Value};

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn parsing(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn x_content(reason: &str, cause: Option<QuorixError>) -> QuorixError {
    let caused_by = cause.map(|c| {
        let envelope = crate::server::err_to_http_envelope(&c).error;
        Box::new(CausedBy::new(envelope.error_type, envelope.reason))
    });
    QuorixError::Parsing {
        reason: format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX),
        line: Some(1),
        col: Some(1),
        caused_by,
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

fn number_error(text: &str) -> QuorixError {
    parsing(format!("For input string: \"{text}\""))
}

fn as_f64(value: &Value) -> QuorixResult<f64> {
    match value {
        Value::Number(n) => Ok(n.as_f64().unwrap_or(0.0)),
        Value::String(s) => s.trim().parse().map_err(|_| number_error(s)),
        other => Err(parsing(format!(
            "Current token ({}) not numeric, can not use numeric value accessors",
            token_name(other)
        ))),
    }
}

fn as_f32(value: &Value) -> QuorixResult<f32> {
    as_f64(value).map(|v| v as f32)
}

fn as_int(value: &Value) -> QuorixResult<i64> {
    match value {
        Value::Number(n) => Ok(n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64)),
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .or_else(|_| s.trim().parse::<f64>().map(|f| f as i64))
            .map_err(|_| number_error(s)),
        other => Err(parsing(format!(
            "Current token ({}) not numeric, can not use numeric value accessors",
            token_name(other)
        ))),
    }
}

fn as_bool(value: &Value) -> QuorixResult<bool> {
    match value {
        Value::Bool(b) => Ok(*b),
        Value::String(s) if s == "true" => Ok(true),
        Value::String(s) if s == "false" => Ok(false),
        other => Err(parsing(format!(
            "Current token ({}) not of boolean type",
            token_name(other)
        ))),
    }
}

fn as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn as_mode(value: &Value) -> QuorixResult<SpellMode> {
    match as_text(value).to_lowercase().as_str() {
        "missing" => Ok(SpellMode::Missing),
        "popular" => Ok(SpellMode::Popular),
        "always" => Ok(SpellMode::Always),
        other => Err(illegal(format!("Illegal suggest mode {other}"))),
    }
}

fn as_sort(value: &Value) -> QuorixResult<SpellSort> {
    match as_text(value).to_uppercase().as_str() {
        "SCORE" => Ok(SpellSort::Score),
        "FREQUENCY" => Ok(SpellSort::Frequency),
        other => Err(illegal(format!(
            "No enum constant org.opensearch.search.suggest.SortBy.{other}"
        ))),
    }
}

fn as_distance(value: &Value) -> QuorixResult<SpellDistance> {
    match as_text(value).to_lowercase().as_str() {
        "internal" => Ok(SpellDistance::Internal),
        "damerau_levenshtein" => Ok(SpellDistance::DamerauLevenshtein),
        "levenshtein" => Ok(SpellDistance::Levenshtein),
        "jaro_winkler" => Ok(SpellDistance::JaroWinkler),
        "ngram" => Ok(SpellDistance::NGram),
        other => Err(illegal(format!("Illegal distance option {other}"))),
    }
}

/// Reads a number of a term suggester and refuses it below `min`.
fn at_least(value: &Value, min: i32, text: &str) -> QuorixResult<i32> {
    match i32::try_from(as_int(value)?) {
        Ok(n) if n >= min => Ok(n),
        _ => Err(illegal(text)),
    }
}

/// Reads a frequency: a share of the documents, or a whole number of them.
fn as_frequency(value: &Value, name: &str) -> QuorixResult<f32> {
    let n = as_f32(value)?;
    if n < 0.0 {
        Err(illegal(format!("{name} must be positive")))
    } else if n > 1.0 && n.fract() != 0.0 {
        Err(illegal(format!(
            "if {name} is greater than 1, it must not be a fraction"
        )))
    } else {
        Ok(n)
    }
}

/// Parses the `term` object of a suggest clause.
pub(crate) fn parse_term_suggester(value: &Value) -> QuorixResult<TermSuggestSpec> {
    let Value::Object(object) = value else {
        return Err(parsing("suggestion does not support [term]"));
    };
    let mut spec = TermSuggestSpec::default();
    let mut field = None;
    for (key, value) in object {
        if matches!(value, Value::Object(_) | Value::Array(_) | Value::Null) {
            return Err(parsing(format!(
                "suggester[term] parsing failed on [{key}]"
            )));
        }
        match key.as_str() {
            "field" => field = Some(as_text(value)),
            "analyzer" => spec.analyzer = Some(as_text(value)),
            "size" => spec.size = at_least(value, 1, "size must be positive")? as usize,
            "shard_size" => {
                spec.shard_size = Some(at_least(value, 1, "shardSize must be positive")? as usize);
            }
            "suggest_mode" => spec.suggest_mode = as_mode(value)?,
            "accuracy" => {
                spec.accuracy = as_f32(value)?;
                if !(0.0..=1.0).contains(&spec.accuracy) {
                    return Err(illegal("accuracy must be between 0 and 1"));
                }
            }
            "sort" => spec.sort = as_sort(value)?,
            "string_distance" => spec.string_distance = as_distance(value)?,
            "max_edits" => {
                let text = "maxEdits must be between 1 and 2";
                spec.max_edits = at_least(value, 1, text)?;
                if spec.max_edits > 2 {
                    return Err(illegal(text));
                }
            }
            "max_inspections" => {
                spec.max_inspections = at_least(value, 0, "maxInspections must be positive")?;
            }
            "max_term_freq" => spec.max_term_freq = as_frequency(value, "maxTermFreq")?,
            "prefix_length" => {
                spec.prefix_length = at_least(value, 0, "prefixLength must be positive")?;
            }
            "min_word_length" => {
                spec.min_word_length =
                    at_least(value, 1, "minWordLength must be greater or equal to 1")?;
            }
            "min_doc_freq" => spec.min_doc_freq = as_frequency(value, "minDocFreq")?,
            _ => {
                return Err(parsing(format!(
                    "suggester[term] doesn't support field [{key}]"
                )));
            }
        }
    }
    spec.field = field.ok_or_else(|| parsing("the required field option [field] is missing"))?;
    if spec.field.is_empty() {
        return Err(illegal("suggestion field name is empty"));
    }
    Ok(spec)
}

/// Parses the `phrase` object of a suggest clause.
pub(crate) fn parse_phrase_suggester(value: &Value) -> QuorixResult<PhraseSuggestSpec> {
    let Value::Object(object) = value else {
        return Err(parsing("suggestion does not support [phrase]"));
    };
    let mut spec = PhraseSuggestSpec::default();
    let mut field: Option<String> = None;
    let mut smoothing_set = false;
    for (key, value) in object {
        match value {
            Value::Array(items) => {
                if key == "direct_generator" {
                    for item in items {
                        let Value::Object(generator) = item else {
                            break;
                        };
                        spec.direct_generator.push(parse_generator(generator)?);
                    }
                } else {
                    return Err(parsing(format!(
                        "suggester[phrase]  doesn't support array field [{key}]"
                    )));
                }
            }
            Value::Object(inner) => match key.as_str() {
                "smoothing" => {
                    if smoothing_set {
                        return Err(illegal("only one smoothing model supported"));
                    }
                    smoothing_set = true;
                    spec.smoothing = parse_smoothing(inner)?;
                }
                "highlight" => spec.highlight = parse_highlight(inner)?,
                "collate" => spec.collate = parse_collate(inner)?,
                _ => {
                    return Err(parsing(format!(
                        "suggester[phrase]  doesn't support array field [{key}]"
                    )));
                }
            },
            Value::Null => {}
            scalar => match key.as_str() {
                "analyzer" => spec.analyzer = Some(as_text(scalar)),
                "field" => field = Some(as_text(scalar)),
                "size" => {
                    let size = as_int(scalar)?;
                    if size <= 0 {
                        return Err(illegal("size must be positive"));
                    }
                    spec.size = size as usize;
                }
                "shard_size" => spec.shard_size = Some(as_int(scalar)?.max(0) as usize),
                "real_word_error_likelihood" => {
                    let v = as_f32(scalar)?;
                    if v <= 0.0 {
                        return Err(illegal("real_word_error_likelihood must be > 0.0"));
                    }
                    spec.real_word_error_likelihood = v;
                }
                "confidence" => {
                    let v = as_f32(scalar)?;
                    if v < 0.0 {
                        return Err(illegal("confidence must be >= 0.0"));
                    }
                    spec.confidence = v;
                }
                "separator" => spec.separator = as_text(scalar),
                "max_errors" => {
                    let v = as_f32(scalar)?;
                    if v <= 0.0 {
                        return Err(illegal("max_error must be > 0.0"));
                    }
                    spec.max_errors = v;
                }
                "gram_size" => {
                    let v = as_int(scalar)?;
                    if v < 1 {
                        return Err(illegal("gramSize must be >= 1"));
                    }
                    spec.gram_size = Some(v as usize);
                }
                "force_unigrams" => spec.force_unigrams = as_bool(scalar)?,
                "token_limit" => {
                    let v = as_int(scalar)?;
                    if v <= 0 {
                        return Err(illegal("token_limit must be >= 1"));
                    }
                    spec.token_limit = v as usize;
                }
                _ => {
                    return Err(parsing(format!(
                        "suggester[phrase] doesn't support field [{key}]"
                    )));
                }
            },
        }
    }
    spec.field = field.ok_or_else(|| parsing("the required field option [field] is missing"))?;
    if spec.field.is_empty() {
        return Err(illegal("suggestion field name is empty"));
    }
    Ok(spec)
}

fn parse_generator(object: &Map<String, Value>) -> QuorixResult<DirectGeneratorSpec> {
    let mut g = DirectGeneratorSpec::default();
    let mut field: Option<String> = None;
    let failed = |name: &str, cause: QuorixError| {
        x_content(
            &format!("[direct_generator] failed to parse field [{name}]"),
            Some(cause),
        )
    };
    for (key, value) in object {
        match key.as_str() {
            "field" => field = Some(as_text(value)),
            "pre_filter" => g.pre_filter = Some(as_text(value)),
            "post_filter" => g.post_filter = Some(as_text(value)),
            "suggest_mode" => g.suggest_mode = as_mode(value)?,
            "min_doc_freq" => g.min_doc_freq = as_f32(value)?,
            "accuracy" => g.accuracy = as_f32(value)?,
            "size" => {
                let size = as_int(value)?;
                if size <= 0 {
                    return Err(failed("size", illegal("Size must be positive")));
                }
                g.size = size as usize;
            }
            "sort" => g.sort = as_sort(value)?,
            "string_distance" => g.string_distance = as_distance(value)?,
            "max_inspections" => g.max_inspections = as_int(value)? as i32,
            "max_term_freq" => g.max_term_freq = as_f32(value)?,
            "max_edits" => {
                let edits = as_int(value)?;
                if !(1..=2).contains(&edits) {
                    return Err(failed(
                        "max_edits",
                        illegal(format!("Illegal max_edits value {edits}")),
                    ));
                }
                g.max_edits = edits as i32;
            }
            "min_word_length" => g.min_word_length = as_int(value)? as i32,
            "prefix_length" => g.prefix_length = as_int(value)? as i32,
            other => {
                return Err(x_content(
                    &format!("[direct_generator] unknown field [{other}]"),
                    None,
                ));
            }
        }
    }
    g.field = field.ok_or_else(|| illegal("Required [field]"))?;
    Ok(g)
}

fn parse_smoothing(object: &Map<String, Value>) -> QuorixResult<SmoothingModel> {
    let mut model = SmoothingModel::default();
    for (name, value) in object {
        let Value::Object(inner) = value else {
            return Err(parsing(format!(
                "[smoothing] unknown token [{}] after [{name}]",
                token_name(value)
            )));
        };
        model = match name.as_str() {
            "linear" => {
                let (mut tri, mut bi, mut uni) = (0.0, 0.0, 0.0);
                for (key, v) in inner {
                    let target = match key.as_str() {
                        "trigram_lambda" => &mut tri,
                        "bigram_lambda" => &mut bi,
                        "unigram_lambda" => &mut uni,
                        other => {
                            return Err(illegal(format!(
                                "suggester[phrase][smoothing][linear] doesn't support field [{other}]"
                            )));
                        }
                    };
                    *target = as_f64(v)?;
                    if *target < 0.0 {
                        return Err(illegal(format!("{key} must be positive")));
                    }
                }
                if (tri + bi + uni - 1.0).abs() > 0.001 {
                    return Err(illegal("linear smoothing lambdas must sum to 1"));
                }
                SmoothingModel::LinearInterpolation {
                    trigram_lambda: tri,
                    bigram_lambda: bi,
                    unigram_lambda: uni,
                }
            }
            "laplace" => SmoothingModel::Laplace {
                alpha: inner.get("alpha").map_or(Ok(0.5), as_f64)?,
            },
            "stupid_backoff" => SmoothingModel::StupidBackoff {
                discount: inner.get("discount").map_or(Ok(0.4), as_f64)?,
            },
            other => {
                return Err(illegal(format!(
                    "suggester[phrase] doesn't support object field [{other}]"
                )));
            }
        };
    }
    Ok(model)
}

fn parse_highlight(object: &Map<String, Value>) -> QuorixResult<Option<SuggestHighlight>> {
    let (mut pre, mut post) = (None, None);
    for (key, value) in object {
        match key.as_str() {
            "pre_tag" => pre = Some(as_text(value)),
            "post_tag" => post = Some(as_text(value)),
            other => {
                return Err(parsing(format!(
                    "suggester[phrase][highlight] doesn't support field [{other}]"
                )));
            }
        }
    }
    match (pre, post) {
        (Some(pre), Some(post)) => Ok(Some(SuggestHighlight::new(pre, post))),
        (None, None) => Ok(None),
        _ => Err(illegal(
            "Pre and post tag must both be null or both not be null.",
        )),
    }
}

fn parse_collate(object: &Map<String, Value>) -> QuorixResult<Option<CollateOptions>> {
    let mut collate = CollateOptions::default();
    let mut has_query = false;
    for (key, value) in object {
        match key.as_str() {
            "query" => {
                collate.query = match value {
                    Value::String(s) => s.clone(),
                    Value::Object(script) => match script.get("source").or(script.get("inline")) {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => value.to_string(),
                    },
                    other => other.to_string(),
                };
                has_query = true;
            }
            "params" => {
                let Value::Object(params) = value else {
                    return Err(parsing("[collate] params must be an object"));
                };
                let rendered: BTreeMap<String, String> = params
                    .iter()
                    .map(|(k, v)| (k.clone(), as_text(v)))
                    .collect();
                collate.params = rendered;
            }
            "prune" => match value {
                Value::Bool(b) => collate.prune = *b,
                _ => {
                    return Err(parsing(
                        "suggester[phrase][collate] prune must be either 'true' or 'false'",
                    ));
                }
            },
            other => {
                return Err(parsing(format!(
                    "suggester[phrase][collate] doesn't support field [{other}]"
                )));
            }
        }
    }
    Ok(has_query.then_some(collate))
}

fn raw_context(value: &Value) -> RawContext {
    match value {
        Value::Null => RawContext::Null,
        Value::Bool(b) => RawContext::Bool(*b),
        Value::Number(n) => n.as_i64().map_or_else(
            || RawContext::Float(n.as_f64().unwrap_or(0.0)),
            RawContext::Int,
        ),
        Value::String(s) => RawContext::Text(s.clone()),
        Value::Array(items) => RawContext::Array(items.iter().map(raw_context).collect()),
        Value::Object(map) => RawContext::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), raw_context(v)))
                .collect(),
        ),
    }
}

fn parse_fuzziness(value: &Value) -> Option<usize> {
    match value {
        Value::Number(n) => n.as_i64().and_then(|v| usize::try_from(v).ok()),
        Value::String(s) if s.to_ascii_uppercase().starts_with("AUTO") => {
            Some(quorix_search::FUZZINESS_AUTO)
        }
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn parse_completion_fuzzy(value: &Value) -> QuorixResult<Option<CompletionFuzzy>> {
    let nested =
        |cause: QuorixError| x_content("[completion] failed to parse field [fuzzy]", Some(cause));
    let bad = |field: &str| x_content(&format!("[fuzzy] failed to parse field [{field}]"), None);
    let object = match value {
        Value::Bool(true) => return Ok(Some(CompletionFuzzy::default())),
        Value::Bool(false) => return Ok(None),
        Value::Object(object) => object,
        other => {
            return Err(x_content(
                &format!(
                    "[completion] fuzzy doesn't support values of type: {}",
                    token_name(other)
                ),
                None,
            ));
        }
    };
    let mut fuzzy = CompletionFuzzy::default();
    for (key, value) in object {
        match key.as_str() {
            "fuzziness" => {
                fuzzy.fuzziness = parse_fuzziness(value).ok_or_else(|| nested(bad("fuzziness")))?;
            }
            "transpositions" => {
                fuzzy.transpositions = as_bool(value).map_err(|_| nested(bad("transpositions")))?;
            }
            "unicode_aware" => {
                fuzzy.unicode_aware = as_bool(value).map_err(|_| nested(bad("unicode_aware")))?;
            }
            "min_length" => {
                fuzzy.min_length = as_int(value)
                    .ok()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| nested(bad("min_length")))?;
            }
            "prefix_length" => {
                fuzzy.prefix_length = as_int(value)
                    .ok()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| nested(bad("prefix_length")))?;
            }
            "max_determinized_states" => {
                as_int(value).map_err(|_| nested(bad("max_determinized_states")))?;
            }
            other => {
                return Err(nested(x_content(
                    &format!("[fuzzy] unknown field [{other}]"),
                    None,
                )));
            }
        }
    }
    Ok(Some(fuzzy))
}

fn check_regex_options(value: &Value) -> QuorixResult<()> {
    let nested =
        |cause: QuorixError| x_content("[completion] failed to parse field [regex]", Some(cause));
    let Value::Object(object) = value else {
        return Err(x_content(
            &format!(
                "[completion] regex doesn't support values of type: {}",
                token_name(value)
            ),
            None,
        ));
    };
    for (key, value) in object {
        match key.as_str() {
            "flags" => {
                let valid = match value {
                    Value::Number(_) => true,
                    Value::String(flags) => flags.split('|').all(|flag| {
                        matches!(
                            flag.trim(),
                            "ALL"
                                | "ANYSTRING"
                                | "COMPLEMENT"
                                | "EMPTY"
                                | "INTERSECTION"
                                | "INTERVAL"
                                | "NONE"
                        )
                    }),
                    _ => false,
                };
                if !valid {
                    return Err(nested(x_content(
                        "[regex] failed to parse field [flags]",
                        None,
                    )));
                }
            }
            "max_determinized_states" => {
                as_int(value).map_err(|_| {
                    nested(x_content(
                        "[regex] failed to parse field [max_determinized_states]",
                        None,
                    ))
                })?;
            }
            other => {
                return Err(nested(x_content(
                    &format!("[regex] unknown field [{other}]"),
                    None,
                )));
            }
        }
    }
    Ok(())
}

/// Parses the `completion` object of a suggest clause.
pub(crate) fn parse_completion_suggester(value: &Value) -> QuorixResult<CompletionSuggestSpec> {
    let Value::Object(object) = value else {
        return Err(x_content(
            &format!(
                "[completion] completion doesn't support values of type: {}",
                token_name(value)
            ),
            None,
        ));
    };
    let mut field: Option<String> = None;
    let mut spec = CompletionSuggestSpec::new("");
    let failed = |name: &str, cause: Option<QuorixError>| {
        x_content(
            &format!("[completion] failed to parse field [{name}]"),
            cause,
        )
    };
    for (key, value) in object {
        match key.as_str() {
            "field" => field = Some(as_text(value)),
            "analyzer" => {}
            "size" => {
                let size = as_int(value).map_err(|e| failed("size", Some(e)))?;
                if size <= 0 {
                    return Err(failed("size", Some(illegal("size must be positive"))));
                }
                spec.size = usize::try_from(size).unwrap_or(usize::MAX);
            }
            "shard_size" => {
                let size = as_int(value).map_err(|e| failed("shard_size", Some(e)))?;
                if size <= 0 {
                    return Err(failed(
                        "shard_size",
                        Some(illegal("shardSize must be positive")),
                    ));
                }
                spec.shard_size = Some(usize::try_from(size).unwrap_or(usize::MAX));
            }
            "skip_duplicates" => {
                spec.skip_duplicates =
                    as_bool(value).map_err(|e| failed("skip_duplicates", Some(e)))?;
            }
            "fuzzy" => spec.fuzzy = parse_completion_fuzzy(value)?,
            "regex" => check_regex_options(value)?,
            "contexts" | "context" => {
                if !value.is_object() {
                    return Err(x_content(
                        &format!(
                            "[completion] {key} doesn't support values of type: {}",
                            token_name(value)
                        ),
                        None,
                    ));
                }
                spec.raw_contexts = Some(raw_context(value));
            }
            other => {
                return Err(x_content(
                    &format!("[completion] unknown field [{other}]"),
                    None,
                ));
            }
        }
    }
    spec.field = field.ok_or_else(|| parsing("the required field option [field] is missing"))?;
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_term_suggester_is_read_like_opensearch_does() {
        let spec = parse_term_suggester(&json!({
            "field": "body", "suggest_mode": "ALWAYS", "sort": "Frequency", "size": "3",
            "string_distance": "jaro_winkler", "max_term_freq": 7,
        }))
        .expect("valid");
        assert_eq!(spec.suggest_mode, SpellMode::Always);
        assert_eq!(spec.sort, SpellSort::Frequency);
        assert_eq!(spec.string_distance, SpellDistance::JaroWinkler);
        assert_eq!((spec.size, spec.max_term_freq), (3, 7.0));

        for (body, reason) in [
            (json!({}), "the required field option [field] is missing"),
            (json!({"field": "f", "size": 0}), "size must be positive"),
            (
                json!({"field": "f", "accuracy": 1.5}),
                "accuracy must be between 0 and 1",
            ),
            (
                json!({"field": "f", "max_edits": 3}),
                "maxEdits must be between 1 and 2",
            ),
            (
                json!({"field": "f", "min_doc_freq": 1.5}),
                "if minDocFreq is greater than 1, it must not be a fraction",
            ),
            (
                json!({"field": "f", "transpositions": true}),
                "suggester[term] doesn't support field [transpositions]",
            ),
        ] {
            let error = parse_term_suggester(&body).expect_err(reason);
            assert!(error.to_string().contains(reason), "{body}: {error}");
        }
    }
}
