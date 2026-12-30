//! Coordinator-side semantic highlighting backed by remote ML connectors.
//!
//! Matches OpenSearch 3.10.1 (`neural-search` `SemanticHighlighter`, `HighlightConfigResolver`,
//! `HighlightContextBuilder`, `SemanticHighlightingProcessor`, `HighlightTagApplier`,
//! `HighlightValueUtils`, and `MLCommonsClientAccessor` batch highlighting output parsing), with
//! two deliberate differences:
//! - Requests without `batch_inference: true` or `ext.semantic_highlighting_batch: true` also run
//!   in batched remote mode on the coordinating node instead of failing with OpenSearch's
//!   hardcoded `QUESTION_ANSWERING` single-inference input bug.
//! - `bool` queries with non-matching `filter` clauses never trigger OpenSearch's
//!   `BooleanQueryTextExtractor` `NullPointerException`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::{
    DEFAULT_POST_TAG, DEFAULT_PRE_TAG, HighlightRequest, HighlightType, Query, SemanticModelId,
    TermValue, utf16_len, utf16_offset_to_byte_ceil, utf16_offset_to_byte_floor,
};
use serde_json::{Map, Value};

use crate::engine::{ClusterSettings, EngineSearchResult, SingleNodeEngine};

const SYSTEM_FACTORY_TYPE: &str = "semantic-highlighter";
const DEFAULT_MAX_INFERENCE_BATCH_SIZE: usize = 100;

/// Resolved per-request semantic highlighting target (top-level or inside `nested.inner_hits`).
#[derive(Debug, Clone)]
pub struct SemanticHighlightTarget {
    /// Highlighted field name as written in the request (e.g. `"body"` or `"comments.text"`).
    pub field_name: String,
    /// Enclosing `nested` path when declared inside `inner_hits`.
    pub nested_path: Option<String>,
    /// `inner_hits` bucket name when declared inside `inner_hits`.
    pub inner_hits_bucket: Option<String>,
    /// Raw `options.model_id` value (validated before calling any model).
    pub model_id: Option<SemanticModelId>,
    /// Whether `options.batch_inference` was explicitly set to `true`.
    pub batch_inference_explicit: bool,
    /// Configured `options.max_inference_batch_size` (defaults to 100 when unset or non-positive).
    pub max_inference_batch_size: Option<i64>,
    /// Opening tag (`pre_tags[0]`, defaulting to `"<em>"`).
    pub pre_tag: String,
    /// Closing tag (`post_tags[0]`, defaulting to `"</em>"`).
    pub post_tag: String,
    /// Snippet length in UTF-16 code units when no sentences match (`options.no_match_size`).
    pub no_match_size: usize,
    /// Whether `options.encoder` is `"html"` (case-insensitive).
    pub html_encoder: bool,
}

impl SemanticHighlightTarget {
    fn is_nested(&self) -> bool {
        self.nested_path.is_some()
    }
}

/// Pre-resolved semantic highlighting plan attached to a search request or distributed [`crate::core_handler::Plan`].
#[derive(Debug, Clone)]
pub struct SemanticHighlightPlan {
    /// All discovered `type: "semantic"` targets (top-level first, then `nested.inner_hits`).
    pub targets: Vec<SemanticHighlightTarget>,
    /// Extracted query text (`highlight.highlight_query` takes precedence over main `query`).
    pub query_text: Option<String>,
    /// Whether `ext.semantic_highlighting_batch: true` was set on the request.
    pub ext_batch: bool,
}

/// Discovers all `type: "semantic"` targets on `highlight` and inside `nested.inner_hits`.
///
/// Returns `None` when the request contains no semantic highlight fields.
#[must_use]
pub fn resolve_plan(
    highlight: Option<&HighlightRequest>,
    main_query: &Query,
    ext_batch: bool,
) -> Option<SemanticHighlightPlan> {
    let mut targets = Vec::new();
    if let Some(hl) = highlight {
        collect_targets_from_request(hl, None, None, &mut targets);
    }
    collect_nested_inner_hit_targets(main_query, &mut targets);
    if targets.is_empty() {
        return None;
    }

    let query_text = highlight
        .and_then(|hl| hl.highlight_query.as_deref())
        .and_then(extract_query_text)
        .filter(|s| !s.is_empty())
        .or_else(|| extract_query_text(main_query).filter(|s| !s.is_empty()));

    Some(SemanticHighlightPlan {
        targets,
        query_text,
        ext_batch,
    })
}

fn collect_targets_from_request(
    hl: &HighlightRequest,
    nested_path: Option<&str>,
    inner_hits_bucket: Option<&str>,
    sink: &mut Vec<SemanticHighlightTarget>,
) {
    for field_name in hl.fields.keys() {
        let resolved = hl.resolve_for_field(field_name);
        if resolved.highlight_type != HighlightType::Semantic {
            continue;
        }
        let no_match_size = resolved
            .options
            .no_match_size
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0);
        let html_encoder = resolved
            .options
            .encoder
            .as_deref()
            .is_some_and(|e| e.eq_ignore_ascii_case("html"));
        sink.push(SemanticHighlightTarget {
            field_name: field_name.clone(),
            nested_path: nested_path.map(str::to_owned),
            inner_hits_bucket: inner_hits_bucket.map(str::to_owned),
            model_id: resolved.options.model_id,
            batch_inference_explicit: resolved.options.batch_inference.unwrap_or(false),
            max_inference_batch_size: resolved.options.max_inference_batch_size,
            pre_tag: resolved
                .pre_tags
                .first()
                .map_or_else(|| DEFAULT_PRE_TAG.to_owned(), Clone::clone),
            post_tag: resolved
                .post_tags
                .first()
                .map_or_else(|| DEFAULT_POST_TAG.to_owned(), Clone::clone),
            no_match_size,
            html_encoder,
        });
    }
}

fn collect_nested_inner_hit_targets(query: &Query, sink: &mut Vec<SemanticHighlightTarget>) {
    match query {
        Query::Nested(n) => {
            if let Some(ref inner) = n.inner_hits
                && inner.body.contains("highlight")
                && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&inner.body)
                && let Some(hl_val) = map.get("highlight")
                && let Ok(hl_bytes) = serde_json::to_vec(hl_val)
                && let Ok(hl) = quorix_query::parse_highlight_request_bytes(&hl_bytes)
            {
                let bucket = inner.name.as_deref().unwrap_or(&n.path);
                collect_targets_from_request(&hl, Some(&n.path), Some(bucket), sink);
            }
            collect_nested_inner_hit_targets(&n.query, sink);
        }
        Query::Bool(b) => {
            for q in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                collect_nested_inner_hit_targets(q, sink);
            }
        }
        Query::ConstantScore(cs) => collect_nested_inner_hit_targets(&cs.filter, sink),
        Query::Boosting(b) => {
            collect_nested_inner_hit_targets(&b.positive, sink);
            collect_nested_inner_hit_targets(&b.negative, sink);
        }
        Query::DisMax(d) => {
            for q in &d.queries {
                collect_nested_inner_hit_targets(q, sink);
            }
        }
        Query::FunctionScore(fs) => collect_nested_inner_hit_targets(&fs.query, sink),
        Query::ScriptScore(ss) => collect_nested_inner_hit_targets(&ss.query, sink),
        Query::Hybrid(h) => {
            for q in &h.queries {
                collect_nested_inner_hit_targets(q, sink);
            }
        }
        _ => {}
    }
}

/// Extracts question text from `query`, matching OpenSearch 3.10.1
/// `ProcessorUtils.extractQueryTextFromBuilder`.
#[must_use]
pub fn extract_query_text(query: &Query) -> Option<String> {
    match query {
        Query::Match(m) => Some(m.query.clone()),
        Query::Neural(n) => n.query_text.clone(),
        Query::NeuralSparse(ns) => ns.query_text.clone(),
        Query::Term(t) => Some(term_value_to_string(&t.value)),
        Query::Hybrid(h) => {
            let mut out = String::new();
            for sub in &h.queries {
                let piece = extract_query_text(sub)?;
                append_non_empty(&mut out, &piece);
            }
            Some(out)
        }
        Query::Nested(n) => extract_query_text(&n.query),
        Query::Bool(b) => {
            let mut out = String::new();
            append_non_empty(&mut out, &join_supported_clauses(&b.must));
            append_non_empty(&mut out, &join_supported_clauses(&b.should));
            append_non_empty(&mut out, &join_supported_clauses(&b.filter));
            (!out.is_empty()).then_some(out)
        }
        Query::DisMax(d) => {
            let joined = join_supported_clauses(&d.queries);
            (!joined.is_empty()).then_some(joined)
        }
        Query::ConstantScore(cs) => extract_query_text(&cs.filter),
        Query::Boosting(b) => extract_query_text(&b.positive),
        Query::FunctionScore(fs) => extract_query_text(&fs.query),
        Query::ScriptScore(ss) => extract_query_text(&ss.query),
        _ => None,
    }
}

fn join_supported_clauses(clauses: &[Query]) -> String {
    let mut out = String::new();
    for clause in clauses {
        if let Some(sub) = extract_query_text(clause) {
            append_non_empty(&mut out, &sub);
        }
    }
    out
}

fn append_non_empty(out: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(piece);
}

fn term_value_to_string(v: &TermValue) -> String {
    match v {
        TermValue::String(s) => s.clone(),
        TermValue::Int(i) => i.to_string(),
        TermValue::Uint(u) => u.to_string(),
        TermValue::Float(f) => f.to_string(),
        TermValue::Bool(b) => b.to_string(),
    }
}

/// Checks whether `cluster.search.enabled_system_generated_factories` contains
/// `"semantic-highlighter"`.
fn is_system_factory_enabled(settings: &ClusterSettings) -> bool {
    let Some(raw) = settings
        .transient
        .get("cluster.search.enabled_system_generated_factories")
        .or_else(|| {
            settings
                .persistent
                .get("cluster.search.enabled_system_generated_factories")
        })
    else {
        return false;
    };
    let trimmed = raw.trim();
    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed) {
        return items
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.trim() == SYSTEM_FACTORY_TYPE));
    }
    if let Ok(Value::String(s)) = serde_json::from_str::<Value>(trimmed) {
        return s.split(',').any(|part| part.trim() == SYSTEM_FACTORY_TYPE);
    }
    trimmed
        .split(',')
        .any(|part| part.trim() == SYSTEM_FACTORY_TYPE)
}

fn check_system_factory(
    engine: &SingleNodeEngine,
    plan: &SemanticHighlightPlan,
) -> QuorixResult<()> {
    let settings = engine.cluster_settings();
    if is_system_factory_enabled(&settings) {
        return Ok(());
    }
    for target in &plan.targets {
        if plan.ext_batch || target.batch_inference_explicit {
            return Err(QuorixError::Typed {
                status: 500,
                error_type: "illegal_state_exception".to_owned(),
                reason: format!(
                    "Field [{}] is configured for batch semantic highlighting but the system-generated processor is not enabled. Add '{SYSTEM_FACTORY_TYPE}' to the cluster setting 'cluster.search.enabled_system_generated_factories' to enable batch highlighting.",
                    target.field_name
                ),
                caused_by: None,
            });
        }
    }
    Ok(())
}

fn target_unmasked(
    engine: &SingleNodeEngine,
    rules: &crate::field_rules::FieldRules<'_>,
    index: &str,
    field: &str,
) -> bool {
    if !rules.has_fls() && !rules.has_masking() {
        return true;
    }
    if !rules.is_unmasked(field) {
        return false;
    }
    if let Ok(meta) = engine.index_metadata_from_state(index)
        && let Some(target) = meta
            .mapping
            .get_field_path(field)
            .and_then(|f| f.alias_path.as_deref())
    {
        return rules.is_unmasked(target);
    }
    true
}

fn require_model_id(target: &SemanticHighlightTarget) -> QuorixResult<&str> {
    match target.model_id.as_ref() {
        Some(SemanticModelId::Text(s)) if !s.is_empty() => Ok(s.as_str()),
        Some(SemanticModelId::NonString(java_type)) => Err(QuorixError::IllegalArgument {
            reason: format!("model_id must be a non-null string, but was {java_type}"),
        }),
        None | Some(SemanticModelId::Text(_)) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "options.model_id is required on the [{}] semantic highlight field",
                target.field_name
            ),
        }),
    }
}

fn effective_batch_size(target: &SemanticHighlightTarget) -> usize {
    target
        .max_inference_batch_size
        .and_then(|n| (n > 0).then_some(n as usize))
        .unwrap_or(DEFAULT_MAX_INFERENCE_BATCH_SIZE)
}

/// Applies semantic highlighting to a single-node [`EngineSearchResult`] after DLS/FLS projection
/// and after all shard locks are released.
pub(crate) fn apply_to_engine_result(
    engine: &SingleNodeEngine,
    plan: &SemanticHighlightPlan,
    result: &mut EngineSearchResult,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    check_system_factory(engine, plan)?;
    let Some(query_text) = plan.query_text.as_deref() else {
        return Err(QuorixError::IllegalArgument {
            reason:
                "Could not extract query text for semantic highlighting from the request's main query"
                    .to_owned(),
        });
    };
    if result.response.hits.is_empty() {
        return Ok(());
    }
    let hit_count = result.response.hits.len();
    if result.hit_extras.len() < hit_count {
        result.hit_extras.resize_with(hit_count, || None);
    }

    let mut top_sources: Vec<Option<Value>> = Vec::with_capacity(hit_count);
    for hit in &result.response.hits {
        let src = hit
            .full_source
            .as_ref()
            .or(hit.source.as_ref())
            .and_then(|b| serde_json::from_slice::<Value>(b).ok());
        top_sources.push(src);
    }

    let mut decoded_inner_buckets: BTreeMap<(usize, String), Value> = BTreeMap::new();
    for target in &plan.targets {
        if !target.is_nested() {
            continue;
        }
        let bucket_name = target
            .inner_hits_bucket
            .as_deref()
            .or(target.nested_path.as_deref())
            .unwrap_or("");
        for (hit_idx, slot) in result.hit_extras.iter().enumerate() {
            let key = (hit_idx, bucket_name.to_owned());
            if decoded_inner_buckets.contains_key(&key) {
                continue;
            }
            let Some(hits_val) = slot
                .as_ref()
                .and_then(|m| m.get("inner_hits"))
                .and_then(|ih| ih.get(bucket_name))
                .and_then(|b| b.get("hits"))
            else {
                continue;
            };
            let decoded = match hits_val
                .as_object()
                .and_then(|m| m.get(crate::search_dsl::RAW_JSON_KEY))
                .and_then(Value::as_str)
            {
                Some(raw) => {
                    serde_json::from_str::<Value>(raw).map_err(|e| QuorixError::Internal {
                        reason: format!("failed to parse inner_hits JSON: {e}"),
                        caused_by: None,
                    })?
                }
                None => hits_val.clone(),
            };
            decoded_inner_buckets.insert(key, decoded);
        }
    }

    let mut rules_by_index: std::collections::HashMap<&str, crate::field_rules::FieldRules<'_>> =
        std::collections::HashMap::new();
    let mut rows = Vec::new();
    let mut groups = Vec::new();
    for target in &plan.targets {
        let model_id = require_model_id(target)?.to_owned();
        if target.is_nested() {
            let bucket_name = target
                .inner_hits_bucket
                .as_deref()
                .or(target.nested_path.as_deref())
                .unwrap_or("");
            let leaf = strip_nested_prefix(&target.field_name, target.nested_path.as_deref());
            for (hit_idx, hit) in result.response.hits.iter().enumerate() {
                let hit_index = hit.index.as_str();
                let rules = rules_by_index.entry(hit_index).or_insert_with(|| {
                    crate::field_rules::FieldRules::for_index(engine, sec, hit_index)
                });
                if !target_unmasked(engine, rules, hit_index, &target.field_name) {
                    continue;
                }
                let Some(inner_arr) = decoded_inner_buckets
                    .get(&(hit_idx, bucket_name.to_owned()))
                    .and_then(|h| h.get("hits"))
                    .and_then(Value::as_array)
                else {
                    continue;
                };
                for (inner_idx, inner_hit) in inner_arr.iter().enumerate() {
                    let Some(src) = inner_hit.get("_source") else {
                        continue;
                    };
                    let elements = read_elements_with_fallback(src, leaf);
                    if elements.is_empty() {
                        continue;
                    }
                    push_group(
                        &mut rows,
                        &mut groups,
                        target,
                        &model_id,
                        query_text,
                        RowLocation::Inner {
                            hit_idx,
                            bucket: bucket_name.to_owned(),
                            inner_idx,
                        },
                        elements,
                    );
                }
            }
        } else {
            for (hit_idx, maybe_src) in top_sources.iter().enumerate() {
                let hit_index = result.response.hits[hit_idx].index.as_str();
                let rules = rules_by_index.entry(hit_index).or_insert_with(|| {
                    crate::field_rules::FieldRules::for_index(engine, sec, hit_index)
                });
                if !target_unmasked(engine, rules, hit_index, &target.field_name) {
                    continue;
                }
                let Some(src) = maybe_src else {
                    continue;
                };
                let elements = read_elements_with_fallback(src, &target.field_name);
                if elements.is_empty() {
                    continue;
                }
                push_group(
                    &mut rows,
                    &mut groups,
                    target,
                    &model_id,
                    query_text,
                    RowLocation::Top { hit_idx },
                    elements,
                );
            }
        }
    }

    if rows.is_empty() {
        return Ok(());
    }

    let caller = crate::ml_handler::resolve_ml_caller_security(engine, Some(sec))?;
    let highlights = crate::ml_handler::with_optional_ml_caller_security(caller, || {
        execute_batches(engine, &rows)
    })?;
    let updates = build_highlight_updates(&groups, &highlights)?;
    let mut touched_buckets: std::collections::BTreeSet<(usize, String)> =
        std::collections::BTreeSet::new();
    for (loc, field_name, fragments) in updates {
        let val = Value::Array(fragments.into_iter().map(Value::String).collect());
        match loc {
            RowLocation::Top { hit_idx } => {
                let map = result.hit_extras[hit_idx].get_or_insert_with(Map::new);
                insert_highlight_entry(map, field_name, val);
            }
            RowLocation::Inner {
                hit_idx,
                bucket,
                inner_idx,
            } => {
                let key = (hit_idx, bucket);
                if let Some(inner_map) = decoded_inner_buckets
                    .get_mut(&key)
                    .and_then(|h| h.get_mut("hits"))
                    .and_then(Value::as_array_mut)
                    .and_then(|arr| arr.get_mut(inner_idx))
                    .and_then(Value::as_object_mut)
                {
                    insert_highlight_entry(inner_map, field_name, val);
                    touched_buckets.insert(key);
                }
            }
        }
    }
    for (hit_idx, bucket) in touched_buckets {
        if let Some(updated_hits) = decoded_inner_buckets.remove(&(hit_idx, bucket.clone()))
            && let Some(bucket_obj) = result.hit_extras[hit_idx]
                .as_mut()
                .and_then(|m| m.get_mut("inner_hits"))
                .and_then(Value::as_object_mut)
                .and_then(|ih| ih.get_mut(&bucket))
                .and_then(Value::as_object_mut)
        {
            bucket_obj.insert("hits".to_owned(), updated_hits);
        }
    }
    Ok(())
}

/// Applies semantic highlighting once on the coordinating node against joined JSON hit strings.
pub(crate) fn apply_to_rendered(
    engine: &SingleNodeEngine,
    plan: &SemanticHighlightPlan,
    hits: &mut [String],
    sec: Option<&SecurityContext>,
) -> QuorixResult<()> {
    check_system_factory(engine, plan)?;
    let Some(query_text) = plan.query_text.as_deref() else {
        return Err(QuorixError::IllegalArgument {
            reason:
                "Could not extract query text for semantic highlighting from the request's main query"
                    .to_owned(),
        });
    };
    if hits.is_empty() {
        return Ok(());
    }

    let mut parsed_hits: Vec<Map<String, Value>> = Vec::with_capacity(hits.len());
    for raw in hits.iter() {
        let Value::Object(map) =
            serde_json::from_str::<Value>(raw).map_err(|e| QuorixError::Internal {
                reason: format!("a fetched hit is not a JSON object: {e}"),
                caused_by: None,
            })?
        else {
            return Err(QuorixError::Internal {
                reason: "a fetched hit is not a JSON object".to_owned(),
                caused_by: None,
            });
        };
        parsed_hits.push(map);
    }

    let mut rules_by_index: std::collections::HashMap<&str, crate::field_rules::FieldRules<'_>> =
        std::collections::HashMap::new();
    let mut rows = Vec::new();
    let mut groups = Vec::new();
    for target in &plan.targets {
        let model_id = require_model_id(target)?.to_owned();
        if target.is_nested() {
            let bucket_name = target
                .inner_hits_bucket
                .as_deref()
                .or(target.nested_path.as_deref())
                .unwrap_or("");
            let leaf = strip_nested_prefix(&target.field_name, target.nested_path.as_deref());
            for (hit_idx, map) in parsed_hits.iter().enumerate() {
                if let Some(sec) = sec {
                    let Some(hit_index) = map.get("_index").and_then(Value::as_str) else {
                        continue;
                    };
                    let rules = rules_by_index.entry(hit_index).or_insert_with(|| {
                        crate::field_rules::FieldRules::for_index(engine, sec, hit_index)
                    });
                    if !target_unmasked(engine, rules, hit_index, &target.field_name) {
                        continue;
                    }
                }
                let Some(inner_arr) = map
                    .get("inner_hits")
                    .and_then(|ih| ih.get(bucket_name))
                    .and_then(|b| b.get("hits"))
                    .and_then(|h| h.get("hits"))
                    .and_then(Value::as_array)
                else {
                    continue;
                };
                for (inner_idx, inner_hit) in inner_arr.iter().enumerate() {
                    let Some(src) = inner_hit.get("_source") else {
                        continue;
                    };
                    let elements = read_elements_with_fallback(src, leaf);
                    if elements.is_empty() {
                        continue;
                    }
                    push_group(
                        &mut rows,
                        &mut groups,
                        target,
                        &model_id,
                        query_text,
                        RowLocation::Inner {
                            hit_idx,
                            bucket: bucket_name.to_owned(),
                            inner_idx,
                        },
                        elements,
                    );
                }
            }
        } else {
            for (hit_idx, map) in parsed_hits.iter().enumerate() {
                if let Some(sec) = sec {
                    let Some(hit_index) = map.get("_index").and_then(Value::as_str) else {
                        continue;
                    };
                    let rules = rules_by_index.entry(hit_index).or_insert_with(|| {
                        crate::field_rules::FieldRules::for_index(engine, sec, hit_index)
                    });
                    if !target_unmasked(engine, rules, hit_index, &target.field_name) {
                        continue;
                    }
                }
                let Some(src) = map.get("_source") else {
                    continue;
                };
                let elements = read_elements_with_fallback(src, &target.field_name);
                if elements.is_empty() {
                    continue;
                }
                push_group(
                    &mut rows,
                    &mut groups,
                    target,
                    &model_id,
                    query_text,
                    RowLocation::Top { hit_idx },
                    elements,
                );
            }
        }
    }

    if rows.is_empty() {
        return Ok(());
    }

    let caller = crate::ml_handler::resolve_ml_caller_security(engine, sec)?;
    let highlights = crate::ml_handler::with_optional_ml_caller_security(caller, || {
        execute_batches(engine, &rows)
    })?;
    let updates = build_highlight_updates(&groups, &highlights)?;
    let mut touched = vec![false; parsed_hits.len()];
    for (loc, field_name, fragments) in updates {
        let val = Value::Array(fragments.into_iter().map(Value::String).collect());
        match loc {
            RowLocation::Top { hit_idx } => {
                insert_highlight_entry(&mut parsed_hits[hit_idx], field_name, val);
                touched[hit_idx] = true;
            }
            RowLocation::Inner {
                hit_idx,
                bucket,
                inner_idx,
            } => {
                if let Some(inner_map) = parsed_hits[hit_idx]
                    .get_mut("inner_hits")
                    .and_then(Value::as_object_mut)
                    .and_then(|ih| ih.get_mut(&bucket))
                    .and_then(Value::as_object_mut)
                    .and_then(|b| b.get_mut("hits"))
                    .and_then(Value::as_object_mut)
                    .and_then(|h| h.get_mut("hits"))
                    .and_then(Value::as_array_mut)
                    .and_then(|arr| arr.get_mut(inner_idx))
                    .and_then(Value::as_object_mut)
                {
                    insert_highlight_entry(inner_map, field_name, val);
                    touched[hit_idx] = true;
                }
            }
        }
    }
    for (idx, changed) in touched.into_iter().enumerate() {
        if changed {
            hits[idx] =
                serde_json::to_string(&Value::Object(parsed_hits[idx].clone())).map_err(|e| {
                    QuorixError::Internal {
                        reason: format!("failed to serialize highlighted hit: {e}"),
                        caused_by: None,
                    }
                })?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum RowLocation {
    Top {
        hit_idx: usize,
    },
    Inner {
        hit_idx: usize,
        bucket: String,
        inner_idx: usize,
    },
}

struct InferenceRow {
    model_id: String,
    max_batch_size: usize,
    question: String,
    context: String,
}

struct ElementGroup {
    location: RowLocation,
    field_name: String,
    pre_tag: String,
    post_tag: String,
    no_match_size: usize,
    html_encoder: bool,
    row_start: usize,
    elements: Vec<String>,
}

fn push_group(
    rows: &mut Vec<InferenceRow>,
    groups: &mut Vec<ElementGroup>,
    target: &SemanticHighlightTarget,
    model_id: &str,
    query_text: &str,
    location: RowLocation,
    elements: Vec<String>,
) {
    let row_start = rows.len();
    let max_batch_size = effective_batch_size(target);
    for element in &elements {
        rows.push(InferenceRow {
            model_id: model_id.to_owned(),
            max_batch_size,
            question: query_text.to_owned(),
            context: element.clone(),
        });
    }
    groups.push(ElementGroup {
        location,
        field_name: target.field_name.clone(),
        pre_tag: target.pre_tag.clone(),
        post_tag: target.post_tag.clone(),
        no_match_size: target.no_match_size,
        html_encoder: target.html_encoder,
        row_start,
        elements,
    });
}

fn insert_highlight_entry(container: &mut Map<String, Value>, field_name: String, value: Value) {
    let hl = container
        .entry("highlight".to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if let Value::Object(map) = hl {
        map.insert(field_name, value);
    }
}

fn execute_batches(
    engine: &SingleNodeEngine,
    rows: &[InferenceRow],
) -> QuorixResult<Vec<Vec<Value>>> {
    let mut results: Vec<Vec<Value>> = vec![Vec::new(); rows.len()];
    let mut by_model: BTreeMap<&str, (usize, Vec<usize>)> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        let entry = by_model
            .entry(row.model_id.as_str())
            .or_insert_with(|| (row.max_batch_size.max(1), Vec::new()));
        entry.1.push(idx);
    }

    for (model_id, (batch_size, indices)) in by_model {
        for chunk in indices.chunks(batch_size.max(1)) {
            let items: Vec<(String, String)> = chunk
                .iter()
                .map(|&i| (rows[i].question.clone(), rows[i].context.clone()))
                .collect();
            let raw_val = crate::ml_runtime::highlight_sentences_remote(
                engine.ml_state(),
                engine.ml_runtime(),
                model_id,
                &items,
            )?;
            let batch_out = parse_batch_highlighting_output(&raw_val)?;
            if batch_out.len() != chunk.len() {
                return Err(QuorixError::Typed {
                    status: 500,
                    error_type: "illegal_state_exception".to_owned(),
                    reason: "Batch results size mismatch".to_owned(),
                    caused_by: None,
                });
            }
            for (&row_idx, doc_spans) in chunk.iter().zip(batch_out) {
                results[row_idx] = doc_spans;
            }
        }
    }

    Ok(results)
}

fn build_highlight_updates(
    groups: &[ElementGroup],
    results: &[Vec<Value>],
) -> QuorixResult<Vec<(RowLocation, String, Vec<String>)>> {
    let mut updates = Vec::new();
    for group in groups {
        let mut fragments = Vec::new();
        for (offset, element) in group.elements.iter().enumerate() {
            let spans = &results[group.row_start + offset];
            if let Some(highlighted) = apply_tags(
                element,
                spans,
                &group.pre_tag,
                &group.post_tag,
                group.html_encoder,
            )? {
                fragments.push(highlighted);
            }
        }
        if fragments.is_empty()
            && group.no_match_size > 0
            && let Some(first) = group.elements.first().filter(|s| !s.is_empty())
        {
            let snippet = quorix_query::truncate_utf16_safe(first, group.no_match_size);
            let out = if group.html_encoder {
                html_escape(snippet)
            } else {
                snippet.to_owned()
            };
            if !out.is_empty() {
                fragments.push(out);
            }
        }
        if !fragments.is_empty() {
            updates.push((group.location.clone(), group.field_name.clone(), fragments));
        }
    }
    Ok(updates)
}

/// Parses OpenSearch 3.10.1 remote sentence-highlighting output (`highlights` as list of lists
/// or list of span objects), unwrapping `inference_results` / `dataAsMap` envelopes when present.
fn parse_batch_highlighting_output(root: &Value) -> QuorixResult<Vec<Vec<Value>>> {
    let data_maps = extract_data_maps(root);
    let mut results = Vec::new();
    for data_map in data_maps {
        let Some(obj) = data_map.as_object() else {
            results.push(Vec::new());
            continue;
        };
        let Some(hl_val) = obj.get("highlights") else {
            results.push(Vec::new());
            continue;
        };
        if hl_val.is_null() {
            results.push(Vec::new());
            continue;
        }
        let Some(list) = hl_val.as_array() else {
            return Err(illegal_state(format!(
                "Expected highlights to be a List, but got: {}",
                java_type_name(hl_val)
            )));
        };
        if list.is_empty() {
            results.push(Vec::new());
            continue;
        }
        let first = &list[0];
        if first.is_null() {
            results.push(Vec::new());
            continue;
        }
        if first.is_array() {
            for doc_entry in list {
                results.push(process_doc_highlights(doc_entry)?);
            }
        } else if first.is_object() {
            results.push(process_doc_highlights(hl_val)?);
        } else {
            return Err(illegal_state(format!(
                "Expected highlights to be a list of lists or list of maps, but got list of: {}",
                java_type_name(first)
            )));
        }
    }
    Ok(results)
}

fn extract_data_maps(root: &Value) -> Vec<&Value> {
    if let Some(ir) = root.get("inference_results").and_then(Value::as_array) {
        let mut out = Vec::new();
        for res in ir {
            if let Some(outputs) = res.get("output").and_then(Value::as_array) {
                for tensor in outputs {
                    if let Some(dm) = tensor.get("dataAsMap") {
                        out.push(dm);
                    }
                }
            }
        }
        return out;
    }
    if let Some(dm) = root.get("dataAsMap") {
        return vec![dm];
    }
    vec![root]
}

fn process_doc_highlights(doc_val: &Value) -> QuorixResult<Vec<Value>> {
    if doc_val.is_null() {
        return Ok(Vec::new());
    }
    let Some(list) = doc_val.as_array() else {
        return Err(illegal_state(format!(
            "Expected document highlights to be a List, but got: {}",
            java_type_name(doc_val)
        )));
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        if item.is_null() {
            continue;
        }
        let Some(obj) = item.as_object() else {
            return Err(illegal_state(format!(
                "Expected highlight item to be a Map, but got: {}",
                java_type_name(item)
            )));
        };
        if !obj.contains_key("start") || !obj.contains_key("end") {
            continue;
        }
        out.push(item.clone());
    }
    Ok(out)
}

fn illegal_state(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 500,
        error_type: "illegal_state_exception".to_owned(),
        reason,
        caused_by: None,
    }
}

fn invalid_position(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 500,
        error_type: "exception".to_owned(),
        reason,
        caused_by: None,
    }
}

fn java_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "Boolean",
        Value::Number(n) if n.is_i64() => "Integer",
        Value::Number(_) => "Double",
        Value::String(_) => "String",
        Value::Array(_) => "ArrayList",
        Value::Object(_) => "LinkedHashMap",
    }
}

fn format_java_value(v: &Value) -> String {
    match v {
        Value::Null => "null".to_owned(),
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                format!("{i}.0")
            } else {
                n.to_string()
            }
        }
        other => other.to_string(),
    }
}

fn parse_span_coord(v: &Value) -> Option<i64> {
    let n = v.as_number()?;
    if let Some(i) = n.as_i64() {
        Some(i)
    } else if let Some(u) = n.as_u64() {
        i64::try_from(u).ok()
    } else {
        let f = n.as_f64()?;
        f.is_finite().then_some(f as i64)
    }
}

/// Validates and applies UTF-16 highlight spans to `text`, matching OpenSearch 3.10.1
/// `HighlightTagApplier.applyTags`.
fn apply_tags(
    text: &str,
    highlights: &[Value],
    pre_tag: &str,
    post_tag: &str,
    html_encode: bool,
) -> QuorixResult<Option<String>> {
    if highlights.is_empty() {
        return Ok(None);
    }
    let text_u16_len = utf16_len(text) as usize;
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(highlights.len());
    for item in highlights {
        let start_val = item.get("start").unwrap_or(&Value::Null);
        let end_val = item.get("end").unwrap_or(&Value::Null);
        let (Some(start), Some(end)) = (parse_span_coord(start_val), parse_span_coord(end_val))
        else {
            return Err(invalid_position(format!(
                "Invalid highlight positions: start and end must be numeric, but got start={}, end={}",
                format_java_value(start_val),
                format_java_value(end_val)
            )));
        };
        if start < 0 || end as usize > text_u16_len || start >= end {
            return Err(invalid_position(format!(
                "Invalid highlight positions: start={start}, end={end}, textLength={text_u16_len}. Positions must satisfy: 0 <= start < end <= textLength"
            )));
        }
        spans.push((start as usize, end as usize));
    }

    for i in 1..spans.len() {
        let (prev_start, prev_end) = spans[i - 1];
        let (curr_start, curr_end) = spans[i];
        if curr_start < prev_start {
            return Err(invalid_position(
                "Invalid highlight positions: highlights are not sorted by start position"
                    .to_owned(),
            ));
        }
        if curr_start == prev_start {
            return Err(invalid_position(format!(
                "Invalid highlight positions: duplicate start position {curr_start}"
            )));
        }
        if curr_start < prev_end {
            return Err(invalid_position(format!(
                "Invalid highlight positions: overlapping spans [{prev_start},{prev_end}) and [{curr_start},{curr_end})"
            )));
        }
    }

    let mut out =
        String::with_capacity(text.len() + (pre_tag.len() + post_tag.len()) * spans.len());
    let mut cursor_byte = 0usize;
    let push_slice = |dst: &mut String, slice: &str| {
        if html_encode {
            dst.push_str(&html_escape(slice));
        } else {
            dst.push_str(slice);
        }
    };
    for (start_u16, end_u16) in spans {
        let start_byte =
            utf16_offset_to_byte_floor(text, u32::try_from(start_u16).unwrap_or(u32::MAX));
        let end_byte = utf16_offset_to_byte_ceil(text, u32::try_from(end_u16).unwrap_or(u32::MAX));
        if start_byte > cursor_byte {
            push_slice(&mut out, &text[cursor_byte..start_byte]);
        }
        out.push_str(pre_tag);
        push_slice(&mut out, &text[start_byte..end_byte]);
        out.push_str(post_tag);
        cursor_byte = end_byte;
    }
    if cursor_byte < text.len() {
        push_slice(&mut out, &text[cursor_byte..]);
    }
    Ok(Some(out))
}

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn strip_nested_prefix<'a>(field_name: &'a str, nested_path: Option<&str>) -> &'a str {
    let Some(path) = nested_path.filter(|p| !p.is_empty()) else {
        return field_name;
    };
    field_name
        .strip_prefix(path)
        .and_then(|rest| rest.strip_prefix('.'))
        .unwrap_or(field_name)
}

fn read_elements_with_fallback(source: &Value, field_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(map) = source.as_object() {
        if let Some(val) = map.get(field_name) {
            collect_text_elements(val, &mut out);
        }
        if out.is_empty() && field_name.contains('.') {
            let parts: Vec<&str> = field_name.split('.').collect();
            values_at(source, &parts, &mut out);
        }
        if out.is_empty()
            && let Some(dot) = field_name.rfind('.')
            && let Some(val) = map.get(&field_name[dot + 1..])
        {
            collect_text_elements(val, &mut out);
        }
    }
    out
}

fn values_at(value: &Value, path: &[&str], out: &mut Vec<String>) {
    let Some((first, rest)) = path.split_first() else {
        collect_text_elements(value, out);
        return;
    };
    match value {
        Value::Object(map) => {
            if let Some(next) = map.get(*first) {
                values_at(next, rest, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                values_at(item, path, out);
            }
        }
        _ => {}
    }
}

fn collect_text_elements(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) if !s.is_empty() => out.push(s.clone()),
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Array(items) => {
            for item in items {
                collect_text_elements(item, out);
            }
        }
        _ => {}
    }
}
