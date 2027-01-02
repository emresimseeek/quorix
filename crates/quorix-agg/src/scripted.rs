//! Painless scripted aggregations and pipeline aggregations.
//!
//! Implements:
//! - [`ScriptedMetricSpec`] / [`execute_scripted_metric_agg`]: `init_script`, `map_script`,
//!   `combine_script`, `reduce_script` with automatic Tier-1 Cranelift JIT promotion over
//!   `> 1_000` live docs.
//! - [`BucketScriptSpec`] / [`eval_bucket_script_value`]: per-bucket Painless computation over
//!   `buckets_path` variables.
//! - [`BucketSelectorSpec`] / [`eval_bucket_selector_keep`]: per-bucket boolean Painless filter
//!   over `buckets_path` variables.
//! - [`eval_moving_fn_custom_script`]: custom Painless window script over `values` array.
//! - [`execute_script_metric_agg`], [`execute_script_terms_agg`], and
//!   [`execute_script_histogram_agg`]: `script` value sources on metric (`sum`/`avg`/`min`/`max`/
//!   `stats`), `terms`, and `histogram` aggregations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_painless::ScriptContext;
use quorix_query::{
    CompiledSearchScript, MICRO_BATCH_DOCS, ScriptParam, ScriptSpec, ScriptValue,
    SegmentDocValuesBridge, SelectionMask,
};
use serde::{Deserialize, Serialize};

use crate::ast::{
    AsString, BucketKey, GapPolicy, HistogramBucket, HistogramResult, MetricAggSpec, MetricResult,
    TermsBucket, TermsResult, format_optional_value,
};
use crate::cardinality::HllPlusPlus;
use crate::metrics::WelfordState;
use crate::partial::MetricState;
use crate::traits::AggContext;

/// Specification for OpenSearch `scripted_metric` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptedMetricSpec {
    /// Optional script initializing per-segment `state` (defaults to empty map `{}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_script: Option<ScriptSpec>,
    /// Required script executed per live document with `state`, `doc`, and `params`.
    pub map_script: ScriptSpec,
    /// Required script combining per-segment `state` into a shard result.
    pub combine_script: ScriptSpec,
    /// Required script reducing all combined `states` into the final aggregation value.
    pub reduce_script: ScriptSpec,
    /// Optional shared `params` merged into each stage script.
    #[serde(default)]
    pub params: BTreeMap<String, ScriptParam>,
}

/// Specification for OpenSearch `bucket_script` parent pipeline aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketScriptSpec {
    /// Mapping of script variable names to `buckets_path` selectors.
    pub buckets_path: BTreeMap<String, String>,
    /// Painless expression returning a numeric value.
    pub script: ScriptSpec,
    /// Gap policy when any referenced metric path is missing (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Specification for OpenSearch `bucket_selector` parent pipeline aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketSelectorSpec {
    /// Mapping of script variable names to `buckets_path` selectors.
    pub buckets_path: BTreeMap<String, String>,
    /// Boolean Painless expression returning `true` to retain the bucket.
    pub script: ScriptSpec,
    /// Gap policy when any referenced metric path is missing (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
}

fn agg_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: reason.into(),
    }
}

/// The parameters of the aggregation are added to those of every script; a name in both is an
/// error.
fn merge_params(
    script: &ScriptSpec,
    extra: &BTreeMap<String, ScriptParam>,
) -> QuorixResult<ScriptSpec> {
    let mut out = script.clone();
    for (name, value) in extra {
        if out.params.insert(name.clone(), value.clone()).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Parameter name \"{name}\" used in both aggregation and script parameters"
                ),
            });
        }
    }
    Ok(out)
}

/// Rewrites standalone identifier occurrences in `source` (outside string literals and after `.`)
/// to `params.<prefix><ident>` so Painless `ScriptContext::Aggs` can bind `states`, `values`,
/// and `bucket_script`/`bucket_selector` variable names without modifying `quorix-painless`.
fn rewrite_identifiers_to_params(source: &str, names: &[&str], prefix: &str) -> String {
    let mut out = String::with_capacity(source.len() + 16);
    let bytes = source.as_bytes();
    let mut i = 0;
    let mut in_quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            in_quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &source[start..i];
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            if !preceded_by_dot && names.contains(&ident) {
                out.push_str("params.");
                out.push_str(prefix);
                out.push_str(ident);
            } else {
                out.push_str(ident);
            }
            continue;
        }
        let ch = source[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn script_value_to_param(val: &ScriptValue) -> ScriptParam {
    match val {
        ScriptValue::Null => ScriptParam::Null,
        ScriptValue::Bool(b) => ScriptParam::Bool(*b),
        ScriptValue::Int(i) => ScriptParam::Int(*i),
        ScriptValue::Float(f) => ScriptParam::Float(*f),
        ScriptValue::String(s) => ScriptParam::String(s.clone()),
        ScriptValue::Array(items) => {
            ScriptParam::Array(items.iter().map(script_value_to_param).collect())
        }
        ScriptValue::Object(map) => ScriptParam::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), script_value_to_param(v)))
                .collect(),
        ),
    }
}

/// Executes a `scripted_metric` aggregation over `segments` with caller-supplied doc masks.
///
/// Automatically promotes `map_script` to Tier-1 Cranelift JIT on any segment with
/// `live_doc_count > 1_000`.
pub fn execute_scripted_metric_agg<F>(
    spec: &ScriptedMetricSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: F,
) -> QuorixResult<ScriptValue>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let states = combined_script_states(spec, segments, sec, ctx, fill_mask)?;
    reduce_script_states(spec, &states)
}

/// What `combine_script` gives for every segment.
pub(crate) fn combined_script_states<F>(
    spec: &ScriptedMetricSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    mut fill_mask: F,
) -> QuorixResult<Vec<ScriptValue>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let init_spec = spec
        .init_script
        .as_ref()
        .map(|s| merge_params(s, &spec.params))
        .transpose()?;
    let map_spec = merge_params(&spec.map_script, &spec.params)?;
    let combine_spec = merge_params(&spec.combine_script, &spec.params)?;
    // A name used twice is refused before any script runs.
    merge_params(&spec.reduce_script, &spec.params)?;

    let mut combined_states = Vec::with_capacity(segments.len());

    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut state = ScriptValue::Object(BTreeMap::new());
        if let Some(ref init_s) = init_spec {
            let mut init_compiled = CompiledSearchScript::compile(init_s, ScriptContext::Aggs)?;
            init_compiled.set_cancel(ctx.cancel());
            state = init_compiled.eval_state_mutating(None, None, &state, 0.0)?;
        }

        let mut map_compiled = CompiledSearchScript::compile(&map_spec, ScriptContext::Aggs)?;
        let mut bridge =
            SegmentDocValuesBridge::new(segment.as_ref(), sec, map_compiled.referenced_fields());
        let live_count = bridge.live_doc_count();
        map_compiled.maybe_promote_tier1(live_count);
        map_compiled.set_cancel(ctx.cancel());

        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-agg::scripted_metric",
        );
        let max_doc = segment.doc_count_internal(&priv_token);
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            let mut err: Option<QuorixError> = None;
            let mut cur_state = state;
            mask.for_each_active(|rel| {
                if err.is_some() {
                    return;
                }
                let doc_id = base + u32::from(rel);
                if !bridge.load_doc(doc_id) {
                    return;
                }
                match bridge.with_provider(|provider| {
                    map_compiled.eval_state_mutating(
                        Some(provider),
                        Some(sec),
                        &cur_state,
                        ctx.score(seg_idx, doc_id),
                    )
                }) {
                    Ok(next) => cur_state = next,
                    Err(e) => err = Some(e),
                }
            });
            state = cur_state;
            if let Some(e) = err {
                return Err(e);
            }
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }

        let mut combine_compiled =
            CompiledSearchScript::compile(&combine_spec, ScriptContext::Aggs)?;
        combine_compiled.set_cancel(ctx.cancel());
        let combined = combine_compiled.eval_with_params(&[], Some(&state))?;
        combined_states.push(combined);
    }
    Ok(combined_states)
}

/// Runs `reduce_script` over the combined states.
pub(crate) fn reduce_script_states(
    spec: &ScriptedMetricSpec,
    states: &[ScriptValue],
) -> QuorixResult<ScriptValue> {
    let mut reduce_spec = merge_params(&spec.reduce_script, &spec.params)?;
    reduce_spec.source = rewrite_identifiers_to_params(&reduce_spec.source, &["states"], "__q_");
    let states = states.iter().map(script_value_to_param).collect();

    let mut reduce_compiled = CompiledSearchScript::compile(&reduce_spec, ScriptContext::Aggs)?;
    reduce_compiled.eval_with_params(
        &[("__q_states".to_owned(), ScriptParam::Array(states))],
        None,
    )
}

/// Evaluates a `bucket_script` expression over resolved `buckets_path` variable values.
pub fn eval_bucket_script_value(
    spec: &BucketScriptSpec,
    vars: &BTreeMap<String, Option<f64>>,
) -> QuorixResult<Option<f64>> {
    let mut extra_params = Vec::with_capacity(vars.len());
    let mut var_names: Vec<&str> = Vec::with_capacity(vars.len());
    for (name, opt_val) in vars {
        let val = match opt_val {
            Some(v) => *v,
            None => match spec.gap_policy {
                GapPolicy::Skip | GapPolicy::KeepValues => return Ok(None),
                GapPolicy::InsertZeros => 0.0,
            },
        };
        var_names.push(name.as_str());
        extra_params.push((name.clone(), ScriptParam::Float(val)));
        extra_params.push((format!("__bp_{name}"), ScriptParam::Float(val)));
    }
    let mut rewritten = spec.script.clone();
    rewritten.source = rewrite_identifiers_to_params(&rewritten.source, &var_names, "__bp_");
    let mut compiled = CompiledSearchScript::compile(&rewritten, ScriptContext::Aggs)?;
    let result = compiled.eval_with_params(&extra_params, None)?;
    match result {
        ScriptValue::Null => Ok(None),
        other => other
            .as_f64()
            .ok_or_else(|| agg_err(format!("bucket_script must return a number, got {other:?}")))
            .map(Some),
    }
}

/// Evaluates a boolean `bucket_selector` expression over resolved `buckets_path` variables.
/// Returns `true` if the bucket should be kept, `false` if filtered out.
pub fn eval_bucket_selector_keep(
    spec: &BucketSelectorSpec,
    vars: &BTreeMap<String, Option<f64>>,
) -> QuorixResult<bool> {
    let mut extra_params = Vec::with_capacity(vars.len() * 2);
    let mut var_names: Vec<&str> = Vec::with_capacity(vars.len());
    for (name, opt_val) in vars {
        let val = match opt_val {
            Some(v) => *v,
            None => match spec.gap_policy {
                GapPolicy::Skip | GapPolicy::KeepValues => return Ok(false),
                GapPolicy::InsertZeros => 0.0,
            },
        };
        var_names.push(name.as_str());
        extra_params.push((name.clone(), ScriptParam::Float(val)));
        extra_params.push((format!("__bp_{name}"), ScriptParam::Float(val)));
    }
    let mut rewritten = spec.script.clone();
    rewritten.source = rewrite_identifiers_to_params(&rewritten.source, &var_names, "__bp_");
    let mut compiled = CompiledSearchScript::compile(&rewritten, ScriptContext::Aggs)?;
    let result = compiled.eval_with_params(&extra_params, None)?;
    result.as_bool().ok_or_else(|| {
        agg_err(format!(
            "bucket_selector must return a boolean, got {result:?}"
        ))
    })
}

/// Evaluates a custom Painless `moving_fn` script over the supplied window `values` slice.
pub fn eval_moving_fn_custom_script(
    script: &ScriptSpec,
    values: &[f64],
) -> QuorixResult<Option<f64>> {
    let mut rewritten = script.clone();
    rewritten.source = format!("double[] values = params.__mv_values; {}", rewritten.source);
    let mut compiled = CompiledSearchScript::compile(&rewritten, ScriptContext::Aggs)?;
    let param_vals = ScriptParam::Array(values.iter().map(|&v| ScriptParam::Float(v)).collect());
    let result = compiled.eval_with_params(&[("__mv_values".to_owned(), param_vals)], None)?;
    match result {
        ScriptValue::Null => Ok(None),
        other => other
            .as_f64()
            .ok_or_else(|| {
                agg_err(format!(
                    "moving_fn script must return a number, got {other:?}"
                ))
            })
            .map(|v| (!v.is_nan()).then_some(v)),
    }
}

/// Executes a scripted value-source metric aggregation (`sum`, `avg`, `min`, `max`, `stats`)
/// over `segments`, promoting to Tier-1 Cranelift JIT on segments with `> 1_000` live docs.
pub fn execute_script_metric_agg<F>(
    spec: &MetricAggSpec,
    script: &ScriptSpec,
    format: Option<&str>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: F,
) -> QuorixResult<MetricResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let (result, _) =
        execute_script_metric_agg_with_state(spec, script, format, segments, sec, ctx, fill_mask)?;
    Ok(result)
}

/// Like [`execute_script_metric_agg`], also returning the mergeable [`MetricState`] for
/// cross-node partial reduction.
pub(crate) fn execute_script_metric_agg_with_state<F>(
    spec: &MetricAggSpec,
    script: &ScriptSpec,
    format: Option<&str>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    mut fill_mask: F,
) -> QuorixResult<(MetricResult, MetricState)>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut count = 0_u64;
    let mut sum = 0.0_f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut welford = WelfordState::default();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut compiled = CompiledSearchScript::compile(script, ScriptContext::Aggs)?;
        let mut bridge =
            SegmentDocValuesBridge::new(segment.as_ref(), sec, compiled.referenced_fields());
        compiled.maybe_promote_tier1(bridge.live_doc_count());
        compiled.set_cancel(ctx.cancel());

        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-agg::script_metric",
        );
        let max_doc = segment.doc_count_internal(&priv_token);
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            let mut err: Option<QuorixError> = None;
            mask.for_each_active(|rel| {
                if err.is_some() {
                    return;
                }
                let doc_id = base + u32::from(rel);
                if !bridge.load_doc(doc_id) {
                    return;
                }
                match compiled.eval_value_on_bridge(&bridge, sec, ctx.score(seg_idx, doc_id), None)
                {
                    Ok(ScriptValue::Null) => {}
                    Ok(val) => {
                        let Some(v) = val.as_f64() else {
                            err = Some(agg_err(format!(
                                "metric script must return a numeric value, got {val:?}"
                            )));
                            return;
                        };
                        count += 1;
                        sum += v;
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                        welford.push(v);
                    }
                    Err(e) => err = Some(e),
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }
    }

    let _ = welford;
    match spec {
        MetricAggSpec::Sum(_) => Ok((
            MetricResult::Single {
                value: Some(sum),
                value_as_string: format_optional_value(Some(sum), format),
            },
            MetricState::Numbers {
                count: 0,
                values: vec![sum, 0.0],
            },
        )),
        MetricAggSpec::Avg(_) => {
            let v = (count > 0).then_some(sum / count as f64);
            Ok((
                MetricResult::Single {
                    value: v,
                    value_as_string: format_optional_value(v, format),
                },
                MetricState::Numbers {
                    count,
                    values: vec![sum, 0.0],
                },
            ))
        }
        MetricAggSpec::Min(_) => {
            let v = (count > 0).then_some(min);
            Ok((
                MetricResult::Single {
                    value: v,
                    value_as_string: format_optional_value(v, format),
                },
                MetricState::Numbers {
                    count,
                    values: vec![min],
                },
            ))
        }
        MetricAggSpec::Max(_) => {
            let v = (count > 0).then_some(max);
            Ok((
                MetricResult::Single {
                    value: v,
                    value_as_string: format_optional_value(v, format),
                },
                MetricState::Numbers {
                    count,
                    values: vec![max],
                },
            ))
        }
        MetricAggSpec::Stats(_) => {
            let min_v = (count > 0).then_some(min);
            let max_v = (count > 0).then_some(max);
            let avg_v = (count > 0).then_some(sum / count as f64);
            Ok((
                MetricResult::Stats {
                    count,
                    min: min_v,
                    max: max_v,
                    avg: avg_v,
                    sum,
                    min_as_string: format_optional_value(min_v, format).map(AsString::from),
                    max_as_string: format_optional_value(max_v, format).map(AsString::from),
                    avg_as_string: format_optional_value(avg_v, format).map(AsString::from),
                    sum_as_string: format_optional_value(Some(sum), format).map(AsString::from),
                },
                MetricState::Numbers {
                    count,
                    values: vec![sum, 0.0, min, max],
                },
            ))
        }
        MetricAggSpec::ValueCount(_) => Ok((
            MetricResult::ValueCount { value: count },
            MetricState::Numbers {
                count,
                values: Vec::new(),
            },
        )),
        other => Err(agg_err(format!(
            "script value source is not supported for metric aggregation [{}]",
            other.type_name()
        ))),
    }
}

/// Executes a scripted `cardinality` aggregation into a mergeable HLL++ [`MetricState`] for
/// cross-node partial reduction.
pub(crate) fn execute_script_cardinality_state<F>(
    script: &ScriptSpec,
    precision_threshold: usize,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    mut fill_mask: F,
) -> QuorixResult<(MetricResult, MetricState)>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut sketch = HllPlusPlus::new(precision_threshold);
    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut compiled = CompiledSearchScript::compile(script, ScriptContext::Aggs)?;
        let mut bridge =
            SegmentDocValuesBridge::new(segment.as_ref(), sec, compiled.referenced_fields());
        compiled.maybe_promote_tier1(bridge.live_doc_count());
        compiled.set_cancel(ctx.cancel());

        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-agg::script_cardinality",
        );
        let max_doc = segment.doc_count_internal(&priv_token);
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            let mut err: Option<QuorixError> = None;
            mask.for_each_active(|rel| {
                if err.is_some() {
                    return;
                }
                let doc_id = base + u32::from(rel);
                if !bridge.load_doc(doc_id) {
                    return;
                }
                match compiled.eval_value_on_bridge(&bridge, sec, ctx.score(seg_idx, doc_id), None)
                {
                    Ok(ScriptValue::Null) => {}
                    Ok(ScriptValue::Bool(b)) => {
                        sketch.insert_bytes(b.to_string().as_bytes());
                    }
                    Ok(ScriptValue::Int(i)) => {
                        sketch.insert_bytes(i.to_string().as_bytes());
                    }
                    Ok(ScriptValue::Float(f)) => {
                        sketch.insert_bytes(f.to_string().as_bytes());
                    }
                    Ok(ScriptValue::String(s)) => {
                        sketch.insert_bytes(s.as_bytes());
                    }
                    Ok(other) => {
                        sketch.insert_bytes(format!("{other:?}").as_bytes());
                    }
                    Err(e) => err = Some(e),
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }
    }
    let value = sketch.finalize_estimate();
    Ok((MetricResult::Cardinality { value }, sketch.into_state()))
}

/// Executes a `cardinality` aggregation with a Painless `script` value source using
/// HyperLogLog++ with the default precision threshold (3,000), matching cross-node reduction.
pub fn execute_script_cardinality_agg<F>(
    script: &ScriptSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: F,
) -> QuorixResult<MetricResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let (result, _) =
        execute_script_cardinality_state(script, 3_000, segments, sec, ctx, fill_mask)?;
    Ok(result)
}

/// Executes a `terms` aggregation with a Painless `script` value source.
pub fn execute_script_terms_agg<F>(
    script: &ScriptSpec,
    size: usize,
    min_doc_count: u64,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: F,
) -> QuorixResult<TermsResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    execute_script_terms_agg_ordered(
        script,
        ScriptTermsParams {
            size,
            min_doc_count,
            order: &[],
            numeric_as_double: false,
        },
        segments,
        sec,
        ctx,
        fill_mask,
    )
}

/// Size, ordering and key typing of a `terms` aggregation over a script.
#[derive(Clone, Copy)]
pub struct ScriptTermsParams<'a> {
    /// Number of buckets returned.
    pub size: usize,
    /// Minimum document count of a bucket.
    pub min_doc_count: u64,
    /// Bucket order.
    pub order: &'a [crate::ast::TermsOrderCriterion],
    /// Whether numeric keys are doubles (a script next to a field).
    pub numeric_as_double: bool,
}

/// Executes a `terms` aggregation with a Painless `script` value source,
/// honoring `order` criteria before truncating to `size`.
pub fn execute_script_terms_agg_ordered<F>(
    script: &ScriptSpec,
    params: ScriptTermsParams<'_>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    mut fill_mask: F,
) -> QuorixResult<TermsResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let ScriptTermsParams {
        size,
        min_doc_count,
        order,
        numeric_as_double,
    } = params;
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    // Keys that came from numbers: whole numbers or fractions.
    let mut kinds: BTreeMap<String, bool> = BTreeMap::new();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut compiled = CompiledSearchScript::compile(script, ScriptContext::Aggs)?;
        let mut bridge =
            SegmentDocValuesBridge::new(segment.as_ref(), sec, compiled.referenced_fields());
        compiled.maybe_promote_tier1(bridge.live_doc_count());
        compiled.set_cancel(ctx.cancel());

        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-agg::script_terms",
        );
        let max_doc = segment.doc_count_internal(&priv_token);
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            let mut err: Option<QuorixError> = None;
            mask.for_each_active(|rel| {
                if err.is_some() {
                    return;
                }
                let doc_id = base + u32::from(rel);
                if !bridge.load_doc(doc_id) {
                    return;
                }
                match compiled.eval_value_on_bridge(&bridge, sec, ctx.score(seg_idx, doc_id), None)
                {
                    Ok(ScriptValue::Null) => {}
                    Ok(val) => {
                        if let Some(key) = val.to_sort_string() {
                            match &val {
                                ScriptValue::Int(_) => {
                                    kinds.entry(key.clone()).or_insert(false);
                                }
                                ScriptValue::Float(_) => {
                                    kinds.insert(key.clone(), true);
                                }
                                _ => {}
                            }
                            *counts.entry(key).or_insert(0) += 1;
                        }
                    }
                    Err(e) => err = Some(script_value_source_error(e)),
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }
    }

    let mut entries: Vec<(BucketKey, u64)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= min_doc_count)
        .map(|(k, c)| {
            let key = script_terms_bucket_key(&k, kinds.get(&k).copied(), numeric_as_double);
            (key, c)
        })
        .collect();
    sort_script_terms_entries(&mut entries, order);

    let sum_other_doc_count: u64 = entries.iter().skip(size).map(|(_, c)| *c).sum();
    entries.truncate(size);

    let buckets = entries
        .into_iter()
        .map(|(key, doc_count)| TermsBucket {
            key,
            key_as_string: None,
            doc_count,
            doc_count_error_upper_bound: None,
            sub_aggs: BTreeMap::new(),
        })
        .collect();

    Ok(TermsResult {
        doc_count_error_upper_bound: 0,
        sum_other_doc_count,
        buckets,
    })
}

fn script_terms_bucket_key(raw: &str, kind: Option<bool>, numeric_as_double: bool) -> BucketKey {
    match kind {
        Some(fraction) if fraction || numeric_as_double => raw
            .parse::<f64>()
            .map_or_else(|_| BucketKey::String(raw.to_owned()), BucketKey::Float),
        Some(_) => raw
            .parse::<i64>()
            .map_or_else(|_| BucketKey::String(raw.to_owned()), BucketKey::Integer),
        None => BucketKey::String(raw.to_owned()),
    }
}

fn sort_script_terms_entries(
    entries: &mut [(BucketKey, u64)],
    order: &[crate::ast::TermsOrderCriterion],
) {
    entries.sort_by(|a, b| {
        if order.is_empty() {
            return b
                .1
                .cmp(&a.1)
                .then_with(|| crate::terms::compare_bucket_keys(&a.0, &b.0));
        }
        for c in order {
            let ord = match (&c.key, c.dir) {
                (crate::ast::TermsOrderKey::Count, crate::ast::TermsOrderDir::Desc) => {
                    b.1.cmp(&a.1)
                }
                (crate::ast::TermsOrderKey::Count, crate::ast::TermsOrderDir::Asc) => a.1.cmp(&b.1),
                (crate::ast::TermsOrderKey::Key, crate::ast::TermsOrderDir::Asc) => {
                    crate::terms::compare_bucket_keys(&a.0, &b.0)
                }
                (crate::ast::TermsOrderKey::Key, crate::ast::TermsOrderDir::Desc) => {
                    crate::terms::compare_bucket_keys(&b.0, &a.0)
                }
                (crate::ast::TermsOrderKey::SubAgg(_), _) => std::cmp::Ordering::Equal,
            };
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        crate::terms::compare_bucket_keys(&a.0, &b.0)
    });
}

/// Executes a `histogram` aggregation with a Painless `script` value source.
#[allow(clippy::too_many_arguments)]
pub fn execute_script_histogram_agg<F>(
    script: &ScriptSpec,
    interval: f64,
    offset: f64,
    min_doc_count: u64,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    mut fill_mask: F,
) -> QuorixResult<HistogramResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if !(interval.is_finite() && interval > 0.0) {
        return Err(agg_err(format!(
            "histogram interval must be finite and positive, got {interval}"
        )));
    }
    let mut counts: BTreeMap<i64, u64> = BTreeMap::new();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut compiled = CompiledSearchScript::compile(script, ScriptContext::Aggs)?;
        let mut bridge =
            SegmentDocValuesBridge::new(segment.as_ref(), sec, compiled.referenced_fields());
        compiled.maybe_promote_tier1(bridge.live_doc_count());
        compiled.set_cancel(ctx.cancel());

        let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-agg::script_histogram",
        );
        let max_doc = segment.doc_count_internal(&priv_token);
        let mut base = 0_u32;
        while base < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base, &mut mask);
            let mut err: Option<QuorixError> = None;
            mask.for_each_active(|rel| {
                if err.is_some() {
                    return;
                }
                let doc_id = base + u32::from(rel);
                if !bridge.load_doc(doc_id) {
                    return;
                }
                match compiled.eval_value_on_bridge(&bridge, sec, ctx.score(seg_idx, doc_id), None)
                {
                    Ok(ScriptValue::Null) => {}
                    Ok(val) => {
                        let Some(v) = val.as_f64() else {
                            err = Some(agg_err(format!(
                                "histogram script must return a numeric value, got {val:?}"
                            )));
                            return;
                        };
                        let idx = ((v - offset) / interval).floor() as i64;
                        *counts.entry(idx).or_insert(0) += 1;
                    }
                    Err(e) => err = Some(e),
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            let Some(next) = base.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base = next;
        }
    }

    let buckets = counts
        .into_iter()
        .filter(|(_, c)| *c >= min_doc_count)
        .map(|(idx, doc_count)| HistogramBucket {
            key: idx as f64 * interval + offset,
            key_as_string: None,
            doc_count,
            sub_aggs: BTreeMap::new(),
        })
        .collect();

    Ok(HistogramResult::Unkeyed { buckets })
}

/// Names the value source in the error of a script that returned a value that holds itself.
fn script_value_source_error(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::IllegalArgument { reason }
            if reason == quorix_painless::SELF_REFERENCE_MESSAGE =>
        {
            QuorixError::IllegalArgument {
                reason: format!("{reason} (ScriptBytesValues value)"),
            }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{TermsOrderCriterion, TermsOrderDir, TermsOrderKey};

    #[test]
    fn script_terms_sort_orders_numeric_keys_numerically() {
        let mut entries = vec![
            (script_terms_bucket_key("10", Some(false), false), 1),
            (script_terms_bucket_key("2", Some(false), false), 1),
            (script_terms_bucket_key("1", Some(false), false), 1),
        ];
        sort_script_terms_entries(
            &mut entries,
            &[TermsOrderCriterion {
                key: TermsOrderKey::Key,
                dir: TermsOrderDir::Asc,
            }],
        );
        let keys: Vec<BucketKey> = entries.into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            keys,
            vec![
                BucketKey::Integer(1),
                BucketKey::Integer(2),
                BucketKey::Integer(10),
            ]
        );
    }

    #[test]
    fn script_cardinality_agg_matches_partial_state_on_empty_segments() {
        let script = ScriptSpec {
            source: "doc['x'].value".to_owned(),
            lang: "painless".to_owned(),
            params: BTreeMap::new(),
        };
        let sec = SecurityContext::unrestricted();
        let ctx = AggContext::new(None);
        let direct =
            execute_script_cardinality_agg(&script, &[], &sec, ctx, |_, _, _| {}).expect("direct");
        let (partial, state) =
            execute_script_cardinality_state(&script, 3_000, &[], &sec, ctx, |_, _, _| {})
                .expect("state");
        assert_eq!(direct, partial);
        assert_eq!(direct, MetricResult::Cardinality { value: 0 });
        assert!(matches!(state, MetricState::Hashes(h) if h.is_empty()));
    }
}
