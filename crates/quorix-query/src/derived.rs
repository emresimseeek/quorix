//! OpenSearch 3.10.1 `derived` field execution engine.
//!
//! Compiles [`DerivedFieldSpec`] scripts in [`ScriptContext::Derived`], executes them via
//! `Tier0Vm` with `doc[...]` and lazy FLS-scoped `params._source`, reads
//! `ExecutionOutput.emitted`, coerces/validates against [`DerivedFieldType`], and supports
//! two-phase query evaluation with optional `prefilter_field` pruning.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{DerivedFieldSpec, DerivedFieldType, DerivedParamValue};
use quorix_painless::{DocValuesProvider, ScriptContext};

use crate::dsl::{Query, RangeBound, RangeValue, TermValue};
use crate::script_exec::{CompiledSearchScript, ScriptParam, ScriptSpec, ScriptValue};
use crate::source_hydrate::MaskValueFn;

/// Converts a mapping-level [`DerivedParamValue`] to a [`ScriptParam`].
#[must_use]
pub fn derived_param_to_script_param(val: &DerivedParamValue) -> ScriptParam {
    match val {
        DerivedParamValue::Null => ScriptParam::Null,
        DerivedParamValue::Bool(b) => ScriptParam::Bool(*b),
        DerivedParamValue::Int(i) => ScriptParam::Int(*i),
        DerivedParamValue::Float(f) => ScriptParam::Float(*f),
        DerivedParamValue::String(s) => ScriptParam::String(s.clone()),
        DerivedParamValue::Array(items) => {
            ScriptParam::Array(items.iter().map(derived_param_to_script_param).collect())
        }
        DerivedParamValue::Object(map) => ScriptParam::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), derived_param_to_script_param(v)))
                .collect(),
        ),
    }
}

/// Converts a [`DerivedFieldSpec`] into a [`ScriptSpec`] ready for Painless compilation.
#[must_use]
pub fn derived_spec_to_script_spec(spec: &DerivedFieldSpec) -> ScriptSpec {
    let mut params = BTreeMap::new();
    for (k, v) in &spec.script.params {
        params.insert(k.clone(), derived_param_to_script_param(v));
    }
    ScriptSpec {
        source: spec.script.source.clone(),
        lang: spec.script.lang.clone(),
        params,
    }
}

/// Compiled `derived` field evaluator holding reusable Painless VM state and invocation metrics.
pub struct DerivedFieldEvaluator {
    name: String,
    spec: DerivedFieldSpec,
    script: CompiledSearchScript,
    invocations: u64,
}

impl std::fmt::Debug for DerivedFieldEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DerivedFieldEvaluator")
            .field("name", &self.name)
            .field("field_type", &self.spec.field_type)
            .field("prefilter_field", &self.spec.prefilter_field)
            .field("invocations", &self.invocations)
            .finish()
    }
}

impl DerivedFieldEvaluator {
    /// Compiles a named [`DerivedFieldSpec`] in [`ScriptContext::Derived`].
    pub fn compile(name: impl Into<String>, spec: DerivedFieldSpec) -> QuorixResult<Self> {
        let name = name.into();
        spec.validate(&name)?;
        let script_spec = derived_spec_to_script_spec(&spec);
        let script = CompiledSearchScript::compile(&script_spec, ScriptContext::Derived)?;
        Ok(Self {
            name,
            spec,
            script,
            invocations: 0,
        })
    }

    /// Returns the derived field name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the underlying [`DerivedFieldSpec`].
    #[must_use]
    pub const fn spec(&self) -> &DerivedFieldSpec {
        &self.spec
    }

    /// Returns `true` if the compiled script references `params._source` (or `_source`).
    #[must_use]
    pub const fn references_source(&self) -> bool {
        self.script.references_source()
    }

    /// Returns all `doc['field']` names referenced by the compiled script.
    #[must_use]
    pub fn referenced_fields(&self) -> &[String] {
        self.script.referenced_fields()
    }

    /// Returns the number of times the derived Painless script was invoked.
    #[must_use]
    pub const fn invocations(&self) -> u64 {
        self.invocations
    }

    /// Evaluates the derived field script for one document, returning all coerced emitted values.
    pub fn emit_values(
        &mut self,
        provider: Option<&dyn DocValuesProvider>,
        security: &SecurityContext,
        source_bytes: Option<&[u8]>,
        mask_fn: Option<&MaskValueFn<'_>>,
    ) -> QuorixResult<Vec<ScriptValue>> {
        self.invocations += 1;
        let raw_emitted = self.script.eval_derived_with_source(
            provider,
            Some(security),
            source_bytes,
            mask_fn,
        )?;
        let mut out = Vec::with_capacity(raw_emitted.len());
        for val in raw_emitted {
            match coerce_emitted_value(val, self.spec.field_type) {
                Ok(v) => out.push(v),
                Err(_) if self.spec.ignore_malformed => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(out)
    }
}

/// Validates and coerces one emitted [`ScriptValue`] against its declared [`DerivedFieldType`].
pub fn coerce_emitted_value(
    value: ScriptValue,
    field_type: DerivedFieldType,
) -> QuorixResult<ScriptValue> {
    if matches!(value, ScriptValue::Null) {
        return Ok(ScriptValue::Null);
    }
    match field_type {
        DerivedFieldType::Keyword | DerivedFieldType::Text | DerivedFieldType::Ip => match value {
            ScriptValue::String(s) => Ok(ScriptValue::String(s)),
            ScriptValue::Int(i) => Ok(ScriptValue::String(i.to_string())),
            ScriptValue::Float(f) => Ok(ScriptValue::String(f.to_string())),
            ScriptValue::Bool(b) => Ok(ScriptValue::String(b.to_string())),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "derived field of type [{}] cannot accept emitted value {other:?}",
                    field_type.as_str()
                ),
            }),
        },
        DerivedFieldType::Long | DerivedFieldType::Date => match value {
            ScriptValue::Int(i) => Ok(ScriptValue::Int(i)),
            ScriptValue::Float(f) if f.is_finite() => Ok(ScriptValue::Int(f as i64)),
            ScriptValue::String(s) => s.trim().parse::<i64>().map(ScriptValue::Int).map_err(|_| {
                QuorixError::IllegalArgument {
                    reason: format!(
                        "derived field of type [{}] cannot parse [{s}] as long",
                        field_type.as_str()
                    ),
                }
            }),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "derived field of type [{}] cannot accept emitted value {other:?}",
                    field_type.as_str()
                ),
            }),
        },
        DerivedFieldType::Double | DerivedFieldType::Float => match value {
            ScriptValue::Float(f) if f.is_finite() => Ok(ScriptValue::Float(f)),
            ScriptValue::Int(i) => Ok(ScriptValue::Float(i as f64)),
            ScriptValue::String(s) => s
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(ScriptValue::Float)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("derived field of type [double] cannot parse [{s}] as double"),
                }),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "derived field of type [double] cannot accept emitted value {other:?}"
                ),
            }),
        },
        DerivedFieldType::Boolean => match value {
            ScriptValue::Bool(b) => Ok(ScriptValue::Bool(b)),
            ScriptValue::String(s) => match s.trim() {
                "true" => Ok(ScriptValue::Bool(true)),
                "false" => Ok(ScriptValue::Bool(false)),
                _ => Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "derived field of type [boolean] cannot parse [{s}] as boolean"
                    ),
                }),
            },
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "derived field of type [boolean] cannot accept emitted value {other:?}"
                ),
            }),
        },
        DerivedFieldType::GeoPoint | DerivedFieldType::Object => Ok(value),
    }
}

/// Checks whether a query targets the given derived field name, returning the query node if so.
#[must_use]
pub fn query_target_field(query: &Query) -> Option<&str> {
    match query {
        Query::Term(q) => Some(q.field.as_str()),
        Query::Terms(q) => Some(q.field.as_str()),
        Query::Range(q) => Some(q.field.as_str()),
        Query::Prefix(q) => Some(q.field.as_str()),
        Query::Exists(q) => Some(q.field.as_str()),
        Query::Match(q) => Some(q.field.as_str()),
        _ => None,
    }
}

/// Returns a rewritten `Query` that replaces the target field name with `prefilter_field` for
/// cheap Phase-1 candidate pruning via the inverted index / BKD tree.
///
/// For `match`, `term`, `terms`, `prefix`, and `range` queries targeting a derived field that has
/// `prefilter_field` configured, this returns `Some(prefilter_query)`. For `exists` queries, it
/// checks existence of `prefilter_field`.
#[must_use]
pub fn build_prefilter_query(query: &Query, prefilter_field: &str) -> Option<Query> {
    match query {
        Query::Term(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Term(cloned))
        }
        Query::Terms(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Terms(cloned))
        }
        Query::Range(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Range(cloned))
        }
        Query::Prefix(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Prefix(cloned))
        }
        Query::Exists(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Exists(cloned))
        }
        Query::Match(q) => {
            let mut cloned = q.clone();
            cloned.field = prefilter_field.to_owned();
            Some(Query::Match(cloned))
        }
        _ => None,
    }
}

/// Evaluates a leaf query (`term`, `terms`, `range`, `prefix`, `exists`, `match`) against the
/// emitted [`ScriptValue`]s of a derived field (Phase 2 verification).
#[must_use]
pub fn emitted_values_match_query(emitted: &[ScriptValue], query: &Query) -> bool {
    match query {
        Query::Exists(_) => emitted.iter().any(|v| !matches!(v, ScriptValue::Null)),
        Query::Term(q) => emitted.iter().any(|v| value_matches_term(v, &q.value)),
        Query::Terms(q) => emitted
            .iter()
            .any(|v| q.values.iter().any(|tv| value_matches_term(v, tv))),
        Query::Prefix(q) => emitted.iter().any(|v| match v {
            ScriptValue::String(s) => s.starts_with(q.value.as_str()),
            _ => false,
        }),
        Query::Match(q) => {
            let needle = q.query.to_lowercase();
            emitted.iter().any(|v| match v {
                ScriptValue::String(s) => s.to_lowercase().contains(&needle),
                ScriptValue::Int(i) => i.to_string() == q.query,
                ScriptValue::Float(f) => f.to_string() == q.query,
                ScriptValue::Bool(b) => b.to_string() == q.query,
                _ => false,
            })
        }
        Query::Range(q) => emitted
            .iter()
            .any(|v| value_satisfies_lower(v, &q.lower) && value_satisfies_upper(v, &q.upper)),
        _ => false,
    }
}

fn value_matches_term(val: &ScriptValue, term: &TermValue) -> bool {
    match (val, term) {
        (ScriptValue::String(s), TermValue::String(t)) => s == t,
        (ScriptValue::Int(i), TermValue::Int(t)) => *i == *t,
        (ScriptValue::Int(i), TermValue::Uint(t)) => i64::try_from(*t).is_ok_and(|u| *i == u),
        (ScriptValue::Int(i), TermValue::Float(t)) => (*i as f64 - *t).abs() < f64::EPSILON,
        (ScriptValue::Float(f), TermValue::Float(t)) => (*f - *t).abs() < f64::EPSILON,
        (ScriptValue::Float(f), TermValue::Int(t)) => (*f - *t as f64).abs() < f64::EPSILON,
        (ScriptValue::Float(f), TermValue::Uint(t)) => (*f - *t as f64).abs() < f64::EPSILON,
        (ScriptValue::Bool(b), TermValue::Bool(t)) => *b == *t,
        _ => false,
    }
}

fn value_satisfies_lower(val: &ScriptValue, bound: &RangeBound) -> bool {
    match bound {
        RangeBound::Unbounded => true,
        RangeBound::Included(rv) => matches!(
            compare_value_range(val, rv),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        ),
        RangeBound::Excluded(rv) => {
            matches!(
                compare_value_range(val, rv),
                Some(std::cmp::Ordering::Greater)
            )
        }
    }
}

fn value_satisfies_upper(val: &ScriptValue, bound: &RangeBound) -> bool {
    match bound {
        RangeBound::Unbounded => true,
        RangeBound::Included(rv) => matches!(
            compare_value_range(val, rv),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ),
        RangeBound::Excluded(rv) => {
            matches!(compare_value_range(val, rv), Some(std::cmp::Ordering::Less))
        }
    }
}

fn compare_value_range(val: &ScriptValue, bound: &RangeValue) -> Option<std::cmp::Ordering> {
    match (val, bound) {
        (ScriptValue::Int(a), RangeValue::Int(b) | RangeValue::DateMillis(b)) => Some(a.cmp(b)),
        (ScriptValue::Int(a), RangeValue::Uint(b)) => (*a as i128).partial_cmp(&i128::from(*b)),
        (ScriptValue::Int(a), RangeValue::Float(b)) => (*a as f64).partial_cmp(b),
        (ScriptValue::Float(a), RangeValue::Float(b)) => a.partial_cmp(b),
        (ScriptValue::Float(a), RangeValue::Int(b) | RangeValue::DateMillis(b)) => {
            a.partial_cmp(&(*b as f64))
        }
        (ScriptValue::Float(a), RangeValue::Uint(b)) => a.partial_cmp(&(*b as f64)),
        (ScriptValue::String(a), RangeValue::Keyword(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

/// Converts a [`ScriptValue`] into an optional sort key (`f64` for numeric/boolean, `String` for
/// keyword/text/ip).
#[must_use]
pub fn emitted_value_to_sort_f64(emitted: &[ScriptValue]) -> Option<f64> {
    emitted.iter().find_map(|v| match v {
        ScriptValue::Int(i) => Some(*i as f64),
        ScriptValue::Float(f) => Some(*f),
        ScriptValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    })
}

/// Returns the first string-compatible sort key from emitted values.
#[must_use]
pub fn emitted_value_to_sort_string(emitted: &[ScriptValue]) -> Option<String> {
    emitted.iter().find_map(ScriptValue::to_sort_string)
}
