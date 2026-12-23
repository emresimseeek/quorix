//! Runner of the `script` request processor of search pipelines: `ctx._source` holds the scalar
//! fields of the search source and `ctx.request_context` the state that response processors read.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{CausedBy, QuorixError, QuorixResult};
use quorix_painless::{
    CompiledBytecode, SCRIPT_ARENA_MAX_CHUNKS, ScriptArena, ScriptContext, ScriptError,
    Tier0Inputs, Tier0Vm, compile_tier0, script_failure,
};

use crate::script_exec::{ScriptSpec, ScriptValue};

/// Compiled pipeline script.
pub struct CompiledRequestScript {
    bytecode: CompiledBytecode,
    vm: Tier0Vm,
    arena: ScriptArena,
    spec: ScriptSpec,
}

impl std::fmt::Debug for CompiledRequestScript {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledRequestScript")
            .field("source", &self.spec.source)
            .finish()
    }
}

/// Fields of `ctx` after the script ran.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestScriptState {
    /// `ctx._source`.
    pub source: BTreeMap<String, ScriptValue>,
    /// `ctx.request_context`.
    pub request_context: BTreeMap<String, ScriptValue>,
}

impl CompiledRequestScript {
    /// Compiles `spec`; a script without statements is a compile error as in OpenSearch.
    pub fn compile(spec: &ScriptSpec) -> QuorixResult<Self> {
        if spec.source.trim().is_empty() {
            return Err(script_failure(
                "compile error",
                &spec.source,
                &spec.lang,
                Some(0),
                Some(CausedBy::new(
                    "illegal_argument_exception",
                    "invalid function definition: found no statements for function [execute] \
                     with [1] parameters",
                )),
            ));
        }
        spec.validate()?;
        let bytecode = compile_tier0(&spec.source, ScriptContext::Update)
            .map_err(|err| err.to_script_failure(&spec.source, &spec.lang))?;
        let arena = ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).map_err(map_err)?;
        Ok(Self {
            bytecode,
            vm: Tier0Vm::new(),
            arena,
            spec: spec.clone(),
        })
    }

    /// Runs the script over `state` and returns the changed state.
    pub fn apply(&mut self, state: &RequestScriptState) -> QuorixResult<RequestScriptState> {
        self.arena.reset();
        let params = ScriptValue::Object(
            self.spec
                .params
                .iter()
                .map(|(k, v)| (k.clone(), param_value(v)))
                .collect(),
        )
        .to_def_value(&mut self.arena)?;
        let ctx = ScriptValue::Object(BTreeMap::from([
            (
                "_source".to_owned(),
                ScriptValue::Object(state.source.clone()),
            ),
            (
                "request_context".to_owned(),
                ScriptValue::Object(state.request_context.clone()),
            ),
        ]))
        .to_def_value(&mut self.arena)?;
        let inputs = Tier0Inputs::new().with_params(params).with_ctx(ctx);
        self.vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(|err| self.runtime_failure(&err))?;
        crate::script_exec::ensure_walkable(ctx, &self.arena)?;
        let ScriptValue::Object(mut fields) = ScriptValue::from_def_value(ctx, &self.arena) else {
            return Err(QuorixError::IllegalArgument {
                reason: "ctx must stay a map".to_owned(),
            });
        };
        let mut take = |name: &str| match fields.remove(name) {
            Some(ScriptValue::Object(map)) => map,
            _ => BTreeMap::new(),
        };
        Ok(RequestScriptState {
            source: take("_source"),
            request_context: take("request_context"),
        })
    }

    fn runtime_failure(&self, err: &ScriptError) -> QuorixError {
        let (kind, reason) = err.java_cause();
        script_failure(
            "runtime error",
            &self.spec.source,
            &self.spec.lang,
            None,
            Some(CausedBy::new(kind, reason)),
        )
    }
}

fn param_value(param: &crate::script_exec::ScriptParam) -> ScriptValue {
    use crate::script_exec::ScriptParam as P;
    match param {
        P::Null => ScriptValue::Null,
        P::Bool(b) => ScriptValue::Bool(*b),
        P::Int(i) => ScriptValue::Int(*i),
        P::Float(f) => ScriptValue::Float(*f),
        P::String(s) => ScriptValue::String(s.clone()),
        P::FloatArray(v) => ScriptValue::Array(
            v.iter()
                .map(|f| ScriptValue::Float(f64::from(*f)))
                .collect(),
        ),
        P::Array(v) => ScriptValue::Array(v.iter().map(param_value).collect()),
        P::Object(m) => {
            ScriptValue::Object(m.iter().map(|(k, v)| (k.clone(), param_value(v))).collect())
        }
    }
}

fn map_err(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("painless runtime error: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(source: &str, state: &RequestScriptState) -> QuorixResult<RequestScriptState> {
        CompiledRequestScript::compile(&ScriptSpec::painless(source))?.apply(state)
    }

    #[test]
    fn script_changes_source_and_request_context() {
        let state = RequestScriptState {
            source: BTreeMap::from([("size".to_owned(), ScriptValue::Int(3))]),
            request_context: BTreeMap::new(),
        };
        let out = run(
            "ctx._source.size += 10; ctx.request_context['foo.original_size'] = 2",
            &state,
        )
        .expect("script runs");
        assert_eq!(out.source["size"], ScriptValue::Int(13));
        assert_eq!(
            out.request_context["foo.original_size"],
            ScriptValue::Int(2)
        );
    }

    #[test]
    fn empty_script_is_a_compile_error() {
        let err = CompiledRequestScript::compile(&ScriptSpec::painless("")).expect_err("empty");
        assert!(matches!(err, QuorixError::Script(_)));
    }
}
