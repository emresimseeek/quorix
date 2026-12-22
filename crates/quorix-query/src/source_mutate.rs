//! Mutable `ctx._source` and `ctx.op` (`index` | `noop` | `delete`) execution engine for
//! `_update`, `_update_by_query`, `_reindex`, and ingest pipeline `script` processors.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};
use quorix_painless::{
    CompiledBytecode, DefValue, SCRIPT_ARENA_MAX_CHUNKS, ScriptArena, ScriptContext, Tier0Inputs,
    Tier0Vm, ValueTag, compile_tier0,
};

use crate::script_exec::{ScriptParam, ScriptSpec};
use crate::source_hydrate::{hydrate_json_bytes_unrestricted, write_def_value_json};

/// Resulting document operation extracted from `ctx.op` after running an Update/Ingest script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CtxOp {
    /// Persist the (possibly mutated) document (`ctx.op = "index"` or omitted).
    #[default]
    Index,
    /// Skip WAL write and version bump (`ctx.op = "noop"`).
    Noop,
    /// Tombstone/delete the document (`ctx.op = "delete"`).
    Delete,
}

impl CtxOp {
    /// Parses a `ctx.op` string value matching OpenSearch 3.10.1 semantics.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw {
            "index" | "create" => Ok(Self::Index),
            "noop" | "none" => Ok(Self::Noop),
            "delete" => Ok(Self::Delete),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unknown ctx.op [{other}]; expected one of [index, create, noop, delete]"
                ),
            }),
        }
    }
}

/// Per-document input supplied to [`CompiledSourceMutator::apply`].
#[derive(Debug, Clone, Copy)]
pub struct SourceMutationInput<'a> {
    /// Raw JSON bytes of the document's `_source`.
    pub source_json: &'a [u8],
    /// Document `_id`.
    pub id: &'a str,
    /// Document `_index`.
    pub index: &'a str,
    /// Current wall-clock timestamp in epoch milliseconds exposed via `ctx.now`.
    pub now_millis: i64,
}

/// Outcome of executing an Update or Ingest Painless script against a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMutationOutcome {
    /// Action requested by `ctx.op`.
    pub op: CtxOp,
    /// `true` when `op == CtxOp::Index` and `ctx._source` differed from the input snapshot.
    pub mutated: bool,
    /// Re-serialized JSON bytes when `mutated == true`; `None` when unchanged, `noop`, or `delete`.
    pub updated_source: Option<Vec<u8>>,
}

/// Reusable Painless `Update` / `Ingest` script runner backed by `Tier0Vm` and a per-document
/// [`ScriptArena`].
pub struct CompiledSourceMutator {
    context: ScriptContext,
    params: BTreeMap<String, ScriptParam>,
    bytecode: CompiledBytecode,
    vm: Tier0Vm,
    arena: ScriptArena,
}

impl std::fmt::Debug for CompiledSourceMutator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledSourceMutator")
            .field("context", &self.context)
            .field("params_len", &self.params.len())
            .finish()
    }
}

impl CompiledSourceMutator {
    /// Compiles `spec` for [`ScriptContext::Update`].
    pub fn compile_update(spec: &ScriptSpec) -> QuorixResult<Self> {
        Self::compile(spec, ScriptContext::Update)
    }

    /// Compiles `spec` for [`ScriptContext::Ingest`].
    pub fn compile_ingest(spec: &ScriptSpec) -> QuorixResult<Self> {
        Self::compile(spec, ScriptContext::Ingest)
    }

    /// Compiles `spec` for `context` (`Update` or `Ingest`).
    pub fn compile(spec: &ScriptSpec, context: ScriptContext) -> QuorixResult<Self> {
        spec.validate()?;
        let bytecode = compile_tier0(spec.source.as_str(), context).map_err(|err| {
            QuorixError::IllegalArgument {
                reason: format!("painless compile error: {err}"),
            }
        })?;
        let arena = ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).map_err(map_script_err)?;
        Ok(Self {
            context,
            params: spec.params.clone(),
            bytecode,
            vm: Tier0Vm::new(),
            arena,
        })
    }

    /// Executes the script against `input`, detecting whether `ctx._source` was mutated and
    /// re-serializing back to JSON **only** when mutated and `ctx.op == "index"`.
    pub fn apply(
        &mut self,
        input: &SourceMutationInput<'_>,
    ) -> QuorixResult<SourceMutationOutcome> {
        self.arena.reset();

        // Hydrate params map.
        let params_dv = self.arena.alloc_map().map_err(map_script_err)?;
        let params_handle = params_dv
            .as_chunk_ref()
            .ok_or_else(|| QuorixError::Internal {
                reason: "allocated params map missing chunk handle".to_owned(),
                caused_by: None,
            })?;
        for (k, v) in &self.params {
            let key_dv = self.arena.alloc_str(k).map_err(map_script_err)?;
            let val_dv = v.to_def_value(&mut self.arena)?;
            self.arena
                .map_insert(params_handle, key_dv, val_dv)
                .map_err(map_script_err)?;
        }

        // Hydrate mutable ctx map.
        let ctx_dv = self.arena.alloc_map().map_err(map_script_err)?;
        let ctx_handle = ctx_dv.as_chunk_ref().ok_or_else(|| QuorixError::Internal {
            reason: "allocated ctx map missing chunk handle".to_owned(),
            caused_by: None,
        })?;

        let source_dv = hydrate_json_bytes_unrestricted(input.source_json, &mut self.arena)?;
        // Snapshot the canonical pre-execution representation so we only detect real mutations
        // (ignoring insignificant JSON whitespace or key order differences).
        let mut before_json = Vec::with_capacity(input.source_json.len());
        write_def_value_json(source_dv, &self.arena, &mut before_json);

        let k_source = self.arena.alloc_str("_source").map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_source, source_dv)
            .map_err(map_script_err)?;

        let k_id = self.arena.alloc_str("_id").map_err(map_script_err)?;
        let v_id = self.arena.alloc_str(input.id).map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_id, v_id)
            .map_err(map_script_err)?;

        let k_index = self.arena.alloc_str("_index").map_err(map_script_err)?;
        let v_index = self.arena.alloc_str(input.index).map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_index, v_index)
            .map_err(map_script_err)?;

        let k_op = self.arena.alloc_str("op").map_err(map_script_err)?;
        let v_op = self.arena.alloc_str("index").map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_op, v_op)
            .map_err(map_script_err)?;

        let k_now = self.arena.alloc_str("now").map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_now, DefValue::from_i64(input.now_millis))
            .map_err(map_script_err)?;

        let inputs = Tier0Inputs::new().with_params(params_dv).with_ctx(ctx_dv);
        self.vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(map_script_err)?;

        // Read ctx.op.
        let op = match self.arena.map_get(ctx_handle, &k_op) {
            Some(dv) if dv.tag() == ValueTag::Str => {
                let s = dv
                    .as_chunk_ref()
                    .and_then(|h| self.arena.get_str(h))
                    .unwrap_or("index");
                CtxOp::parse(s)?
            }
            Some(dv) if dv.is_null() => CtxOp::Index,
            None => CtxOp::Index,
            Some(other) => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("ctx.op must be a string, got tag {:?}", other.tag()),
                });
            }
        };

        match op {
            CtxOp::Noop => Ok(SourceMutationOutcome {
                op: CtxOp::Noop,
                mutated: false,
                updated_source: None,
            }),
            CtxOp::Delete => Ok(SourceMutationOutcome {
                op: CtxOp::Delete,
                mutated: false,
                updated_source: None,
            }),
            CtxOp::Index => {
                let after_dv = self
                    .arena
                    .map_get(ctx_handle, &k_source)
                    .unwrap_or_else(DefValue::null);
                let mut after_json = Vec::with_capacity(before_json.len() + 32);
                write_def_value_json(after_dv, &self.arena, &mut after_json);
                if after_json == before_json {
                    Ok(SourceMutationOutcome {
                        op: CtxOp::Index,
                        mutated: false,
                        updated_source: None,
                    })
                } else {
                    Ok(SourceMutationOutcome {
                        op: CtxOp::Index,
                        mutated: true,
                        updated_source: Some(after_json),
                    })
                }
            }
        }
    }
}

fn map_script_err(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("painless runtime error: {err}"),
    }
}
