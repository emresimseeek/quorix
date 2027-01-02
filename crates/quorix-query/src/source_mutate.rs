//! Mutable `ctx._source` and `ctx.op` (`index` | `noop` | `delete`) execution engine for
//! `_update`, `_update_by_query`, `_reindex`, and ingest pipeline `script` processors.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_painless::{
    CompiledBytecode, DefValue, SCRIPT_ARENA_MAX_CHUNKS, ScriptArena, ScriptContext, Tier0Inputs,
    Tier0Vm, ValueTag, compile_tier0,
};

use crate::script_exec::{ScriptParam, ScriptSpec, ensure_walkable};
use crate::source_hydrate::{hydrate_json_bytes_unrestricted, write_def_value_json};

/// Resulting document operation extracted from `ctx.op` after running an Update/Ingest script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CtxOp {
    /// Persist the (possibly mutated) document (`ctx.op = "index"` or omitted).
    #[default]
    Index,
    /// Create the document only if it does not already exist (`ctx.op = "create"`).
    /// On an existing document in `_update`, OpenSearch 3.10.1 treats this as a `noop`.
    Create,
    /// Skip WAL write and version bump (`ctx.op = "noop"`).
    Noop,
    /// Tombstone/delete the document (`ctx.op = "delete"`).
    Delete,
}

impl CtxOp {
    /// Parses a `ctx.op` string value matching OpenSearch 3.10.1 semantics.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw {
            "index" => Ok(Self::Index),
            "create" => Ok(Self::Create),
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
    source: String,
    lang: String,
    cancel: Option<CancellationToken>,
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
        let bytecode = compile_tier0(spec.source.as_str(), context)
            .map_err(|err| err.to_script_failure(&spec.source, &spec.lang))?;
        let arena = ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).map_err(map_script_err)?;
        Ok(Self {
            context,
            params: spec.params.clone(),
            bytecode,
            vm: Tier0Vm::new(),
            arena,
            source: spec.source.clone(),
            lang: spec.lang.clone(),
            cancel: None,
        })
    }

    /// Binds a cooperative cancellation token checked at script entry and every 4,096 loop
    /// iterations.
    pub fn set_cancel(&mut self, cancel: Option<&CancellationToken>) {
        self.cancel = cancel.cloned();
    }

    /// Executes the script against `input`, detecting whether `ctx._source` was mutated and
    /// re-serializing back to JSON **only** when mutated and `ctx.op == "index"`.
    pub fn apply(
        &mut self,
        input: &SourceMutationInput<'_>,
    ) -> QuorixResult<SourceMutationOutcome> {
        self.apply_with_op(input, "index")
    }

    /// Executes the script against `input` with an explicit initial `ctx.op` (e.g. `"create"`
    /// for `scripted_upsert` creating a missing document).
    pub fn apply_with_op(
        &mut self,
        input: &SourceMutationInput<'_>,
        initial_op: &str,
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
        let v_op = self.arena.alloc_str(initial_op).map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_op, v_op)
            .map_err(map_script_err)?;

        let k_now = self.arena.alloc_str("now").map_err(map_script_err)?;
        self.arena
            .map_insert(ctx_handle, k_now, DefValue::from_i64(input.now_millis))
            .map_err(map_script_err)?;

        let k_underscore_now = self.arena.alloc_str("_now").map_err(map_script_err)?;
        self.arena
            .map_insert(
                ctx_handle,
                k_underscore_now,
                DefValue::from_i64(input.now_millis),
            )
            .map_err(map_script_err)?;

        let inputs = inputs_with_cancel(self.cancel.as_ref(), params_dv, ctx_dv);
        self.vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                failed_to_execute(crate::script_exec::runtime_failure(
                    &err,
                    &self.source,
                    &self.lang,
                    self.arena.error_offset(),
                ))
            })?;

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
            op @ (CtxOp::Index | CtxOp::Create) => {
                let after_dv = self
                    .arena
                    .map_get(ctx_handle, &k_source)
                    .unwrap_or_else(DefValue::null);
                ensure_walkable(after_dv, &self.arena)?;
                let mut after_json = Vec::with_capacity(before_json.len() + 32);
                write_def_value_json(after_dv, &self.arena, &mut after_json);
                if after_json == before_json {
                    Ok(SourceMutationOutcome {
                        op,
                        mutated: false,
                        updated_source: None,
                    })
                } else {
                    Ok(SourceMutationOutcome {
                        op,
                        mutated: true,
                        updated_source: Some(after_json),
                    })
                }
            }
        }
    }
}

/// Document as a `_reindex` / `_update_by_query` script sees it through `ctx`.
#[derive(Debug, Clone, Copy)]
pub struct ByQueryDoc<'a> {
    /// `ctx._index`.
    pub index: &'a str,
    /// `ctx._id`.
    pub id: &'a str,
    /// `ctx._version` (`-1` when the version was not fetched).
    pub version: i64,
    /// `ctx._routing`.
    pub routing: Option<&'a str>,
    /// Raw JSON `ctx._source`.
    pub source_json: &'a [u8],
}

/// Result of a by-query script. Metadata fields are `Some` only when the script changed them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByQueryMutation {
    /// Operation requested through `ctx.op`.
    pub op: CtxOp,
    /// `ctx._source` after the script.
    pub source: Vec<u8>,
    /// New `ctx._index`.
    pub index: Option<String>,
    /// New `ctx._id` (`Some(None)` when set to `null`).
    pub id: Option<Option<String>>,
    /// New `ctx._version` (`Some(None)` when set to `null`).
    pub version: Option<Option<i64>>,
    /// New `ctx._routing` (`Some(None)` when set to `null`).
    pub routing: Option<Option<String>>,
}

impl CompiledSourceMutator {
    /// Runs the script like OpenSearch does for `_reindex` and `_update_by_query`: `ctx` holds
    /// `_index`, `_id`, `_version`, `_routing`, `_source` and `op` and nothing else.
    pub fn apply_by_query(&mut self, doc: &ByQueryDoc<'_>) -> QuorixResult<ByQueryMutation> {
        self.arena.reset();
        let params_dv = self.arena.alloc_map().map_err(map_script_err)?;
        let params_handle = params_dv
            .as_chunk_ref()
            .ok_or_else(|| internal("allocated params map missing chunk handle"))?;
        for (k, v) in &self.params {
            let key_dv = self.arena.alloc_str(k).map_err(map_script_err)?;
            let val_dv = v.to_def_value(&mut self.arena)?;
            self.arena
                .map_insert(params_handle, key_dv, val_dv)
                .map_err(map_script_err)?;
        }
        let ctx_dv = self.arena.alloc_map().map_err(map_script_err)?;
        let ctx = ctx_dv
            .as_chunk_ref()
            .ok_or_else(|| internal("allocated ctx map missing chunk handle"))?;
        let source_dv = hydrate_json_bytes_unrestricted(doc.source_json, &mut self.arena)?;
        let k_source = self.arena.alloc_str("_source").map_err(map_script_err)?;
        let k_index = self.arena.alloc_str("_index").map_err(map_script_err)?;
        let k_id = self.arena.alloc_str("_id").map_err(map_script_err)?;
        let k_version = self.arena.alloc_str("_version").map_err(map_script_err)?;
        let k_routing = self.arena.alloc_str("_routing").map_err(map_script_err)?;
        let k_op = self.arena.alloc_str("op").map_err(map_script_err)?;
        let index_dv = self.arena.alloc_str(doc.index).map_err(map_script_err)?;
        let id_dv = self.arena.alloc_str(doc.id).map_err(map_script_err)?;
        let routing_dv = match doc.routing {
            Some(routing) => self.arena.alloc_str(routing).map_err(map_script_err)?,
            None => DefValue::null(),
        };
        let op_dv = self.arena.alloc_str("index").map_err(map_script_err)?;
        for (key, value) in [
            (k_source, source_dv),
            (k_index, index_dv),
            (k_id, id_dv),
            (k_version, DefValue::from_i64(doc.version)),
            (k_routing, routing_dv),
            (k_op, op_dv),
        ] {
            self.arena
                .map_insert(ctx, key, value)
                .map_err(map_script_err)?;
        }
        let inputs = inputs_with_cancel(self.cancel.as_ref(), params_dv, ctx_dv);
        self.vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                crate::script_exec::runtime_failure(
                    &err,
                    &self.source,
                    &self.lang,
                    self.arena.error_offset(),
                )
            })?;

        let op_entry = self.arena.map_get(ctx, &k_op);
        let op = match op_entry {
            Some(dv) if dv.tag() == ValueTag::Str => {
                let raw = dv
                    .as_chunk_ref()
                    .and_then(|h| self.arena.get_str(h))
                    .unwrap_or_default();
                if raw == "index" || raw.eq_ignore_ascii_case("index") {
                    CtxOp::Index
                } else if raw == "noop" || raw.eq_ignore_ascii_case("noop") {
                    CtxOp::Noop
                } else if raw == "delete" || raw.eq_ignore_ascii_case("delete") {
                    CtxOp::Delete
                } else {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Operation type [{}] not allowed, only [noop, index, delete] are allowed",
                            raw.to_lowercase()
                        ),
                    });
                }
            }
            _ => {
                return Err(QuorixError::IllegalArgument {
                    reason: "Script cleared operation type".to_owned(),
                });
            }
        };

        let source_entry = self.arena.map_get(ctx, &k_source);
        let after = source_entry.unwrap_or_else(DefValue::null);
        ensure_walkable(after, &self.arena)?;
        let mut source = Vec::with_capacity(doc.source_json.len() + 32);
        write_def_value_json(after, &self.arena, &mut source);

        let index_entry = self.arena.map_get(ctx, &k_index);
        let id_entry = self.arena.map_get(ctx, &k_id);
        let routing_entry = self.arena.map_get(ctx, &k_routing);
        let version_entry = self.arena.map_get(ctx, &k_version);

        let new_index = self.ctx_string_if_changed(index_entry, Some(doc.index))?;
        let new_id = self.ctx_string_if_changed(id_entry, Some(doc.id))?;
        let new_routing = self.ctx_string_if_changed(routing_entry, doc.routing)?;
        let new_version = match version_entry {
            None => None,
            Some(dv) if dv.is_null() => None,
            Some(dv) => Some(match (dv.as_i64(), dv.as_i32(), dv.as_f64()) {
                (Some(v), _, _) => v,
                (_, Some(v), _) => i64::from(v),
                (_, _, Some(v)) if v.fract() == 0.0 && v.abs() < 9.0e15 => v as i64,
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "_version may only be set to an int or a long".to_owned(),
                    });
                }
            }),
        };
        if op == CtxOp::Index {
            let all_six_present = source_entry.is_some()
                && index_entry.is_some()
                && id_entry.is_some()
                && version_entry.is_some()
                && routing_entry.is_some()
                && op_entry.is_some();
            if !(all_six_present && self.arena.map_len(ctx) == Some(6)) {
                let known = [k_source, k_index, k_id, k_version, k_routing, k_op];
                let mut extra = Vec::new();
                for (key, _) in self.arena.map_entries(ctx).unwrap_or_default() {
                    if !known.iter().any(|k| k.structural_eq(&key, &self.arena))
                        && let Some(name) = key.as_chunk_ref().and_then(|h| self.arena.get_str(h))
                    {
                        extra.push(name.to_owned());
                    }
                }
                if !extra.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Invalid fields added to context [{}]", extra.join(",")),
                    });
                }
            }
        }
        Ok(ByQueryMutation {
            op,
            source,
            index: new_index.flatten(),
            id: new_id,
            version: match new_version {
                Some(v) if v == doc.version => None,
                other => Some(other),
            },
            routing: new_routing,
        })
    }

    /// Returns `Ok(None)` when `entry` equals `expected` without allocating a `String`, or
    /// `Ok(Some(new_value))` when the script changed or cleared the field.
    fn ctx_string_if_changed(
        &self,
        entry: Option<DefValue>,
        expected: Option<&str>,
    ) -> QuorixResult<Option<Option<String>>> {
        match entry {
            None => Ok(expected.is_some().then_some(None)),
            Some(dv) if dv.is_null() => Ok(expected.is_some().then_some(None)),
            Some(dv) => match dv.tag() {
                ValueTag::Str => {
                    let s = dv.as_chunk_ref().and_then(|h| self.arena.get_str(h));
                    if s == expected {
                        Ok(None)
                    } else {
                        Ok(Some(s.map(str::to_owned)))
                    }
                }
                _ => {
                    ensure_walkable(dv, &self.arena)?;
                    let mut out = Vec::new();
                    write_def_value_json(dv, &self.arena, &mut out);
                    let owned = String::from_utf8_lossy(&out).into_owned();
                    if expected == Some(owned.as_str()) {
                        Ok(None)
                    } else {
                        Ok(Some(Some(owned)))
                    }
                }
            },
        }
    }
}

fn internal(reason: &str) -> QuorixError {
    QuorixError::Internal {
        reason: reason.to_owned(),
        caused_by: None,
    }
}

fn map_script_err(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("painless runtime error: {err}"),
    }
}

/// Document as an ingest `script` processor sees it: `ctx` is the source map itself with the
/// metadata fields next to the source fields.
#[derive(Debug, Clone, Copy)]
pub struct IngestScriptDoc<'a> {
    /// Raw JSON object of the document source.
    pub source_json: &'a [u8],
    /// `ctx._index`.
    pub index: &'a str,
    /// `ctx._id`.
    pub id: Option<&'a str>,
    /// `ctx._routing`.
    pub routing: Option<&'a str>,
    /// `ctx._version`.
    pub version: Option<i64>,
    /// `ctx._version_type`.
    pub version_type: Option<&'a str>,
    /// Raw JSON object of `ctx._ingest`.
    pub ingest_json: &'a [u8],
}

/// Document after an ingest script ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestScriptResult {
    /// JSON object of the source fields.
    pub source: Vec<u8>,
    /// `ctx._index`.
    pub index: Option<String>,
    /// `ctx._id`.
    pub id: Option<String>,
    /// `ctx._routing`.
    pub routing: Option<String>,
    /// `ctx._version`.
    pub version: Option<i64>,
    /// `ctx._version_type`.
    pub version_type: Option<String>,
}

const INGEST_META_KEYS: [&str; 6] = [
    "_index",
    "_id",
    "_routing",
    "_version",
    "_version_type",
    "_ingest",
];

impl CompiledSourceMutator {
    /// Runs the script with the source fields directly on `ctx`; `ctx._source` is the same map.
    fn prepare_ingest_ctx(
        &mut self,
        doc: &IngestScriptDoc<'_>,
    ) -> QuorixResult<(
        DefValue,
        DefValue,
        quorix_painless::ChunkHandle,
        Vec<DefValue>,
        DefValue,
    )> {
        self.arena.reset();
        let params_dv = self.arena.alloc_map().map_err(map_script_err)?;
        let params_handle = params_dv
            .as_chunk_ref()
            .ok_or_else(|| internal("allocated params map missing chunk handle"))?;
        for (k, v) in &self.params {
            let key_dv = self.arena.alloc_str(k).map_err(map_script_err)?;
            let val_dv = v.to_def_value(&mut self.arena)?;
            self.arena
                .map_insert(params_handle, key_dv, val_dv)
                .map_err(map_script_err)?;
        }
        let ctx_dv = hydrate_json_bytes_unrestricted(doc.source_json, &mut self.arena)?;
        if ctx_dv.tag() != ValueTag::Map {
            return Err(internal("the ingest source is not an object"));
        }
        let ctx = ctx_dv
            .as_chunk_ref()
            .ok_or_else(|| internal("ctx map missing chunk handle"))?;
        let mut keys = Vec::with_capacity(INGEST_META_KEYS.len() + 1);
        for name in INGEST_META_KEYS {
            keys.push(self.arena.alloc_str(name).map_err(map_script_err)?);
        }
        let k_source = self.arena.alloc_str("_source").map_err(map_script_err)?;
        let text = |this: &mut Self, v: Option<&str>| -> QuorixResult<DefValue> {
            match v {
                Some(s) => this.arena.alloc_str(s).map_err(map_script_err),
                None => Ok(DefValue::null()),
            }
        };
        let values = [
            text(self, Some(doc.index))?,
            text(self, doc.id)?,
            text(self, doc.routing)?,
            doc.version.map_or_else(DefValue::null, DefValue::from_i64),
            text(self, doc.version_type)?,
            hydrate_json_bytes_unrestricted(doc.ingest_json, &mut self.arena)?,
        ];
        for (key, value) in keys.iter().zip(values) {
            self.arena
                .map_insert(ctx, *key, value)
                .map_err(map_script_err)?;
        }
        self.arena
            .map_insert(ctx, k_source, ctx_dv)
            .map_err(map_script_err)?;
        Ok((params_dv, ctx_dv, ctx, keys, k_source))
    }

    /// Evaluates an ingest `if` condition script, returning its boolean result.
    pub fn eval_ingest_condition(&mut self, doc: &IngestScriptDoc<'_>) -> QuorixResult<bool> {
        let (params_dv, ctx_dv, _, _, _) = self.prepare_ingest_ctx(doc)?;
        let inputs = inputs_with_cancel(self.cancel.as_ref(), params_dv, ctx_dv);
        let out = self
            .vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                crate::script_exec::runtime_failure(
                    &err,
                    &self.source,
                    &self.lang,
                    self.arena.error_offset(),
                )
            })?;
        Ok(match out.value.tag() {
            ValueTag::Bool => out.value.as_bool().unwrap_or(false),
            ValueTag::Null => false,
            _ => true,
        })
    }

    /// Runs a compiled ingest script against `doc` and returns the mutated source and metadata.
    pub fn apply_ingest(&mut self, doc: &IngestScriptDoc<'_>) -> QuorixResult<IngestScriptResult> {
        let (params_dv, ctx_dv, ctx, keys, k_source) = self.prepare_ingest_ctx(doc)?;
        let inputs = inputs_with_cancel(self.cancel.as_ref(), params_dv, ctx_dv);
        self.vm
            .execute(&self.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                crate::script_exec::runtime_failure(
                    &err,
                    &self.source,
                    &self.lang,
                    self.arena.error_offset(),
                )
            })?;
        self.arena.map_remove(ctx, &k_source);

        let mut out = Vec::with_capacity(INGEST_META_KEYS.len());
        for key in &keys {
            out.push(self.arena.map_remove(ctx, key));
        }
        let as_string = |dv: &Option<DefValue>, arena: &ScriptArena| -> Option<String> {
            let dv = dv.as_ref()?;
            if dv.tag() == ValueTag::Str {
                dv.as_chunk_ref()
                    .and_then(|h| arena.get_str(h))
                    .map(str::to_owned)
            } else {
                None
            }
        };
        let version = out[3].as_ref().and_then(|dv| match dv.tag() {
            ValueTag::I32 | ValueTag::I64 => dv.as_i64(),
            _ => None,
        });
        let result_meta = (
            as_string(&out[0], &self.arena),
            as_string(&out[1], &self.arena),
            as_string(&out[2], &self.arena),
            version,
            as_string(&out[4], &self.arena),
        );
        self.arena
            .check_walkable(ctx_dv)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: match err.to_string().as_str() {
                    m if m.starts_with("Iterable object is self-referencing itself") => {
                        format!("{m} (ingest script)")
                    }
                    m => m.to_owned(),
                },
            })?;
        let mut source = Vec::with_capacity(doc.source_json.len() + 32);
        write_def_value_json(ctx_dv, &self.arena, &mut source);
        Ok(IngestScriptResult {
            source,
            index: result_meta.0,
            id: result_meta.1,
            routing: result_meta.2,
            version: result_meta.3,
            version_type: result_meta.4,
        })
    }
}

/// Immutable compiled Painless bytecode for an ingest `script` processor or `if` condition.
///
/// Safe to share across threads behind an `Arc<OnceLock<...>>` inside a pipeline definition.
pub struct CompiledIngestScript {
    params: BTreeMap<String, ScriptParam>,
    bytecode: CompiledBytecode,
    source: String,
    lang: String,
}

impl std::fmt::Debug for CompiledIngestScript {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledIngestScript")
            .field("params_len", &self.params.len())
            .field("lang", &self.lang)
            .finish()
    }
}

impl CompiledIngestScript {
    /// Compiles `spec` for [`ScriptContext::Ingest`].
    pub fn compile(spec: &ScriptSpec) -> QuorixResult<Self> {
        spec.validate()?;
        let bytecode = compile_tier0(spec.source.as_str(), ScriptContext::Ingest)
            .map_err(|err| err.to_script_failure(&spec.source, &spec.lang))?;
        Ok(Self {
            params: spec.params.clone(),
            bytecode,
            source: spec.source.clone(),
            lang: spec.lang.clone(),
        })
    }
}

/// Direct in-memory document input for ingest scripts (avoids JSON serialization/parsing).
#[derive(Debug, Clone, Copy)]
pub struct IngestParamDoc<'a> {
    /// Document `_source` fields.
    pub source: &'a BTreeMap<String, ScriptParam>,
    /// `ctx._index`.
    pub index: &'a str,
    /// `ctx._id`.
    pub id: Option<&'a str>,
    /// `ctx._routing`.
    pub routing: Option<&'a str>,
    /// `ctx._version`.
    pub version: Option<i64>,
    /// `ctx._version_type`.
    pub version_type: Option<&'a str>,
    /// `ctx._ingest` metadata fields.
    pub ingest_meta: &'a BTreeMap<String, ScriptParam>,
}

/// Reusable Tier-0 VM and arena for executing [`CompiledIngestScript`]s across many documents.
pub struct IngestScriptRuntime {
    vm: Tier0Vm,
    arena: ScriptArena,
}

impl std::fmt::Debug for IngestScriptRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IngestScriptRuntime").finish()
    }
}

fn hydrate_param_map(
    arena: &mut ScriptArena,
    map: &BTreeMap<String, ScriptParam>,
) -> QuorixResult<(DefValue, quorix_painless::ChunkHandle)> {
    let m = arena.alloc_map().map_err(map_script_err)?;
    let handle = m
        .as_chunk_ref()
        .ok_or_else(|| internal("allocated script map missing chunk handle"))?;
    for (k, v) in map {
        let key_dv = arena.alloc_str(k).map_err(map_script_err)?;
        let val_dv = v.to_def_value(arena)?;
        arena
            .map_insert(handle, key_dv, val_dv)
            .map_err(map_script_err)?;
    }
    Ok((m, handle))
}

impl IngestScriptRuntime {
    /// Creates a new reusable runtime with a single Tier-0 VM and arena.
    pub fn new() -> QuorixResult<Self> {
        let arena = ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).map_err(map_script_err)?;
        Ok(Self {
            vm: Tier0Vm::new(),
            arena,
        })
    }

    fn prepare_param_ctx(
        &mut self,
        params: &BTreeMap<String, ScriptParam>,
        doc: &IngestParamDoc<'_>,
    ) -> QuorixResult<(
        DefValue,
        DefValue,
        quorix_painless::ChunkHandle,
        Vec<DefValue>,
        DefValue,
    )> {
        self.arena.reset();
        let (params_dv, _) = hydrate_param_map(&mut self.arena, params)?;
        let (ctx_dv, ctx) = hydrate_param_map(&mut self.arena, doc.source)?;
        let mut keys = Vec::with_capacity(INGEST_META_KEYS.len());
        for name in INGEST_META_KEYS {
            keys.push(self.arena.alloc_str(name).map_err(map_script_err)?);
        }
        let k_source = self.arena.alloc_str("_source").map_err(map_script_err)?;
        let text = |arena: &mut ScriptArena, v: Option<&str>| -> QuorixResult<DefValue> {
            match v {
                Some(s) => arena.alloc_str(s).map_err(map_script_err),
                None => Ok(DefValue::null()),
            }
        };
        let (ingest_dv, _) = hydrate_param_map(&mut self.arena, doc.ingest_meta)?;
        let values = [
            text(&mut self.arena, Some(doc.index))?,
            text(&mut self.arena, doc.id)?,
            text(&mut self.arena, doc.routing)?,
            doc.version.map_or_else(DefValue::null, DefValue::from_i64),
            text(&mut self.arena, doc.version_type)?,
            ingest_dv,
        ];
        for (key, value) in keys.iter().zip(values) {
            self.arena
                .map_insert(ctx, *key, value)
                .map_err(map_script_err)?;
        }
        self.arena
            .map_insert(ctx, k_source, ctx_dv)
            .map_err(map_script_err)?;
        Ok((params_dv, ctx_dv, ctx, keys, k_source))
    }

    /// Evaluates a compiled ingest `if` condition directly from in-memory maps.
    pub fn eval_condition_params(
        &mut self,
        script: &CompiledIngestScript,
        doc: &IngestParamDoc<'_>,
    ) -> QuorixResult<bool> {
        let (params_dv, ctx_dv, _, _, _) = self.prepare_param_ctx(&script.params, doc)?;
        let inputs = Tier0Inputs::new().with_params(params_dv).with_ctx(ctx_dv);
        let out = self
            .vm
            .execute(&script.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                crate::script_exec::runtime_failure(
                    &err,
                    &script.source,
                    &script.lang,
                    self.arena.error_offset(),
                )
            })?;
        Ok(match out.value.tag() {
            ValueTag::Bool => out.value.as_bool().unwrap_or(false),
            ValueTag::Null => false,
            _ => true,
        })
    }

    /// Runs a compiled ingest `script` processor directly from in-memory maps and returns the
    /// mutated source JSON and metadata.
    pub fn apply_script_params(
        &mut self,
        script: &CompiledIngestScript,
        doc: &IngestParamDoc<'_>,
    ) -> QuorixResult<IngestScriptResult> {
        let (params_dv, ctx_dv, ctx, keys, k_source) =
            self.prepare_param_ctx(&script.params, doc)?;
        let inputs = Tier0Inputs::new().with_params(params_dv).with_ctx(ctx_dv);
        self.vm
            .execute(&script.bytecode, &mut self.arena, &inputs)
            .map_err(|err| {
                crate::script_exec::runtime_failure(
                    &err,
                    &script.source,
                    &script.lang,
                    self.arena.error_offset(),
                )
            })?;
        self.arena.map_remove(ctx, &k_source);

        let mut out = Vec::with_capacity(INGEST_META_KEYS.len());
        for key in &keys {
            out.push(self.arena.map_remove(ctx, key));
        }
        let as_string = |dv: &Option<DefValue>, arena: &ScriptArena| -> Option<String> {
            let dv = dv.as_ref()?;
            if dv.tag() == ValueTag::Str {
                dv.as_chunk_ref()
                    .and_then(|h| arena.get_str(h))
                    .map(str::to_owned)
            } else {
                None
            }
        };
        let version = out[3].as_ref().and_then(|dv| match dv.tag() {
            ValueTag::I32 | ValueTag::I64 => dv.as_i64(),
            _ => None,
        });
        let result_meta = (
            as_string(&out[0], &self.arena),
            as_string(&out[1], &self.arena),
            as_string(&out[2], &self.arena),
            version,
            as_string(&out[4], &self.arena),
        );
        self.arena
            .check_walkable(ctx_dv)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: match err.to_string().as_str() {
                    m if m.starts_with("Iterable object is self-referencing itself") => {
                        format!("{m} (ingest script)")
                    }
                    m => m.to_owned(),
                },
            })?;
        let mut source = Vec::with_capacity(128);
        write_def_value_json(ctx_dv, &self.arena, &mut source);
        Ok(IngestScriptResult {
            source,
            index: result_meta.0,
            id: result_meta.1,
            routing: result_meta.2,
            version: result_meta.3,
            version_type: result_meta.4,
        })
    }
}

fn inputs_with_cancel<'a>(
    cancel: Option<&'a CancellationToken>,
    params_dv: DefValue,
    ctx_dv: DefValue,
) -> Tier0Inputs<'a> {
    let mut inputs = Tier0Inputs::new().with_params(params_dv).with_ctx(ctx_dv);
    if let Some(tok) = cancel {
        inputs = inputs.with_cancel(tok.cancel_flag());
    }
    inputs
}

/// An update script that failed: `illegal_argument_exception` "failed to execute script" with the
/// `script_exception` as its cause.
fn failed_to_execute(err: QuorixError) -> QuorixError {
    let QuorixError::Script(failure) = err else {
        return err;
    };
    let mut cause = quorix_common::CausedBy::new("script_exception", failure.reason.clone());
    cause.script = Some(failure.details.clone());
    cause.caused_by = failure.cause.clone().map(Box::new);
    QuorixError::Typed {
        status: 400,
        error_type: "illegal_argument_exception".to_owned(),
        reason: "failed to execute script".to_owned(),
        caused_by: Some(Box::new(cause)),
    }
}
