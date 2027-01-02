//! Safe runtime operations invoked through the indirect helper vtable from
//! Tier-1 Cranelift code.
//!
//! The `extern "C"` functions in this module are concrete trampolines stored in
//! [`ScriptHelperVtable`]. They catch panics, latch structured errors on
//! [`ScriptVmCtx`], and never unwind across the FFI boundary. Raw pointer
//! dereferences are confined to the audited accessors in `vm_ctx`.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use crate::arena::ScriptArena;
use crate::bytecode::{CallSite, Constant};
use crate::doc_values_bridge::{
    DocValue, GeoPoint, ScriptDocValues, haversin_meters, plane_distance_meters,
};
use crate::runtime_error::{ERR_ILLEGAL_STATE, ERR_NULL_POINTER, ScriptError};
use crate::stdlib_collections::compare_def_values;
use crate::stdlib_format::{FormatArg, FormatValue, format_text};
use crate::stdlib_math::{
    Boolean, Double, Float, Integer, Long, Math, compare_f64, java_double_to_string,
};
use crate::string_utf16::PainlessString;
use crate::value::{ChunkHandle, DefValue, ValueTag};
use crate::vm::{MAX_ARRAY_SIZE, Tier0Inputs};
use crate::vm_ctx::{
    SCRIPT_OK, ScriptVmCtx, raw_arena, raw_args, raw_ctx, raw_host, raw_runtime_from_host,
};

/// Internal tag for the `doc` root value.
pub(crate) const RT_TAG_DOC_ROOT: u64 = 100;
/// Internal tag for a `doc['field']` view carrying a string chunk handle.
pub(crate) const RT_TAG_DOC_FIELD: u64 = 101;
/// Internal tag for a geo point carrying an arena list `[lat, lon]`.
pub(crate) const RT_TAG_GEO: u64 = 102;
/// Internal tag for a user exception carrying an arena list `[kind, message]`.
pub(crate) const RT_TAG_EXCEPTION: u64 = 103;
/// Internal tag for a compiled regex pattern carrying `[source, flags]`.
pub(crate) const RT_TAG_PATTERN: u64 = 104;

/// Dynamic unary op: arithmetic negation.
pub(crate) const OP_NEG: i32 = 0;
/// Dynamic unary op: bitwise complement.
pub(crate) const OP_BITNOT: i32 = 1;

/// Binary op codes shared with the JIT lowering pass.
pub(crate) const OP_ADD: i32 = 0;
/// Subtraction.
pub(crate) const OP_SUB: i32 = 1;
/// Multiplication.
pub(crate) const OP_MUL: i32 = 2;
/// Division.
pub(crate) const OP_DIV: i32 = 3;
/// Remainder.
pub(crate) const OP_MOD: i32 = 4;
/// Left shift.
pub(crate) const OP_SHL: i32 = 5;
/// Arithmetic right shift.
pub(crate) const OP_SHR: i32 = 6;
/// Unsigned right shift.
pub(crate) const OP_USHR: i32 = 7;
/// Bitwise AND.
pub(crate) const OP_BITAND: i32 = 8;
/// Bitwise OR.
pub(crate) const OP_BITOR: i32 = 9;
/// Bitwise XOR.
pub(crate) const OP_BITXOR: i32 = 10;

/// Comparison op codes shared with the JIT lowering pass.
pub(crate) const CMP_EQ: i32 = 0;
/// Inequality.
pub(crate) const CMP_NE: i32 = 1;
/// Reference equality.
pub(crate) const CMP_REF_EQ: i32 = 2;
/// Reference inequality.
pub(crate) const CMP_REF_NE: i32 = 3;
/// Numeric less-than.
pub(crate) const CMP_LT: i32 = 4;
/// Numeric less-than-or-equal.
pub(crate) const CMP_LE: i32 = 5;
/// Numeric greater-than.
pub(crate) const CMP_GT: i32 = 6;
/// Numeric greater-than-or-equal.
pub(crate) const CMP_GE: i32 = 7;
/// Regex find.
pub(crate) const CMP_MATCH: i32 = 8;
/// Regex full match.
pub(crate) const CMP_FULL_MATCH: i32 = 9;

/// Unbox kind codes shared with the JIT lowering pass.
pub(crate) const UNBOX_I32: i32 = 0;
/// Unbox to `long`.
pub(crate) const UNBOX_I64: i32 = 1;
/// Unbox to `float`.
pub(crate) const UNBOX_F32: i32 = 2;
/// Unbox to `double`.
pub(crate) const UNBOX_F64: i32 = 3;
/// Unbox to `boolean`.
pub(crate) const UNBOX_BOOL: i32 = 4;

/// Global selector codes shared with the JIT lowering pass.
pub(crate) const GLOBAL_PARAMS: i32 = 0;
/// `doc` root.
pub(crate) const GLOBAL_DOC: i32 = 1;
/// `_score`.
pub(crate) const GLOBAL_SCORE: i32 = 2;
/// `ctx`.
pub(crate) const GLOBAL_CTX: i32 = 3;
/// `state`.
pub(crate) const GLOBAL_STATE: i32 = 4;

/// Per-execution Tier-1 host data shared with helper trampolines.
#[derive(Debug)]
pub struct Tier1Runtime<'d, 'i> {
    /// Module constant pool (strings and regex patterns).
    pub constants: &'d [Constant],
    /// Resolved method call sites.
    pub call_sites: &'d [CallSite],
    /// Script inputs (`params`, `ctx`, doc values, security, score, state).
    pub inputs: &'i Tier0Inputs<'i>,
    /// Default unrestricted security context fallback.
    pub security_default: quorix_common::SecurityContext,
    /// Per-execution constant cache (strings/patterns allocated once).
    pub const_cache: Vec<Option<DefValue>>,
    /// Derived-field `emit(...)` outputs.
    pub emitted: Vec<DefValue>,
    /// Pending value thrown by `throw`, consumed by `catch_error`.
    pub pending_thrown: Option<DefValue>,
}

impl<'d, 'i> Tier1Runtime<'d, 'i> {
    /// Creates a runtime for one script execution.
    pub fn new(
        constants: &'d [Constant],
        call_sites: &'d [CallSite],
        inputs: &'i Tier0Inputs<'i>,
    ) -> Self {
        Self {
            constants,
            call_sites,
            inputs,
            security_default: quorix_common::SecurityContext::unrestricted(),
            const_cache: vec![None; constants.len()],
            emitted: Vec::new(),
            pending_thrown: None,
        }
    }

    fn security(&self) -> &quorix_common::SecurityContext {
        self.inputs.security.unwrap_or(&self.security_default)
    }

    fn constant(&self, id: u32) -> Result<&Constant, ScriptError> {
        self.constants
            .get(id as usize)
            .ok_or(ScriptError::IllegalState)
    }

    fn constant_str(&self, id: u32) -> Result<&str, ScriptError> {
        match self.constant(id)? {
            Constant::Str(text) => Ok(text.as_str()),
            _ => Err(ScriptError::IllegalState),
        }
    }

    fn call_site(&self, id: u32) -> Result<&CallSite, ScriptError> {
        self.call_sites
            .get(id as usize)
            .ok_or(ScriptError::IllegalState)
    }
}

// ---------------------------------------------------------------------------
// Raw boundary helpers
// ---------------------------------------------------------------------------

fn error_from_code(code: i32) -> ScriptError {
    match code {
        crate::runtime_error::ERR_FUEL_EXHAUSTED => ScriptError::FuelExhausted,
        crate::runtime_error::ERR_CANCELLED => ScriptError::Cancelled,
        crate::runtime_error::ERR_CALL_DEPTH_EXCEEDED => ScriptError::CallDepthExceeded,
        crate::runtime_error::ERR_NULL_POINTER => ScriptError::NullPointer,
        crate::runtime_error::ERR_DIVISION_BY_ZERO => ScriptError::DivisionByZero,
        crate::runtime_error::ERR_INDEX_OUT_OF_BOUNDS => ScriptError::IndexOutOfBounds,
        crate::runtime_error::ERR_TYPE_ERROR => ScriptError::TypeError,
        crate::runtime_error::ERR_ILLEGAL_ARGUMENT => ScriptError::IllegalArgument,
        crate::runtime_error::ERR_ILLEGAL_STATE => ScriptError::IllegalState,
        crate::runtime_error::ERR_STRING_TOO_LONG => ScriptError::StringTooLong,
        crate::runtime_error::ERR_USER_THROWN => ScriptError::UserThrown,
        other => ScriptError::IllegalStateMessage(format!("script error status {other}")),
    }
}

fn with_host(
    ctx_ptr: *mut ScriptVmCtx,
    f: impl FnOnce(&mut ScriptVmCtx, &mut Tier1Runtime<'static, 'static>) -> i32,
) -> i32 {
    let host = raw_host(ctx_ptr);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(ctx) = raw_ctx(ctx_ptr) else {
            return ERR_NULL_POINTER;
        };
        let Some(runtime) = raw_runtime_from_host(host) else {
            return ctx.set_error(ScriptError::IllegalState);
        };
        f(ctx, runtime)
    }));
    match result {
        Ok(code) => code,
        Err(_) => match raw_ctx(ctx_ptr) {
            Some(ctx) => ctx.set_error(ScriptError::IllegalState),
            None => ERR_NULL_POINTER,
        },
    }
}

fn finish_value(ctx: &mut ScriptVmCtx, result: Result<DefValue, ScriptError>) -> i32 {
    match result {
        Ok(value) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Err(err) => ctx.set_error(err),
    }
}

fn run_arena_helper(
    ctx_ptr: *mut ScriptVmCtx,
    f: impl FnOnce(
        &mut Tier1Runtime<'static, 'static>,
        &mut ScriptArena,
    ) -> Result<DefValue, ScriptError>,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            f(runtime, arena)
        };
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: latch a structured error from its status code.
pub(crate) extern "C" fn helper_set_error(ctx_ptr: *mut ScriptVmCtx, code: i32) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(ctx) = raw_ctx(ctx_ptr) else {
            return ERR_NULL_POINTER;
        };
        if ctx.err.is_some() {
            return ctx.err_code;
        }
        ctx.set_error(error_from_code(code))
    }))
    .unwrap_or(ERR_ILLEGAL_STATE)
}

/// `extern "C"` helper: load a module constant into `ret_val`.
pub(crate) extern "C" fn helper_load_const(ctx_ptr: *mut ScriptVmCtx, cid: u32) -> i32 {
    run_arena_helper(ctx_ptr, |runtime, arena| {
        if let Some(Some(cached)) = runtime.const_cache.get(cid as usize) {
            return Ok(*cached);
        }
        let value = match runtime.constant(cid)? {
            Constant::Str(text) => arena.alloc_str(text)?,
            Constant::Pattern { source, flags } => {
                let source_value = arena.alloc_str(source)?;
                let flags_value = DefValue::from_i32(*flags as i32);
                let list = arena.alloc_list()?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                arena.list_push(handle, source_value)?;
                arena.list_push(handle, flags_value)?;
                DefValue::from_parts(RT_TAG_PATTERN, handle.encode())
            }
        };
        if let Some(slot) = runtime.const_cache.get_mut(cid as usize) {
            *slot = Some(value);
        }
        Ok(value)
    })
}

/// `extern "C"` helper: load a context-bound global into `ret_val`.
pub(crate) extern "C" fn helper_load_global(ctx_ptr: *mut ScriptVmCtx, global: u32) -> i32 {
    run_arena_helper(ctx_ptr, |runtime, arena| {
        Ok(match global as i32 {
            GLOBAL_PARAMS => {
                let params = runtime.inputs.params.unwrap_or_else(DefValue::null);
                if is_tag(params, ValueTag::Map)
                    && let Some(handle) = params.as_chunk_ref()
                {
                    arena.freeze_map(handle);
                }
                params
            }
            GLOBAL_DOC => DefValue::from_parts(RT_TAG_DOC_ROOT, 0),
            GLOBAL_SCORE => DefValue::from_f64(f64::from(runtime.inputs.score)),
            GLOBAL_CTX => runtime.inputs.ctx.unwrap_or_else(DefValue::null),
            GLOBAL_STATE => runtime.inputs.state.unwrap_or_else(DefValue::null),
            _ => return Err(ScriptError::IllegalArgument),
        })
    })
}

/// `extern "C"` helper: load an allowlisted static field into `ret_val`.
pub(crate) extern "C" fn helper_static_field(
    ctx_ptr: *mut ScriptVmCtx,
    owner_cid: u32,
    field_cid: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = (|| -> Result<DefValue, ScriptError> {
            let owner = runtime.constant_str(owner_cid)?;
            let field = runtime.constant_str(field_cid)?;
            let canonical = crate::allowlist::canonical_class_name(owner).unwrap_or(owner);
            let value = match (canonical, field) {
                ("Math", "PI") => DefValue::from_f64(Math::PI),
                ("Math", "E") => DefValue::from_f64(Math::E),
                ("Integer", "MAX_VALUE") => DefValue::from_i32(i32::MAX),
                ("Integer", "MIN_VALUE") => DefValue::from_i32(i32::MIN),
                ("Integer", "SIZE") => DefValue::from_i32(32),
                ("Integer", "BYTES") => DefValue::from_i32(4),
                ("Long", "MAX_VALUE") => DefValue::from_i64(i64::MAX),
                ("Long", "MIN_VALUE") => DefValue::from_i64(i64::MIN),
                ("Long", "SIZE") => DefValue::from_i32(64),
                ("Long", "BYTES") => DefValue::from_i32(8),
                ("Float", "MAX_VALUE") => DefValue::from_f64(f64::from(f32::MAX)),
                ("Float", "MIN_VALUE") => DefValue::from_f64(f64::from(f32::from_bits(1))),
                ("Float", "POSITIVE_INFINITY") => DefValue::from_f64(f64::INFINITY),
                ("Float", "NEGATIVE_INFINITY") => DefValue::from_f64(f64::NEG_INFINITY),
                ("Float", "NaN") => DefValue::from_f64(f64::NAN),
                ("Double", "MAX_VALUE") => DefValue::from_f64(f64::MAX),
                ("Double", "MIN_VALUE") => DefValue::from_f64(f64::from_bits(1)),
                ("Double", "POSITIVE_INFINITY") => DefValue::from_f64(f64::INFINITY),
                ("Double", "NEGATIVE_INFINITY") => DefValue::from_f64(f64::NEG_INFINITY),
                ("Double", "NaN") => DefValue::from_f64(f64::NAN),
                ("Boolean", "TRUE") => DefValue::from_bool(true),
                ("Boolean", "FALSE") => DefValue::from_bool(false),
                ("Character", name) => match crate::character::static_int_field(name) {
                    Some(v) => DefValue::from_i32(v),
                    None => return Err(ScriptError::IllegalArgument),
                },
                _ => return Err(ScriptError::IllegalArgument),
            };
            Ok(value)
        })();
        finish_value(ctx, result)
    })
}

// ---------------------------------------------------------------------------
// Value conversions
// ---------------------------------------------------------------------------

fn is_tag(value: DefValue, tag: ValueTag) -> bool {
    value.tag == tag as u64
}

fn is_null_value(value: DefValue) -> bool {
    value.tag == ValueTag::Null as u64
}

fn is_numeric_value(value: DefValue) -> bool {
    value.tag == ValueTag::I32 as u64
        || value.tag == ValueTag::I64 as u64
        || value.tag == ValueTag::F64 as u64
}

fn to_i32(value: DefValue) -> Result<i32, ScriptError> {
    match value.tag {
        x if x == ValueTag::Null as u64 => Err(ScriptError::NullPointer),
        x if x == ValueTag::I32 as u64 => Ok(value.payload as i32),
        x if x == ValueTag::I64 as u64 => Ok(value.payload as i64 as i32),
        x if x == ValueTag::F64 as u64 => Ok(f64::from_bits(value.payload) as i32),
        x if x == ValueTag::Bool as u64 => Err(ScriptError::TypeError),
        _ => Err(ScriptError::TypeError),
    }
}

fn to_i64(value: DefValue) -> Result<i64, ScriptError> {
    match value.tag {
        x if x == ValueTag::Null as u64 => Err(ScriptError::NullPointer),
        x if x == ValueTag::I32 as u64 => Ok(value.payload as i32 as i64),
        x if x == ValueTag::I64 as u64 => Ok(value.payload as i64),
        x if x == ValueTag::F64 as u64 => Ok(f64::from_bits(value.payload) as i64),
        x if x == ValueTag::Bool as u64 => Err(ScriptError::TypeError),
        _ => Err(ScriptError::TypeError),
    }
}

fn to_f64(value: DefValue) -> Result<f64, ScriptError> {
    match value.tag {
        x if x == ValueTag::Null as u64 => Err(ScriptError::NullPointer),
        x if x == ValueTag::I32 as u64 => Ok(f64::from(value.payload as i32)),
        x if x == ValueTag::I64 as u64 => Ok(value.payload as i64 as f64),
        x if x == ValueTag::F64 as u64 => Ok(f64::from_bits(value.payload)),
        x if x == ValueTag::Bool as u64 => Err(ScriptError::TypeError),
        _ => Err(ScriptError::TypeError),
    }
}

fn to_bool(value: DefValue) -> Result<bool, ScriptError> {
    match value.tag {
        x if x == ValueTag::Null as u64 => Err(ScriptError::NullPointer),
        x if x == ValueTag::Bool as u64 => Ok(value.payload != 0),
        _ => Err(ScriptError::TypeError),
    }
}

fn string_from_def(arena: &ScriptArena, value: DefValue) -> Result<String, ScriptError> {
    if is_null_value(value) {
        return Err(ScriptError::NullPointer);
    }
    if !is_tag(value, ValueTag::Str) {
        return Err(ScriptError::TypeError);
    }
    let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    arena
        .get_str(handle)
        .map(str::to_owned)
        .ok_or(ScriptError::IllegalState)
}

fn stringify_def(arena: &ScriptArena, value: DefValue) -> Result<String, ScriptError> {
    arena.check_walkable(value)?;
    stringify_walked(arena, value)
}

fn stringify_walked(arena: &ScriptArena, value: DefValue) -> Result<String, ScriptError> {
    match value.tag {
        x if x == ValueTag::Null as u64 => Ok("null".to_owned()),
        x if x == ValueTag::Bool as u64 => Ok((value.payload != 0).to_string()),
        x if x == ValueTag::I32 as u64 => Ok((value.payload as i32).to_string()),
        x if x == ValueTag::I64 as u64 => Ok((value.payload as i64).to_string()),
        x if x == ValueTag::F64 as u64 => Ok(java_double_to_string(f64::from_bits(value.payload))),
        x if x == ValueTag::Str as u64 => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena
                .get_str(handle)
                .map(str::to_owned)
                .ok_or(ScriptError::IllegalState)
        }
        x if x == ValueTag::List as u64 => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
            let mut parts = Vec::with_capacity(len as usize);
            for index in 0..len {
                let item = arena
                    .list_get(handle, index)
                    .ok_or(ScriptError::IllegalState)?;
                parts.push(stringify_walked(arena, item)?);
            }
            Ok(format!("[{}]", parts.join(", ")))
        }
        x if x == ValueTag::Map as u64 => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            let mut parts = Vec::with_capacity(entries.len());
            for (key, item) in entries {
                parts.push(format!(
                    "{}={}",
                    stringify_walked(arena, key)?,
                    stringify_walked(arena, item)?
                ));
            }
            Ok(format!("{{{}}}", parts.join(", ")))
        }
        x if x == ValueTag::Date as u64 => Ok(value.payload.to_string()),
        x if x == ValueTag::Pattern as u64 => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena
                .get_str(handle)
                .map(str::to_owned)
                .ok_or(ScriptError::IllegalState)
        }
        x if x == RT_TAG_DOC_ROOT => Ok("...".to_owned()),
        x if x == RT_TAG_DOC_FIELD => {
            let handle = ChunkHandle::decode(value.payload).ok_or(ScriptError::IllegalState)?;
            let field = arena.get_str(handle).ok_or(ScriptError::IllegalState)?;
            Err(ScriptError::NotInTier1(format!("text of doc['{field}']")))
        }
        x if x == RT_TAG_PATTERN => {
            let (source, _flags) = pattern_parts(arena, value)?;
            Ok(source)
        }
        x if x == RT_TAG_GEO => {
            let geo = geo_parts(arena, value)?;
            Ok(geo.to_text())
        }
        x if x == RT_TAG_EXCEPTION => {
            let (kind, message) = exception_parts(arena, value)?;
            Ok(crate::vm::exception_text(&kind, &message))
        }
        _ => Err(ScriptError::TypeError),
    }
}

fn pattern_parts(arena: &ScriptArena, value: DefValue) -> Result<(String, u32), ScriptError> {
    let handle = ChunkHandle::decode(value.payload).ok_or(ScriptError::IllegalState)?;
    let source = arena.list_get(handle, 0).ok_or(ScriptError::IllegalState)?;
    let flags = arena.list_get(handle, 1).ok_or(ScriptError::IllegalState)?;
    Ok((string_from_def(arena, source)?, to_i32(flags)? as u32))
}

fn geo_parts(arena: &ScriptArena, value: DefValue) -> Result<GeoPoint, ScriptError> {
    let handle = ChunkHandle::decode(value.payload).ok_or(ScriptError::IllegalState)?;
    let lat = arena.list_get(handle, 0).ok_or(ScriptError::IllegalState)?;
    let lon = arena.list_get(handle, 1).ok_or(ScriptError::IllegalState)?;
    Ok(GeoPoint::new(to_f64(lat)?, to_f64(lon)?))
}

fn make_geo(arena: &mut ScriptArena, point: GeoPoint) -> Result<DefValue, ScriptError> {
    let list = arena.alloc_list()?;
    let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    arena.list_push(handle, DefValue::from_f64(point.lat))?;
    arena.list_push(handle, DefValue::from_f64(point.lon))?;
    Ok(DefValue::from_parts(RT_TAG_GEO, handle.encode()))
}

fn exception_parts(arena: &ScriptArena, value: DefValue) -> Result<(String, String), ScriptError> {
    let handle = ChunkHandle::decode(value.payload).ok_or(ScriptError::IllegalState)?;
    let kind = arena.list_get(handle, 0).ok_or(ScriptError::IllegalState)?;
    let message = arena.list_get(handle, 1).ok_or(ScriptError::IllegalState)?;
    Ok((
        string_from_def(arena, kind)?,
        string_from_def(arena, message)?,
    ))
}

/// Kind and message of a thrown exception value; `None` for any other value.
pub(crate) fn thrown_exception(arena: &ScriptArena, value: DefValue) -> Option<(String, String)> {
    (value.tag == RT_TAG_EXCEPTION)
        .then(|| exception_parts(arena, value).ok())
        .flatten()
}

fn make_exception(
    arena: &mut ScriptArena,
    kind: &str,
    message: &str,
) -> Result<DefValue, ScriptError> {
    let list = arena.alloc_list()?;
    let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    let kind_value = arena.alloc_str(kind)?;
    let message_value = arena.alloc_str(message)?;
    arena.list_push(handle, kind_value)?;
    arena.list_push(handle, message_value)?;
    Ok(DefValue::from_parts(RT_TAG_EXCEPTION, handle.encode()))
}

fn truthy_value(value: DefValue) -> Result<bool, ScriptError> {
    to_bool(value)
}

// ---------------------------------------------------------------------------
// Core dynamic operations
// ---------------------------------------------------------------------------

/// `extern "C"` helper: apply a dynamic unary operation.
pub(crate) extern "C" fn helper_unary_dynamic(
    ctx_ptr: *mut ScriptVmCtx,
    op: i32,
    tag: u64,
    payload: u64,
) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let value = DefValue::from_parts(tag, payload);
        let result = (|| -> Result<DefValue, ScriptError> {
            if is_null_value(value) {
                return Err(ScriptError::NullPointer);
            }
            match value.tag {
                x if x == ValueTag::I32 as u64 => {
                    let number = value.payload as i32;
                    match op {
                        OP_NEG => Ok(DefValue::from_i32(number.wrapping_neg())),
                        OP_BITNOT => Ok(DefValue::from_i32(!number)),
                        _ => Err(ScriptError::TypeError),
                    }
                }
                x if x == ValueTag::I64 as u64 => {
                    let number = value.payload as i64;
                    match op {
                        OP_NEG => Ok(DefValue::from_i64(number.wrapping_neg())),
                        OP_BITNOT => Ok(DefValue::from_i64(!number)),
                        _ => Err(ScriptError::TypeError),
                    }
                }
                x if x == ValueTag::F64 as u64 => {
                    let number = f64::from_bits(value.payload);
                    match op {
                        OP_NEG => Ok(DefValue::from_f64(-number)),
                        _ => Err(ScriptError::TypeError),
                    }
                }
                _ => Err(ScriptError::TypeError),
            }
        })();
        finish_value(ctx, result)
    })
}

fn binary_typed_dynamic(
    op: i32,
    kind: u8,
    left: DefValue,
    right: DefValue,
) -> Result<DefValue, ScriptError> {
    match kind {
        0 => {
            let a = to_i32(left)?;
            let b = to_i32(right)?;
            let result = match op {
                OP_ADD => a.wrapping_add(b),
                OP_SUB => a.wrapping_sub(b),
                OP_MUL => a.wrapping_mul(b),
                OP_DIV => {
                    if b == 0 {
                        return Err(ScriptError::DivisionByZero);
                    }
                    a.wrapping_div(b)
                }
                OP_MOD => {
                    if b == 0 {
                        return Err(ScriptError::DivisionByZero);
                    }
                    a.wrapping_rem(b)
                }
                OP_SHL => a.wrapping_shl(b as u32),
                OP_SHR => a.wrapping_shr(b as u32),
                OP_USHR => (a as u32).wrapping_shr(b as u32) as i32,
                OP_BITAND => a & b,
                OP_BITOR => a | b,
                OP_BITXOR => a ^ b,
                _ => return Err(ScriptError::TypeError),
            };
            Ok(DefValue::from_i32(result))
        }
        1 => {
            let a = to_i64(left)?;
            let b = to_i64(right)?;
            let result = match op {
                OP_ADD => a.wrapping_add(b),
                OP_SUB => a.wrapping_sub(b),
                OP_MUL => a.wrapping_mul(b),
                OP_DIV => {
                    if b == 0 {
                        return Err(ScriptError::DivisionByZero);
                    }
                    a.wrapping_div(b)
                }
                OP_MOD => {
                    if b == 0 {
                        return Err(ScriptError::DivisionByZero);
                    }
                    a.wrapping_rem(b)
                }
                OP_SHL => a.wrapping_shl(b as u32),
                OP_SHR => a.wrapping_shr(b as u32),
                OP_USHR => (a as u64).wrapping_shr(b as u32) as i64,
                OP_BITAND => a & b,
                OP_BITOR => a | b,
                OP_BITXOR => a ^ b,
                _ => return Err(ScriptError::TypeError),
            };
            Ok(DefValue::from_i64(result))
        }
        3 => {
            let a = to_f64(left)?;
            let b = to_f64(right)?;
            let result = match op {
                OP_ADD => a + b,
                OP_SUB => a - b,
                OP_MUL => a * b,
                OP_DIV => a / b,
                OP_MOD => a % b,
                _ => return Err(ScriptError::TypeError),
            };
            Ok(DefValue::from_f64(result))
        }
        _ => Err(ScriptError::TypeError),
    }
}

fn numeric_kind(value: DefValue) -> Option<u8> {
    match value.tag {
        x if x == ValueTag::I32 as u64 => Some(0),
        x if x == ValueTag::I64 as u64 => Some(1),
        x if x == ValueTag::F64 as u64 => Some(3),
        _ => None,
    }
}

fn promote_kind(left: u8, right: u8) -> u8 {
    if left == 3 || right == 3 {
        3
    } else if left == 1 || right == 1 {
        1
    } else {
        0
    }
}

fn binary_dynamic_impl(
    arena: &mut ScriptArena,
    op: i32,
    left: DefValue,
    right: DefValue,
) -> Result<DefValue, ScriptError> {
    if op == OP_ADD && (is_tag(left, ValueTag::Str) || is_tag(right, ValueTag::Str)) {
        let left_text = stringify_def(arena, left)?;
        let right_text = stringify_def(arena, right)?;
        let text = format!("{left_text}{right_text}");
        return arena.alloc_str(&text);
    }
    if matches!(op, OP_BITAND | OP_BITOR | OP_BITXOR)
        && is_tag(left, ValueTag::Bool)
        && is_tag(right, ValueTag::Bool)
    {
        let a = left.payload != 0;
        let b = right.payload != 0;
        let result = match op {
            OP_BITAND => a & b,
            OP_BITOR => a | b,
            OP_BITXOR => a ^ b,
            _ => return Err(ScriptError::TypeError),
        };
        return Ok(DefValue::from_bool(result));
    }
    let left_kind = numeric_kind(left).ok_or_else(|| {
        if is_null_value(left) {
            ScriptError::NullPointer
        } else {
            ScriptError::TypeError
        }
    })?;
    let right_kind = numeric_kind(right).ok_or_else(|| {
        if is_null_value(right) {
            ScriptError::NullPointer
        } else {
            ScriptError::TypeError
        }
    })?;
    let promoted = promote_kind(left_kind, right_kind);
    let is_shift = matches!(op, OP_SHL | OP_SHR | OP_USHR);
    let is_bitwise = matches!(op, OP_BITAND | OP_BITOR | OP_BITXOR);
    let result_kind = if is_shift || is_bitwise {
        match left_kind {
            0 => 0,
            1 => 1,
            _ => return Err(ScriptError::TypeError),
        }
    } else {
        promoted
    };
    binary_typed_dynamic(op, result_kind, left, right)
}

/// `extern "C"` helper: apply a dynamic binary operation.
pub(crate) extern "C" fn helper_binary_dynamic(
    ctx_ptr: *mut ScriptVmCtx,
    op: i32,
    left_tag: u64,
    left_payload: u64,
    right_tag: u64,
    right_payload: u64,
) -> i32 {
    run_arena_helper(ctx_ptr, |_runtime, arena| {
        binary_dynamic_impl(
            arena,
            op,
            DefValue::from_parts(left_tag, left_payload),
            DefValue::from_parts(right_tag, right_payload),
        )
    })
}

/// `extern "C"` helper: concatenate two boxed values as strings.
pub(crate) extern "C" fn helper_concat(
    ctx_ptr: *mut ScriptVmCtx,
    left_tag: u64,
    left_payload: u64,
    right_tag: u64,
    right_payload: u64,
) -> i32 {
    run_arena_helper(ctx_ptr, |_runtime, arena| {
        let left = stringify_def(arena, DefValue::from_parts(left_tag, left_payload))?;
        let right = stringify_def(arena, DefValue::from_parts(right_tag, right_payload))?;
        let text = format!("{left}{right}");
        arena.alloc_str(&text)
    })
}

fn numeric_eq(left: DefValue, right: DefValue) -> Result<bool, ScriptError> {
    let left_kind = numeric_kind(left).ok_or(ScriptError::TypeError)?;
    let right_kind = numeric_kind(right).ok_or(ScriptError::TypeError)?;
    if left_kind == 3 || right_kind == 3 {
        Ok(to_f64(left)? == to_f64(right)?)
    } else {
        Ok(to_i64(left)? == to_i64(right)?)
    }
}

fn structural_eq(
    arena: &ScriptArena,
    left: DefValue,
    right: DefValue,
) -> Result<bool, ScriptError> {
    if is_null_value(left) || is_null_value(right) {
        return Ok(is_null_value(left) && is_null_value(right));
    }
    if is_numeric_value(left) && is_numeric_value(right) {
        return numeric_eq(left, right);
    }
    if is_tag(left, ValueTag::Bool) && is_tag(right, ValueTag::Bool) {
        return Ok((left.payload != 0) == (right.payload != 0));
    }
    let standard_left = left.tag <= ValueTag::Pattern as u64;
    let standard_right = right.tag <= ValueTag::Pattern as u64;
    if standard_left && standard_right {
        return Ok(left.structural_eq(&right, arena));
    }
    if left.tag == right.tag {
        return match left.tag {
            x if x == RT_TAG_GEO => {
                let a = geo_parts(arena, left)?;
                let b = geo_parts(arena, right)?;
                Ok(compare_f64(a.lat, b.lat) == 0 && compare_f64(a.lon, b.lon) == 0)
            }
            x if x == RT_TAG_PATTERN => {
                let (a, _) = pattern_parts(arena, left)?;
                let (b, _) = pattern_parts(arena, right)?;
                Ok(a == b)
            }
            x if x == RT_TAG_EXCEPTION => {
                let a = exception_parts(arena, left)?;
                let b = exception_parts(arena, right)?;
                Ok(a == b)
            }
            _ => Ok(left.payload == right.payload),
        };
    }
    Ok(false)
}

fn reference_eq(left: DefValue, right: DefValue) -> bool {
    if is_tag(left, ValueTag::F64) && is_tag(right, ValueTag::F64) {
        return f64::from_bits(left.payload) == f64::from_bits(right.payload);
    }
    left.tag == right.tag && left.payload == right.payload
}

fn numeric_compare(op: i32, left: DefValue, right: DefValue) -> Result<bool, ScriptError> {
    let left_kind = numeric_kind(left).ok_or_else(|| {
        if is_null_value(left) {
            ScriptError::NullPointer
        } else {
            ScriptError::TypeError
        }
    })?;
    let right_kind = numeric_kind(right).ok_or_else(|| {
        if is_null_value(right) {
            ScriptError::NullPointer
        } else {
            ScriptError::TypeError
        }
    })?;
    let ordering = if left_kind == 3 || right_kind == 3 {
        let a = to_f64(left)?;
        let b = to_f64(right)?;
        if a.is_nan() || b.is_nan() {
            None
        } else {
            a.partial_cmp(&b)
        }
    } else {
        Some(to_i64(left)?.cmp(&to_i64(right)?))
    };
    let Some(ordering) = ordering else {
        return Ok(false);
    };
    Ok(match op {
        CMP_LT => ordering == Ordering::Less,
        CMP_LE => ordering != Ordering::Greater,
        CMP_GT => ordering == Ordering::Greater,
        CMP_GE => ordering != Ordering::Less,
        _ => false,
    })
}

fn regex_match(
    arena: &ScriptArena,
    op: i32,
    left: DefValue,
    right: DefValue,
) -> Result<bool, ScriptError> {
    if is_null_value(left) || is_null_value(right) {
        return Err(ScriptError::NullPointer);
    }
    let text = stringify_def(arena, left)?;
    let (source, flags) = if right.tag == RT_TAG_PATTERN {
        pattern_parts(arena, right)?
    } else if is_tag(right, ValueTag::Str) {
        (stringify_def(arena, right)?, 0)
    } else {
        return Err(ScriptError::TypeError);
    };
    let pattern = crate::regex_engine::cached_pattern(&source, flags)?;
    let mut matcher = pattern.matcher(&text);
    let matched = if op == CMP_FULL_MATCH {
        matcher.matches()?
    } else {
        matcher.find()?
    };
    Ok(matched)
}

fn compare_impl(
    arena: &ScriptArena,
    op: i32,
    left: DefValue,
    right: DefValue,
) -> Result<bool, ScriptError> {
    match op {
        CMP_EQ => structural_eq(arena, left, right),
        CMP_NE => Ok(!structural_eq(arena, left, right)?),
        CMP_REF_EQ => Ok(reference_eq(left, right)),
        CMP_REF_NE => Ok(!reference_eq(left, right)),
        CMP_LT | CMP_LE | CMP_GT | CMP_GE => numeric_compare(op, left, right),
        CMP_MATCH | CMP_FULL_MATCH => regex_match(arena, op, left, right),
        _ => Err(ScriptError::TypeError),
    }
}

/// `extern "C"` helper: compare two boxed values.
pub(crate) extern "C" fn helper_compare(
    ctx_ptr: *mut ScriptVmCtx,
    op: i32,
    left_tag: u64,
    left_payload: u64,
    right_tag: u64,
    right_payload: u64,
) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let result = {
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            compare_impl(
                arena,
                op,
                DefValue::from_parts(left_tag, left_payload),
                DefValue::from_parts(right_tag, right_payload),
            )
        };
        finish_value(ctx, result.map(DefValue::from_bool))
    })
}

/// `extern "C"` helper: convert a boxed value to truthiness.
pub(crate) extern "C" fn helper_truthy(ctx_ptr: *mut ScriptVmCtx, tag: u64, payload: u64) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let result = truthy_value(DefValue::from_parts(tag, payload));
        finish_value(ctx, result.map(DefValue::from_bool))
    })
}

/// `extern "C"` helper: unbox a dynamic value into a typed canonical primitive.
pub(crate) extern "C" fn helper_unbox(
    ctx_ptr: *mut ScriptVmCtx,
    kind: i32,
    tag: u64,
    payload: u64,
) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let value = DefValue::from_parts(tag, payload);
        let result = (|| -> Result<DefValue, ScriptError> {
            match kind {
                UNBOX_I32 => Ok(DefValue::from_i32(to_i32(value)?)),
                UNBOX_I64 => Ok(DefValue::from_i64(to_i64(value)?)),
                UNBOX_F32 => Ok(DefValue::from_f64(f64::from(to_f64(value)? as f32))),
                UNBOX_F64 => Ok(DefValue::from_f64(to_f64(value)?)),
                UNBOX_BOOL => Ok(DefValue::from_bool(to_bool(value)?)),
                _ => Err(ScriptError::IllegalArgument),
            }
        })();
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: guarded 64-bit integer division/remainder.
pub(crate) extern "C" fn helper_div_i64(
    ctx_ptr: *mut ScriptVmCtx,
    left: i64,
    right: i64,
    is_rem: i32,
) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        if right == 0 {
            return ctx.set_error(ScriptError::DivisionByZero);
        }
        let value = if is_rem != 0 {
            left.wrapping_rem(right)
        } else {
            left.wrapping_div(right)
        };
        ctx.ret_val = DefValue::from_i64(value);
        SCRIPT_OK
    })
}

// ---------------------------------------------------------------------------
// Doc values
// ---------------------------------------------------------------------------

fn doc_field_name(arena: &ScriptArena, value: DefValue) -> Result<String, ScriptError> {
    let handle = ChunkHandle::decode(value.payload).ok_or(ScriptError::IllegalState)?;
    arena
        .get_str(handle)
        .map(str::to_owned)
        .ok_or(ScriptError::IllegalState)
}

fn doc_value_to_def(arena: &mut ScriptArena, value: DocValue<'_>) -> Result<DefValue, ScriptError> {
    match value {
        DocValue::Int(v) => Ok(DefValue::from_i32(v)),
        DocValue::Long(v) | DocValue::DateMillis(v) | DocValue::DateNanos(v) => {
            Ok(DefValue::from_i64(v))
        }
        DocValue::UnsignedLong(v) => match i64::try_from(v) {
            Ok(small) => Ok(DefValue::from_i64(small)),
            Err(_) => arena.alloc_str(&v.to_string()),
        },
        DocValue::Float(v) => Ok(DefValue::from_f64(f64::from(v))),
        DocValue::Double(v) => Ok(DefValue::from_f64(v)),
        DocValue::Boolean(v) => Ok(DefValue::from_bool(v)),
        DocValue::Keyword(text) => {
            let owned = text.to_owned();
            arena.alloc_str(&owned)
        }
        DocValue::Binary(_) => Err(ScriptError::TypeError),
        DocValue::GeoPoint(point) => make_geo(arena, point),
    }
}

fn doc_field_size(runtime: &Tier1Runtime<'_, '_>, field: &str) -> Result<usize, ScriptError> {
    match runtime.inputs.doc_values {
        Some(provider) => {
            let view = ScriptDocValues::new(provider, field, runtime.security())?;
            Ok(view.size())
        }
        None => Ok(0),
    }
}

fn doc_field_value(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    field: &str,
) -> Result<DefValue, ScriptError> {
    let Some(provider) = runtime.inputs.doc_values else {
        return Err(ScriptError::IllegalStateMessage(
            crate::doc_values_bridge::EMPTY_FIELD_MESSAGE.to_owned(),
        ));
    };
    let view = ScriptDocValues::new(provider, field, runtime.security())?;
    let value = view.value()?;
    // Convert before mutating the arena where possible.
    match value {
        DocValue::Keyword(text) => {
            let owned = text.to_owned();
            arena.alloc_str(&owned)
        }
        other => doc_value_to_def(arena, other),
    }
}

fn doc_field_values(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    field: &str,
) -> Result<DefValue, ScriptError> {
    let values: Vec<DocValue<'_>> = match runtime.inputs.doc_values {
        Some(provider) => {
            let view = ScriptDocValues::new(provider, field, runtime.security())?;
            view.to_vec()
        }
        None => Vec::new(),
    };
    let list = arena.alloc_list()?;
    let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    for value in values {
        let def = match value {
            DocValue::Keyword(text) => {
                let owned = text.to_owned();
                arena.alloc_str(&owned)?
            }
            other => {
                // Keyword is handled above; remaining variants borrow no arena.
                match other {
                    DocValue::Int(v) => DefValue::from_i32(v),
                    DocValue::Long(v) | DocValue::DateMillis(v) | DocValue::DateNanos(v) => {
                        DefValue::from_i64(v)
                    }
                    DocValue::UnsignedLong(v) => match i64::try_from(v) {
                        Ok(small) => DefValue::from_i64(small),
                        Err(_) => arena.alloc_str(&v.to_string())?,
                    },
                    DocValue::Float(v) => DefValue::from_f64(f64::from(v)),
                    DocValue::Double(v) => DefValue::from_f64(v),
                    DocValue::Boolean(v) => DefValue::from_bool(v),
                    DocValue::GeoPoint(point) => make_geo(arena, point)?,
                    DocValue::Keyword(_) => unreachable!(),
                    DocValue::Binary(_) => return Err(ScriptError::TypeError),
                }
            }
        };
        arena.list_push(handle, def)?;
    }
    Ok(list)
}

// ---------------------------------------------------------------------------
// Member/index access
// ---------------------------------------------------------------------------

fn get_member_impl(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    object: DefValue,
    name: &str,
) -> Result<DefValue, ScriptError> {
    if is_null_value(object) {
        return Err(ScriptError::NullPointer);
    }
    if object.tag == RT_TAG_DOC_FIELD {
        let field = doc_field_name(arena, object)?;
        return match name {
            "value" => doc_field_value(arena, runtime, &field),
            "values" => doc_field_values(arena, runtime, &field),
            "empty" => {
                let size = doc_field_size(runtime, &field)?;
                Ok(DefValue::from_bool(size == 0))
            }
            _ => Err(ScriptError::NotInTier1(format!("DocValues.{name}"))),
        };
    }
    if object.tag == RT_TAG_GEO {
        let point = geo_parts(arena, object)?;
        return match name {
            "lat" => Ok(DefValue::from_f64(point.lat)),
            "lon" => Ok(DefValue::from_f64(point.lon)),
            _ => Err(ScriptError::NotInTier1(format!("GeoPoint.{name}"))),
        };
    }
    if object.tag == RT_TAG_EXCEPTION {
        let (kind, message) = exception_parts(arena, object)?;
        return match name {
            "message" | "localizedMessage" => arena.alloc_str(&message),
            "kind" => arena.alloc_str(&kind),
            _ => Err(ScriptError::TypeError),
        };
    }
    if is_tag(object, ValueTag::Map) {
        let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let key = arena.alloc_str(name)?;
        let value = arena.map_get(handle, &key);
        return Ok(value.unwrap_or_else(DefValue::null));
    }
    // `Map.entrySet()` entries are `[key, value]` pairs.
    if is_tag(object, ValueTag::List) && matches!(name, "key" | "value") {
        let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        return arena
            .map_entry_part(handle, u32::from(name == "value"))
            .ok_or(ScriptError::TypeError);
    }
    Err(ScriptError::TypeError)
}

/// `extern "C"` helper: read a member from a boxed value.
pub(crate) extern "C" fn helper_get_member(
    ctx_ptr: *mut ScriptVmCtx,
    tag: u64,
    payload: u64,
    name_cid: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Ok(name) = runtime.constant_str(name_cid).map(str::to_owned) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            get_member_impl(arena, runtime, DefValue::from_parts(tag, payload), &name)
        };
        finish_value(ctx, result)
    })
}

fn set_member_impl(
    arena: &mut ScriptArena,
    object: DefValue,
    name: &str,
    value: DefValue,
) -> Result<(), ScriptError> {
    if is_null_value(object) {
        return Err(ScriptError::NullPointer);
    }
    if is_tag(object, ValueTag::Map) {
        let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let key = arena.alloc_str(name)?;
        arena.map_insert(handle, key, value)?;
        return Ok(());
    }
    Err(ScriptError::TypeError)
}

/// `extern "C"` helper: write a member on a boxed value.
pub(crate) extern "C" fn helper_set_member(
    ctx_ptr: *mut ScriptVmCtx,
    tag: u64,
    payload: u64,
    name_cid: u32,
    value_tag: u64,
    value_payload: u64,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Ok(name) = runtime.constant_str(name_cid).map(str::to_owned) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            set_member_impl(
                arena,
                DefValue::from_parts(tag, payload),
                &name,
                DefValue::from_parts(value_tag, value_payload),
            )
        };
        match result {
            Ok(()) => SCRIPT_OK,
            Err(err) => ctx.set_error(err),
        }
    })
}

fn get_index_impl(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    object: DefValue,
    index: DefValue,
) -> Result<DefValue, ScriptError> {
    if is_null_value(object) {
        return Err(ScriptError::NullPointer);
    }
    if object.tag == RT_TAG_DOC_ROOT {
        if is_null_value(index) {
            return Err(ScriptError::NullPointer);
        }
        if !is_tag(index, ValueTag::Str) {
            return Err(ScriptError::TypeError);
        }
        if index.as_chunk_ref().is_none() {
            return Err(ScriptError::IllegalState);
        }
        return Ok(DefValue::from_parts(RT_TAG_DOC_FIELD, index.payload));
    }
    if object.tag == RT_TAG_DOC_FIELD {
        return invoke_doc_field_method(arena, runtime, object, "get", &[index]);
    }
    match object.tag {
        x if x == ValueTag::List as u64 => {
            let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let idx = crate::vm::item_index(arena, handle, to_i32(index)?)
                .ok_or(ScriptError::IndexOutOfBounds)?;
            arena
                .list_get(handle, idx)
                .ok_or(ScriptError::IndexOutOfBounds)
        }
        x if x == ValueTag::Map as u64 => {
            let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let key = index;
            Ok(arena.map_get(handle, &key).unwrap_or_else(DefValue::null))
        }
        x if x == ValueTag::Str as u64 => {
            let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let text = arena
                .get_str(handle)
                .ok_or(ScriptError::IllegalState)?
                .to_owned();
            let idx = to_i32(index)?;
            if idx < 0 {
                return Err(ScriptError::IndexOutOfBounds);
            }
            let string = PainlessString::new(&text);
            let code = string.char_at(idx as usize)?;
            Ok(DefValue::from_i32(i32::from(code)))
        }
        _ => Err(ScriptError::TypeError),
    }
}

/// `extern "C"` helper: read an index from a boxed value.
pub(crate) extern "C" fn helper_get_index(
    ctx_ptr: *mut ScriptVmCtx,
    object_tag: u64,
    object_payload: u64,
    index_tag: u64,
    index_payload: u64,
) -> i32 {
    run_arena_helper(ctx_ptr, |runtime, arena| {
        get_index_impl(
            arena,
            runtime,
            DefValue::from_parts(object_tag, object_payload),
            DefValue::from_parts(index_tag, index_payload),
        )
    })
}

fn set_index_impl(
    arena: &mut ScriptArena,
    object: DefValue,
    index: DefValue,
    value: DefValue,
) -> Result<(), ScriptError> {
    if is_null_value(object) {
        return Err(ScriptError::NullPointer);
    }
    match object.tag {
        x if x == ValueTag::List as u64 => {
            let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let idx = crate::vm::item_index(arena, handle, to_i32(index)?)
                .ok_or(ScriptError::IndexOutOfBounds)?;
            arena.list_set(handle, idx, value)
        }
        x if x == ValueTag::Map as u64 => {
            let handle = object.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena.map_insert(handle, index, value)?;
            Ok(())
        }
        _ => Err(ScriptError::TypeError),
    }
}

/// `extern "C"` helper: write an index on a boxed value.
pub(crate) extern "C" fn helper_set_index(
    ctx_ptr: *mut ScriptVmCtx,
    object_tag: u64,
    object_payload: u64,
    index_tag: u64,
    index_payload: u64,
    value_tag: u64,
    value_payload: u64,
) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let result = {
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            set_index_impl(
                arena,
                DefValue::from_parts(object_tag, object_payload),
                DefValue::from_parts(index_tag, index_payload),
                DefValue::from_parts(value_tag, value_payload),
            )
        };
        match result {
            Ok(()) => SCRIPT_OK,
            Err(err) => ctx.set_error(err),
        }
    })
}

/// `extern "C"` helper: read `.length` from an array/list value.
pub(crate) extern "C" fn helper_array_length(
    ctx_ptr: *mut ScriptVmCtx,
    tag: u64,
    payload: u64,
) -> i32 {
    run_arena_helper(ctx_ptr, |_runtime, arena| {
        let value = DefValue::from_parts(tag, payload);
        if is_null_value(value) {
            return Err(ScriptError::NullPointer);
        }
        if !is_tag(value, ValueTag::List) {
            return Err(ScriptError::TypeError);
        }
        let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
        Ok(DefValue::from_i32(len as i32))
    })
}

// ---------------------------------------------------------------------------
// Iteration, instanceof, emit, throw
// ---------------------------------------------------------------------------

fn iter_items(arena: &mut ScriptArena, source: DefValue) -> Result<Vec<DefValue>, ScriptError> {
    if is_null_value(source) {
        return Err(ScriptError::NullPointer);
    }
    match source.tag {
        x if x == ValueTag::List as u64 => {
            let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
            let mut items = Vec::with_capacity(len as usize);
            for index in 0..len {
                items.push(
                    arena
                        .list_get(handle, index)
                        .ok_or(ScriptError::IllegalState)?,
                );
            }
            Ok(items)
        }
        x if x == ValueTag::Map as u64 => {
            let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            Ok(entries.into_iter().map(|(key, _)| key).collect())
        }
        x if x == ValueTag::Str as u64 => {
            let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let text = arena
                .get_str(handle)
                .ok_or(ScriptError::IllegalState)?
                .to_owned();
            Ok(text
                .encode_utf16()
                .map(|unit| DefValue::from_i32(i32::from(unit)))
                .collect())
        }
        _ => Err(ScriptError::TypeError),
    }
}

/// `extern "C"` helper: number of elements yielded by an iterable.
pub(crate) extern "C" fn helper_iter_len(ctx_ptr: *mut ScriptVmCtx, tag: u64, payload: u64) -> i32 {
    with_host(ctx_ptr, |ctx, _runtime| {
        let result = {
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            iter_items(arena, DefValue::from_parts(tag, payload))
                .map(|items| DefValue::from_i32(items.len() as i32))
        };
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: retrieve an element at an iteration index.
pub(crate) extern "C" fn helper_iter_get(
    ctx_ptr: *mut ScriptVmCtx,
    tag: u64,
    payload: u64,
    index: i32,
) -> i32 {
    run_arena_helper(ctx_ptr, |_runtime, arena| {
        if index < 0 {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let items = iter_items(arena, DefValue::from_parts(tag, payload))?;
        items
            .get(index as usize)
            .copied()
            .ok_or(ScriptError::IndexOutOfBounds)
    })
}

fn instance_of(arena: &ScriptArena, value: DefValue, type_name: &str) -> bool {
    if is_null_value(value) {
        return false;
    }
    let canonical = crate::allowlist::canonical_class_name(type_name).unwrap_or(type_name);
    match canonical {
        "String" | "CharSequence" => is_tag(value, ValueTag::Str),
        "List" | "ArrayList" | "Collection" => is_tag(value, ValueTag::List),
        "Set" | "HashSet" => is_tag(value, ValueTag::List),
        "Map.Entry" => {
            is_tag(value, ValueTag::List)
                && value
                    .as_chunk_ref()
                    .is_some_and(|entry| arena.list_len(entry) == Some(2))
        }
        "Map" | "HashMap" => is_tag(value, ValueTag::Map),
        "Integer" => is_tag(value, ValueTag::I32),
        "Long" => is_tag(value, ValueTag::I64),
        "Float" | "Double" => is_tag(value, ValueTag::F64),
        "Number" => is_numeric_value(value),
        "Boolean" => is_tag(value, ValueTag::Bool),
        "Pattern" => value.tag == RT_TAG_PATTERN || is_tag(value, ValueTag::Pattern),
        "GeoPoint" => value.tag == RT_TAG_GEO,
        "Object" | "def" => true,
        class if value.tag == RT_TAG_EXCEPTION => exception_parts(arena, value)
            .is_ok_and(|(kind, _)| crate::runtime_error::is_exception(&kind, class)),
        _ => false,
    }
}

/// `extern "C"` helper: runtime `instanceof` test.
pub(crate) extern "C" fn helper_instance_of(
    ctx_ptr: *mut ScriptVmCtx,
    tag: u64,
    payload: u64,
    type_cid: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Ok(type_name) = runtime.constant_str(type_cid).map(str::to_owned) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            Ok(DefValue::from_bool(instance_of(
                arena,
                DefValue::from_parts(tag, payload),
                &type_name,
            )))
        };
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: record a derived-field emit.
pub(crate) extern "C" fn helper_emit(ctx_ptr: *mut ScriptVmCtx, tag: u64, payload: u64) -> i32 {
    with_host(ctx_ptr, |_ctx, runtime| {
        runtime.emitted.push(DefValue::from_parts(tag, payload));
        SCRIPT_OK
    })
}

/// `extern "C"` helper: throw a user exception value.
pub(crate) extern "C" fn helper_throw(ctx_ptr: *mut ScriptVmCtx, tag: u64, payload: u64) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        runtime.pending_thrown = Some(DefValue::from_parts(tag, payload));
        ctx.set_error(ScriptError::UserThrown)
    })
}

fn is_uncatchable_error(err: &ScriptError) -> bool {
    matches!(
        err,
        ScriptError::NotInTier1(_)
            | ScriptError::FuelExhausted
            | ScriptError::Cancelled
            | ScriptError::CallDepthExceeded
            | ScriptError::MemoryLimitExceeded { .. }
            | ScriptError::Compile(_)
    )
}

/// `extern "C"` helper: convert a latched error/status into an exception value.
pub(crate) extern "C" fn helper_catch_error(ctx_ptr: *mut ScriptVmCtx, status: i32) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = (|| -> Result<DefValue, ScriptError> {
            if ctx.err.is_none() {
                ctx.set_error(error_from_code(status));
            }
            let err = ctx.err.clone().unwrap_or_else(|| error_from_code(status));
            if is_uncatchable_error(&err) {
                return Err(err);
            }
            if matches!(err, ScriptError::UserThrown)
                && let Some(thrown) = runtime.pending_thrown.take()
            {
                ctx.err = None;
                ctx.err_code = SCRIPT_OK;
                return Ok(thrown);
            }
            ctx.err = None;
            ctx.err_code = SCRIPT_OK;
            let Some(arena) = raw_arena(ctx) else {
                return Err(ScriptError::NullPointer);
            };
            let (kind, message) = err.caught();
            make_exception(arena, kind, &message)
        })();
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: allocate an array/list of `size` elements, each a zero with the tag
/// `fill`.
pub(crate) extern "C" fn helper_new_array_size(
    ctx_ptr: *mut ScriptVmCtx,
    size: i32,
    fill: i32,
) -> i32 {
    run_arena_helper(ctx_ptr, |_runtime, arena| {
        if size < 0 {
            return Err(ScriptError::IllegalArgument);
        }
        let length = usize::try_from(size).map_err(|_| ScriptError::IllegalArgument)?;
        if length > MAX_ARRAY_SIZE {
            return Err(ScriptError::IllegalArgumentMessage(format!(
                "array size {length} exceeds maximum {MAX_ARRAY_SIZE}"
            )));
        }
        let list = arena.alloc_list()?;
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for _ in 0..length {
            arena.list_push(
                handle,
                DefValue::from_parts(u64::from(fill.unsigned_abs()), 0),
            )?;
        }
        Ok(list)
    })
}

// ---------------------------------------------------------------------------
// Static/method call dispatch and constructors
// ---------------------------------------------------------------------------

fn arg_at(args: &[DefValue], index: usize) -> Result<DefValue, ScriptError> {
    args.get(index).copied().ok_or(ScriptError::IllegalArgument)
}

fn canonical(name: &str) -> &str {
    crate::allowlist::canonical_class_name(name).unwrap_or(name)
}

fn write_return_typed(
    arena: &mut ScriptArena,
    return_type: &crate::ir::PainlessType,
    value: DefValue,
) -> Result<DefValue, ScriptError> {
    use crate::ir::PainlessType;
    match return_type {
        PainlessType::Int => Ok(DefValue::from_i32(to_i32(value)?)),
        PainlessType::Byte | PainlessType::Short | PainlessType::Char => {
            Ok(DefValue::from_i32(to_i32(value)?))
        }
        PainlessType::Long => Ok(DefValue::from_i64(to_i64(value)?)),
        PainlessType::Float => {
            let number = to_f64(value)? as f32;
            Ok(DefValue::from_f64(f64::from(number)))
        }
        PainlessType::Double => Ok(DefValue::from_f64(to_f64(value)?)),
        PainlessType::Boolean => Ok(DefValue::from_bool(to_bool(value)?)),
        PainlessType::Void => {
            let _ = arena;
            Ok(DefValue::null())
        }
        _ => Ok(value),
    }
}

/// The first static method of the call sites that this runtime does not have, or method of a
/// receiver whose class is known. The names are tried with sample values, so the list of what is
/// there stays in one place: the functions below.
pub(crate) fn unknown_member(sites: &[CallSite]) -> Option<String> {
    if sites.is_empty() {
        return None;
    }
    let mut arena = ScriptArena::with_default_limits();
    let inputs = Tier0Inputs::new();
    let runtime = Tier1Runtime::new(&[], &[], &inputs);
    sites
        .iter()
        .find(|site| {
            let Ok(samples) = sample_values(&mut arena) else {
                return true;
            };
            let [number, text, list, map, truth] = samples;
            if site.is_static {
                return samples.iter().any(|sample| {
                    let args = vec![*sample; site.arity];
                    is_unknown(&invoke_static(&mut arena, &runtime, site, &args))
                });
            }
            let receiver = match canonical(&site.owner) {
                "String" => text,
                "List" | "ArrayList" | "Collection" | "Set" | "HashSet" => list,
                "Map" | "HashMap" => map,
                "Integer" | "Long" | "Float" | "Double" | "Number" => number,
                "Boolean" => truth,
                _ => return false,
            };
            let args = vec![number; site.arity];
            is_unknown(&invoke_method(&mut arena, &runtime, site, receiver, &args))
        })
        .map(|site| format!("{}.{}", site.owner, site.method))
}

pub(crate) fn knows_constructor(name: &str) -> bool {
    let mut arena = ScriptArena::with_default_limits();
    !is_unknown(&invoke_constructor(&mut arena, name, &[]))
}

fn is_unknown(result: &Result<DefValue, ScriptError>) -> bool {
    matches!(result, Err(ScriptError::NotInTier1(_)))
}

fn sample_values(arena: &mut ScriptArena) -> Result<[DefValue; 5], ScriptError> {
    Ok([
        DefValue::from_i32(1),
        arena.alloc_str("1")?,
        arena.alloc_list()?,
        arena.alloc_map()?,
        DefValue::from_bool(true),
    ])
}

fn invoke_static(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    site: &CallSite,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let owner = canonical(&site.owner).to_owned();
    let name = site.method.as_str();
    let result: DefValue = match owner.as_str() {
        "Math" => eval_math_static(arena, name, &site.return_type, args)?,
        "System" => DefValue::from_i64(crate::system_clock::read(name)?),
        "Character" => eval_character_static(arena, name, args)?,
        "Integer" => eval_integer_static(arena, name, args)?,
        "Long" => eval_long_static(arena, name, args)?,
        "Float" => eval_float_static(arena, name, args)?,
        "Double" => eval_double_static(arena, name, args)?,
        "Boolean" => eval_boolean_static(arena, name, args)?,
        "String" => eval_string_static(arena, name, args)?,
        "Objects" => eval_objects_static(arena, name, args)?,
        "Arrays" => eval_arrays_static(arena, name, args)?,
        "Collections" => eval_collections_static(arena, name, args)?,
        "ScoreHelpers" => eval_score_helper_static(name, args)?,
        _ => {
            let _ = runtime;
            return Err(ScriptError::NotInTier1(format!(
                "unsupported static method {owner}.{name}"
            )));
        }
    };
    write_return_typed(arena, &site.return_type, result)
}

fn eval_score_helper_static(name: &str, args: &[DefValue]) -> Result<DefValue, ScriptError> {
    let value = match name {
        "decayNumericLinear" => {
            let origin = to_f64(arg_at(args, 0)?)?;
            let scale = to_f64(arg_at(args, 1)?)?;
            let offset = to_f64(arg_at(args, 2)?)?;
            let decay = to_f64(arg_at(args, 3)?)?;
            let doc_value = to_f64(arg_at(args, 4)?)?;
            let diff = (doc_value - origin).abs();
            if diff <= offset {
                1.0
            } else {
                let slope = (decay - 1.0) / scale;
                (1.0 + slope * (diff - offset)).max(0.0)
            }
        }
        "decayNumericExp" => {
            let origin = to_f64(arg_at(args, 0)?)?;
            let scale = to_f64(arg_at(args, 1)?)?;
            let offset = to_f64(arg_at(args, 2)?)?;
            let decay = to_f64(arg_at(args, 3)?)?;
            let doc_value = to_f64(arg_at(args, 4)?)?;
            let diff = (doc_value - origin).abs();
            if diff <= offset {
                1.0
            } else {
                let lambda = decay.ln() / scale;
                (lambda * (diff - offset)).exp()
            }
        }
        "decayNumericGauss" => {
            let origin = to_f64(arg_at(args, 0)?)?;
            let scale = to_f64(arg_at(args, 1)?)?;
            let offset = to_f64(arg_at(args, 2)?)?;
            let decay = to_f64(arg_at(args, 3)?)?;
            let doc_value = to_f64(arg_at(args, 4)?)?;
            let diff = (doc_value - origin).abs();
            if diff <= offset {
                1.0
            } else {
                let dist = diff - offset;
                let sigma_sq = -(scale * scale) / (2.0 * decay.ln());
                (-(dist * dist) / (2.0 * sigma_sq)).exp()
            }
        }
        "sigmoid" => {
            let val = to_f64(arg_at(args, 0)?)?;
            let k = to_f64(arg_at(args, 1)?)?;
            let a = to_f64(arg_at(args, 2)?)?;
            let val_a = val.powf(a);
            val_a / (k.powf(a) + val_a)
        }
        "saturation" => {
            let val = to_f64(arg_at(args, 0)?)?;
            let k = to_f64(arg_at(args, 1)?)?;
            val / (k + val)
        }
        _ => {
            return Err(ScriptError::NotInTier1(format!(
                "unsupported score helper '{name}'"
            )));
        }
    };
    Ok(DefValue::from_f64(value))
}

fn eval_math_static(
    arena: &mut ScriptArena,
    name: &str,
    return_type: &crate::ir::PainlessType,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    use crate::ir::PainlessType;
    match name {
        "abs" => {
            let value = arg_at(args, 0)?;
            if value.tag() == ValueTag::F64 {
                return Ok(DefValue::from_f64(Math::abs_f64(to_f64(value)?)));
            }
            match return_type {
                PainlessType::Int => Ok(DefValue::from_i32(Math::abs_i32(to_i32(value)?))),
                PainlessType::Long => Ok(DefValue::from_i64(Math::abs_i64(to_i64(value)?))),
                PainlessType::Float => Ok(DefValue::from_f64(f64::from(Math::abs_f32(
                    to_f64(value)? as f32,
                )))),
                _ => Ok(DefValue::from_f64(Math::abs_f64(to_f64(value)?))),
            }
        }
        "min" | "max" => {
            let a = arg_at(args, 0)?;
            let b = arg_at(args, 1)?;
            let is_min = name == "min";
            if a.tag() == ValueTag::F64 || b.tag() == ValueTag::F64 {
                let a = to_f64(a)?;
                let b = to_f64(b)?;
                return Ok(DefValue::from_f64(if is_min {
                    Math::min_f64(a, b)
                } else {
                    Math::max_f64(a, b)
                }));
            }
            match return_type {
                PainlessType::Int => {
                    let a = to_i32(a)?;
                    let b = to_i32(b)?;
                    Ok(DefValue::from_i32(if is_min {
                        Math::min_i32(a, b)
                    } else {
                        Math::max_i32(a, b)
                    }))
                }
                PainlessType::Long => {
                    let a = to_i64(a)?;
                    let b = to_i64(b)?;
                    Ok(DefValue::from_i64(if is_min {
                        Math::min_i64(a, b)
                    } else {
                        Math::max_i64(a, b)
                    }))
                }
                PainlessType::Float => {
                    let a = to_f64(a)? as f32;
                    let b = to_f64(b)? as f32;
                    Ok(DefValue::from_f64(f64::from(if is_min {
                        Math::min_f32(a, b)
                    } else {
                        Math::max_f32(a, b)
                    })))
                }
                _ => {
                    let a = to_f64(a)?;
                    let b = to_f64(b)?;
                    Ok(DefValue::from_f64(if is_min {
                        Math::min_f64(a, b)
                    } else {
                        Math::max_f64(a, b)
                    }))
                }
            }
        }
        "sqrt" => Ok(DefValue::from_f64(Math::sqrt(to_f64(arg_at(args, 0)?)?))),
        "cbrt" => Ok(DefValue::from_f64(Math::cbrt(to_f64(arg_at(args, 0)?)?))),
        "pow" => Ok(DefValue::from_f64(Math::pow(
            to_f64(arg_at(args, 0)?)?,
            to_f64(arg_at(args, 1)?)?,
        ))),
        "exp" => Ok(DefValue::from_f64(Math::exp(to_f64(arg_at(args, 0)?)?))),
        "expm1" => Ok(DefValue::from_f64(Math::expm1(to_f64(arg_at(args, 0)?)?))),
        "log" => Ok(DefValue::from_f64(Math::log(to_f64(arg_at(args, 0)?)?))),
        "log10" => Ok(DefValue::from_f64(Math::log10(to_f64(arg_at(args, 0)?)?))),
        "log1p" => Ok(DefValue::from_f64(Math::log1p(to_f64(arg_at(args, 0)?)?))),
        "floor" => Ok(DefValue::from_f64(Math::floor(to_f64(arg_at(args, 0)?)?))),
        "ceil" => Ok(DefValue::from_f64(Math::ceil(to_f64(arg_at(args, 0)?)?))),
        "rint" => Ok(DefValue::from_f64(Math::rint(to_f64(arg_at(args, 0)?)?))),
        "round" => match return_type {
            PainlessType::Int => Ok(DefValue::from_i32(Math::round_f32(
                to_f64(arg_at(args, 0)?)? as f32,
            ))),
            _ => Ok(DefValue::from_i64(Math::round_f64(to_f64(arg_at(
                args, 0,
            )?)?))),
        },
        "random" => Ok(DefValue::from_f64(next_random_f64())),
        "sin" => Ok(DefValue::from_f64(Math::sin(to_f64(arg_at(args, 0)?)?))),
        "cos" => Ok(DefValue::from_f64(Math::cos(to_f64(arg_at(args, 0)?)?))),
        "tan" => Ok(DefValue::from_f64(Math::tan(to_f64(arg_at(args, 0)?)?))),
        "asin" => Ok(DefValue::from_f64(Math::asin(to_f64(arg_at(args, 0)?)?))),
        "acos" => Ok(DefValue::from_f64(Math::acos(to_f64(arg_at(args, 0)?)?))),
        "atan" => Ok(DefValue::from_f64(Math::atan(to_f64(arg_at(args, 0)?)?))),
        "atan2" => Ok(DefValue::from_f64(Math::atan2(
            to_f64(arg_at(args, 0)?)?,
            to_f64(arg_at(args, 1)?)?,
        ))),
        "sinh" => Ok(DefValue::from_f64(Math::sinh(to_f64(arg_at(args, 0)?)?))),
        "cosh" => Ok(DefValue::from_f64(Math::cosh(to_f64(arg_at(args, 0)?)?))),
        "tanh" => Ok(DefValue::from_f64(Math::tanh(to_f64(arg_at(args, 0)?)?))),
        "hypot" => Ok(DefValue::from_f64(Math::hypot(
            to_f64(arg_at(args, 0)?)?,
            to_f64(arg_at(args, 1)?)?,
        ))),
        "signum" => Ok(DefValue::from_f64(Math::signum(to_f64(arg_at(args, 0)?)?))),
        "toDegrees" => Ok(DefValue::from_f64(Math::to_degrees(to_f64(arg_at(
            args, 0,
        )?)?))),
        "toRadians" => Ok(DefValue::from_f64(Math::to_radians(to_f64(arg_at(
            args, 0,
        )?)?))),
        "floorDiv" => Ok(DefValue::from_i32(Math::floor_div_i32(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        )?)),
        "floorMod" => Ok(DefValue::from_i32(Math::floor_mod_i32(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        )?)),
        "copySign" => Ok(DefValue::from_f64(Math::copy_sign(
            to_f64(arg_at(args, 0)?)?,
            to_f64(arg_at(args, 1)?)?,
        ))),
        "ulp" => Ok(DefValue::from_f64(Math::ulp(to_f64(arg_at(args, 0)?)?))),
        "addExact" => Ok(DefValue::from_i32(Math::add_exact_i32(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        )?)),
        "subtractExact" => Ok(DefValue::from_i32(Math::subtract_exact_i32(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        )?)),
        "multiplyExact" => Ok(DefValue::from_i32(Math::multiply_exact_i32(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        )?)),
        "toIntExact" => Ok(DefValue::from_i32(Math::to_int_exact(to_i64(arg_at(
            args, 0,
        )?)?)?)),
        _ => {
            let _ = arena;
            Err(ScriptError::NotInTier1(format!("unsupported Math.{name}")))
        }
    }
}

fn eval_character_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let a = to_i32(arg_at(args, 0)?)?;
    if args.len() == 1 {
        if let Some(b) = crate::character::bool_method(name, a) {
            return Ok(DefValue::from_bool(b));
        }
        if let Some(v) = crate::character::int_method_1(name, a) {
            return Ok(DefValue::from_i32(v));
        }
        return match name {
            "valueOf" => Ok(DefValue::from_i32(a & 0xFFFF)),
            "toString" => arena.alloc_str(&crate::character::char_to_string(a)),
            _ => Err(ScriptError::NotInTier1(format!(
                "unsupported static method Character.{name}"
            ))),
        };
    }
    let b = to_i32(arg_at(args, 1)?)?;
    if name == "isSurrogatePair" {
        return Ok(DefValue::from_bool(crate::character::is_surrogate_pair(
            a, b,
        )));
    }
    if let Some(v) = crate::character::int_method_2(name, a, b) {
        return Ok(DefValue::from_i32(v));
    }
    Err(ScriptError::NotInTier1(format!(
        "unsupported static method Character.{name}"
    )))
}

fn eval_integer_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "parseInt" | "decode" => {
            let text = string_from_def(arena, arg_at(args, 0)?)?;
            if name == "decode" {
                Ok(DefValue::from_i32(Integer::decode(&text)?))
            } else if args.len() >= 2 {
                let radix = to_i32(arg_at(args, 1)?)?;
                Ok(DefValue::from_i32(Integer::parse_int_radix(
                    &text,
                    radix as u32,
                )?))
            } else {
                Ok(DefValue::from_i32(Integer::parse_int(&text)?))
            }
        }
        "toString" => {
            let value = to_i32(arg_at(args, 0)?)?;
            if args.len() >= 2 {
                let radix = to_i32(arg_at(args, 1)?)?;
                let text = Integer::to_string_radix(value, radix as u32)?;
                Ok(arena.alloc_str(&text)?)
            } else {
                Ok(arena.alloc_str(&value.to_string())?)
            }
        }
        "toHexString" => {
            let value = to_i32(arg_at(args, 0)?)? as u32;
            Ok(arena.alloc_str(&format!("{value:x}"))?)
        }
        "toBinaryString" => {
            let value = to_i32(arg_at(args, 0)?)? as u32;
            Ok(arena.alloc_str(&format!("{value:b}"))?)
        }
        "compare" => Ok(DefValue::from_i32(Integer::compare(
            to_i32(arg_at(args, 0)?)?,
            to_i32(arg_at(args, 1)?)?,
        ))),
        "max" => Ok(DefValue::from_i32(
            to_i32(arg_at(args, 0)?)?.max(to_i32(arg_at(args, 1)?)?),
        )),
        "min" => Ok(DefValue::from_i32(
            to_i32(arg_at(args, 0)?)?.min(to_i32(arg_at(args, 1)?)?),
        )),
        "valueOf" => Ok(DefValue::from_i32(to_i32(arg_at(args, 0)?)?)),
        "sum" => Ok(DefValue::from_i32(
            to_i32(arg_at(args, 0)?)?.wrapping_add(to_i32(arg_at(args, 1)?)?),
        )),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Integer.{name}"
        ))),
    }
}

fn eval_long_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "parseLong" => {
            let text = string_from_def(arena, arg_at(args, 0)?)?;
            if args.len() >= 2 {
                let radix = to_i32(arg_at(args, 1)?)?;
                Ok(DefValue::from_i64(Long::parse_long_radix(
                    &text,
                    radix as u32,
                )?))
            } else {
                Ok(DefValue::from_i64(Long::parse_long(&text)?))
            }
        }
        "toString" => {
            let value = to_i64(arg_at(args, 0)?)?;
            if args.len() >= 2 {
                let radix = to_i32(arg_at(args, 1)?)?;
                let text = Long::to_string_radix(value, radix as u32)?;
                Ok(arena.alloc_str(&text)?)
            } else {
                Ok(arena.alloc_str(&value.to_string())?)
            }
        }
        "toHexString" => {
            let value = to_i64(arg_at(args, 0)?)? as u64;
            Ok(arena.alloc_str(&format!("{value:x}"))?)
        }
        "compare" => Ok(DefValue::from_i32(Long::compare(
            to_i64(arg_at(args, 0)?)?,
            to_i64(arg_at(args, 1)?)?,
        ))),
        "max" => Ok(DefValue::from_i64(
            to_i64(arg_at(args, 0)?)?.max(to_i64(arg_at(args, 1)?)?),
        )),
        "min" => Ok(DefValue::from_i64(
            to_i64(arg_at(args, 0)?)?.min(to_i64(arg_at(args, 1)?)?),
        )),
        "valueOf" => Ok(DefValue::from_i64(to_i64(arg_at(args, 0)?)?)),
        _ => Err(ScriptError::NotInTier1(format!("unsupported Long.{name}"))),
    }
}

fn eval_float_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "parseFloat" => {
            let text = string_from_def(arena, arg_at(args, 0)?)?;
            let value = Float::parse_float(&text)?;
            Ok(DefValue::from_f64(f64::from(value)))
        }
        "toString" => {
            let value = to_f64(arg_at(args, 0)?)? as f32;
            let text = Float::to_string(value);
            Ok(arena.alloc_str(&text)?)
        }
        "isNaN" => {
            let value = to_f64(arg_at(args, 0)?)? as f32;
            Ok(DefValue::from_bool(Float::is_nan(value)))
        }
        "isInfinite" => {
            let value = to_f64(arg_at(args, 0)?)? as f32;
            Ok(DefValue::from_bool(Float::is_infinite(value)))
        }
        "valueOf" => Ok(DefValue::from_f64(f64::from(
            to_f64(arg_at(args, 0)?)? as f32
        ))),
        _ => Err(ScriptError::NotInTier1(format!("unsupported Float.{name}"))),
    }
}

fn eval_double_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "parseDouble" => {
            let text = string_from_def(arena, arg_at(args, 0)?)?;
            Ok(DefValue::from_f64(Double::parse_double(&text)?))
        }
        "toString" => {
            let value = to_f64(arg_at(args, 0)?)?;
            let text = Double::to_string(value);
            Ok(arena.alloc_str(&text)?)
        }
        "isNaN" => Ok(DefValue::from_bool(Double::is_nan(to_f64(arg_at(
            args, 0,
        )?)?))),
        "isInfinite" => Ok(DefValue::from_bool(Double::is_infinite(to_f64(arg_at(
            args, 0,
        )?)?))),
        "valueOf" => Ok(DefValue::from_f64(to_f64(arg_at(args, 0)?)?)),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Double.{name}"
        ))),
    }
}

fn eval_boolean_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "parseBoolean" => {
            let text = stringify_def(arena, arg_at(args, 0)?)?;
            Ok(DefValue::from_bool(Boolean::parse_boolean(&text)))
        }
        "toString" => {
            let value = to_bool(arg_at(args, 0)?)?;
            Ok(arena.alloc_str(&value.to_string())?)
        }
        "valueOf" => Ok(DefValue::from_bool(to_bool(arg_at(args, 0)?)?)),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Boolean.{name}"
        ))),
    }
}

fn eval_string_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "valueOf" => {
            let text = stringify_def(arena, arg_at(args, 0)?)?;
            Ok(arena.alloc_str(&text)?)
        }
        "format" => {
            let template = string_from_def(arena, arg_at(args, 0)?)?;
            let formatted = format_java_template(arena, &template, &args[1..])?;
            Ok(arena.alloc_str(&formatted)?)
        }
        "join" => {
            let delimiter = string_from_def(arena, arg_at(args, 0)?)?;
            let items = args[1..]
                .iter()
                .map(|v| stringify_def(arena, *v))
                .collect::<Result<Vec<_>, _>>()?;
            let joined = items.join(&delimiter);
            Ok(arena.alloc_str(&joined)?)
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported String.{name}"
        ))),
    }
}

fn eval_objects_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            arg_at(args, 0)?,
            arg_at(args, 1)?,
        )?)),
        "isNull" => Ok(DefValue::from_bool(is_null_value(arg_at(args, 0)?))),
        "nonNull" => Ok(DefValue::from_bool(!is_null_value(arg_at(args, 0)?))),
        "toString" => {
            let value = arg_at(args, 0)?;
            if is_null_value(value) {
                Ok(arena.alloc_str(&stringify_def(arena, arg_at(args, 1)?)?)?)
            } else {
                let text = stringify_def(arena, value)?;
                Ok(arena.alloc_str(&text)?)
            }
        }
        "requireNonNull" => {
            let value = arg_at(args, 0)?;
            if is_null_value(value) && args.len() > 1 {
                Err(ScriptError::NotInTier1(
                    "unsupported message of requireNonNull".to_owned(),
                ))
            } else if is_null_value(value) {
                Err(ScriptError::NullPointer)
            } else {
                Ok(value)
            }
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Objects.{name}"
        ))),
    }
}

fn list_items(arena: &ScriptArena, value: DefValue) -> Result<Vec<DefValue>, ScriptError> {
    if is_null_value(value) {
        return Err(ScriptError::NullPointer);
    }
    if !is_tag(value, ValueTag::List) {
        return Err(ScriptError::TypeError);
    }
    let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
    let mut items = Vec::with_capacity(len as usize);
    for index in 0..len {
        items.push(
            arena
                .list_get(handle, index)
                .ok_or(ScriptError::IllegalState)?,
        );
    }
    Ok(items)
}

fn eval_arrays_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "asList" => {
            let items = iter_items(arena, arg_at(args, 0)?)?;
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for item in items {
                arena.list_push(handle, item)?;
            }
            Ok(list)
        }
        "equals" => {
            let left = list_items(arena, arg_at(args, 0)?)?;
            let right = list_items(arena, arg_at(args, 1)?)?;
            if left.len() != right.len() {
                return Ok(DefValue::from_bool(false));
            }
            for (a, b) in left.iter().zip(&right) {
                if !structural_eq(arena, *a, *b)? {
                    return Ok(DefValue::from_bool(false));
                }
            }
            Ok(DefValue::from_bool(true))
        }
        "copyOf" => {
            let items = list_items(arena, arg_at(args, 0)?)?;
            let length = to_i32(arg_at(args, 1)?)?;
            if length < 0 {
                return Err(ScriptError::IllegalArgument);
            }
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for index in 0..length {
                let item = items
                    .get(index as usize)
                    .copied()
                    .unwrap_or_else(DefValue::null);
                arena.list_push(handle, item)?;
            }
            Ok(list)
        }
        "sort" => {
            let value = arg_at(args, 0)?;
            let mut items = list_items(arena, value)?;
            items.sort_by(|a, b| compare_def_values(a, b, arena).unwrap_or(Ordering::Equal));
            rewrite_list(arena, value, &items)?;
            Ok(DefValue::null())
        }
        "fill" => {
            let value = arg_at(args, 0)?;
            let fill_value = arg_at(args, 1)?;
            let len = list_items(arena, value)?.len();
            let items = vec![fill_value; len];
            rewrite_list(arena, value, &items)?;
            Ok(DefValue::null())
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Arrays.{name}"
        ))),
    }
}

fn eval_collections_static(
    arena: &mut ScriptArena,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "emptyList" | "emptySet" => arena.alloc_list(),
        "emptyMap" => arena.alloc_map(),
        "singletonList" | "singletonSet" => {
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena.list_push(handle, arg_at(args, 0)?)?;
            Ok(list)
        }
        "singletonMap" => {
            let map = arena.alloc_map()?;
            let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena.map_insert(handle, arg_at(args, 0)?, arg_at(args, 1)?)?;
            Ok(map)
        }
        "sort" => {
            let value = arg_at(args, 0)?;
            let mut items = list_items(arena, value)?;
            items.sort_by(|a, b| compare_def_values(a, b, arena).unwrap_or(Ordering::Equal));
            rewrite_list(arena, value, &items)?;
            Ok(DefValue::null())
        }
        "reverse" => {
            let value = arg_at(args, 0)?;
            let mut items = list_items(arena, value)?;
            items.reverse();
            rewrite_list(arena, value, &items)?;
            Ok(DefValue::null())
        }
        "max" | "min" => {
            let value = arg_at(args, 0)?;
            let items = list_items(arena, value)?;
            let mut best = item_selection(&items, name == "max", arena)?;
            if let Some(index) = items
                .iter()
                .position(|item| structural_eq(arena, *item, best).unwrap_or(false))
            {
                best = items[index];
            }
            Ok(best)
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Collections.{name}"
        ))),
    }
}

fn item_selection(
    items: &[DefValue],
    max: bool,
    arena: &ScriptArena,
) -> Result<DefValue, ScriptError> {
    let mut best = items.first().copied().ok_or(ScriptError::IllegalArgument)?;
    for item in &items[1..] {
        let ordering = compare_def_values(item, &best, arena)?;
        if (max && ordering == Ordering::Greater) || (!max && ordering == Ordering::Less) {
            best = *item;
        }
    }
    Ok(best)
}

fn next_random_f64() -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    static RANDOM_STATE: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let mut x = RANDOM_STATE.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (bits as f64) / ((1_u64 << 53) as f64)
}

fn format_java_template(
    arena: &mut ScriptArena,
    template: &str,
    args: &[DefValue],
) -> Result<String, ScriptError> {
    let mut values = Vec::new();
    for arg in args {
        if arg.tag() != ValueTag::List {
            values.push(format_arg(arena, *arg)?);
            continue;
        }
        let handle = arg.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
        arena.charge_native(len as usize * size_of::<FormatArg>())?;
        for index in 0..len {
            let item = arena
                .list_get(handle, index)
                .ok_or(ScriptError::IllegalState)?;
            values.push(format_arg(arena, item)?);
        }
    }
    let text = format_text(template, &values)?;
    arena.charge_native(text.len())?;
    Ok(text)
}

fn format_arg(arena: &mut ScriptArena, value: DefValue) -> Result<FormatArg, ScriptError> {
    let text = stringify_def(arena, value)?;
    arena.charge_native(text.len())?;
    let (class, shown) = match value.tag() {
        ValueTag::Null => ("null", FormatValue::Null),
        ValueTag::Bool => ("java.lang.Boolean", FormatValue::Bool(value.payload != 0)),
        ValueTag::I32 => (
            "java.lang.Integer",
            FormatValue::Int(i64::from(value.payload as i32), 32),
        ),
        ValueTag::I64 => ("java.lang.Long", FormatValue::Int(value.payload as i64, 64)),
        ValueTag::F64 => (
            "java.lang.Double",
            FormatValue::Real(f64::from_bits(value.payload)),
        ),
        ValueTag::Str => ("java.lang.String", FormatValue::Other),
        ValueTag::List => ("java.util.ArrayList", FormatValue::Other),
        ValueTag::Map => ("java.util.HashMap", FormatValue::Other),
        _ => ("java.lang.Object", FormatValue::Other),
    };
    Ok(FormatArg {
        value: shown,
        text,
        hash: hash_def(arena, value)?,
        class: class.to_owned(),
    })
}

/// `hashCode()` of a value.
fn hash_def(arena: &ScriptArena, value: DefValue) -> Result<i32, ScriptError> {
    let wide = |bits: u64| (bits ^ (bits >> 32)) as i32;
    Ok(match value.tag() {
        ValueTag::Bool => {
            if value.payload == 0 {
                1237
            } else {
                1231
            }
        }
        ValueTag::I64 => wide(value.payload),
        ValueTag::F64 if f64::from_bits(value.payload).is_nan() => 0x7ff8_0000,
        ValueTag::F64 => wide(value.payload),
        ValueTag::Str => string_from_def(arena, value)?
            .encode_utf16()
            .fold(0_i32, |hash, unit| {
                hash.wrapping_mul(31).wrapping_add(i32::from(unit))
            }),
        ValueTag::List => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let mut hash = 1_i32;
            for index in 0..arena.list_len(handle).ok_or(ScriptError::IllegalState)? {
                let item = arena
                    .list_get(handle, index)
                    .ok_or(ScriptError::IllegalState)?;
                hash = hash.wrapping_mul(31).wrapping_add(hash_def(arena, item)?);
            }
            hash
        }
        ValueTag::Map => {
            let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let mut hash = 0_i32;
            for (key, item) in arena.map_entries(handle).ok_or(ScriptError::IllegalState)? {
                hash = hash.wrapping_add(hash_def(arena, key)? ^ hash_def(arena, item)?);
            }
            hash
        }
        _ => value.payload as i32,
    })
}

fn invoke_method(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    site: &CallSite,
    receiver: DefValue,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    if is_null_value(receiver) {
        return Err(ScriptError::NullPointer);
    }
    let name = site.method.as_str();
    let owner = canonical(&site.owner);
    let result = if receiver.tag == RT_TAG_DOC_FIELD {
        invoke_doc_field_method(arena, runtime, receiver, name, args)?
    } else if receiver.tag == RT_TAG_GEO {
        invoke_geo_method(arena, receiver, name, args)?
    } else if receiver.tag == RT_TAG_EXCEPTION {
        invoke_exception_method(arena, receiver, name, args)?
    } else if is_tag(receiver, ValueTag::Str) {
        invoke_string_method(arena, receiver, name, args)?
    } else if is_tag(receiver, ValueTag::List)
        && matches!(
            owner,
            "List" | "ArrayList" | "Collection" | "Set" | "HashSet"
        )
    {
        if matches!(owner, "Set" | "HashSet") {
            invoke_set_method(arena, receiver, name, args)?
        } else {
            invoke_list_method(arena, receiver, name, args, &site.return_type)?
        }
    } else if is_tag(receiver, ValueTag::Map) && matches!(owner, "Map" | "HashMap") {
        invoke_map_method(arena, receiver, name, args)?
    } else if is_numeric_value(receiver)
        && matches!(owner, "Integer" | "Long" | "Float" | "Double" | "Number")
    {
        invoke_number_method(arena, receiver, name, args)?
    } else if is_tag(receiver, ValueTag::Bool) && matches!(owner, "Boolean") {
        invoke_boolean_method(arena, receiver, name, args)?
    } else if receiver.tag == RT_TAG_PATTERN || is_tag(receiver, ValueTag::Pattern) {
        invoke_pattern_method(arena, receiver, name, args)?
    } else {
        return Err(ScriptError::NotInTier1(format!(
            "unsupported method {}.{name}",
            site.owner
        )));
    };
    write_return_typed(arena, &site.return_type, result)
}

/// `extern "C"` helper: call an allowlisted static method.
pub(crate) extern "C" fn helper_call_static(
    ctx_ptr: *mut ScriptVmCtx,
    call_id: u32,
    args_ptr: *const u64,
    argc: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Some(raw) = raw_args(args_ptr, argc) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            let args: Vec<DefValue> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| DefValue::from_parts(pair[0], pair[1]))
                .collect();
            let Ok(site) = runtime.call_site(call_id) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            invoke_static(arena, runtime, site, &args)
        };
        finish_value(ctx, result)
    })
}

/// `extern "C"` helper: call an allowlisted instance method.
pub(crate) extern "C" fn helper_call_method(
    ctx_ptr: *mut ScriptVmCtx,
    call_id: u32,
    recv_tag: u64,
    recv_payload: u64,
    args_ptr: *const u64,
    argc: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Some(raw) = raw_args(args_ptr, argc) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            let args: Vec<DefValue> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| DefValue::from_parts(pair[0], pair[1]))
                .collect();
            let Ok(site) = runtime.call_site(call_id) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            invoke_method(
                arena,
                runtime,
                site,
                DefValue::from_parts(recv_tag, recv_payload),
                &args,
            )
        };
        finish_value(ctx, result)
    })
}

fn invoke_doc_field_method(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let field = doc_field_name(arena, receiver)?;
    match name {
        "size" => Ok(DefValue::from_i32(doc_field_size(runtime, &field)? as i32)),
        "isEmpty" => Ok(DefValue::from_bool(doc_field_size(runtime, &field)? == 0)),
        "getValue" => {
            if let Some(index) = args.first() {
                let idx = to_i32(*index)?;
                if idx < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let Some(provider) = runtime.inputs.doc_values else {
                    return Err(ScriptError::IndexOutOfBounds);
                };
                let view = ScriptDocValues::new(provider, &field, runtime.security())?;
                let value = view.get(idx as usize)?;
                doc_value_to_def(arena, value)
            } else {
                doc_field_value(arena, runtime, &field)
            }
        }
        "get" => {
            let idx = to_i32(arg_at(args, 0)?)?;
            if idx < 0 {
                return Err(ScriptError::IndexOutOfBounds);
            }
            let Some(provider) = runtime.inputs.doc_values else {
                return Err(ScriptError::IndexOutOfBounds);
            };
            let view = ScriptDocValues::new(provider, &field, runtime.security())?;
            let value = view.get(idx as usize)?;
            doc_value_to_def(arena, value)
        }
        "getValues" => doc_field_values(arena, runtime, &field),
        "contains" => {
            let candidate = arg_at(args, 0)?;
            let values = doc_field_values(arena, runtime, &field)?;
            let items = list_items(arena, values)?;
            for item in items {
                if structural_eq(arena, item, candidate)? {
                    return Ok(DefValue::from_bool(true));
                }
            }
            Ok(DefValue::from_bool(false))
        }
        "arcDistanceWithDefault" | "planeDistanceWithDefault"
            if doc_field_size(runtime, &field)? == 0 =>
        {
            Ok(DefValue::from_f64(to_f64(arg_at(args, 2)?)?))
        }
        "getLat"
        | "getLon"
        | "getLatitude"
        | "getLongitude"
        | "arcDistance"
        | "planeDistance"
        | "arcDistanceWithDefault"
        | "planeDistanceWithDefault" => {
            let point = doc_field_first_geo(arena, runtime, &field)?;
            invoke_geo_method(arena, point, name, args)
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported DocValues.{name}"
        ))),
    }
}

fn doc_field_first_geo(
    arena: &mut ScriptArena,
    runtime: &Tier1Runtime<'_, '_>,
    field: &str,
) -> Result<DefValue, ScriptError> {
    let value = doc_field_value(arena, runtime, field)?;
    if value.tag != RT_TAG_GEO {
        return Err(ScriptError::NotInTier1(
            "a geo method on another field".to_owned(),
        ));
    }
    Ok(value)
}

fn invoke_geo_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let point = geo_parts(arena, receiver)?;
    match name {
        "getLat" | "getLatitude" => Ok(DefValue::from_f64(point.lat)),
        "getLon" | "getLongitude" => Ok(DefValue::from_f64(point.lon)),
        "arcDistance" | "arcDistanceWithDefault" => {
            let lat = to_f64(arg_at(args, 0)?)?;
            let lon = to_f64(arg_at(args, 1)?)?;
            Ok(DefValue::from_f64(haversin_meters(
                point.lat, point.lon, lat, lon,
            )))
        }
        "planeDistance" | "planeDistanceWithDefault" => {
            let lat = to_f64(arg_at(args, 0)?)?;
            let lon = to_f64(arg_at(args, 1)?)?;
            Ok(DefValue::from_f64(plane_distance_meters(
                point.lat, point.lon, lat, lon,
            )))
        }
        "toString" => Ok(arena.alloc_str(&point.to_text())?),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported GeoPoint.{name}"
        ))),
    }
}

fn invoke_exception_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let (kind, message) = exception_parts(arena, receiver)?;
    match name {
        "getMessage" | "getLocalizedMessage" => Ok(arena.alloc_str(&message)?),
        "toString" => arena.alloc_str(&crate::vm::exception_text(&kind, &message)),
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            receiver,
            arg_at(args, 0)?,
        )?)),
        "hashCode" => Ok(DefValue::from_i32(hash_def(arena, receiver)?)),
        "getCause" => Ok(DefValue::null()),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Exception.{name}"
        ))),
    }
}

fn alloc_string_value(arena: &mut ScriptArena, text: &str) -> Result<DefValue, ScriptError> {
    arena.alloc_str(text)
}

fn string_arg(arena: &ScriptArena, args: &[DefValue], index: usize) -> Result<String, ScriptError> {
    let value = arg_at(args, index)?;
    if is_null_value(value) {
        return Err(ScriptError::NullPointer);
    }
    if !is_tag(value, ValueTag::Str) {
        return Err(ScriptError::TypeError);
    }
    let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    arena
        .get_str(handle)
        .map(str::to_owned)
        .ok_or(ScriptError::IllegalState)
}

fn invoke_string_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let text = string_from_def(arena, receiver)?;
    if name == "length" {
        return Ok(DefValue::from_i32(
            PainlessString::new(&text).length() as i32
        ));
    }
    if name == "charAt" {
        let string = PainlessString::new(&text);
        let index = to_i32(arg_at(args, 0)?)?;
        if index < 0 {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let code = string.char_at(index as usize)?;
        return Ok(DefValue::from_i32(i32::from(code)));
    }
    if name == "substring" {
        let string = PainlessString::new(&text);
        let start = to_i32(arg_at(args, 0)?)?;
        if start < 0 {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let result = if args.len() >= 2 {
            let end = to_i32(arg_at(args, 1)?)?;
            if end < start {
                return Err(ScriptError::IndexOutOfBounds);
            }
            string.substring_range(start as usize, end as usize)?
        } else {
            string.substring(start as usize)?
        };
        return alloc_string_value(arena, &result);
    }
    if name == "indexOf" {
        let string = PainlessString::new(&text);
        let from = if args.len() >= 2 {
            to_i32(arg_at(args, 1)?)? as i64
        } else {
            0
        };
        let needle = if args.is_empty() {
            String::new()
        } else if is_tag(arg_at(args, 0)?, ValueTag::Str) {
            string_arg(arena, args, 0)?
        } else {
            let code = to_i32(arg_at(args, 0)?)?;
            if let Some(ch) = char::from_u32(code as u32) {
                ch.to_string()
            } else {
                return Ok(DefValue::from_i32(-1));
            }
        };
        let position = string.index_of(&needle, from);
        return Ok(DefValue::from_i32(position as i32));
    }
    if name == "lastIndexOf" {
        let string = PainlessString::new(&text);
        let from = if args.len() >= 2 {
            to_i32(arg_at(args, 1)?)? as i64
        } else {
            string.length() as i64
        };
        let needle = if args.is_empty() {
            String::new()
        } else if is_tag(arg_at(args, 0)?, ValueTag::Str) {
            string_arg(arena, args, 0)?
        } else {
            let code = to_i32(arg_at(args, 0)?)?;
            match char::from_u32(code as u32) {
                Some(ch) => ch.to_string(),
                None => return Ok(DefValue::from_i32(-1)),
            }
        };
        return Ok(DefValue::from_i32(
            string.last_index_of(&needle, from) as i32
        ));
    }
    let string = PainlessString::new(&text);
    let result = match name {
        "isEmpty" => DefValue::from_bool(text.is_empty()),
        "length" => DefValue::from_i32(string.length() as i32),
        "contains" => {
            let needle = string_arg(arena, args, 0)?;
            DefValue::from_bool(string.contains(&needle))
        }
        "startsWith" => {
            let prefix = string_arg(arena, args, 0)?;
            let offset = if args.len() >= 2 {
                to_i32(arg_at(args, 1)?)? as usize
            } else {
                0
            };
            DefValue::from_bool(string.starts_with(&prefix, offset))
        }
        "endsWith" => {
            let suffix = string_arg(arena, args, 0)?;
            DefValue::from_bool(string.ends_with(&suffix))
        }
        "toUpperCase" => {
            let value = text.to_uppercase();
            alloc_string_value(arena, &value)?
        }
        "toLowerCase" => {
            let value = text.to_lowercase();
            alloc_string_value(arena, &value)?
        }
        "trim" => {
            let value = text.trim().to_owned();
            alloc_string_value(arena, &value)?
        }
        "repeat" => {
            let count = to_i32(arg_at(args, 0)?)?;
            if count < 0 {
                return Err(ScriptError::IllegalArgument);
            }
            let count = count as usize;
            let bytes = text
                .len()
                .checked_mul(count)
                .ok_or(ScriptError::StringTooLong)?;
            if bytes > arena.max_string_bytes() {
                return Err(ScriptError::StringTooLong);
            }
            let value = text.repeat(count);
            alloc_string_value(arena, &value)?
        }
        "replace" => {
            let target = string_arg(arena, args, 0)?;
            let replacement = string_arg(arena, args, 1)?;
            let value = text.replace(target.as_str(), &replacement);
            alloc_string_value(arena, &value)?
        }
        "replaceAll" => {
            let pattern = string_arg(arena, args, 0)?;
            let replacement = string_arg(arena, args, 1)?;
            let compiled = crate::regex_engine::cached_pattern(&pattern, 0)?;
            let value = string.replace_all(&compiled, &replacement)?;
            alloc_string_value(arena, &value)?
        }
        "replaceFirst" => {
            let pattern = string_arg(arena, args, 0)?;
            let replacement = string_arg(arena, args, 1)?;
            let compiled = crate::regex_engine::cached_pattern(&pattern, 0)?;
            let value = string.replace_first(&compiled, &replacement)?;
            alloc_string_value(arena, &value)?
        }
        "matches" => {
            let pattern = string_arg(arena, args, 0)?;
            let compiled = crate::regex_engine::cached_pattern(&pattern, 0)?;
            DefValue::from_bool(compiled.matcher(&text).matches()?)
        }
        "split" => {
            let pattern = string_arg(arena, args, 0)?;
            let limit = if args.len() >= 2 {
                to_i32(arg_at(args, 1)?)?
            } else {
                0
            };
            let compiled = crate::regex_engine::cached_pattern(&pattern, 0)?;
            let parts = string.split(&compiled, limit)?;
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for part in parts {
                let item = arena.alloc_str(&part)?;
                arena.list_push(handle, item)?;
            }
            list
        }
        "compareTo" => {
            let other = string_arg(arena, args, 0)?;
            let ordering = match text.as_str().cmp(other.as_str()) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            };
            DefValue::from_i32(ordering)
        }
        "compareToIgnoreCase" => {
            let other = string_arg(arena, args, 0)?;
            let ordering = match text.to_lowercase().cmp(&other.to_lowercase()) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            };
            DefValue::from_i32(ordering)
        }
        "equals" => {
            let other = arg_at(args, 0)?;
            let equal = is_tag(other, ValueTag::Str) && string_from_def(arena, other)? == text;
            DefValue::from_bool(equal)
        }
        "equalsIgnoreCase" => {
            let other = arg_at(args, 0)?;
            let equal = is_tag(other, ValueTag::Str)
                && string_from_def(arena, other)?.eq_ignore_ascii_case(&text);
            DefValue::from_bool(equal)
        }
        "toString" => alloc_string_value(arena, &text)?,
        "concat" => {
            let other = string_arg(arena, args, 0)?;
            let value = format!("{text}{other}");
            alloc_string_value(arena, &value)?
        }
        _ => {
            return Err(ScriptError::NotInTier1(format!(
                "unsupported String.{name}"
            )));
        }
    };
    Ok(result)
}

fn rewrite_list(
    arena: &mut ScriptArena,
    list: DefValue,
    items: &[DefValue],
) -> Result<(), ScriptError> {
    let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    let mut current = arena.list_len(handle).ok_or(ScriptError::IllegalState)? as usize;
    while current > items.len() {
        let _ = arena.list_pop(handle)?;
        current -= 1;
    }
    for (index, item) in items.iter().enumerate() {
        if index < current {
            arena.list_set(handle, index as u32, *item)?;
        } else {
            arena.list_push(handle, *item)?;
        }
    }
    Ok(())
}

fn invoke_list_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
    return_type: &crate::ir::PainlessType,
) -> Result<DefValue, ScriptError> {
    use crate::ir::PainlessType;
    let items = list_items(arena, receiver)?;
    match name {
        "size" => Ok(DefValue::from_i32(items.len() as i32)),
        "isEmpty" => Ok(DefValue::from_bool(items.is_empty())),
        "get" => {
            let index = to_i32(arg_at(args, 0)?)?;
            if index < 0 {
                return Err(ScriptError::IndexOutOfBounds);
            }
            items
                .get(index as usize)
                .copied()
                .ok_or(ScriptError::IndexOutOfBounds)
        }
        "set" => {
            let index = to_i32(arg_at(args, 0)?)?;
            if index < 0 || index as usize >= items.len() {
                return Err(ScriptError::IndexOutOfBounds);
            }
            let old = items[index as usize];
            let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena.list_set(handle, index as u32, arg_at(args, 1)?)?;
            Ok(old)
        }
        "add" => {
            if args.len() == 1 {
                let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                arena.list_push(handle, arg_at(args, 0)?)?;
                Ok(DefValue::from_bool(true))
            } else {
                let index = to_i32(arg_at(args, 0)?)?;
                if index < 0 || index as usize > items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let mut next = items.clone();
                next.insert(index as usize, arg_at(args, 1)?);
                rewrite_list(arena, receiver, &next)?;
                Ok(DefValue::null())
            }
        }
        "remove" => {
            if matches!(return_type, PainlessType::Boolean) {
                let target = arg_at(args, 0)?;
                if let Some(index) = items
                    .iter()
                    .position(|item| structural_eq(arena, *item, target).unwrap_or(false))
                {
                    let mut next = items.clone();
                    next.remove(index);
                    rewrite_list(arena, receiver, &next)?;
                    Ok(DefValue::from_bool(true))
                } else {
                    Ok(DefValue::from_bool(false))
                }
            } else {
                let index = to_i32(arg_at(args, 0)?)?;
                if index < 0 || index as usize >= items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let removed = items[index as usize];
                let mut next = items.clone();
                next.remove(index as usize);
                rewrite_list(arena, receiver, &next)?;
                Ok(removed)
            }
        }
        "contains" => {
            let target = arg_at(args, 0)?;
            let mut found = false;
            for item in &items {
                if structural_eq(arena, *item, target)? {
                    found = true;
                    break;
                }
            }
            Ok(DefValue::from_bool(found))
        }
        "indexOf" => {
            let target = arg_at(args, 0)?;
            for (index, item) in items.iter().enumerate() {
                if structural_eq(arena, *item, target)? {
                    return Ok(DefValue::from_i32(index as i32));
                }
            }
            Ok(DefValue::from_i32(-1))
        }
        "lastIndexOf" => {
            let target = arg_at(args, 0)?;
            let mut found = -1;
            for (index, item) in items.iter().enumerate() {
                if structural_eq(arena, *item, target)? {
                    found = index as i32;
                }
            }
            Ok(DefValue::from_i32(found))
        }
        "sort" => {
            let mut next = items.clone();
            next.sort_by(|a, b| compare_def_values(a, b, arena).unwrap_or(Ordering::Equal));
            rewrite_list(arena, receiver, &next)?;
            Ok(DefValue::null())
        }
        "reverse" => {
            let mut next = items.clone();
            next.reverse();
            rewrite_list(arena, receiver, &next)?;
            Ok(DefValue::null())
        }
        "clear" => {
            rewrite_list(arena, receiver, &[])?;
            Ok(DefValue::null())
        }
        "toArray" => Ok(receiver),
        "addAll" => {
            let source = arg_at(args, 0)?;
            let additions = list_items(arena, source)?;
            if args.len() == 1 {
                let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let mut changed = false;
                for item in additions {
                    arena.list_push(handle, item)?;
                    changed = true;
                }
                Ok(DefValue::from_bool(changed))
            } else {
                let index = to_i32(arg_at(args, 0)?)?;
                if index < 0 || index as usize > items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let mut next = items.clone();
                for (offset, item) in additions.into_iter().enumerate() {
                    next.insert(index as usize + offset, item);
                }
                rewrite_list(arena, receiver, &next)?;
                Ok(DefValue::from_bool(true))
            }
        }
        "containsAll" => {
            let other = list_items(arena, arg_at(args, 0)?)?;
            for target in other {
                let mut found = false;
                for item in &items {
                    if structural_eq(arena, *item, target)? {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Ok(DefValue::from_bool(false));
                }
            }
            Ok(DefValue::from_bool(true))
        }
        "removeAll" => {
            let other = list_items(arena, arg_at(args, 0)?)?;
            let mut next = Vec::new();
            let mut changed = false;
            for item in items {
                let mut drop = false;
                for target in &other {
                    if structural_eq(arena, item, *target)? {
                        drop = true;
                        break;
                    }
                }
                if drop {
                    changed = true;
                } else {
                    next.push(item);
                }
            }
            rewrite_list(arena, receiver, &next)?;
            Ok(DefValue::from_bool(changed))
        }
        "retainAll" => {
            let other = list_items(arena, arg_at(args, 0)?)?;
            let mut next = Vec::new();
            let mut changed = false;
            for item in items {
                let mut keep = false;
                for target in &other {
                    if structural_eq(arena, item, *target)? {
                        keep = true;
                        break;
                    }
                }
                if keep {
                    next.push(item);
                } else {
                    changed = true;
                }
            }
            rewrite_list(arena, receiver, &next)?;
            Ok(DefValue::from_bool(changed))
        }
        "subList" => {
            let from = to_i32(arg_at(args, 0)?)?;
            let to = to_i32(arg_at(args, 1)?)?;
            if from < 0 || to < from || to as usize > items.len() {
                return Err(ScriptError::IndexOutOfBounds);
            }
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for item in &items[from as usize..to as usize] {
                arena.list_push(handle, *item)?;
            }
            Ok(list)
        }
        "toString" => {
            let text = stringify_def(arena, receiver)?;
            alloc_string_value(arena, &text)
        }
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            receiver,
            arg_at(args, 0)?,
        )?)),
        "hashCode" => Ok(DefValue::from_i32(hash_def(arena, receiver)?)),
        "getKey" | "getValue" if items.len() == 2 => Ok(items[usize::from(name == "getValue")]),
        _ => Err(ScriptError::NotInTier1(format!("unsupported List.{name}"))),
    }
}

fn invoke_set_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let items = list_items(arena, receiver)?;
    match name {
        "size" => Ok(DefValue::from_i32(items.len() as i32)),
        "isEmpty" => Ok(DefValue::from_bool(items.is_empty())),
        "contains" => {
            let target = arg_at(args, 0)?;
            let mut found = false;
            for item in &items {
                if structural_eq(arena, *item, target)? {
                    found = true;
                    break;
                }
            }
            Ok(DefValue::from_bool(found))
        }
        "add" => {
            let target = arg_at(args, 0)?;
            for item in &items {
                if structural_eq(arena, *item, target)? {
                    return Ok(DefValue::from_bool(false));
                }
            }
            let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            arena.list_push(handle, target)?;
            Ok(DefValue::from_bool(true))
        }
        "remove" => {
            let target = arg_at(args, 0)?;
            if let Some(index) = items
                .iter()
                .position(|item| structural_eq(arena, *item, target).unwrap_or(false))
            {
                let mut next = items.clone();
                next.remove(index);
                rewrite_list(arena, receiver, &next)?;
                Ok(DefValue::from_bool(true))
            } else {
                Ok(DefValue::from_bool(false))
            }
        }
        "clear" => {
            rewrite_list(arena, receiver, &[])?;
            Ok(DefValue::null())
        }
        "toArray" => Ok(receiver),
        "toString" => {
            let text = stringify_def(arena, receiver)?;
            alloc_string_value(arena, &text)
        }
        _ => Err(ScriptError::NotInTier1(format!("unsupported Set.{name}"))),
    }
}

fn invoke_map_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
    match name {
        "size" => Ok(DefValue::from_i32(
            arena.map_len(handle).ok_or(ScriptError::IllegalState)? as i32,
        )),
        "isEmpty" => Ok(DefValue::from_bool(
            arena.map_len(handle).ok_or(ScriptError::IllegalState)? == 0,
        )),
        "get" => {
            let key = arg_at(args, 0)?;
            Ok(arena.map_get(handle, &key).unwrap_or_else(DefValue::null))
        }
        "getOrDefault" => {
            let key = arg_at(args, 0)?;
            let default = arg_at(args, 1)?;
            Ok(arena.map_get(handle, &key).unwrap_or(default))
        }
        "containsKey" => {
            let key = arg_at(args, 0)?;
            Ok(DefValue::from_bool(arena.map_contains_key(handle, &key)))
        }
        "containsValue" => {
            let target = arg_at(args, 0)?;
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            for (_, value) in entries {
                if structural_eq(arena, value, target)? {
                    return Ok(DefValue::from_bool(true));
                }
            }
            Ok(DefValue::from_bool(false))
        }
        "put" => {
            let key = arg_at(args, 0)?;
            let value = arg_at(args, 1)?;
            let old = arena.map_get(handle, &key).unwrap_or_else(DefValue::null);
            arena.map_insert(handle, key, value)?;
            Ok(old)
        }
        "putIfAbsent" => {
            let key = arg_at(args, 0)?;
            let value = arg_at(args, 1)?;
            if let Some(existing) = arena.map_get(handle, &key) {
                Ok(existing)
            } else {
                arena.map_insert(handle, key, value)?;
                Ok(DefValue::null())
            }
        }
        "remove" => {
            if arena.is_frozen_map(handle) {
                return Err(ScriptError::UnsupportedOperation);
            }
            let key = arg_at(args, 0)?;
            Ok(arena
                .map_remove(handle, &key)
                .unwrap_or_else(DefValue::null))
        }
        "clear" => {
            if arena.is_frozen_map(handle) {
                return Err(ScriptError::UnsupportedOperation);
            }
            let mut keys = Vec::new();
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            for (key, _) in entries {
                keys.push(key);
            }
            for key in keys {
                let _ = arena.map_remove(handle, &key);
            }
            Ok(DefValue::null())
        }
        "keySet" => {
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            let list = arena.alloc_list()?;
            let list_handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for (key, _) in entries {
                arena.list_push(list_handle, key)?;
            }
            Ok(list)
        }
        "values" => {
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            let list = arena.alloc_list()?;
            let list_handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for (_, value) in entries {
                arena.list_push(list_handle, value)?;
            }
            Ok(list)
        }
        "entrySet" => {
            let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
            let list = arena.alloc_list()?;
            let list_handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for (key, value) in entries {
                let entry = arena.alloc_list()?;
                let entry_handle = entry.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                arena.list_push(entry_handle, key)?;
                arena.list_push(entry_handle, value)?;
                arena.list_push(list_handle, entry)?;
            }
            Ok(list)
        }
        "toString" => {
            let text = stringify_def(arena, receiver)?;
            alloc_string_value(arena, &text)
        }
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            receiver,
            arg_at(args, 0)?,
        )?)),
        "hashCode" => Ok(DefValue::from_i32(hash_def(arena, receiver)?)),
        _ => Err(ScriptError::NotInTier1(format!("unsupported Map.{name}"))),
    }
}

fn invoke_number_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    _args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "intValue" => Ok(DefValue::from_i32(to_i32(receiver)?)),
        "longValue" => Ok(DefValue::from_i64(to_i64(receiver)?)),
        "floatValue" => Ok(DefValue::from_f64(f64::from(to_f64(receiver)? as f32))),
        "doubleValue" => Ok(DefValue::from_f64(to_f64(receiver)?)),
        "shortValue" => Ok(DefValue::from_i32(to_i32(receiver)? as i16 as i32)),
        "byteValue" => Ok(DefValue::from_i32(to_i32(receiver)? as i8 as i32)),
        "toString" => {
            let text = stringify_def(arena, receiver)?;
            Ok(arena.alloc_str(&text)?)
        }
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            receiver,
            arg_at(_args, 0)?,
        )?)),
        "hashCode" => Ok(DefValue::from_i32(hash_def(arena, receiver)?)),
        "compareTo" => {
            let other = arg_at(_args, 0)?;
            let ordering = crate::stdlib_collections::compare_def_values(&receiver, &other, arena)?;
            Ok(DefValue::from_i32(match ordering {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            }))
        }
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Number.{name}"
        ))),
    }
}

fn invoke_boolean_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    match name {
        "booleanValue" => Ok(receiver),
        "toString" => {
            let text = stringify_def(arena, receiver)?;
            Ok(arena.alloc_str(&text)?)
        }
        "equals" => Ok(DefValue::from_bool(structural_eq(
            arena,
            receiver,
            arg_at(args, 0)?,
        )?)),
        "hashCode" => Ok(DefValue::from_i32(hash_def(arena, receiver)?)),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Boolean.{name}"
        ))),
    }
}

fn invoke_pattern_method(
    arena: &mut ScriptArena,
    receiver: DefValue,
    name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let (source, flags) = if receiver.tag == RT_TAG_PATTERN {
        pattern_parts(arena, receiver)?
    } else {
        let handle = receiver.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        (
            arena
                .get_str(handle)
                .ok_or(ScriptError::IllegalState)?
                .to_owned(),
            0,
        )
    };
    match name {
        "matcher" => {
            let input = string_arg(arena, args, 0)?;
            let mut matcher_value = ExecPatternMatcher::new(&source, flags, &input)?;
            let matched = matcher_value.find();
            // Representing a full Matcher requires extra state; expose boolean-ish
            // and common operations through a compact arena list
            // `[pattern_source, input, matched, start, end]`.
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let source_value = arena.alloc_str(&source)?;
            let input_value = arena.alloc_str(&input)?;
            arena.list_push(handle, source_value)?;
            arena.list_push(handle, input_value)?;
            arena.list_push(handle, DefValue::from_bool(matched))?;
            arena.list_push(handle, DefValue::from_i32(0))?;
            arena.list_push(handle, DefValue::from_i32(0))?;
            Ok(DefValue::from_parts(RT_TAG_EXCEPTION + 10, handle.encode()))
        }
        "split" => {
            let input = string_arg(arena, args, 0)?;
            let compiled = crate::regex_engine::cached_pattern(&source, flags)?;
            let limit = if args.len() >= 2 {
                to_i32(arg_at(args, 1)?)?
            } else {
                0
            };
            let parts = PainlessString::new(&input).split(&compiled, limit)?;
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for part in parts {
                let value = arena.alloc_str(&part)?;
                arena.list_push(handle, value)?;
            }
            Ok(list)
        }
        "pattern" | "toString" => Ok(arena.alloc_str(&source)?),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported Pattern.{name}"
        ))),
    }
}

struct ExecPatternMatcher {
    pattern: std::sync::Arc<crate::regex_engine::CompiledPattern>,
    input: String,
    matched: bool,
}

impl ExecPatternMatcher {
    fn new(source: &str, flags: u32, input: &str) -> Result<Self, ScriptError> {
        Ok(Self {
            pattern: crate::regex_engine::cached_pattern(source, flags)?,
            input: input.to_owned(),
            matched: false,
        })
    }

    fn find(&mut self) -> bool {
        self.matched = self.pattern.matcher(&self.input).find().unwrap_or(false);
        self.matched
    }
}

fn invoke_constructor(
    arena: &mut ScriptArena,
    type_name: &str,
    args: &[DefValue],
) -> Result<DefValue, ScriptError> {
    let name = canonical(type_name).to_owned();
    match name.as_str() {
        "ArrayList" | "List" => {
            let list = arena.alloc_list()?;
            if let Some(source) = args.first() {
                let items = iter_items(arena, *source)?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for item in items {
                    arena.list_push(handle, item)?;
                }
            }
            Ok(list)
        }
        "HashMap" | "Map" => {
            let map = arena.alloc_map()?;
            if let Some(source) = args.first() {
                if !is_tag(*source, ValueTag::Map) {
                    return Err(ScriptError::TypeError);
                }
                let source_handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let entries = arena
                    .map_entries(source_handle)
                    .ok_or(ScriptError::IllegalState)?;
                let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for (key, value) in entries {
                    arena.map_insert(handle, key, value)?;
                }
            }
            Ok(map)
        }
        "HashSet" | "Set" => {
            let list = arena.alloc_list()?;
            let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            if let Some(source) = args.first() {
                let items = iter_items(arena, *source)?;
                for item in items {
                    let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
                    let mut found = false;
                    for index in 0..len {
                        if let Some(current) = arena.list_get(handle, index)
                            && structural_eq(arena, current, item)?
                        {
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        arena.list_push(handle, item)?;
                    }
                }
            }
            Ok(list)
        }
        "String" => {
            let text = match args.first() {
                Some(value) => stringify_def(arena, *value)?,
                None => String::new(),
            };
            arena.alloc_str(&text)
        }
        "IllegalArgumentException" | "IllegalStateException" | "Exception" => {
            let message = match args.first() {
                Some(value) => stringify_def(arena, *value)?,
                None => String::new(),
            };
            make_exception(arena, &name, &message)
        }
        "GeoPoint" => match args {
            [single] => {
                let text = stringify_def(arena, *single)?;
                let parts: Vec<&str> = text
                    .trim_matches(|c| c == '[' || c == ']')
                    .split(',')
                    .collect();
                if parts.len() != 2 {
                    return Err(ScriptError::IllegalArgument);
                }
                let lat = parts[0]
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| ScriptError::IllegalArgument)?;
                let lon = parts[1]
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| ScriptError::IllegalArgument)?;
                make_geo(arena, GeoPoint::new(lat, lon))
            }
            [lat, lon] => make_geo(arena, GeoPoint::new(to_f64(*lat)?, to_f64(*lon)?)),
            _ => Err(ScriptError::IllegalArgument),
        },
        "Object" => arena.alloc_map(),
        _ => Err(ScriptError::NotInTier1(format!(
            "unsupported constructor for '{name}'"
        ))),
    }
}

/// `extern "C"` helper: construct an allowlisted object.
pub(crate) extern "C" fn helper_new_object(
    ctx_ptr: *mut ScriptVmCtx,
    type_cid: u32,
    args_ptr: *const u64,
    argc: u32,
) -> i32 {
    with_host(ctx_ptr, |ctx, runtime| {
        let result = {
            let Ok(type_name) = runtime.constant_str(type_cid).map(str::to_owned) else {
                return ctx.set_error(ScriptError::IllegalState);
            };
            let Some(raw) = raw_args(args_ptr, argc) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            let args: Vec<DefValue> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| DefValue::from_parts(pair[0], pair[1]))
                .collect();
            let Some(arena) = raw_arena(ctx) else {
                return ctx.set_error(ScriptError::NullPointer);
            };
            invoke_constructor(arena, &type_name, &args)
        };
        finish_value(ctx, result)
    })
}
