//! ABI-safe per-script VM context and portable `extern "C"` helper trampolines.
//!
//! JIT/VM code never emits hardware traps: every helper returns an `i32` status
//! (`0` = OK, non-zero = error already stored in [`ScriptVmCtx::err`]), writes
//! its result through `ctx.ret_val`, and enforces fuel, call depth, null checks,
//! and arena memory caps in Rust.
//!
//! This is the only module in `quorix-painless` allowed to use `unsafe`, solely
//! to dereference the raw `*mut ScriptVmCtx` / `*mut ScriptArena` pointers passed
//! across the `extern "C"` boundary. Every `unsafe` block contains exactly one
//! unsafe operation and is verified under Miri Strict Provenance.

#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::arena::ScriptArena;
use crate::runtime_error::ScriptError;
use crate::value::{ChunkHandle, DefValue, ValueTag};

/// Successful helper/VM status code.
pub const SCRIPT_OK: i32 = 0;
/// Default maximum nested script call depth (guards against stack overflow).
pub const DEFAULT_MAX_CALL_DEPTH: u32 = 128;
/// Bitmask for polling the cancellation flag every 4,096 loop back-edges.
pub const CANCEL_CHECK_MASK: i64 = 0xFFF;

/// Per-script runtime context shared with JIT-compiled code as a hidden first
/// pointer argument (`*mut ScriptVmCtx`).
#[repr(C)]
pub struct ScriptVmCtx {
    /// Exclusive handle to the bounded per-script [`ScriptArena`].
    pub arena: *mut ScriptArena,
    /// Pointer to the immutable helper function-pointer table.
    pub helpers: *const ScriptHelperVtable,
    /// Remaining loop/fuel budget.
    pub fuel: i64,
    /// Maximum allowed nested call depth (`DEFAULT_MAX_CALL_DEPTH` by default).
    pub max_call_depth: u32,
    /// Current nested call depth.
    pub call_depth: u32,
    /// Return slot written by helper trampolines on success.
    pub ret_val: DefValue,
    /// Non-zero error status code mirrored from `err`.
    pub err_code: i32,
    /// First structured runtime error, if any.
    pub err: Option<ScriptError>,
    /// Opaque host runtime pointer used by Tier-1 JIT helpers.
    pub host: *mut std::ffi::c_void,
    /// Optional cooperative cancellation flag polled at script entry and every 4,096 loop iterations.
    pub cancel: *const AtomicBool,
}

impl ScriptVmCtx {
    /// Creates a fresh VM context bound to `arena` and `helpers`.
    #[must_use]
    pub fn new(arena: &mut ScriptArena, helpers: &ScriptHelperVtable, fuel: i64) -> Self {
        Self {
            arena: std::ptr::from_mut(arena),
            helpers: std::ptr::from_ref(helpers),
            fuel,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            call_depth: 0,
            ret_val: DefValue::null(),
            err_code: SCRIPT_OK,
            err: None,
            host: std::ptr::null_mut(),
            cancel: std::ptr::null(),
        }
    }

    /// Returns `true` when an attached cooperative cancellation flag is set.
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        if self.cancel.is_null() {
            return false;
        }
        // SAFETY: When non-null, `self.cancel` comes from a live `&AtomicBool`
        // borrowed for the synchronous duration of the script invocation.
        let flag = unsafe { &*self.cancel };
        flag.load(Ordering::Relaxed)
    }

    /// Checks the attached cancellation flag, returning [`SCRIPT_OK`] or latching
    /// [`ScriptError::Cancelled`].
    #[inline]
    pub fn check_cancel(&mut self) -> i32 {
        if self.err.is_some() {
            return self.err_code;
        }
        if self.is_cancelled() {
            return self.set_error(ScriptError::Cancelled);
        }
        SCRIPT_OK
    }

    /// Consumes one unit of fuel, returning [`SCRIPT_OK`] or latching
    /// [`ScriptError::FuelExhausted`] when `fuel <= 0` or [`ScriptError::Cancelled`]
    /// when an attached cancellation flag is set.
    pub fn check_fuel(&mut self) -> i32 {
        if self.err.is_some() {
            return self.err_code;
        }
        if self.fuel <= 0 {
            return self.set_error(ScriptError::FuelExhausted);
        }
        if (self.fuel & CANCEL_CHECK_MASK) == 0 && self.is_cancelled() {
            return self.set_error(ScriptError::Cancelled);
        }
        self.fuel -= 1;
        SCRIPT_OK
    }

    /// Enters a nested call, returning [`SCRIPT_OK`] or latching
    /// [`ScriptError::CallDepthExceeded`] when `call_depth >= max_call_depth`.
    pub fn enter_call(&mut self) -> i32 {
        if self.err.is_some() {
            return self.err_code;
        }
        if self.call_depth >= self.max_call_depth {
            return self.set_error(ScriptError::CallDepthExceeded);
        }
        self.call_depth += 1;
        SCRIPT_OK
    }

    /// Exits a nested call, saturating at zero.
    pub fn exit_call(&mut self) -> i32 {
        self.call_depth = self.call_depth.saturating_sub(1);
        SCRIPT_OK
    }

    /// Latches `err` (if absent) and returns its non-zero status code.
    pub fn set_error(&mut self, err: ScriptError) -> i32 {
        let code = err.error_code();
        self.err = Some(err);
        self.err_code = code;
        code
    }

    /// Takes the latched error, resetting the status code to [`SCRIPT_OK`].
    pub fn take_error(&mut self) -> Option<ScriptError> {
        let err = self.err.take();
        if err.is_some() {
            self.err_code = SCRIPT_OK;
        }
        err
    }

    /// Returns the last helper return value.
    #[must_use]
    pub const fn ret_val(&self) -> DefValue {
        self.ret_val
    }
}

/// Portable function-pointer table of `extern "C"` script runtime helpers.
///
/// All helpers take `*mut ScriptVmCtx` as their first argument and return
/// [`SCRIPT_OK`] or a non-zero [`ScriptError::error_code`]. Return values are
/// written into `ctx.ret_val` rather than returned in registers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScriptHelperVtable {
    /// Allocates a chunk-backed string from `(ptr, len)` UTF-8 bytes.
    pub alloc_str: extern "C" fn(*mut ScriptVmCtx, *const u8, usize) -> i32,
    /// Allocates an empty chunk-backed list.
    pub alloc_list: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Pushes a `DefValue` `(tag, payload)` onto a list.
    pub list_push: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64) -> i32,
    /// Reads the list element at `index` into `ctx.ret_val`.
    pub list_get: extern "C" fn(*mut ScriptVmCtx, u64, u64, u32) -> i32,
    /// Writes the list length (as `I32`) into `ctx.ret_val`.
    pub list_len: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Allocates an empty chunk-backed map.
    pub alloc_map: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Inserts/updates `(key, value)` in a map and writes `Bool` inserted into `ret_val`.
    pub map_insert: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64, u64, u64) -> i32,
    /// Looks up `key` in a map (missing key yields `Null` in `ret_val`).
    pub map_get: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64) -> i32,
    /// Consumes one unit of fuel.
    pub check_fuel: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Polls the attached cooperative cancellation flag.
    pub check_cancel: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Increments call depth with a recursion guard.
    pub enter_call: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Decrements call depth.
    pub exit_call: extern "C" fn(*mut ScriptVmCtx) -> i32,
    /// Computes structural equality of two `DefValue`s and writes `Bool` into `ret_val`.
    pub structural_eq: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64) -> i32,
    /// Latches the structured error for a numeric status code.
    pub set_error: extern "C" fn(*mut ScriptVmCtx, i32) -> i32,
    /// Loads a module constant by constant-pool id into `ret_val`.
    pub load_const: extern "C" fn(*mut ScriptVmCtx, u32) -> i32,
    /// Loads a context-bound global by selector into `ret_val`.
    pub load_global: extern "C" fn(*mut ScriptVmCtx, u32) -> i32,
    /// Loads an allowlisted static field into `ret_val`.
    pub static_field: extern "C" fn(*mut ScriptVmCtx, u32, u32) -> i32,
    /// Applies a dynamic unary operation to a boxed value.
    pub unary_dynamic: extern "C" fn(*mut ScriptVmCtx, i32, u64, u64) -> i32,
    /// Applies a dynamic binary operation to boxed values.
    pub binary_dynamic: extern "C" fn(*mut ScriptVmCtx, i32, u64, u64, u64, u64) -> i32,
    /// Concatenates two boxed values as strings.
    pub concat: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64) -> i32,
    /// Applies a comparison/equality/regex operation to boxed values.
    pub compare: extern "C" fn(*mut ScriptVmCtx, i32, u64, u64, u64, u64) -> i32,
    /// Converts a boxed value to truthiness (`Bool` in `ret_val`).
    pub truthy: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Unboxes a dynamic value into a typed canonical primitive.
    pub unbox: extern "C" fn(*mut ScriptVmCtx, i32, u64, u64) -> i32,
    /// Integer 64-bit division/remainder after explicit zero/overflow guards.
    pub div_i64: extern "C" fn(*mut ScriptVmCtx, i64, i64, i32) -> i32,
    /// Reads a member/property from a boxed value.
    pub get_member: extern "C" fn(*mut ScriptVmCtx, u64, u64, u32) -> i32,
    /// Writes a member/property on a boxed value.
    pub set_member: extern "C" fn(*mut ScriptVmCtx, u64, u64, u32, u64, u64) -> i32,
    /// Reads an index from a boxed list/map/string/doc value.
    pub get_index: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64) -> i32,
    /// Writes an index on a boxed list/map value.
    pub set_index: extern "C" fn(*mut ScriptVmCtx, u64, u64, u64, u64, u64, u64) -> i32,
    /// Reads `.length` from a boxed array/list value.
    pub array_length: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Calls an allowlisted static method.
    pub call_static: extern "C" fn(*mut ScriptVmCtx, u32, *const u64, u32) -> i32,
    /// Calls an allowlisted instance method.
    pub call_method: extern "C" fn(*mut ScriptVmCtx, u32, u64, u64, *const u64, u32) -> i32,
    /// Constructs an allowlisted object.
    pub new_object: extern "C" fn(*mut ScriptVmCtx, u32, *const u64, u32) -> i32,
    /// Allocates a zero-filled array of the requested length.
    pub new_array_size: extern "C" fn(*mut ScriptVmCtx, i32, i32) -> i32,
    /// Evaluates a runtime `instanceof` test.
    pub instance_of: extern "C" fn(*mut ScriptVmCtx, u64, u64, u32) -> i32,
    /// Returns the number of elements yielded by an iterable value.
    pub iter_len: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Returns the element at an iteration index.
    pub iter_get: extern "C" fn(*mut ScriptVmCtx, u64, u64, i32) -> i32,
    /// Emits a derived-field value.
    pub emit: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Throws a user exception value.
    pub throw: extern "C" fn(*mut ScriptVmCtx, u64, u64) -> i32,
    /// Converts a latched error/status into a catchable exception value.
    pub catch_error: extern "C" fn(*mut ScriptVmCtx, i32) -> i32,
}

impl ScriptHelperVtable {
    /// Returns the default portable runtime helper table.
    #[must_use]
    pub const fn default_vtable() -> Self {
        Self {
            alloc_str: helper_alloc_str,
            alloc_list: helper_alloc_list,
            list_push: helper_list_push,
            list_get: helper_list_get,
            list_len: helper_list_len,
            alloc_map: helper_alloc_map,
            map_insert: helper_map_insert,
            map_get: helper_map_get,
            check_fuel: helper_check_fuel,
            check_cancel: helper_check_cancel,
            enter_call: helper_enter_call,
            exit_call: helper_exit_call,
            structural_eq: helper_structural_eq,
            set_error: crate::jit::runtime::helper_set_error,
            load_const: crate::jit::runtime::helper_load_const,
            load_global: crate::jit::runtime::helper_load_global,
            static_field: crate::jit::runtime::helper_static_field,
            unary_dynamic: crate::jit::runtime::helper_unary_dynamic,
            binary_dynamic: crate::jit::runtime::helper_binary_dynamic,
            concat: crate::jit::runtime::helper_concat,
            compare: crate::jit::runtime::helper_compare,
            truthy: crate::jit::runtime::helper_truthy,
            unbox: crate::jit::runtime::helper_unbox,
            div_i64: crate::jit::runtime::helper_div_i64,
            get_member: crate::jit::runtime::helper_get_member,
            set_member: crate::jit::runtime::helper_set_member,
            get_index: crate::jit::runtime::helper_get_index,
            set_index: crate::jit::runtime::helper_set_index,
            array_length: crate::jit::runtime::helper_array_length,
            call_static: crate::jit::runtime::helper_call_static,
            call_method: crate::jit::runtime::helper_call_method,
            new_object: crate::jit::runtime::helper_new_object,
            new_array_size: crate::jit::runtime::helper_new_array_size,
            instance_of: crate::jit::runtime::helper_instance_of,
            iter_len: crate::jit::runtime::helper_iter_len,
            iter_get: crate::jit::runtime::helper_iter_get,
            emit: crate::jit::runtime::helper_emit,
            throw: crate::jit::runtime::helper_throw,
            catch_error: crate::jit::runtime::helper_catch_error,
        }
    }
}

impl Default for ScriptHelperVtable {
    fn default() -> Self {
        Self::default_vtable()
    }
}

/// Validates and borrows the context pointer supplied by an `extern "C"` caller.
fn ctx_from_raw<'a>(ptr: *mut ScriptVmCtx) -> Option<&'a mut ScriptVmCtx> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Every trampoline in this module is called with a live, aligned,
    // exclusively borrowed `*mut ScriptVmCtx` that remains valid for the call;
    // the null case is rejected immediately above.
    Some(unsafe { &mut *ptr })
}

/// Runs `f` with exclusive access to the context's arena.
fn with_arena_mut<R>(
    ctx: &mut ScriptVmCtx,
    f: impl FnOnce(&mut ScriptArena) -> R,
) -> Result<R, i32> {
    if ctx.arena.is_null() {
        return Err(ctx.set_error(ScriptError::NullPointer));
    }
    // SAFETY: `ctx.arena` was derived from a live `&mut ScriptArena` passed to
    // `ScriptVmCtx::new` and is only accessed through this exclusively borrowed
    // context; the borrow ends before this function returns.
    let arena = unsafe { &mut *ctx.arena };
    Ok(f(arena))
}

/// Runs `f` with shared access to the context's arena.
fn with_arena_ref<R>(ctx: &mut ScriptVmCtx, f: impl FnOnce(&ScriptArena) -> R) -> Result<R, i32> {
    if ctx.arena.is_null() {
        return Err(ctx.set_error(ScriptError::NullPointer));
    }
    // SAFETY: `ctx.arena` was derived from a live `&mut ScriptArena` passed to
    // `ScriptVmCtx::new`; no mutable reference to the arena exists while this
    // shared reborrow is active, and the borrow ends before this function returns.
    let arena = unsafe { &*ctx.arena };
    Ok(f(arena))
}

/// Checks the current error latch and returns early with its status code.
fn latched_error(ctx: &ScriptVmCtx) -> Option<i32> {
    ctx.err.is_some().then_some(ctx.err_code)
}

/// Validates a `DefValue` chunk reference expecting `expected` tag.
fn expect_handle(
    ctx: &mut ScriptVmCtx,
    value: DefValue,
    expected: ValueTag,
) -> Result<ChunkHandle, i32> {
    let tag = value.tag();
    if tag == ValueTag::Null {
        return Err(ctx.set_error(ScriptError::NullPointer));
    }
    if tag != expected {
        return Err(ctx.set_error(ScriptError::TypeError));
    }
    value
        .as_chunk_ref()
        .ok_or_else(|| ctx.set_error(ScriptError::IllegalState))
}

extern "C" fn helper_alloc_str(ctx_ptr: *mut ScriptVmCtx, ptr: *const u8, len: usize) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    if len > 0 && ptr.is_null() {
        return ctx.set_error(ScriptError::NullPointer);
    }
    let bytes: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: The caller guarantees `ptr` is valid for reads of `len`
        // initialized bytes for the duration of this trampoline call.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    let Ok(text) = std::str::from_utf8(bytes) else {
        return ctx.set_error(ScriptError::TypeError);
    };
    match with_arena_mut(ctx, |arena| arena.alloc_str(text)) {
        Ok(Ok(value)) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_alloc_list(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    match with_arena_mut(ctx, ScriptArena::alloc_list) {
        Ok(Ok(value)) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_list_push(
    ctx_ptr: *mut ScriptVmCtx,
    list_tag: u64,
    list_payload: u64,
    val_tag: u64,
    val_payload: u64,
) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let list = DefValue::from_parts(list_tag, list_payload);
    let Ok(list) = expect_handle(ctx, list, ValueTag::List) else {
        return ctx.err_code;
    };
    let value = DefValue::from_parts(val_tag, val_payload);
    match with_arena_mut(ctx, |arena| arena.list_push(list, value)) {
        Ok(Ok(())) => SCRIPT_OK,
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_list_get(
    ctx_ptr: *mut ScriptVmCtx,
    list_tag: u64,
    list_payload: u64,
    index: u32,
) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let list = DefValue::from_parts(list_tag, list_payload);
    let Ok(list) = expect_handle(ctx, list, ValueTag::List) else {
        return ctx.err_code;
    };
    match with_arena_ref(ctx, |arena| {
        if arena.list_len(list).is_none() {
            return Err(ScriptError::IllegalState);
        }
        arena
            .list_get(list, index)
            .ok_or(ScriptError::IndexOutOfBounds)
    }) {
        Ok(Ok(value)) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_list_len(ctx_ptr: *mut ScriptVmCtx, list_tag: u64, list_payload: u64) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let list = DefValue::from_parts(list_tag, list_payload);
    let Ok(list) = expect_handle(ctx, list, ValueTag::List) else {
        return ctx.err_code;
    };
    match with_arena_ref(ctx, |arena| arena.list_len(list)) {
        Ok(Some(len)) => match i32::try_from(len) {
            Ok(len) => {
                ctx.ret_val = DefValue::from_i32(len);
                SCRIPT_OK
            }
            Err(_) => ctx.set_error(ScriptError::IllegalState),
        },
        Ok(None) => ctx.set_error(ScriptError::IllegalState),
        Err(code) => code,
    }
}

extern "C" fn helper_alloc_map(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    match with_arena_mut(ctx, ScriptArena::alloc_map) {
        Ok(Ok(value)) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_map_insert(
    ctx_ptr: *mut ScriptVmCtx,
    map_tag: u64,
    map_payload: u64,
    key_tag: u64,
    key_payload: u64,
    val_tag: u64,
    val_payload: u64,
) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let map = DefValue::from_parts(map_tag, map_payload);
    let Ok(map) = expect_handle(ctx, map, ValueTag::Map) else {
        return ctx.err_code;
    };
    let key = DefValue::from_parts(key_tag, key_payload);
    let value = DefValue::from_parts(val_tag, val_payload);
    match with_arena_mut(ctx, |arena| arena.map_insert(map, key, value)) {
        Ok(Ok(inserted)) => {
            ctx.ret_val = DefValue::from_bool(inserted);
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_map_get(
    ctx_ptr: *mut ScriptVmCtx,
    map_tag: u64,
    map_payload: u64,
    key_tag: u64,
    key_payload: u64,
) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let map = DefValue::from_parts(map_tag, map_payload);
    let Ok(map) = expect_handle(ctx, map, ValueTag::Map) else {
        return ctx.err_code;
    };
    let key = DefValue::from_parts(key_tag, key_payload);
    match with_arena_ref(ctx, |arena| {
        if arena.map_len(map).is_none() {
            return Err(ScriptError::IllegalState);
        }
        Ok(arena.map_get(map, &key))
    }) {
        Ok(Ok(Some(value))) => {
            ctx.ret_val = value;
            SCRIPT_OK
        }
        Ok(Ok(None)) => {
            ctx.ret_val = DefValue::null();
            SCRIPT_OK
        }
        Ok(Err(err)) => ctx.set_error(err),
        Err(code) => code,
    }
}

extern "C" fn helper_check_fuel(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    ctx.check_fuel()
}

extern "C" fn helper_check_cancel(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    ctx.check_cancel()
}

extern "C" fn helper_enter_call(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    ctx.enter_call()
}

extern "C" fn helper_exit_call(ctx_ptr: *mut ScriptVmCtx) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    ctx.exit_call()
}

extern "C" fn helper_structural_eq(
    ctx_ptr: *mut ScriptVmCtx,
    left_tag: u64,
    left_payload: u64,
    right_tag: u64,
    right_payload: u64,
) -> i32 {
    let Some(ctx) = ctx_from_raw(ctx_ptr) else {
        return ScriptError::NullPointer.error_code();
    };
    if let Some(code) = latched_error(ctx) {
        return code;
    }
    let left = DefValue::from_parts(left_tag, left_payload);
    let right = DefValue::from_parts(right_tag, right_payload);
    match with_arena_ref(ctx, |arena| left.structural_eq(&right, arena)) {
        Ok(equal) => {
            ctx.ret_val = DefValue::from_bool(equal);
            SCRIPT_OK
        }
        Err(code) => code,
    }
}

/// Borrows a live context pointer supplied by an `extern "C"` JIT helper.
pub(crate) fn raw_ctx<'a>(ptr: *mut ScriptVmCtx) -> Option<&'a mut ScriptVmCtx> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: JIT entry and helper trampolines pass a live, aligned, exclusively
    // borrowed `*mut ScriptVmCtx` that outlives the call; null is rejected above.
    Some(unsafe { &mut *ptr })
}

/// Reads the opaque host runtime pointer from a raw context without taking a
/// long-lived borrow of the context itself.
pub(crate) fn raw_host(ptr: *mut ScriptVmCtx) -> *mut std::ffi::c_void {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `ptr` is a live context pointer supplied by the JIT entry call;
    // this only copies the `host` pointer word and null is rejected above.
    unsafe { (*ptr).host }
}

/// Borrows the erased Tier-1 host runtime from its opaque pointer.
pub(crate) fn raw_runtime_from_host<'a>(
    host: *mut std::ffi::c_void,
) -> Option<&'a mut crate::jit::runtime::Tier1Runtime<'static, 'static>> {
    if host.is_null() {
        return None;
    }
    // SAFETY: Tier-1 execution stores `&mut Tier1Runtime` in `ctx.host` for the
    // duration of the synchronous JIT call and clears it afterwards. The erased
    // lifetimes are only borrowed for this call.
    Some(unsafe { &mut *(host as *mut crate::jit::runtime::Tier1Runtime<'static, 'static>) })
}

/// Borrows the per-script arena exclusively for a helper call.
pub(crate) fn raw_arena(ctx: &mut ScriptVmCtx) -> Option<&mut ScriptArena> {
    if ctx.arena.is_null() {
        return None;
    }
    // SAFETY: `ctx.arena` was derived from the live `&mut ScriptArena` handed to
    // `Tier1JitEngine::execute` and no other mutable borrow is active.
    Some(unsafe { &mut *ctx.arena })
}

/// Views the packed `(tag, payload)` argument pairs built on the JIT stack.
pub(crate) fn raw_args<'a>(ptr: *const u64, argc: u32) -> Option<&'a [u64]> {
    let len = usize::try_from(argc).ok()?.checked_mul(2)?;
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: JIT lowering allocates a stack slot of `argc * 16` bytes, stores
    // `2 * argc` initialized `u64` words, and keeps it alive across the call.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_null_pointer_are_defined() {
        assert_eq!(SCRIPT_OK, 0);
        assert_eq!(DEFAULT_MAX_CALL_DEPTH, 128);
        let vtable = ScriptHelperVtable::default_vtable();
        assert_eq!(
            (vtable.check_fuel)(std::ptr::null_mut()),
            ScriptError::NullPointer.error_code()
        );
        assert_eq!(
            (vtable.check_cancel)(std::ptr::null_mut()),
            ScriptError::NullPointer.error_code()
        );
        assert_eq!(
            (vtable.enter_call)(std::ptr::null_mut()),
            ScriptError::NullPointer.error_code()
        );
        assert_eq!(
            (vtable.exit_call)(std::ptr::null_mut()),
            ScriptError::NullPointer.error_code()
        );
    }

    #[test]
    fn fuel_and_call_depth_methods_are_deterministic() {
        let mut arena = ScriptArena::with_default_limits();
        let vtable = ScriptHelperVtable::default_vtable();
        let mut ctx = ScriptVmCtx::new(&mut arena, &vtable, 2);
        assert_eq!(ctx.check_fuel(), SCRIPT_OK);
        assert_eq!(ctx.check_fuel(), SCRIPT_OK);
        assert_ne!(ctx.check_fuel(), SCRIPT_OK);
        assert!(matches!(ctx.take_error(), Some(ScriptError::FuelExhausted)));
        assert_eq!(ctx.err_code, SCRIPT_OK);

        ctx.max_call_depth = 2;
        assert_eq!(ctx.enter_call(), SCRIPT_OK);
        assert_eq!(ctx.enter_call(), SCRIPT_OK);
        assert_eq!(ctx.call_depth, 2);
        assert_ne!(ctx.enter_call(), SCRIPT_OK);
        assert!(matches!(
            ctx.take_error(),
            Some(ScriptError::CallDepthExceeded)
        ));
        assert_eq!(ctx.exit_call(), SCRIPT_OK);
        assert_eq!(ctx.exit_call(), SCRIPT_OK);
        assert_eq!(ctx.exit_call(), SCRIPT_OK);
        assert_eq!(ctx.call_depth, 0);
    }

    #[test]
    fn check_fuel_polls_cancel_flag_every_4096_iterations() {
        let mut arena = ScriptArena::with_default_limits();
        let vtable = ScriptHelperVtable::default_vtable();
        let cancel = AtomicBool::new(true);
        let mut ctx = ScriptVmCtx::new(&mut arena, &vtable, 4097);
        ctx.cancel = std::ptr::from_ref(&cancel);
        assert_eq!(ctx.check_fuel(), SCRIPT_OK);
        assert_eq!(ctx.fuel, 4096);
        assert_eq!(ctx.check_fuel(), ScriptError::Cancelled.error_code());
        assert!(matches!(ctx.take_error(), Some(ScriptError::Cancelled)));
        assert_eq!(ctx.check_cancel(), ScriptError::Cancelled.error_code());
        assert!(matches!(ctx.take_error(), Some(ScriptError::Cancelled)));
    }
}
