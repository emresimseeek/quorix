//! Isolated invocation of finalized Tier-1 JIT entry points.
//!
//! This is the only Tier-1 module besides `vm_ctx` permitted to perform the
//! raw function-pointer call across the Cranelift JIT ABI.

#![allow(unsafe_code)]

use crate::vm_ctx::ScriptVmCtx;

/// Calls the finalized JIT main entry `extern "C" fn(*mut ScriptVmCtx) -> i32`.
pub(super) fn invoke_main(entry: *const u8, ctx: *mut ScriptVmCtx) -> i32 {
    // SAFETY: `entry` points to finalized executable code in the owning
    // `JITModule` whose signature was declared as `extern "C" fn(*mut
    // ScriptVmCtx) -> i32`; `ctx` is a live, aligned, exclusively borrowed
    // ScriptVmCtx for the synchronous duration of this call.
    let function: extern "C" fn(*mut ScriptVmCtx) -> i32 =
        unsafe { std::mem::transmute::<*const u8, extern "C" fn(*mut ScriptVmCtx) -> i32>(entry) };
    function(ctx)
}
