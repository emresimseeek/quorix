//! Tier-1 Cranelift JIT engine, sealed RX `CodeSlab` allocator, zero-trap
//! verifier, and runtime helper bridge.

#![deny(unsafe_code)]

pub mod codeslab;
pub mod compiler;
mod engine;
mod exec;
mod object_loader;
pub(crate) mod runtime;
pub mod slab_manager;
mod verifier;

pub use codeslab::{
    CodeSlab, CodeSlabError, CodeSlabResult, DEFAULT_CODESLAB_BYTES, DEFAULT_COMPACTION_THRESHOLD,
    DEFAULT_MAX_CODESLAB_BYTES, MAX_CODESLAB_BYTES, MIN_CODESLAB_BYTES, align_to_page,
    global_live_codeslab_bytes, global_live_codeslab_count, page_size,
};
pub use compiler::{
    ClifFunction, CompiledClifModule, compile_clif_module, compile_clif_module_for_host,
};
pub use engine::{CompiledTier1, SlabTier1Engine, Tier1JitEngine, compile_tier1, compile_tier1_ir};
pub use slab_manager::{
    CodeSlabConfig, CodeSlabManager, CodeSlabStats, CompiledSlabScript, SlabScriptHandle,
};
pub use verifier::{ZeroTrapViolation, verify_zero_traps, verify_zero_traps_all};
