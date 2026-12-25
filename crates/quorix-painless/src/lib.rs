//! Painless lexer/parser/allowlist, 16B DefValue VM, and Cranelift sealed RX CodeSlab.

#![deny(unsafe_code)]

pub mod allowlist;
pub mod arena;
pub mod ast;
pub mod bytecode;
pub mod character;
pub mod context;
pub mod doc_values_bridge;
pub mod error;
mod ingest_processors;
pub mod ir;
pub mod jit;
pub mod lexer;
pub mod moving_functions;
pub mod parser;
pub mod promotion;
pub mod regex_engine;
pub mod runtime_error;
pub mod score_helpers;
pub mod script_cache;
pub mod stdlib_big;
mod stdlib_collections;
mod stdlib_format;
pub mod stdlib_math;
pub mod stdlib_time;
pub mod string_utf16;
mod system_clock;
pub mod token;
pub mod typecheck;
pub mod value;
pub mod vm;
pub mod vm_ctx;

pub use allowlist::*;
pub use arena::{
    ArenaImage, MAX_VALUE_DEPTH, SCRIPT_ARENA_CHUNK_BYTES, SCRIPT_ARENA_DEFAULT_BYTES,
    SCRIPT_ARENA_MAX_CHUNKS, SCRIPT_ARENA_MAX_STRING_BYTES, SELF_REFERENCE_MESSAGE, ScriptArena,
    read_def_value, write_def_value,
};
pub use ast::{
    AssignOp, BinaryOp, Block, CatchClause, Expr, FunctionDecl, LambdaBody, LambdaParameter,
    Literal, MapEntry, Parameter, PostfixOp, Program, Script, Stmt, Type, TypeRef, UnaryOp,
    VarDecl, VarDeclarator,
};
pub use bytecode::{
    BytecodeModule, CallSite, Chunk, CoerceKind, CompareOp, CompiledBytecode, Constant,
    DynamicBinaryOp, FunctionChunk, Global, Instruction, NO_TARGET, NumericBinaryOp, NumericKind,
    NumericUnaryOp, compile_tier0, compile_tier0_ir,
};
pub use context::{ReturnConstraint, ScriptContext};
pub use doc_values_bridge::{
    DocValue, DocValuesFieldKind, DocValuesIter, DocValuesProvider, DocValuesRef,
    EARTH_MEAN_RADIUS_METERS, EMPTY_FIELD_MESSAGE, GeoPoint, ScriptDocValues, TermStatistic,
    fielddata_disabled_message, haversin_meters, plane_distance_meters,
};
pub use error::{CompileError, CompileResult, script_failure};
pub use ir::*;
pub use jit::{
    ClifFunction, CodeSlab, CodeSlabConfig, CodeSlabError, CodeSlabManager, CodeSlabResult,
    CodeSlabStats, CompiledClifModule, CompiledSlabScript, CompiledTier1, DEFAULT_CODESLAB_BYTES,
    DEFAULT_COMPACTION_THRESHOLD, DEFAULT_MAX_CODESLAB_BYTES, MAX_CODESLAB_BYTES,
    MIN_CODESLAB_BYTES, SlabScriptHandle, SlabTier1Engine, Tier1JitEngine, ZeroTrapViolation,
    align_to_page, compile_clif_module, compile_clif_module_for_host, compile_tier1,
    compile_tier1_ir, global_live_codeslab_bytes, global_live_codeslab_count, page_size,
    verify_zero_traps, verify_zero_traps_all,
};
pub use lexer::{LexResult, Lexer, lex, tokenize};
pub use parser::{MAX_PARSE_DEPTH, Parser, parse, parse_expression};
pub use promotion::{
    DEFAULT_PROMOTION_CALL_THRESHOLD, DEFAULT_PROMOTION_DOC_THRESHOLD, InvocationTracker,
    PromotionConfig, PromotionDecision, TierPromotionState,
};
pub use regex_engine::*;
pub use runtime_error::*;
pub use script_cache::{
    CachedScript, CompilationRateLimit, DEFAULT_COMPILATION_WINDOW, DEFAULT_MAX_COMPILATIONS,
    DEFAULT_SCRIPT_CACHE_MAX_SIZE, ManualScriptCacheClock, ScriptCache, ScriptCacheClock,
    ScriptCacheConfig, ScriptCacheError, ScriptCacheKey, ScriptCacheLookup, ScriptCacheStats,
    ScriptCompilationRateSetting, SystemScriptCacheClock,
};
pub use stdlib_collections::*;
pub use stdlib_math::*;
pub use stdlib_time::*;
pub use string_utf16::*;
pub use token::{Keyword, RegexLiteral, Span, Token, TokenKind};
pub use typecheck::{IntoScript, TypeChecker, compile_to_ir, typecheck};
pub use value::{ChunkHandle, DefValue, MAX_STRUCTURAL_EQ_DEPTH, ValueTag};
pub use vm::{DEFAULT_FUEL_LIMIT, ExecutionOutput, MAX_ARRAY_SIZE, Tier0Inputs, Tier0Vm};
pub use vm_ctx::{DEFAULT_MAX_CALL_DEPTH, SCRIPT_OK, ScriptHelperVtable, ScriptVmCtx};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-painless";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-painless");
    }
}
