//! Hardened `wasmtime` WebAssembly plugin host (`plugin-wasm` feature).
//!
//! Provides a validated pooling engine (`16-64 MiB` slots), dedicated OS epoch ticker
//! thread, isolated WebAssembly CPU worker pool, raw-`.wasm`-only compile boundary
//! (rejecting `.cwasm`/ELF/Mach-O/PE), typed `quorix:plugin/host@0.1.0` WIT capability
//! bridge, and the `/_plugins/_wasm` plugin router.

#![deny(unsafe_code)]

pub mod config;
pub mod error;
pub mod host;
pub mod router;
pub mod wit;

pub use config::{
    DEFAULT_EPOCH_TICK_INTERVAL_MS, DEFAULT_EXECUTION_TIMEOUT_MS, DEFAULT_MAX_RESOURCE_HANDLES,
    DEFAULT_MEMORY_GUARD_SIZE_BYTES, DEFAULT_PER_DOC_FUEL, DEFAULT_SLOT_MEMORY_BYTES,
    DEFAULT_WIT_MAX_LIST_BYTES, DEFAULT_WIT_MAX_LIST_ELEMENTS, MAX_EXECUTION_TIMEOUT_MS,
    MAX_MEMORY_GUARD_SIZE_BYTES, MAX_PER_DOC_FUEL, MAX_RESOURCE_HANDLES_LIMIT,
    MAX_SLOT_MEMORY_BYTES, MAX_TABLE_ELEMENTS, MAX_TOTAL_INSTANCES, MAX_TOTAL_STACKS,
    MAX_TOTAL_TABLES, MAX_WASM_CPU_POOL_THREADS, MAX_WIT_LIST_BYTES, MAX_WIT_LIST_ELEMENTS,
    MIN_MEMORY_GUARD_SIZE_BYTES, MIN_SLOT_MEMORY_BYTES, WASM_PAGE_BYTES, WasmHostConfig,
};
pub use error::WasmHostError;
pub use host::{
    RAW_WASM_MAGIC, RAW_WASM_VERSION, WasmExecutionOutput, WasmExecutionRequest, WasmHost,
    WasmJobFuture, WasmModuleSummary, validate_raw_wasm_payload,
};
pub use router::{WASM_HOST_API_OPERATIONS, WasmHostPluginRouter, authorize_wasm};
pub use wit::{
    QUORIX_WIT_CONTRACT, QUORIX_WIT_CONTRACT_VERSION, QUORIX_WIT_HOST_FUNCTIONS,
    QUORIX_WIT_HOST_INTERFACE, WIT_HOST_EMIT_SCORE, WIT_HOST_LOG_EVENT, WIT_HOST_READ_FIELD,
    WIT_HOST_TRANSFORM_DOC, WasmHostLogEntry, WitHostContext, WitHostFunction, WitLimits,
    WitValueType,
};
