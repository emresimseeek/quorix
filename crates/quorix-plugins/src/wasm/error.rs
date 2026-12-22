//! Structured errors returned by the hardened WebAssembly host and plugin router.

#![deny(unsafe_code)]

use std::fmt;

/// Error type for configuration, validation, compilation, and execution failures in the
/// hardened `wasmtime` WebAssembly plugin host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmHostError {
    /// Payload does not start with the raw WebAssembly `\0asm` magic (for example a
    /// precompiled `.cwasm`, ELF, Mach-O, PE, or arbitrary non-WASM blob).
    PrecompiledArtifactRejected {
        /// Detected container format, if recognized.
        detected: String,
    },
    /// Raw WebAssembly bytes failed wasmtime validation/compilation.
    InvalidWasm(String),
    /// Invalid [`crate::wasm::WasmHostConfig`] field value.
    InvalidConfig(String),
    /// The wasmtime engine could not be constructed.
    EngineInit(String),
    /// Guest execution exhausted its per-document fuel budget.
    FuelExhausted,
    /// Guest execution reached the epoch deadline (wall-clock timeout).
    EpochTimeout,
    /// Guest linear memory growth was denied by `StoreLimits` / pooling limits.
    MemoryLimitExceeded {
        /// Configured maximum linear memory size in bytes.
        limit_bytes: usize,
    },
    /// A WIT host-heap list exceeded the configured byte or element limit.
    WitListLimitExceeded {
        /// Name of the exceeded configuration field.
        limit_name: &'static str,
        /// Configured limit value.
        limit: usize,
        /// Requested value.
        actual: usize,
    },
    /// The bounded `ResourceTable` handle cap was exceeded.
    ResourceHandleLimitExceeded {
        /// Configured maximum number of live resource handles.
        limit: usize,
    },
    /// Guest trapped for a reason other than fuel, epoch, or configured limits.
    Trap(String),
    /// Module imports an unsupported or forbidden host function (for example WASI).
    UnsupportedImport(String),
    /// Generic execution or instantiation failure.
    Execution(String),
    /// A pool worker panicked; the pool remains usable.
    WorkerPanicked,
    /// Bounded execution queue is full.
    Busy,
    /// The isolated CPU pool has been shut down.
    PoolClosed,
    /// Module id was not found in the registry.
    ModuleNotFound(String),
    /// Module id already exists in the registry.
    ModuleAlreadyExists(String),
    /// Invalid module id or execution request.
    InvalidRequest(String),
    /// Caller is not authorized for the requested WASM host operation.
    Forbidden(String),
}

impl WasmHostError {
    /// Returns the OpenSearch-compatible HTTP status code for this error.
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::PrecompiledArtifactRejected { .. } => 400,
            Self::ModuleNotFound(_) => 404,
            Self::ModuleAlreadyExists(_) => 409,
            Self::Busy | Self::PoolClosed | Self::WorkerPanicked | Self::EngineInit(_) => 503,
            Self::Forbidden(_) => 403,
            _ => 400,
        }
    }

    /// Returns the OpenSearch-compatible error `type` string for this error.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::PrecompiledArtifactRejected { .. } | Self::Forbidden(_) => "security_exception",
            Self::InvalidWasm(_) | Self::InvalidConfig(_) | Self::InvalidRequest(_) => {
                "illegal_argument_exception"
            }
            Self::ModuleNotFound(_) => "resource_not_found_exception",
            Self::ModuleAlreadyExists(_) => "resource_already_exists_exception",
            Self::FuelExhausted
            | Self::EpochTimeout
            | Self::MemoryLimitExceeded { .. }
            | Self::WitListLimitExceeded { .. }
            | Self::ResourceHandleLimitExceeded { .. }
            | Self::Trap(_)
            | Self::UnsupportedImport(_)
            | Self::Execution(_) => "wasm_execution_exception",
            Self::WorkerPanicked | Self::Busy | Self::PoolClosed | Self::EngineInit(_) => {
                "unavailable_exception"
            }
        }
    }
}

impl fmt::Display for WasmHostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrecompiledArtifactRejected { detected } => write!(
                f,
                "precompiled or non-WASM artifact rejected before wasmtime ({detected}); \
                 only raw WebAssembly modules starting with \\0asm are accepted"
            ),
            Self::InvalidWasm(reason) => write!(f, "invalid WebAssembly module: {reason}"),
            Self::InvalidConfig(reason) => write!(f, "invalid WASM host configuration: {reason}"),
            Self::EngineInit(reason) => write!(f, "failed to initialize wasmtime engine: {reason}"),
            Self::FuelExhausted => write!(f, "WebAssembly execution exhausted its fuel budget"),
            Self::EpochTimeout => write!(f, "WebAssembly execution exceeded its epoch deadline"),
            Self::MemoryLimitExceeded { limit_bytes } => write!(
                f,
                "WebAssembly linear memory growth denied by limit of {limit_bytes} bytes"
            ),
            Self::WitListLimitExceeded {
                limit_name,
                limit,
                actual,
            } => write!(
                f,
                "WIT host list limit `{limit_name}` exceeded: actual {actual}, limit {limit}"
            ),
            Self::ResourceHandleLimitExceeded { limit } => {
                write!(f, "WIT resource handle cap exceeded: limit {limit}")
            }
            Self::Trap(reason) => write!(f, "WebAssembly trapped: {reason}"),
            Self::UnsupportedImport(reason) => {
                write!(f, "unsupported WebAssembly host import: {reason}")
            }
            Self::Execution(reason) => write!(f, "WebAssembly execution failed: {reason}"),
            Self::WorkerPanicked => write!(f, "WebAssembly worker thread panicked"),
            Self::Busy => write!(f, "WebAssembly execution queue is full"),
            Self::PoolClosed => write!(f, "WebAssembly CPU pool has shut down"),
            Self::ModuleNotFound(module_id) => write!(f, "WASM module [{module_id}] not found"),
            Self::ModuleAlreadyExists(module_id) => {
                write!(f, "WASM module [{module_id}] already exists")
            }
            Self::InvalidRequest(reason) => write!(f, "invalid WASM request: {reason}"),
            Self::Forbidden(reason) => write!(f, "WASM host authorization failed: {reason}"),
        }
    }
}

impl std::error::Error for WasmHostError {}
