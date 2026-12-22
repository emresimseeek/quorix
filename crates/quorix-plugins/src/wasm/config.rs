//! Validated resource and pooling configuration for the hardened WebAssembly host.

#![deny(unsafe_code)]

use std::num::NonZeroUsize;

use super::error::WasmHostError;

/// One WebAssembly page (64 KiB).
pub const WASM_PAGE_BYTES: usize = 64 * 1024;
/// Minimum per-instance linear memory slot reservation (16 MiB).
pub const MIN_SLOT_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum per-instance linear memory slot reservation (64 MiB).
pub const MAX_SLOT_MEMORY_BYTES: usize = 64 * 1024 * 1024;
/// Default per-instance linear memory slot reservation (32 MiB).
pub const DEFAULT_SLOT_MEMORY_BYTES: usize = 32 * 1024 * 1024;

/// Minimum guard region after each pooled linear memory (64 KiB).
pub const MIN_MEMORY_GUARD_SIZE_BYTES: u64 = 64 * 1024;
/// Maximum guard region after each pooled linear memory (2 MiB).
pub const MAX_MEMORY_GUARD_SIZE_BYTES: u64 = 2 * 1024 * 1024;
/// Default lowered guard region after each pooled linear memory (64 KiB).
pub const DEFAULT_MEMORY_GUARD_SIZE_BYTES: u64 = 64 * 1024;

/// Maximum number of pooled instances allowed by validation.
pub const MAX_TOTAL_INSTANCES: u32 = 128;
/// Maximum number of tables allowed by validation.
pub const MAX_TOTAL_TABLES: u32 = 1024;
/// Maximum table elements per table allowed by validation.
pub const MAX_TABLE_ELEMENTS: usize = 65_536;
/// Default table elements per table.
pub const DEFAULT_TABLE_ELEMENTS: usize = 10_000;
/// Maximum async stacks allowed by validation.
pub const MAX_TOTAL_STACKS: u32 = 1024;

/// Maximum WIT host-heap list bytes accepted from guest calls (16 MiB).
pub const MAX_WIT_LIST_BYTES: usize = 16 * 1024 * 1024;
/// Default WIT host-heap list byte cap (4 MiB).
pub const DEFAULT_WIT_MAX_LIST_BYTES: usize = 4 * 1024 * 1024;
/// Maximum WIT host-heap list element count (1_000_000).
pub const MAX_WIT_LIST_ELEMENTS: usize = 1_000_000;
/// Default WIT host-heap list element count (65_536).
pub const DEFAULT_WIT_MAX_LIST_ELEMENTS: usize = 65_536;

/// Maximum resource handles allowed by validation (4096).
pub const MAX_RESOURCE_HANDLES_LIMIT: usize = 4096;
/// Default resource handle cap (256).
pub const DEFAULT_MAX_RESOURCE_HANDLES: usize = 256;

/// Default per-document wasm fuel budget.
pub const DEFAULT_PER_DOC_FUEL: u64 = 1_000_000;
/// Maximum allowed per-document wasm fuel budget.
pub const MAX_PER_DOC_FUEL: u64 = 1_000_000_000;

/// Default epoch tick interval in milliseconds.
pub const DEFAULT_EPOCH_TICK_INTERVAL_MS: u64 = 10;
/// Maximum epoch tick interval in milliseconds.
pub const MAX_EPOCH_TICK_INTERVAL_MS: u64 = 1_000;
/// Default execution timeout in milliseconds.
pub const DEFAULT_EXECUTION_TIMEOUT_MS: u64 = 500;
/// Maximum execution timeout in milliseconds.
pub const MAX_EXECUTION_TIMEOUT_MS: u64 = 60_000;

/// Maximum isolated CPU pool worker threads.
pub const MAX_WASM_CPU_POOL_THREADS: usize = 64;

fn default_total_instances() -> u32 {
    let cpus = std::thread::available_parallelism().map_or(1usize, NonZeroUsize::get);
    u32::try_from(cpus.saturating_mul(2))
        .unwrap_or(MAX_TOTAL_INSTANCES)
        .clamp(1, MAX_TOTAL_INSTANCES)
}

fn default_pool_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1usize, NonZeroUsize::get)
        .clamp(1, 32)
}

/// Validated configuration for the hardened `wasmtime` engine, pooling allocator, epoch
/// ticker, and isolated WebAssembly CPU worker pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmHostConfig {
    /// Per-instance linear memory slot reservation (`16 MiB..=64 MiB`, default `32 MiB`).
    pub slot_memory_bytes: usize,
    /// Guard region after each linear memory (`64 KiB..=2 MiB`, default `64 KiB`).
    pub memory_guard_size_bytes: u64,
    /// Total concurrent pooled instances (`2 * num_cpus` by default, bounded `1..=128`).
    pub total_instances: u32,
    /// Maximum linear memories per component/module (`1..=2`).
    pub max_memories_per_component: u32,
    /// Total tables in the pooling allocator (`1..=1024`).
    pub total_tables: u32,
    /// Maximum elements per table (`64..=65_536`).
    pub table_elements: usize,
    /// Total async stacks in the pooling allocator (`1..=1024`).
    pub total_stacks: u32,
    /// Per-store maximum linear memory bytes (`StoreLimits`, `64 KiB..=slot_memory_bytes`).
    pub store_max_memory_bytes: usize,
    /// WIT host-heap list byte cap (`1..=16 MiB`, default `4 MiB`).
    pub wit_max_list_bytes: usize,
    /// WIT host-heap list element cap (`1..=1_000_000`, default `65_536`).
    pub wit_max_list_elements: usize,
    /// Bounded `ResourceTable` live handle cap (`1..=4096`, default `256`).
    pub max_resource_handles: usize,
    /// Per-document wasm fuel budget (default `1_000_000`).
    pub per_doc_fuel: u64,
    /// Epoch tick interval in milliseconds (default `10`).
    pub epoch_tick_interval_ms: u64,
    /// Wall-clock execution timeout in milliseconds (default `500`).
    pub execution_timeout_ms: u64,
    /// Dedicated isolated wasm CPU pool OS threads (default `available_parallelism`).
    pub wasm_cpu_pool_threads: usize,
}

impl Default for WasmHostConfig {
    fn default() -> Self {
        let total_instances = default_total_instances();
        Self {
            slot_memory_bytes: DEFAULT_SLOT_MEMORY_BYTES,
            memory_guard_size_bytes: DEFAULT_MEMORY_GUARD_SIZE_BYTES,
            total_instances,
            max_memories_per_component: 1,
            total_tables: total_instances,
            table_elements: DEFAULT_TABLE_ELEMENTS,
            total_stacks: total_instances,
            store_max_memory_bytes: DEFAULT_SLOT_MEMORY_BYTES,
            wit_max_list_bytes: DEFAULT_WIT_MAX_LIST_BYTES,
            wit_max_list_elements: DEFAULT_WIT_MAX_LIST_ELEMENTS,
            max_resource_handles: DEFAULT_MAX_RESOURCE_HANDLES,
            per_doc_fuel: DEFAULT_PER_DOC_FUEL,
            epoch_tick_interval_ms: DEFAULT_EPOCH_TICK_INTERVAL_MS,
            execution_timeout_ms: DEFAULT_EXECUTION_TIMEOUT_MS,
            wasm_cpu_pool_threads: default_pool_threads(),
        }
    }
}

impl WasmHostConfig {
    /// Returns the epoch deadline in ticks derived from `execution_timeout_ms` and
    /// `epoch_tick_interval_ms`.
    #[must_use]
    pub fn deadline_epochs(&self) -> u64 {
        (self.execution_timeout_ms / self.epoch_tick_interval_ms.max(1)).max(1)
    }

    /// Validates every bounded field and cross-field invariant.
    pub fn validate(&self) -> Result<(), WasmHostError> {
        if self.slot_memory_bytes < MIN_SLOT_MEMORY_BYTES
            || self.slot_memory_bytes > MAX_SLOT_MEMORY_BYTES
            || !self.slot_memory_bytes.is_multiple_of(WASM_PAGE_BYTES)
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "slot_memory_bytes must be a multiple of {WASM_PAGE_BYTES} within \
                 {MIN_SLOT_MEMORY_BYTES}..={MAX_SLOT_MEMORY_BYTES}, got {}",
                self.slot_memory_bytes
            )));
        }
        if self.memory_guard_size_bytes < MIN_MEMORY_GUARD_SIZE_BYTES
            || self.memory_guard_size_bytes > MAX_MEMORY_GUARD_SIZE_BYTES
            || !self.memory_guard_size_bytes.is_multiple_of(4096)
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "memory_guard_size_bytes must be a multiple of 4096 within \
                 {MIN_MEMORY_GUARD_SIZE_BYTES}..={MAX_MEMORY_GUARD_SIZE_BYTES}, got {}",
                self.memory_guard_size_bytes
            )));
        }
        if self.total_instances == 0 || self.total_instances > MAX_TOTAL_INSTANCES {
            return Err(WasmHostError::InvalidConfig(format!(
                "total_instances must be within 1..={MAX_TOTAL_INSTANCES}, got {}",
                self.total_instances
            )));
        }
        if self.max_memories_per_component == 0 || self.max_memories_per_component > 2 {
            return Err(WasmHostError::InvalidConfig(format!(
                "max_memories_per_component must be within 1..=2, got {}",
                self.max_memories_per_component
            )));
        }
        if self.total_tables == 0
            || self.total_tables > MAX_TOTAL_TABLES
            || self.total_tables < self.total_instances
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "total_tables must be within total_instances..={MAX_TOTAL_TABLES}, got {}",
                self.total_tables
            )));
        }
        if self.table_elements < 64 || self.table_elements > MAX_TABLE_ELEMENTS {
            return Err(WasmHostError::InvalidConfig(format!(
                "table_elements must be within 64..={MAX_TABLE_ELEMENTS}, got {}",
                self.table_elements
            )));
        }
        if self.total_stacks == 0
            || self.total_stacks > MAX_TOTAL_STACKS
            || self.total_stacks < self.total_instances
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "total_stacks must be within total_instances..={MAX_TOTAL_STACKS}, got {}",
                self.total_stacks
            )));
        }
        if self.store_max_memory_bytes < WASM_PAGE_BYTES
            || self.store_max_memory_bytes > self.slot_memory_bytes
            || !self.store_max_memory_bytes.is_multiple_of(WASM_PAGE_BYTES)
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "store_max_memory_bytes must be a multiple of {WASM_PAGE_BYTES} within \
                 {WASM_PAGE_BYTES}..=slot_memory_bytes({}), got {}",
                self.slot_memory_bytes, self.store_max_memory_bytes
            )));
        }
        if self.wit_max_list_bytes == 0 || self.wit_max_list_bytes > MAX_WIT_LIST_BYTES {
            return Err(WasmHostError::InvalidConfig(format!(
                "wit_max_list_bytes must be within 1..={MAX_WIT_LIST_BYTES}, got {}",
                self.wit_max_list_bytes
            )));
        }
        if self.wit_max_list_elements == 0 || self.wit_max_list_elements > MAX_WIT_LIST_ELEMENTS {
            return Err(WasmHostError::InvalidConfig(format!(
                "wit_max_list_elements must be within 1..={MAX_WIT_LIST_ELEMENTS}, got {}",
                self.wit_max_list_elements
            )));
        }
        if self.max_resource_handles == 0 || self.max_resource_handles > MAX_RESOURCE_HANDLES_LIMIT
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "max_resource_handles must be within 1..={MAX_RESOURCE_HANDLES_LIMIT}, got {}",
                self.max_resource_handles
            )));
        }
        if self.per_doc_fuel == 0 || self.per_doc_fuel > MAX_PER_DOC_FUEL {
            return Err(WasmHostError::InvalidConfig(format!(
                "per_doc_fuel must be within 1..={MAX_PER_DOC_FUEL}, got {}",
                self.per_doc_fuel
            )));
        }
        if self.epoch_tick_interval_ms == 0
            || self.epoch_tick_interval_ms > MAX_EPOCH_TICK_INTERVAL_MS
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "epoch_tick_interval_ms must be within 1..={MAX_EPOCH_TICK_INTERVAL_MS}, got {}",
                self.epoch_tick_interval_ms
            )));
        }
        if self.execution_timeout_ms < self.epoch_tick_interval_ms
            || self.execution_timeout_ms > MAX_EXECUTION_TIMEOUT_MS
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "execution_timeout_ms must be within epoch_tick_interval_ms..={MAX_EXECUTION_TIMEOUT_MS}, got {}",
                self.execution_timeout_ms
            )));
        }
        if self.wasm_cpu_pool_threads == 0 || self.wasm_cpu_pool_threads > MAX_WASM_CPU_POOL_THREADS
        {
            return Err(WasmHostError::InvalidConfig(format!(
                "wasm_cpu_pool_threads must be within 1..={MAX_WASM_CPU_POOL_THREADS}, got {}",
                self.wasm_cpu_pool_threads
            )));
        }
        Ok(())
    }
}
