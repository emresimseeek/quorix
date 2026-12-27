//! Hardened `wasmtime` engine, pooling allocator, dedicated OS epoch ticker, isolated
//! WebAssembly CPU worker pool, and raw-WASM-only module registry.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use wasmtime::{
    Caller, Config, Engine, Extern, InstanceAllocationStrategy, Linker, Module,
    PoolingAllocationConfig, Store, StoreLimits, StoreLimitsBuilder, Trap,
};

use super::config::WasmHostConfig;
use super::error::WasmHostError;
use super::wit::{
    QUORIX_WIT_HOST_INTERFACE, WIT_HOST_EMIT_SCORE, WIT_HOST_LOG_EVENT, WIT_HOST_READ_FIELD,
    WIT_HOST_TRANSFORM_DOC, WasmHostLogEntry, WitHostContext,
};

/// Raw WebAssembly binary magic (`\0asm`).
pub const RAW_WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D];
/// Supported WebAssembly binary version (1, little-endian).
pub const RAW_WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

const MAX_MODULE_ID_BYTES: usize = 128;

/// Rejects precompiled `.cwasm` artifacts, ELF, Mach-O, PE, WAT text, and arbitrary
/// non-WASM payloads before any bytes reach `wasmtime`.
pub fn validate_raw_wasm_payload(bytes: &[u8]) -> Result<(), WasmHostError> {
    if bytes.len() >= RAW_WASM_MAGIC.len() && bytes[..4] == RAW_WASM_MAGIC {
        if bytes.len() < 8 || bytes[4..8] != RAW_WASM_VERSION {
            return Err(WasmHostError::InvalidWasm(
                "WebAssembly header must contain version 1".to_owned(),
            ));
        }
        return Ok(());
    }
    Err(WasmHostError::PrecompiledArtifactRejected {
        detected: detect_rejected_payload(bytes).to_owned(),
    })
}

fn detect_rejected_payload(bytes: &[u8]) -> &'static str {
    if bytes.is_empty() {
        return "empty";
    }
    if bytes.starts_with(b"\x7fELF") {
        return "elf/cwasm";
    }
    if bytes.len() >= 4
        && matches!(
            [bytes[0], bytes[1], bytes[2], bytes[3]],
            [0xFE, 0xED, 0xFA, 0xCF]
                | [0xCF, 0xFA, 0xED, 0xFE]
                | [0xFE, 0xED, 0xFA, 0xCE]
                | [0xCE, 0xFA, 0xED, 0xFE]
                | [0xCA, 0xFE, 0xBA, 0xBE]
        )
    {
        return "mach-o/cwasm";
    }
    if bytes.starts_with(b"MZ") {
        return "pe/cwasm";
    }
    "non-wasm-payload"
}

/// Summary metadata for a registered raw WebAssembly module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmModuleSummary {
    /// Registered module identifier.
    pub module_id: String,
    /// Raw `.wasm` payload size in bytes.
    pub raw_bytes: usize,
    /// WIT interface exposed to the module.
    pub wit_interface: &'static str,
    /// Always `true`: compilation happens locally from validated raw wasm.
    pub compiled_locally: bool,
}

/// Input passed to one WebAssembly plugin execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WasmExecutionRequest {
    /// Raw document payload bytes.
    pub doc: Vec<u8>,
    /// Optional named document fields readable through `read_field`.
    pub fields: BTreeMap<String, Vec<u8>>,
}

/// Bounded result of one WebAssembly plugin execution.
#[derive(Debug, Clone, PartialEq)]
pub struct WasmExecutionOutput {
    /// Module identifier that produced this output.
    pub module_id: String,
    /// Score returned by the `quorix_eval` export.
    pub score: f64,
    /// Scores emitted by the guest via `emit_score`.
    pub emitted_scores: Vec<f64>,
    /// Log entries emitted by the guest via `log_event`.
    pub logs: Vec<WasmHostLogEntry>,
    /// Transformed documents produced via `transform_doc`.
    pub transformed_docs: Vec<Vec<u8>>,
    /// Number of live resource handles allocated during execution.
    pub resource_handles_used: usize,
    /// Input document byte length.
    pub doc_bytes: usize,
    /// Fuel consumed by the execution.
    pub fuel_consumed: u64,
    /// Fuel remaining after execution.
    pub fuel_remaining: u64,
    /// Configured epoch deadline ticks for the execution.
    pub epoch_deadline: u64,
}

#[derive(Clone)]
struct RegisteredModule {
    summary: WasmModuleSummary,
    module: Module,
}

struct EpochTicker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EpochTicker {
    fn start(engine: Engine, interval: Duration) -> Result<Self, WasmHostError> {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("quorix-wasm-epoch".to_owned())
            .spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    engine.increment_epoch();
                    thread::park_timeout(interval);
                }
            })
            .map_err(|err| {
                WasmHostError::EngineInit(format!("failed to spawn epoch ticker thread: {err}"))
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

type PoolJob = Box<dyn FnOnce() + Send + 'static>;

struct WasmCpuPool {
    sender: Option<SyncSender<PoolJob>>,
    workers: Vec<JoinHandle<()>>,
}

impl WasmCpuPool {
    fn new(threads: usize, queue_capacity: usize) -> Result<Self, WasmHostError> {
        let (tx, rx) = mpsc::sync_channel::<PoolJob>(queue_capacity.max(threads));
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(threads);
        for index in 0..threads {
            let worker_rx = Arc::clone(&rx);
            let result = thread::Builder::new()
                .name(format!("quorix-wasm-worker-{index}"))
                .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
                .spawn(move || worker_loop(worker_rx));
            match result {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    drop(tx);
                    drop(rx);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(WasmHostError::EngineInit(format!(
                        "failed to spawn wasm worker thread: {err}"
                    )));
                }
            }
        }
        Ok(Self {
            sender: Some(tx),
            workers,
        })
    }

    fn submit<T, F>(&self, f: F) -> Result<WasmJobFuture<T>, WasmHostError>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, WasmHostError> + Send + 'static,
    {
        let sender = self.sender.as_ref().ok_or(WasmHostError::PoolClosed)?;
        let completion = Arc::new(Completion::new());
        let job_completion = Arc::clone(&completion);
        let job: PoolJob = Box::new(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or(Err(WasmHostError::WorkerPanicked));
            job_completion.complete(result);
        });
        match sender.try_send(job) {
            Ok(()) => Ok(WasmJobFuture { completion }),
            Err(TrySendError::Full(_)) => Err(WasmHostError::Busy),
            Err(TrySendError::Disconnected(_)) => Err(WasmHostError::PoolClosed),
        }
    }
}

impl Drop for WasmCpuPool {
    fn drop(&mut self) {
        self.sender.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker_loop(rx: Arc<Mutex<Receiver<PoolJob>>>) {
    loop {
        let job = {
            let guard = rx.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match guard.recv() {
                Ok(job) => job,
                Err(_) => break,
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}

struct CompletionState<T> {
    result: Option<Result<T, WasmHostError>>,
    waker: Option<Waker>,
}

struct Completion<T> {
    state: Mutex<CompletionState<T>>,
    ready: Condvar,
}

impl<T> Completion<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new(CompletionState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<T, WasmHostError>) {
        let waker = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.result = Some(result);
            guard.waker.take()
        };
        self.ready.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn wait(&self) -> Result<T, WasmHostError> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(result) = guard.result.take() {
                return result;
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Future returned by an isolated WebAssembly CPU pool submission.
pub struct WasmJobFuture<T> {
    completion: Arc<Completion<T>>,
}

impl<T> WasmJobFuture<T> {
    /// Blocks the current thread until the job completes.
    pub fn wait(self) -> Result<T, WasmHostError> {
        self.completion.wait()
    }
}

impl<T> Future for WasmJobFuture<T> {
    type Output = Result<T, WasmHostError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut guard = this
            .completion
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(result) = guard.result.take() {
            return Poll::Ready(result);
        }
        guard.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// Hardened WebAssembly host owning the pooling `wasmtime` engine, dedicated epoch ticker
/// thread, isolated CPU worker pool, and registry of locally compiled raw `.wasm` modules.
pub struct WasmHost {
    config: WasmHostConfig,
    engine: Engine,
    _epoch_ticker: EpochTicker,
    cpu_pool: Option<WasmCpuPool>,
    modules: RwLock<BTreeMap<String, Arc<RegisteredModule>>>,
}

impl fmt::Debug for WasmHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WasmHost")
            .field("config", &self.config)
            .field("module_count", &self.list_modules().len())
            .finish()
    }
}

impl WasmHost {
    /// Constructs a hardened host with a validated configuration.
    pub fn new(config: WasmHostConfig) -> Result<Self, WasmHostError> {
        config.validate()?;
        let engine = build_engine(&config)?;
        let epoch_ticker = EpochTicker::start(
            engine.clone(),
            Duration::from_millis(config.epoch_tick_interval_ms),
        )?;
        let queue_capacity = usize::try_from(config.total_instances)
            .unwrap_or(64)
            .max(config.wasm_cpu_pool_threads.saturating_mul(8))
            .max(64);
        let cpu_pool = WasmCpuPool::new(config.wasm_cpu_pool_threads, queue_capacity)?;
        Ok(Self {
            config,
            engine,
            _epoch_ticker: epoch_ticker,
            cpu_pool: Some(cpu_pool),
            modules: RwLock::new(BTreeMap::new()),
        })
    }

    /// Returns the validated host configuration.
    #[must_use]
    pub fn config(&self) -> &WasmHostConfig {
        &self.config
    }

    /// Returns the hardened wasmtime engine.
    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Manually advances the engine epoch for interruption simulation and tests.
    pub fn increment_epoch(&self) {
        self.engine.increment_epoch();
    }

    /// Compiles validated raw `.wasm` bytes into an opaque local AOT artifact.
    ///
    /// The returned bytes are never accepted back by [`Self::register_module`]; they are
    /// intended only for local cold-start caching owned by the same binary/engine config.
    pub fn precompile_local_aot(&self, raw_wasm: &[u8]) -> Result<Vec<u8>, WasmHostError> {
        validate_raw_wasm_payload(raw_wasm)?;
        self.engine
            .precompile_module(raw_wasm)
            .map_err(|err| WasmHostError::InvalidWasm(err.to_string()))
    }

    /// Validates and locally compiles a raw `.wasm` payload, registering it under `module_id`.
    pub fn register_module(
        &self,
        module_id: impl Into<String>,
        raw_wasm: Vec<u8>,
    ) -> Result<WasmModuleSummary, WasmHostError> {
        let module_id = module_id.into();
        validate_module_id(&module_id)?;
        validate_raw_wasm_payload(&raw_wasm)?;
        let raw_bytes = raw_wasm.len();
        let module = Module::new(&self.engine, &raw_wasm)
            .map_err(|err| WasmHostError::InvalidWasm(err.to_string()))?;
        let summary = WasmModuleSummary {
            module_id: module_id.clone(),
            raw_bytes,
            wit_interface: QUORIX_WIT_HOST_INTERFACE,
            compiled_locally: true,
        };
        let mut modules = self
            .modules
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if modules.contains_key(&module_id) {
            return Err(WasmHostError::ModuleAlreadyExists(module_id));
        }
        modules.insert(
            module_id,
            Arc::new(RegisteredModule {
                summary: summary.clone(),
                module,
            }),
        );
        Ok(summary)
    }

    /// Lists registered modules sorted deterministically by module id.
    #[must_use]
    pub fn list_modules(&self) -> Vec<WasmModuleSummary> {
        let modules = self
            .modules
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        modules.values().map(|m| m.summary.clone()).collect()
    }

    /// Returns summary metadata for `module_id`.
    #[must_use]
    pub fn get_module(&self, module_id: &str) -> Option<WasmModuleSummary> {
        let modules = self
            .modules
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        modules.get(module_id).map(|m| m.summary.clone())
    }

    /// Removes `module_id` from the registry.
    pub fn remove_module(&self, module_id: &str) -> Option<WasmModuleSummary> {
        let mut modules = self
            .modules
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        modules.remove(module_id).map(|m| m.summary.clone())
    }

    /// Executes `module_id` on the isolated WebAssembly CPU pool and waits for completion.
    pub fn execute_module(
        &self,
        module_id: &str,
        request: WasmExecutionRequest,
    ) -> Result<WasmExecutionOutput, WasmHostError> {
        self.execute_module_future(module_id, request)?.wait()
    }

    /// Submits `module_id` execution to the isolated CPU pool, returning an awaitable future.
    pub fn execute_module_future(
        &self,
        module_id: &str,
        request: WasmExecutionRequest,
    ) -> Result<WasmJobFuture<WasmExecutionOutput>, WasmHostError> {
        let registered = {
            let modules = self
                .modules
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(
                modules
                    .get(module_id)
                    .ok_or_else(|| WasmHostError::ModuleNotFound(module_id.to_owned()))?,
            )
        };
        let engine = self.engine.clone();
        let config = self.config.clone();
        let module_id = module_id.to_owned();
        let pool = self.cpu_pool.as_ref().ok_or(WasmHostError::PoolClosed)?;
        pool.submit(move || {
            run_compiled_module(&engine, &registered.module, &config, &module_id, request)
        })
    }
}

impl Drop for WasmHost {
    fn drop(&mut self) {
        // Join CPU workers before dropping the epoch ticker so in-flight executions keep
        // observing epoch ticks during shutdown.
        self.cpu_pool.take();
    }
}

fn validate_module_id(module_id: &str) -> Result<(), WasmHostError> {
    if module_id.is_empty() || module_id.len() > MAX_MODULE_ID_BYTES {
        return Err(WasmHostError::InvalidRequest(format!(
            "module id length must be within 1..={MAX_MODULE_ID_BYTES} bytes"
        )));
    }
    if module_id == "." || module_id == ".." || module_id.contains("..") {
        return Err(WasmHostError::InvalidRequest(
            "module id must not contain dot-segments".to_owned(),
        ));
    }
    if !module_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(WasmHostError::InvalidRequest(
            "module id must contain only ASCII alphanumerics, '_', '-', or '.'".to_owned(),
        ));
    }
    Ok(())
}

fn build_engine(config: &WasmHostConfig) -> Result<Engine, WasmHostError> {
    let mut wasmtime_config = Config::new();
    wasmtime_config
        .consume_fuel(true)
        .epoch_interruption(true)
        .memory_reservation(config.slot_memory_bytes as u64)
        .memory_guard_size(config.memory_guard_size_bytes)
        .signals_based_traps(true);
    let mut pooling = PoolingAllocationConfig::new();
    pooling
        .total_core_instances(config.total_instances)
        .total_component_instances(config.total_instances)
        .total_memories(
            config
                .total_instances
                .saturating_mul(config.max_memories_per_component),
        )
        .max_memories_per_component(config.max_memories_per_component)
        .max_memories_per_module(config.max_memories_per_component)
        .total_tables(config.total_tables)
        .max_tables_per_component(1)
        .max_tables_per_module(1)
        .table_elements(config.table_elements)
        .total_stacks(config.total_stacks)
        .max_memory_size(config.slot_memory_bytes)
        .max_unused_warm_slots(0);
    wasmtime_config.allocation_strategy(InstanceAllocationStrategy::Pooling(pooling));
    Engine::new(&wasmtime_config).map_err(|err| WasmHostError::EngineInit(err.to_string()))
}

struct ExecutionState {
    store_limits: StoreLimits,
    wit: WitHostContext,
    fatal_error: Option<WasmHostError>,
}

fn run_compiled_module(
    engine: &Engine,
    module: &Module,
    config: &WasmHostConfig,
    module_id: &str,
    request: WasmExecutionRequest,
) -> Result<WasmExecutionOutput, WasmHostError> {
    let wit = WitHostContext::new(config, request.doc, request.fields)?;
    let store_limits = StoreLimitsBuilder::new()
        .memory_size(config.store_max_memory_bytes)
        .memories(config.max_memories_per_component as usize)
        .tables(1)
        .instances(1)
        .table_elements(config.table_elements)
        .trap_on_grow_failure(true)
        .build();
    let state = ExecutionState {
        store_limits,
        wit,
        fatal_error: None,
    };
    let mut store = Store::new(engine, state);
    store.limiter(|state| &mut state.store_limits);
    store
        .set_fuel(config.per_doc_fuel)
        .map_err(|err| WasmHostError::Execution(err.to_string()))?;
    store.set_epoch_deadline(config.deadline_epochs());
    store.epoch_deadline_trap();

    let mut linker: Linker<ExecutionState> = Linker::new(engine);
    link_quorix_host_capabilities(&mut linker, config)?;
    let instance = match linker.instantiate(&mut store, module) {
        Ok(instance) => instance,
        Err(err) => {
            let fatal = store.data().fatal_error.clone();
            return Err(classify_wasmtime_error(fatal, err, config, true));
        }
    };
    let eval = match instance.get_typed_func::<(), f64>(&mut store, "quorix_eval") {
        Ok(eval) => eval,
        Err(err) => {
            let fatal = store.data().fatal_error.clone();
            return Err(classify_wasmtime_error(fatal, err, config, false));
        }
    };
    match eval.call(&mut store, ()) {
        Ok(score) => {
            if !score.is_finite() {
                return Err(WasmHostError::InvalidRequest(
                    "quorix_eval returned a non-finite score".to_owned(),
                ));
            }
            let remaining = store.get_fuel().unwrap_or(0);
            let epoch_deadline = config.deadline_epochs();
            let state = store.into_data();
            Ok(WasmExecutionOutput {
                module_id: module_id.to_owned(),
                score,
                emitted_scores: state.wit.emitted_scores().to_vec(),
                logs: state.wit.logs().to_vec(),
                transformed_docs: state.wit.transformed_docs().to_vec(),
                resource_handles_used: state.wit.resource_handles_used(),
                doc_bytes: state.wit.doc_len(),
                fuel_consumed: config.per_doc_fuel.saturating_sub(remaining),
                fuel_remaining: remaining,
                epoch_deadline,
            })
        }
        Err(err) => {
            let fatal = store.data().fatal_error.clone();
            Err(classify_wasmtime_error(fatal, err, config, false))
        }
    }
}

fn classify_wasmtime_error(
    fatal: Option<WasmHostError>,
    err: wasmtime::Error,
    config: &WasmHostConfig,
    instantiation: bool,
) -> WasmHostError {
    if let Some(fatal) = fatal {
        return fatal;
    }
    if let Some(host_error) = err.downcast_ref::<WasmHostError>() {
        return host_error.clone();
    }
    let detailed = format!("{err:#}");
    let lower = detailed.to_ascii_lowercase();
    if lower.contains("unknown import")
        || lower.contains("has not been defined")
        || lower.contains("incompatible import type")
    {
        return WasmHostError::UnsupportedImport(detailed);
    }
    if lower.contains("forcing trap when growing memory")
        || lower.contains("forcing trap when growing table")
        || ((lower.contains("memory") || lower.contains("instance allocation"))
            && (lower.contains("limit")
                || lower.contains("maximum")
                || lower.contains("exceed")
                || lower.contains("too large")))
    {
        return WasmHostError::MemoryLimitExceeded {
            limit_bytes: config.store_max_memory_bytes,
        };
    }
    if let Some(trap) = err.downcast_ref::<Trap>() {
        return match trap {
            Trap::OutOfFuel => WasmHostError::FuelExhausted,
            Trap::Interrupt => WasmHostError::EpochTimeout,
            Trap::MemoryOutOfBounds | Trap::AllocationTooLarge => {
                WasmHostError::MemoryLimitExceeded {
                    limit_bytes: config.store_max_memory_bytes,
                }
            }
            other => WasmHostError::Trap(other.to_string()),
        };
    }
    if lower.contains("out of fuel") || lower.contains("fuel") {
        return WasmHostError::FuelExhausted;
    }
    if lower.contains("interrupt") || lower.contains("epoch") {
        return WasmHostError::EpochTimeout;
    }
    if instantiation {
        WasmHostError::InvalidWasm(detailed)
    } else {
        WasmHostError::Execution(detailed)
    }
}

fn fail_host<T>(
    caller: &mut Caller<'_, ExecutionState>,
    error: WasmHostError,
) -> Result<T, wasmtime::Error> {
    caller.data_mut().fatal_error = Some(error.clone());
    Err(error.into())
}

fn read_guest_bytes(
    caller: &mut Caller<'_, ExecutionState>,
    ptr: i32,
    len: i32,
    max_bytes: usize,
) -> Result<Vec<u8>, wasmtime::Error> {
    if ptr < 0 || len < 0 {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("negative guest pointer or length".to_owned()),
        );
    }
    let len = usize::try_from(len).unwrap_or(usize::MAX);
    if len > max_bytes {
        return fail_host(
            caller,
            WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_bytes",
                limit: max_bytes,
                actual: len,
            },
        );
    }
    let start = usize::try_from(ptr).unwrap_or(usize::MAX);
    let Some(end) = start.checked_add(len) else {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("guest memory range overflow".to_owned()),
        );
    };
    let Some(memory) = caller.get_export("memory").and_then(Extern::into_memory) else {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("guest module has no exported memory".to_owned()),
        );
    };
    let copy = {
        let data = memory.data(&*caller);
        if end <= data.len() {
            Some(data[start..end].to_vec())
        } else {
            None
        }
    };
    match copy {
        Some(bytes) => Ok(bytes),
        None => fail_host(
            caller,
            WasmHostError::InvalidRequest(format!(
                "guest memory range {start}..{end} is out of bounds"
            )),
        ),
    }
}

fn copy_to_guest(
    caller: &mut Caller<'_, ExecutionState>,
    ptr: i32,
    cap: i32,
    data: &[u8],
    max_bytes: usize,
) -> Result<i32, wasmtime::Error> {
    if ptr < 0 || cap < 0 {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("negative guest output pointer or capacity".to_owned()),
        );
    }
    let cap = usize::try_from(cap).unwrap_or(usize::MAX);
    if cap > max_bytes {
        return fail_host(
            caller,
            WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_bytes",
                limit: max_bytes,
                actual: cap,
            },
        );
    }
    let write_len = data.len().min(cap);
    if write_len == 0 {
        return Ok(0);
    }
    let start = usize::try_from(ptr).unwrap_or(usize::MAX);
    let Some(end) = start.checked_add(write_len) else {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("guest memory range overflow".to_owned()),
        );
    };
    let Some(memory) = caller.get_export("memory").and_then(Extern::into_memory) else {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest("guest module has no exported memory".to_owned()),
        );
    };
    let memory_len = memory.data(&*caller).len();
    if end > memory_len {
        return fail_host(
            caller,
            WasmHostError::InvalidRequest(format!(
                "guest memory range {start}..{end} is out of bounds"
            )),
        );
    }
    memory.data_mut(&mut *caller)[start..end].copy_from_slice(&data[..write_len]);
    Ok(i32::try_from(write_len).unwrap_or(i32::MAX))
}

fn link_quorix_host_capabilities(
    linker: &mut Linker<ExecutionState>,
    config: &WasmHostConfig,
) -> Result<(), WasmHostError> {
    let max_bytes = config.wit_max_list_bytes;
    linker
        .func_wrap(
            QUORIX_WIT_HOST_INTERFACE,
            WIT_HOST_LOG_EVENT,
            move |mut caller: Caller<'_, ExecutionState>,
                  level: i32,
                  ptr: i32,
                  len: i32|
                  -> Result<i32, wasmtime::Error> {
                let message = read_guest_bytes(&mut caller, ptr, len, max_bytes)?;
                let result = caller.data_mut().wit.log_event(level, &message);
                match result {
                    Ok(()) => Ok(0),
                    Err(err) => fail_host(&mut caller, err),
                }
            },
        )
        .map_err(|err| WasmHostError::Execution(format!("log_event link failed: {err}")))?;
    linker
        .func_wrap(
            QUORIX_WIT_HOST_INTERFACE,
            WIT_HOST_READ_FIELD,
            move |mut caller: Caller<'_, ExecutionState>,
                  key_ptr: i32,
                  key_len: i32,
                  out_ptr: i32,
                  out_cap: i32|
                  -> Result<i32, wasmtime::Error> {
                let key = read_guest_bytes(&mut caller, key_ptr, key_len, max_bytes)?;
                if out_cap < 0 {
                    return fail_host(
                        &mut caller,
                        WasmHostError::InvalidRequest(
                            "negative output capacity for read_field".to_owned(),
                        ),
                    );
                }
                let out_cap_usize = usize::try_from(out_cap).unwrap_or(usize::MAX);
                if out_cap_usize > max_bytes {
                    return fail_host(
                        &mut caller,
                        WasmHostError::WitListLimitExceeded {
                            limit_name: "wit_max_list_bytes",
                            limit: max_bytes,
                            actual: out_cap_usize,
                        },
                    );
                }
                let value = match caller.data_mut().wit.field_value(&key) {
                    Ok(Some(value)) => value,
                    Ok(None) => return Ok(-1),
                    Err(err) => return fail_host(&mut caller, err),
                };
                copy_to_guest(&mut caller, out_ptr, out_cap, &value, max_bytes)
            },
        )
        .map_err(|err| WasmHostError::Execution(format!("read_field link failed: {err}")))?;
    linker
        .func_wrap(
            QUORIX_WIT_HOST_INTERFACE,
            WIT_HOST_EMIT_SCORE,
            move |mut caller: Caller<'_, ExecutionState>,
                  score: f64|
                  -> Result<i32, wasmtime::Error> {
                let result = caller.data_mut().wit.emit_score(score);
                match result {
                    Ok(()) => Ok(0),
                    Err(err) => fail_host(&mut caller, err),
                }
            },
        )
        .map_err(|err| WasmHostError::Execution(format!("emit_score link failed: {err}")))?;
    linker
        .func_wrap(
            QUORIX_WIT_HOST_INTERFACE,
            WIT_HOST_TRANSFORM_DOC,
            move |mut caller: Caller<'_, ExecutionState>,
                  in_ptr: i32,
                  in_len: i32,
                  out_ptr: i32,
                  out_cap: i32|
                  -> Result<i32, wasmtime::Error> {
                let input = read_guest_bytes(&mut caller, in_ptr, in_len, max_bytes)?;
                let transformed = match caller.data_mut().wit.transform_doc(&input) {
                    Ok(transformed) => transformed,
                    Err(err) => return fail_host(&mut caller, err),
                };
                copy_to_guest(&mut caller, out_ptr, out_cap, &transformed, max_bytes)
            },
        )
        .map_err(|err| WasmHostError::Execution(format!("transform_doc link failed: {err}")))?;
    Ok(())
}
