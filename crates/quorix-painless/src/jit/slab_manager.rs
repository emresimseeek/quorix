//! Global sealed `CodeSlab` manager, 256 MB ceiling, and relocation-safe
//! compaction.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use crate::arena::ScriptArena;
use crate::bytecode::{CallSite, Constant};
use crate::context::ScriptContext;
use crate::ir::{PainlessType, TypedScript};
use crate::runtime_error::ScriptError;
use crate::typecheck::{IntoScript, compile_to_ir};
use crate::vm::{DEFAULT_FUEL_LIMIT, ExecutionOutput, Tier0Inputs};
use crate::vm_ctx::DEFAULT_MAX_CALL_DEPTH;

use super::codeslab::{
    CodeSlab, CodeSlabError, CodeSlabResult, DEFAULT_CODESLAB_BYTES, DEFAULT_COMPACTION_THRESHOLD,
    DEFAULT_MAX_CODESLAB_BYTES, MAX_CODESLAB_BYTES, MIN_CODESLAB_BYTES, SlabAccounting,
    align_to_page,
};
use super::compiler::{CompiledClifModule, compile_clif_module};
use super::object_loader::{ObjectImage, emit_object_image};

/// Configuration for [`CodeSlabManager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodeSlabConfig {
    /// Standard slab size in bytes (`64 KiB ..= 256 KiB`, rounded up to the
    /// system page size). A single larger script gets a dedicated larger slab.
    pub slab_bytes: usize,
    /// Global mapped executable memory ceiling in bytes.
    pub max_bytes: usize,
    /// Dead-byte fraction above which a slab is compacted.
    pub compaction_threshold: f64,
}

impl Default for CodeSlabConfig {
    fn default() -> Self {
        Self {
            slab_bytes: DEFAULT_CODESLAB_BYTES,
            max_bytes: DEFAULT_MAX_CODESLAB_BYTES,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
        }
    }
}

impl CodeSlabConfig {
    /// Creates the default slab manager configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the standard slab size.
    #[must_use]
    pub const fn with_slab_bytes(mut self, slab_bytes: usize) -> Self {
        self.slab_bytes = slab_bytes;
        self
    }

    /// Sets the global mapped executable memory ceiling.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Sets the dead-byte compaction threshold.
    #[must_use]
    pub const fn with_compaction_threshold(mut self, compaction_threshold: f64) -> Self {
        self.compaction_threshold = compaction_threshold;
        self
    }

    fn normalized(self) -> Self {
        let clamped = self
            .slab_bytes
            .clamp(MIN_CODESLAB_BYTES, MAX_CODESLAB_BYTES);
        let slab_bytes = align_to_page(clamped).unwrap_or(DEFAULT_CODESLAB_BYTES);
        let compaction_threshold = if self.compaction_threshold.is_finite() {
            self.compaction_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_COMPACTION_THRESHOLD
        };
        Self {
            slab_bytes,
            max_bytes: self.max_bytes,
            compaction_threshold,
        }
    }
}

/// Telemetry snapshot for a [`CodeSlabManager`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CodeSlabStats {
    /// Number of currently mapped slabs owned or in flight for this manager.
    pub active_slabs: usize,
    /// Total mapped executable bytes, including lazy-unmapped old slabs.
    pub total_mapped_bytes: usize,
    /// Bytes occupied by live scripts.
    pub live_code_bytes: usize,
    /// Bytes occupied by dead/evicted script regions awaiting compaction.
    pub dead_code_bytes: usize,
    /// Number of successful relocation-safe compaction passes.
    pub compactions_run: u64,
    /// Number of slabs actually `munmap`'d in `Drop`.
    pub slabs_unmapped: u64,
    /// Number of scripts removed/evicted by the manager.
    pub evictions: u64,
    /// Number of compile requests rejected by the global byte ceiling.
    pub ceiling_rejections: u64,
}

/// Immutable snapshot of a script's live sealed code location. Holding this
/// handle keeps the underlying [`CodeSlab`] mapped for the call duration.
pub struct SlabScriptHandle {
    slab: Arc<CodeSlab>,
    entry_offset: usize,
    script_id: u64,
}

impl fmt::Debug for SlabScriptHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlabScriptHandle")
            .field("script_id", &self.script_id)
            .field("entry_offset", &self.entry_offset)
            .field("slab", &self.slab)
            .finish()
    }
}

impl SlabScriptHandle {
    fn new(slab: Arc<CodeSlab>, entry_offset: usize, script_id: u64) -> Self {
        Self {
            slab,
            entry_offset,
            script_id,
        }
    }

    /// Returns the slab containing this script.
    #[must_use]
    pub fn slab(&self) -> &Arc<CodeSlab> {
        &self.slab
    }

    /// Returns the entry offset within the slab.
    #[must_use]
    pub const fn entry_offset(&self) -> usize {
        self.entry_offset
    }

    /// Returns the absolute entry address.
    #[must_use]
    pub fn entry_address(&self) -> usize {
        self.slab.base_address() + self.entry_offset
    }

    /// Returns the stable script ID.
    #[must_use]
    pub const fn script_id(&self) -> u64 {
        self.script_id
    }
}

struct ScriptSlot {
    current: RwLock<Option<Arc<SlabScriptHandle>>>,
}

impl ScriptSlot {
    fn new(handle: Arc<SlabScriptHandle>) -> Self {
        Self {
            current: RwLock::new(Some(handle)),
        }
    }

    fn load(&self) -> Option<Arc<SlabScriptHandle>> {
        self.current
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn swap(&self, handle: Arc<SlabScriptHandle>) -> Option<Arc<SlabScriptHandle>> {
        self.current
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(handle)
    }

    fn clear(&self) -> Option<Arc<SlabScriptHandle>> {
        self.current
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// A compiled Tier-1 script backed by a sealed RX `Arc<CodeSlab>`.
pub struct CompiledSlabScript {
    id: u64,
    slot: Arc<ScriptSlot>,
    constants: Vec<Constant>,
    call_sites: Vec<CallSite>,
    context: ScriptContext,
    result_type: Option<PainlessType>,
    fuel: i64,
    max_call_depth: u32,
    machine_trap_records: usize,
}

impl fmt::Debug for CompiledSlabScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledSlabScript")
            .field("id", &self.id)
            .field("constants", &self.constants.len())
            .field("call_sites", &self.call_sites.len())
            .field("fuel", &self.fuel)
            .field("max_call_depth", &self.max_call_depth)
            .field("machine_trap_records", &self.machine_trap_records)
            .field("evicted", &self.is_evicted())
            .finish_non_exhaustive()
    }
}

impl CompiledSlabScript {
    /// Returns the stable manager-assigned script ID.
    #[must_use]
    pub const fn script_id(&self) -> u64 {
        self.id
    }

    /// Returns the number of machine `MachBuffer` trap records (always zero
    /// for zero-trap verified Tier-1 scripts).
    #[must_use]
    pub const fn machine_trap_records(&self) -> usize {
        self.machine_trap_records
    }

    /// Returns the script's original [`ScriptContext`].
    #[must_use]
    pub const fn context(&self) -> ScriptContext {
        self.context
    }

    /// Returns the inferred script result type, if any.
    #[must_use]
    pub const fn result_type(&self) -> Option<&PainlessType> {
        self.result_type.as_ref()
    }

    /// Returns `true` after the script has been evicted from its manager.
    #[must_use]
    pub fn is_evicted(&self) -> bool {
        self.slot.load().is_none()
    }

    /// Returns the current sealed slab entry address, or zero when evicted.
    #[must_use]
    pub fn entry_address(&self) -> usize {
        self.slot
            .load()
            .as_deref()
            .map_or(0, SlabScriptHandle::entry_address)
    }

    /// Returns the live `Arc<CodeSlab>` for diagnostics/tests, or `None` when
    /// evicted.
    #[must_use]
    pub fn slab(&self) -> Option<Arc<CodeSlab>> {
        self.slot.load().map(|handle| Arc::clone(handle.slab()))
    }

    /// Alias for [`Self::execute`].
    ///
    /// # Errors
    ///
    /// Returns a [`ScriptError`] from the script, or an eviction error when the
    /// script was removed from its manager.
    pub fn run<'a>(
        &self,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        self.execute(arena, inputs)
    }

    /// Executes the script from its current sealed `CodeSlab`.
    ///
    /// The live `Arc<CodeSlab>` is held by an `Arc<SlabScriptHandle>` for the
    /// entire call, so concurrent eviction or compaction can never unmap the
    /// executing mapping beneath this call.
    ///
    /// # Errors
    ///
    /// Returns a [`ScriptError`] from the script, or an eviction error when the
    /// script was removed from its manager.
    pub fn execute<'a>(
        &self,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        let handle = self.slot.load().ok_or_else(|| {
            ScriptError::IllegalStateMessage(format!(
                "Tier-1 code slab script {} has been evicted",
                self.id
            ))
        })?;
        arena.set_freeze_enabled(self.context.params_unmodifiable());
        super::engine::execute_compiled(
            &self.constants,
            &self.call_sites,
            self.fuel,
            self.max_call_depth,
            arena,
            inputs,
            |ctx| handle.slab().execute_at(handle.entry_offset(), ctx),
        )
    }

    /// Convenience wrapper to execute with a fresh default arena.
    ///
    /// # Errors
    ///
    /// Returns a [`ScriptError`] from the script.
    pub fn run_with_default_arena<'a>(
        &self,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<(ExecutionOutput, ScriptArena), ScriptError> {
        let mut arena = ScriptArena::with_default_limits();
        let output = self.execute(&mut arena, inputs)?;
        Ok((output, arena))
    }
}

struct SlabAlloc {
    script_id: u64,
    size: usize,
    alive: bool,
}

struct SlabRecord {
    slab_id: u64,
    slab: Arc<CodeSlab>,
    used: usize,
    allocations: Vec<SlabAlloc>,
    live_bytes: usize,
    dead_bytes: usize,
}

impl SlabRecord {
    fn new(slab_id: u64, slab: Arc<CodeSlab>) -> Self {
        Self {
            slab_id,
            slab,
            used: 0,
            allocations: Vec::new(),
            live_bytes: 0,
            dead_bytes: 0,
        }
    }

    fn free_offset(&self, alignment: usize, size: usize) -> Option<usize> {
        let offset = align_up(self.used, alignment);
        let end = offset.checked_add(size)?;
        (end <= self.slab.len()).then_some(offset)
    }

    fn push_alloc(&mut self, script_id: u64, offset: usize, size: usize) {
        self.used = offset + size;
        self.allocations.push(SlabAlloc {
            script_id,
            size,
            alive: true,
        });
        self.live_bytes += size;
    }

    fn mark_dead(&mut self, script_id: u64) -> bool {
        let Some(alloc) = self
            .allocations
            .iter_mut()
            .find(|alloc| alloc.script_id == script_id && alloc.alive)
        else {
            return false;
        };
        alloc.alive = false;
        self.live_bytes -= alloc.size;
        self.dead_bytes += alloc.size;
        true
    }

    fn dead_ratio(&self) -> f64 {
        let total = self.live_bytes + self.dead_bytes;
        if total == 0 {
            0.0
        } else {
            self.dead_bytes as f64 / total as f64
        }
    }
}

struct ScriptRecord {
    module: Arc<CompiledClifModule>,
    slot: Arc<ScriptSlot>,
    slab_id: u64,
    offset: usize,
    size: usize,
}

struct ManagerState {
    accounting: Arc<SlabAccounting>,
    slabs: Vec<SlabRecord>,
    scripts: HashMap<u64, ScriptRecord>,
    next_script_id: u64,
    next_slab_id: u64,
    compactions_run: u64,
    evictions: u64,
    ceiling_rejections: u64,
}

impl ManagerState {
    fn new(accounting: Arc<SlabAccounting>) -> Self {
        Self {
            accounting,
            slabs: Vec::new(),
            scripts: HashMap::new(),
            next_script_id: 1,
            next_slab_id: 1,
            compactions_run: 0,
            evictions: 0,
            ceiling_rejections: 0,
        }
    }

    fn create_mapped_slab(
        &mut self,
        len: usize,
        max_bytes: usize,
    ) -> CodeSlabResult<Arc<CodeSlab>> {
        let mapped = self.accounting.mapped_bytes.load(Ordering::Acquire);
        let required = mapped
            .checked_add(len)
            .ok_or(CodeSlabError::CeilingExceeded {
                required: len,
                max_bytes,
            })?;
        if required > max_bytes {
            self.ceiling_rejections += 1;
            return Err(CodeSlabError::CeilingExceeded {
                required: len,
                max_bytes,
            });
        }
        let slab = CodeSlab::map_with_accounting(len, Some(Arc::clone(&self.accounting)))
            .map_err(|err| CodeSlabError::Memory(err.to_string()))?;
        Ok(slab)
    }

    fn allocate_image(
        &mut self,
        config: &CodeSlabConfig,
        image: &ObjectImage,
        script_id: u64,
    ) -> CodeSlabResult<(Arc<CodeSlab>, u64, usize, usize, usize)> {
        let size = image.allocation_size();
        let alignment = image.alignment().max(16);

        if let Some(index) = self
            .slabs
            .iter()
            .position(|record| record.free_offset(alignment, size).is_some())
        {
            let record = &mut self.slabs[index];
            let offset = record
                .free_offset(alignment, size)
                .ok_or_else(|| CodeSlabError::Memory("slab allocation drifted".to_owned()))?;
            let slab = Arc::clone(&record.slab);
            let entry_in_region =
                slab.with_writable_region(offset, size, |dst, addr| image.write_to(dst, addr))?;
            record.push_alloc(script_id, offset, size);
            return Ok((
                Arc::clone(&slab),
                record.slab_id,
                offset,
                size,
                offset + entry_in_region,
            ));
        }

        let desired = config.slab_bytes.max(size);
        let slab_len = align_to_page(desired).ok_or_else(|| {
            CodeSlabError::Memory("code slab length overflows alignment".to_owned())
        })?;
        let slab = self.create_mapped_slab(slab_len, config.max_bytes)?;
        let entry_in_region =
            slab.with_writable_region(0, size, |dst, addr| image.write_to(dst, addr))?;
        let slab_id = self.next_slab_id;
        self.next_slab_id += 1;
        let mut record = SlabRecord::new(slab_id, Arc::clone(&slab));
        record.push_alloc(script_id, 0, size);
        self.slabs.push(record);
        Ok((slab, slab_id, 0, size, entry_in_region))
    }
}

struct PendingSlab {
    slab_id: u64,
    slab: Arc<CodeSlab>,
    used: usize,
}

impl PendingSlab {
    fn free_offset(&self, alignment: usize, size: usize) -> Option<usize> {
        let offset = align_up(self.used, alignment);
        let end = offset.checked_add(size)?;
        (end <= self.slab.len()).then_some(offset)
    }
}

struct PendingAlloc {
    script_id: u64,
    slot: Arc<ScriptSlot>,
    slab_index: usize,
    slab_id: u64,
    offset: usize,
    size: usize,
    entry_offset: usize,
}

/// Global sealed `CodeSlab` manager with a configurable memory ceiling and
/// relocation-safe compaction.
pub struct CodeSlabManager {
    config: CodeSlabConfig,
    inner: Mutex<ManagerState>,
}

impl fmt::Debug for CodeSlabManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodeSlabManager")
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl Default for CodeSlabManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeSlabManager {
    /// Creates a manager with default slab configuration (`128 KiB` slabs,
    /// `256 MiB` ceiling, `0.50` compaction threshold).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(CodeSlabConfig::default())
    }

    /// Creates a manager with explicit bounds.
    #[must_use]
    pub fn with_config(config: CodeSlabConfig) -> Self {
        let config = config.normalized();
        let accounting = Arc::new(SlabAccounting::default());
        Self {
            config,
            inner: Mutex::new(ManagerState::new(accounting)),
        }
    }

    /// Returns the normalized manager configuration.
    #[must_use]
    pub const fn config(&self) -> CodeSlabConfig {
        self.config
    }

    fn lock_state(&self) -> MutexGuard<'_, ManagerState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Parses, type-checks, lowers, and seals a script into a slab.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on compile, emission, memory, or ceiling
    /// failures.
    pub fn compile<I: IntoScript>(
        &self,
        input: I,
        context: ScriptContext,
    ) -> CodeSlabResult<CompiledSlabScript> {
        let ir = compile_to_ir(input, context)?;
        self.compile_ir_with_limits(&ir, DEFAULT_FUEL_LIMIT, DEFAULT_MAX_CALL_DEPTH)
    }

    /// Lowers and seals an already type-checked script IR with default limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on compile, emission, memory, or ceiling
    /// failures.
    pub fn compile_ir(&self, ir: &TypedScript) -> CodeSlabResult<CompiledSlabScript> {
        self.compile_ir_with_limits(ir, DEFAULT_FUEL_LIMIT, DEFAULT_MAX_CALL_DEPTH)
    }

    /// Lowers and seals an already type-checked script IR with explicit
    /// runtime limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on compile, emission, memory, or ceiling
    /// failures.
    pub fn compile_ir_with_limits(
        &self,
        ir: &TypedScript,
        fuel: i64,
        max_call_depth: u32,
    ) -> CodeSlabResult<CompiledSlabScript> {
        let target = super::object_loader::host_object_target_config()?;
        let module = compile_clif_module(ir, target)?;
        self.compile_clif_module_with_limits(module, fuel, max_call_depth)
    }

    /// Seals an already lowered `CompiledClifModule` with default limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_clif_module(
        &self,
        module: CompiledClifModule,
    ) -> CodeSlabResult<CompiledSlabScript> {
        self.compile_clif_module_with_limits(module, DEFAULT_FUEL_LIMIT, DEFAULT_MAX_CALL_DEPTH)
    }

    /// Seals an already lowered `CompiledClifModule` with explicit runtime
    /// limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_clif_module_with_limits(
        &self,
        module: CompiledClifModule,
        fuel: i64,
        max_call_depth: u32,
    ) -> CodeSlabResult<CompiledSlabScript> {
        let image = emit_object_image(&module)?;
        let constants = module.constants.clone();
        let call_sites = module.call_sites.clone();
        let context = module.context;
        let result_type = module.result_type.clone();

        let mut state = self.lock_state();
        let script_id = state.next_script_id;
        let (slab, slab_id, offset, size, entry_offset) =
            state.allocate_image(&self.config, &image, script_id)?;
        state.next_script_id += 1;

        let handle = Arc::new(SlabScriptHandle::new(slab, entry_offset, script_id));
        let slot = Arc::new(ScriptSlot::new(handle));
        state.scripts.insert(
            script_id,
            ScriptRecord {
                module: Arc::new(module),
                slot: Arc::clone(&slot),
                slab_id,
                offset,
                size,
            },
        );
        Ok(CompiledSlabScript {
            id: script_id,
            slot,
            constants,
            call_sites,
            context,
            result_type,
            fuel,
            max_call_depth,
            machine_trap_records: 0,
        })
    }

    /// Marks a script dead, clears its live slot, and triggers compaction when
    /// the owning slab crosses the dead-byte threshold.
    pub fn remove_script(&self, script_id: u64) -> bool {
        let mut state = self.lock_state();
        remove_script_locked(&mut state, &self.config, script_id)
    }

    /// Alias for [`Self::remove_script`].
    pub fn evict(&self, script_id: u64) -> bool {
        self.remove_script(script_id)
    }

    /// Removes every script from the manager and releases all slab references.
    pub fn clear(&self) {
        let mut state = self.lock_state();
        let scripts = std::mem::take(&mut state.scripts);
        for (_, script) in scripts {
            let _ = script.slot.clear();
            state.evictions += 1;
        }
        let slabs = std::mem::take(&mut state.slabs);
        drop(slabs);
    }

    /// Runs relocation-safe compaction on every slab currently over the dead
    /// threshold. Returns the number of compactions performed.
    pub fn maybe_compact(&self) -> usize {
        let mut state = self.lock_state();
        let threshold = self.config.compaction_threshold;
        let candidates: Vec<u64> = state
            .slabs
            .iter()
            .filter(|slab| {
                slab.live_bytes > 0 && slab.dead_bytes > 0 && slab.dead_ratio() > threshold
            })
            .map(|slab| slab.slab_id)
            .collect();
        let mut count = 0;
        for slab_id in candidates {
            if compact_slab(&mut state, &self.config, slab_id).unwrap_or(false) {
                count += 1;
            }
        }
        count
    }

    /// Returns the current telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> CodeSlabStats {
        let state = self.lock_state();
        let live_code_bytes = state.slabs.iter().map(|slab| slab.live_bytes).sum();
        let dead_code_bytes = state.slabs.iter().map(|slab| slab.dead_bytes).sum();
        CodeSlabStats {
            active_slabs: state.accounting.active_slabs.load(Ordering::Acquire),
            total_mapped_bytes: state.accounting.mapped_bytes.load(Ordering::Acquire),
            live_code_bytes,
            dead_code_bytes,
            compactions_run: state.compactions_run,
            slabs_unmapped: state.accounting.slabs_unmapped.load(Ordering::Acquire),
            evictions: state.evictions,
            ceiling_rejections: state.ceiling_rejections,
        }
    }

    /// Returns the number of live scripts registered with the manager.
    #[must_use]
    pub fn script_count(&self) -> usize {
        self.lock_state().scripts.len()
    }

    /// Returns `true` when `script_id` is currently registered.
    #[must_use]
    pub fn contains_script(&self, script_id: u64) -> bool {
        self.lock_state().scripts.contains_key(&script_id)
    }
}

fn remove_script_locked(state: &mut ManagerState, config: &CodeSlabConfig, script_id: u64) -> bool {
    let Some(script) = state.scripts.remove(&script_id) else {
        return false;
    };
    let _ = script.slot.clear();
    state.evictions += 1;
    let slab_id = script.slab_id;

    let Some(index) = state
        .slabs
        .iter()
        .position(|record| record.slab_id == slab_id)
    else {
        return true;
    };
    if !state.slabs[index].mark_dead(script_id) {
        return true;
    }
    if state.slabs[index].live_bytes == 0 {
        let removed = state.slabs.remove(index);
        drop(removed);
        return true;
    }
    if state.slabs[index].dead_ratio() > config.compaction_threshold {
        let _ = compact_slab(state, config, slab_id);
    }
    true
}

fn compact_slab(
    state: &mut ManagerState,
    config: &CodeSlabConfig,
    slab_id: u64,
) -> CodeSlabResult<bool> {
    let Some(old_index) = state
        .slabs
        .iter()
        .position(|record| record.slab_id == slab_id)
    else {
        return Ok(false);
    };
    let old = &state.slabs[old_index];
    if old.live_bytes == 0 {
        let removed = state.slabs.remove(old_index);
        drop(removed);
        return Ok(true);
    }
    let total = old.live_bytes + old.dead_bytes;
    if total == 0 || old.dead_ratio() <= config.compaction_threshold {
        return Ok(false);
    }

    let live: Vec<(u64, Arc<ScriptSlot>, Arc<CompiledClifModule>)> = old
        .allocations
        .iter()
        .filter(|alloc| alloc.alive)
        .map(|alloc| {
            let script = state.scripts.get(&alloc.script_id).ok_or_else(|| {
                CodeSlabError::InvalidObject(format!(
                    "live slab allocation {} has no script record",
                    alloc.script_id
                ))
            })?;
            Ok((
                alloc.script_id,
                Arc::clone(&script.slot),
                Arc::clone(&script.module),
            ))
        })
        .collect::<CodeSlabResult<_>>()?;

    let mut survivors = Vec::with_capacity(live.len());
    for (script_id, slot, module) in live {
        let image = emit_object_image(&module)?;
        survivors.push((script_id, slot, image));
    }

    let mut pending_slabs: Vec<PendingSlab> = Vec::new();
    let mut pending_allocs: Vec<PendingAlloc> = Vec::new();
    for (script_id, slot, image) in survivors {
        let size = image.allocation_size();
        let alignment = image.alignment().max(16);
        let pending_index = if let Some(index) = pending_slabs
            .iter()
            .position(|pending| pending.free_offset(alignment, size).is_some())
        {
            index
        } else {
            let desired = config.slab_bytes.max(size);
            let slab_len = align_to_page(desired).ok_or_else(|| {
                CodeSlabError::Memory("code slab length overflows alignment".to_owned())
            })?;
            let slab = state.create_mapped_slab(slab_len, config.max_bytes)?;
            let pending_id = state.next_slab_id;
            state.next_slab_id += 1;
            pending_slabs.push(PendingSlab {
                slab_id: pending_id,
                slab,
                used: 0,
            });
            pending_slabs.len() - 1
        };

        let pending = &mut pending_slabs[pending_index];
        let offset = pending.free_offset(alignment, size).ok_or_else(|| {
            CodeSlabError::Memory("compaction slab allocation drifted".to_owned())
        })?;
        let slab = Arc::clone(&pending.slab);
        let entry_in_region =
            slab.with_writable_region(offset, size, |dst, addr| image.write_to(dst, addr))?;
        pending.used = offset + size;
        pending_allocs.push(PendingAlloc {
            script_id,
            slot,
            slab_index: pending_index,
            slab_id: pending.slab_id,
            offset,
            size,
            entry_offset: offset + entry_in_region,
        });
    }

    let mut new_records: Vec<SlabRecord> = pending_slabs
        .iter()
        .map(|pending| SlabRecord::new(pending.slab_id, Arc::clone(&pending.slab)))
        .collect();

    let mut old_handles = Vec::with_capacity(pending_allocs.len());
    for alloc in pending_allocs {
        let handle = Arc::new(SlabScriptHandle::new(
            Arc::clone(&pending_slabs[alloc.slab_index].slab),
            alloc.entry_offset,
            alloc.script_id,
        ));
        old_handles.push(alloc.slot.swap(handle));
        new_records[alloc.slab_index].push_alloc(alloc.script_id, alloc.offset, alloc.size);
        if let Some(script) = state.scripts.get_mut(&alloc.script_id) {
            script.slab_id = alloc.slab_id;
            script.offset = alloc.offset;
            script.size = alloc.size;
        }
    }
    drop(old_handles);

    state.slabs.extend(new_records);
    if let Some(index) = state
        .slabs
        .iter()
        .position(|record| record.slab_id == slab_id)
    {
        let removed = state.slabs.remove(index);
        drop(removed);
    }
    state.compactions_run += 1;
    Ok(true)
}

const fn align_up(value: usize, alignment: usize) -> usize {
    let alignment = if alignment == 0 { 1 } else { alignment };
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + (alignment - remainder)
    }
}
