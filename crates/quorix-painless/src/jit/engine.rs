//! Runnable Tier-1 Cranelift JIT backend.

#![deny(unsafe_code)]

use cranelift_codegen::Context;
use cranelift_codegen::control::ControlPlane;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use crate::arena::ScriptArena;
use crate::bytecode::{CallSite, Constant};
use crate::context::ScriptContext;
use crate::error::{CompileError, CompileResult};
use crate::ir::{PainlessType, TypedScript};
use crate::runtime_error::{
    ERR_CALL_DEPTH_EXCEEDED, ERR_CANCELLED, ERR_DIVISION_BY_ZERO, ERR_FUEL_EXHAUSTED,
    ERR_INDEX_OUT_OF_BOUNDS, ERR_MEMORY_LIMIT_EXCEEDED, ERR_NULL_POINTER, ERR_TYPE_ERROR,
    ScriptError,
};
use crate::typecheck::{IntoScript, compile_to_ir};
use crate::value::DefValue;
use crate::vm::{DEFAULT_FUEL_LIMIT, ExecutionOutput, Tier0Inputs};
use crate::vm_ctx::{DEFAULT_MAX_CALL_DEPTH, SCRIPT_OK, ScriptHelperVtable, ScriptVmCtx};

use std::sync::Arc;

use super::codeslab::CodeSlabResult;
use super::compiler::{CompiledClifModule, compile_clif_module};
use super::exec::invoke_main;
use super::runtime::Tier1Runtime;
use super::slab_manager::{CodeSlabConfig, CodeSlabManager, CodeSlabStats, CompiledSlabScript};
use super::verifier::verify_zero_traps;

/// Zero-trap Tier-1 Cranelift JIT configuration and compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier1JitEngine {
    /// Loop/fuel budget for one script execution.
    pub fuel: i64,
    /// Maximum nested user-function call depth.
    pub max_call_depth: u32,
}

impl Default for Tier1JitEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier1JitEngine {
    /// Creates an engine with Tier-0-equivalent default limits.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fuel: DEFAULT_FUEL_LIMIT,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
        }
    }

    /// Sets the fuel budget.
    #[must_use]
    pub const fn with_fuel(mut self, fuel: i64) -> Self {
        self.fuel = fuel;
        self
    }

    /// Sets the maximum call depth.
    #[must_use]
    pub const fn with_max_call_depth(mut self, max_call_depth: u32) -> Self {
        self.max_call_depth = max_call_depth;
        self
    }

    /// Executes an already compiled Tier-1 program against `arena` and `inputs`.
    pub fn execute<'a>(
        &self,
        program: &CompiledTier1,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        program.execute(arena, inputs)
    }

    /// Creates a sealed-slab Tier-1 engine inheriting this engine's fuel and
    /// call-depth limits.
    #[must_use]
    pub fn slab_engine(&self) -> SlabTier1Engine {
        SlabTier1Engine::from_tier1(*self)
    }

    /// Compiles a script into a fresh sealed `CodeSlab` manager.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on compilation, emission, memory, or ceiling
    /// failures.
    pub fn compile_slab<I: IntoScript>(
        &self,
        input: I,
        context: ScriptContext,
    ) -> CodeSlabResult<CompiledSlabScript> {
        self.slab_engine().compile(input, context)
    }

    /// Lowers and seals already type-checked script IR into a fresh sealed
    /// `CodeSlab` manager.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_slab_ir(&self, ir: &TypedScript) -> CodeSlabResult<CompiledSlabScript> {
        self.slab_engine().compile_ir(ir)
    }

    /// Parses, type-checks, verifies, and JIT-compiles a script.
    pub fn compile<I: IntoScript>(
        &self,
        input: I,
        context: ScriptContext,
    ) -> CompileResult<CompiledTier1> {
        let ir = compile_to_ir(input, context)?;
        self.compile_ir(&ir)
    }

    /// Verifies and JIT-compiles an already type-checked script IR.
    pub fn compile_ir(&self, ir: &TypedScript) -> CompileResult<CompiledTier1> {
        let builder = JITBuilder::with_flags(&[], default_libcall_names())
            .map_err(|err| jit_compile_error(format!("failed to create JIT builder: {err}")))?;
        let mut module = JITModule::new(builder);
        let target = module.target_config();
        let clif = compile_clif_module(ir, target)?;
        let CompiledClifModule {
            functions,
            constants,
            call_sites,
            context,
            result_type,
        } = clif;

        // These helpers need objects or document state that only the Tier-0 VM has.
        if let Some(site) = call_sites.iter().find(|site| {
            site.owner == "ScoreHelpers"
                && (site.method.starts_with("decayGeo")
                    || site.method.starts_with("decayDate")
                    || site.method.ends_with("TermFreq")
                    || site.method.ends_with("DocFreq")
                    || site.method == "termFreq"
                    || site.method == "docFreq"
                    || site.method == "randomScore")
        }) {
            return Err(jit_compile_error(format!(
                "{} is not supported by the Tier-1 JIT",
                site.method
            )));
        }

        let mut func_ids = Vec::with_capacity(functions.len());
        for (index, function) in functions.iter().enumerate() {
            verify_zero_traps(&function.function).map_err(|violation| {
                jit_compile_error(format!(
                    "zero-trap verification failed for {}: {violation}",
                    function.name
                ))
            })?;
            let symbol = format!("quorix_t1_{index}");
            let id = module
                .declare_function(&symbol, Linkage::Local, &function.function.signature)
                .map_err(|err| jit_compile_error(format!("declare failed: {err}")))?;
            if id.as_u32() != index as u32 {
                return Err(jit_compile_error(format!(
                    "unexpected function id {} for index {index}",
                    id.as_u32()
                )));
            }
            func_ids.push(id);
        }

        let mut machine_traps = 0usize;
        for (index, function) in functions.into_iter().enumerate() {
            // Compile a clone in a scratch context first so MachBuffer trap
            // metadata can be inspected before JIT memory is populated.
            {
                let mut check_ctx = Context::for_function(function.function.clone());
                let mut control_plane = ControlPlane::default();
                let compiled = check_ctx
                    .compile(module.isa(), &mut control_plane)
                    .map_err(|err| {
                        jit_compile_error(format!(
                            "Cranelift compilation failed for {}: {err:?}",
                            function.name
                        ))
                    })?;
                machine_traps += compiled.buffer.traps().len();
            }
            if machine_traps > 0 {
                return Err(jit_compile_error(format!(
                    "compiled machine code for {} contains {machine_traps} trap record(s)",
                    function.name
                )));
            }
            let mut context = module.make_context();
            context.func = function.function;
            module
                .define_function(func_ids[index], &mut context)
                .map_err(|err| jit_compile_error(format!("define_function failed: {err}")))?;
        }
        module
            .finalize_definitions()
            .map_err(|err| jit_compile_error(format!("finalize_definitions failed: {err}")))?;
        let main_ptr = module.get_finalized_function(func_ids[0]);
        Ok(CompiledTier1 {
            module,
            main_ptr,
            constants,
            call_sites,
            _context: context,
            _result_type: result_type,
            fuel: self.fuel,
            max_call_depth: self.max_call_depth,
            machine_trap_records: machine_traps,
        })
    }
}

fn jit_compile_error(message: impl Into<String>) -> CompileError {
    CompileError::new(1, 1, 0, message, "jit")
}

fn script_error_from_status(status: i32) -> ScriptError {
    match status {
        ERR_MEMORY_LIMIT_EXCEEDED => {
            ScriptError::IllegalStateMessage("script arena memory limit exceeded".to_owned())
        }
        ERR_FUEL_EXHAUSTED => ScriptError::FuelExhausted,
        ERR_CANCELLED => ScriptError::Cancelled,
        ERR_CALL_DEPTH_EXCEEDED => ScriptError::CallDepthExceeded,
        ERR_NULL_POINTER => ScriptError::NullPointer,
        ERR_DIVISION_BY_ZERO => ScriptError::DivisionByZero,
        ERR_INDEX_OUT_OF_BOUNDS => ScriptError::IndexOutOfBounds,
        ERR_TYPE_ERROR => ScriptError::TypeError,
        _ => ScriptError::IllegalStateMessage(format!("script error status {status}")),
    }
}

/// A compiled, finalized Tier-1 JIT module.
pub struct CompiledTier1 {
    module: JITModule,
    main_ptr: *const u8,
    constants: Vec<Constant>,
    call_sites: Vec<CallSite>,
    _context: ScriptContext,
    _result_type: Option<PainlessType>,
    fuel: i64,
    max_call_depth: u32,
    machine_trap_records: usize,
}

impl std::fmt::Debug for CompiledTier1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledTier1")
            .field("constants", &self.constants.len())
            .field("call_sites", &self.call_sites.len())
            .field("fuel", &self.fuel)
            .field("max_call_depth", &self.max_call_depth)
            .field("machine_trap_records", &self.machine_trap_records)
            .finish_non_exhaustive()
    }
}

impl CompiledTier1 {
    /// Returns the number of `MachBuffer` trap metadata records observed while
    /// compiling this module's machine code (always zero for Tier-1 output).
    #[must_use]
    pub const fn machine_trap_records(&self) -> usize {
        self.machine_trap_records
    }

    /// Alias for [`Self::execute`].
    pub fn run<'a>(
        &self,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        self.execute(arena, inputs)
    }

    /// Keeps the owning JIT module reachable for the lifetime of the compiled
    /// entity; returns its finalized entry address for diagnostics.
    #[must_use]
    pub fn entry_address(&self) -> usize {
        self.main_ptr as usize
    }

    /// Executes the compiled Tier-1 entry against `arena` and `inputs`.
    pub fn execute<'a>(
        &self,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        // Keep module alive through the call by borrowing it.
        let _ = &self.module;
        let main_ptr = self.main_ptr;
        arena.set_freeze_enabled(self._context.params_unmodifiable());
        execute_compiled(
            &self.constants,
            &self.call_sites,
            self.fuel,
            self.max_call_depth,
            arena,
            inputs,
            |ctx| invoke_main(main_ptr, ctx),
        )
    }
}

pub(super) fn execute_compiled<'a>(
    constants: &[Constant],
    call_sites: &[CallSite],
    fuel: i64,
    max_call_depth: u32,
    arena: &mut ScriptArena,
    inputs: &Tier0Inputs<'a>,
    invoke: impl FnOnce(*mut ScriptVmCtx) -> i32,
) -> Result<ExecutionOutput, ScriptError> {
    let vtable = ScriptHelperVtable::default_vtable();
    let mut ctx = ScriptVmCtx::new(arena, &vtable, fuel);
    ctx.max_call_depth = max_call_depth;
    ctx.cancel = inputs.cancel.map_or(std::ptr::null(), std::ptr::from_ref);
    if ctx.is_cancelled() {
        return Err(ScriptError::Cancelled);
    }
    let mut runtime = Tier1Runtime::new(constants, call_sites, inputs);
    ctx.host = std::ptr::addr_of_mut!(runtime).cast();
    let status = invoke(std::ptr::from_mut(&mut ctx));
    ctx.host = std::ptr::null_mut();
    arena.thaw_maps();
    if status == SCRIPT_OK {
        let value: DefValue = ctx.ret_val;
        let fuel_remaining = ctx.fuel;
        let emitted = std::mem::take(&mut runtime.emitted);
        Ok(ExecutionOutput {
            value,
            emitted,
            fuel_remaining,
            steps: 0,
        })
    } else {
        let err = ctx
            .take_error()
            .unwrap_or_else(|| script_error_from_status(status));
        Err(surface_thrown(err, runtime.pending_thrown.take(), arena))
    }
}

/// An uncaught `throw new X(msg)` leaves the script with the class and message of `X`, as in the
/// interpreter.
fn surface_thrown(err: ScriptError, thrown: Option<DefValue>, arena: &ScriptArena) -> ScriptError {
    if !matches!(err, ScriptError::UserThrown) {
        return err;
    }
    thrown
        .and_then(|value| super::runtime::thrown_exception(arena, value))
        .and_then(|(kind, message)| ScriptError::from_thrown(&kind, message))
        .unwrap_or(err)
}

/// Tier-1 engine backed by sealed RX `CodeSlab` memory with global ceiling
/// enforcement and relocation-safe compaction.
#[derive(Debug, Clone)]
pub struct SlabTier1Engine {
    jit: Tier1JitEngine,
    manager: Arc<CodeSlabManager>,
}

impl Default for SlabTier1Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl SlabTier1Engine {
    /// Creates a slab-backed Tier-1 engine with default limits and default
    /// slab configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            jit: Tier1JitEngine::new(),
            manager: Arc::new(CodeSlabManager::new()),
        }
    }

    /// Creates a slab-backed Tier-1 engine with explicit slab configuration.
    #[must_use]
    pub fn with_config(config: CodeSlabConfig) -> Self {
        Self {
            jit: Tier1JitEngine::new(),
            manager: Arc::new(CodeSlabManager::with_config(config)),
        }
    }

    /// Creates a slab-backed engine inheriting `jit`'s runtime limits.
    #[must_use]
    pub fn from_tier1(jit: Tier1JitEngine) -> Self {
        Self {
            jit,
            manager: Arc::new(CodeSlabManager::new()),
        }
    }

    /// Creates a slab-backed engine inheriting `jit`'s runtime limits and an
    /// explicit slab configuration.
    #[must_use]
    pub fn from_tier1_with_config(jit: Tier1JitEngine, config: CodeSlabConfig) -> Self {
        Self {
            jit,
            manager: Arc::new(CodeSlabManager::with_config(config)),
        }
    }

    /// Returns the underlying Tier-1 runtime configuration.
    #[must_use]
    pub const fn jit_config(&self) -> Tier1JitEngine {
        self.jit
    }

    /// Sets the fuel budget for scripts compiled by this engine.
    #[must_use]
    pub fn with_fuel(mut self, fuel: i64) -> Self {
        self.jit = self.jit.with_fuel(fuel);
        self
    }

    /// Sets the maximum call depth for scripts compiled by this engine.
    #[must_use]
    pub fn with_max_call_depth(mut self, max_call_depth: u32) -> Self {
        self.jit = self.jit.with_max_call_depth(max_call_depth);
        self
    }

    /// Returns the fuel budget.
    #[must_use]
    pub const fn fuel(&self) -> i64 {
        self.jit.fuel
    }

    /// Returns the maximum user-function call depth.
    #[must_use]
    pub const fn max_call_depth(&self) -> u32 {
        self.jit.max_call_depth
    }

    /// Returns a reference to the shared slab manager.
    #[must_use]
    pub fn manager(&self) -> &CodeSlabManager {
        &self.manager
    }

    /// Returns a shared `Arc` to the slab manager.
    #[must_use]
    pub fn manager_arc(&self) -> Arc<CodeSlabManager> {
        Arc::clone(&self.manager)
    }

    /// Returns the slab manager's current telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> CodeSlabStats {
        self.manager.stats()
    }

    /// Parses, type-checks, lowers, and seals a script into a slab.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on compilation, emission, memory, or ceiling
    /// failures.
    pub fn compile<I: IntoScript>(
        &self,
        input: I,
        context: ScriptContext,
    ) -> CodeSlabResult<CompiledSlabScript> {
        let ir = compile_to_ir(input, context)?;
        self.compile_ir(&ir)
    }

    /// Lowers and seals an already type-checked script IR.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_ir(&self, ir: &TypedScript) -> CodeSlabResult<CompiledSlabScript> {
        let target = super::object_loader::host_object_target_config()?;
        let module = compile_clif_module(ir, target)?;
        self.compile_clif(module)
    }

    /// Seals an already lowered `CompiledClifModule` into a slab.
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_clif(&self, module: CompiledClifModule) -> CodeSlabResult<CompiledSlabScript> {
        self.manager
            .compile_clif_module_with_limits(module, self.jit.fuel, self.jit.max_call_depth)
    }

    /// Alias for [`Self::compile_clif`].
    ///
    /// # Errors
    ///
    /// Returns a [`CodeSlabError`] on emission, memory, or ceiling failures.
    pub fn compile_clif_module(
        &self,
        module: CompiledClifModule,
    ) -> CodeSlabResult<CompiledSlabScript> {
        self.compile_clif(module)
    }

    /// Executes a compiled slab script against `arena` and `inputs`.
    ///
    /// # Errors
    ///
    /// Returns a [`ScriptError`] from the script.
    pub fn execute<'a>(
        &self,
        program: &CompiledSlabScript,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        program.execute(arena, inputs)
    }
}

/// Parses, type-checks, verifies, and JIT-compiles a Tier-1 script with defaults.
pub fn compile_tier1<I: IntoScript>(
    input: I,
    context: ScriptContext,
) -> CompileResult<CompiledTier1> {
    Tier1JitEngine::new().compile(input, context)
}

/// Verifies and JIT-compiles an existing typed IR with defaults.
pub fn compile_tier1_ir(ir: &TypedScript) -> CompileResult<CompiledTier1> {
    Tier1JitEngine::new().compile_ir(ir)
}

impl CompiledTier1 {
    /// Convenience wrapper to execute with a fresh default arena.
    pub fn run_with_default_arena<'a>(
        &self,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<(ExecutionOutput, ScriptArena), ScriptError> {
        let mut arena = ScriptArena::with_default_limits();
        let output = self.execute(&mut arena, inputs)?;
        Ok((output, arena))
    }
}
