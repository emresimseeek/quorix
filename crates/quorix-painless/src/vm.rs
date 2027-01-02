//! Tier-0 zero-trap register bytecode interpreter.
//!
//! Executes [`CompiledBytecode`] using the per-script [`ScriptArena`] and
//! [`ScriptVmCtx`] safety context. Every loop back-edge consumes one unit of
//! `ctx.fuel`, every user-function call goes through `ctx.enter_call` /
//! `ctx.exit_call` (`DEFAULT_MAX_CALL_DEPTH = 128`), and every division,
//! null-dereference, index access, arena allocation, and string length cap is
//! checked explicitly as a structured [`ScriptError`]. There are no panics
//! and no Rust recursion for script calls (an explicit frame stack is used).

#![deny(unsafe_code)]

use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, LazyLock};

use quorix_common::SecurityContext;

use crate::arena::ScriptArena;
use crate::bytecode::{
    CallSite, CoerceKind, CompareOp, CompiledBytecode, Constant, DynamicBinaryOp, Global,
    Instruction, METHOD_REF_FLAG, MethodRefTarget, NO_TARGET, NumericBinaryOp, NumericKind,
    NumericUnaryOp,
};
use crate::doc_values_bridge::{
    DocValue, DocValuesFieldKind, DocValuesProvider, EMPTY_FIELD_MESSAGE, GeoPoint, ScriptDocValues,
};
use crate::ir::UNKNOWN_DOC_METHOD;
use crate::regex_engine::{CompiledPattern, cached_pattern};
use crate::runtime_error::ScriptError;
use crate::score_helpers;
use crate::stdlib_math::{
    Boolean, Double, Float, Integer, Long, Math, compare_f64, java_double_to_string,
    java_float_to_string, max_f32, max_f64, min_f32, min_f64,
};
use crate::string_utf16::{PainlessString, utf16_len};
use crate::value::{ChunkHandle, DefValue, ValueTag};
use crate::vm_ctx::{DEFAULT_MAX_CALL_DEPTH, SCRIPT_OK, ScriptHelperVtable, ScriptVmCtx};

mod big;
pub(crate) mod ext;
mod kinds;
mod temporal;
mod text;
mod util;

use ext::{Kind, Native};

/// Default fuel budget (loop back-edges / iterations) for one script execution; the limit of a
/// single loop in OpenSearch.
pub const DEFAULT_FUEL_LIMIT: i64 = 1_000_000;
/// Upper bound for a single `new arrays[size]` allocation request.
pub const MAX_ARRAY_SIZE: usize = 1_000_000;

/// Runtime inputs supplied to a Tier-0 script invocation.
#[derive(Clone)]
pub struct Tier0Inputs<'a> {
    /// `params` map (`DefValue` of tag `Map`, or any dynamic value).
    pub params: Option<DefValue>,
    /// Per-document doc values provider backing `doc['field']`.
    pub doc_values: Option<&'a dyn DocValuesProvider>,
    /// Security context enforcing FLS/masking for doc values.
    pub security: Option<&'a SecurityContext>,
    /// `_score` value for `script_score`.
    pub score: f32,
    /// `ctx` map for update/ingest contexts.
    pub ctx: Option<DefValue>,
    /// `state` map for scripted metric aggregations.
    pub state: Option<DefValue>,
    /// Optional cooperative cancellation flag polled at entry and every 4,096 loop iterations.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
}

impl std::fmt::Debug for Tier0Inputs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tier0Inputs")
            .field("params", &self.params)
            .field("has_doc_values", &self.doc_values.is_some())
            .field("has_security", &self.security.is_some())
            .field("score", &self.score)
            .field("ctx", &self.ctx)
            .field("state", &self.state)
            .field("has_cancel", &self.cancel.is_some())
            .finish()
    }
}

impl<'a> Default for Tier0Inputs<'a> {
    fn default() -> Self {
        Self {
            params: None,
            doc_values: None,
            security: None,
            score: 0.0,
            ctx: None,
            state: None,
            cancel: None,
        }
    }
}

impl<'a> Tier0Inputs<'a> {
    /// Creates empty inputs (all globals null, score 0.0).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the `params` binding.
    #[must_use]
    pub const fn with_params(mut self, params: DefValue) -> Self {
        self.params = Some(params);
        self
    }

    /// Sets the doc-values provider.
    #[must_use]
    pub fn with_doc_values(mut self, doc_values: &'a dyn DocValuesProvider) -> Self {
        self.doc_values = Some(doc_values);
        self
    }

    /// Sets the security context used for doc-value FLS/masking checks.
    #[must_use]
    pub const fn with_security(mut self, security: &'a SecurityContext) -> Self {
        self.security = Some(security);
        self
    }

    /// Sets `_score`.
    #[must_use]
    pub const fn with_score(mut self, score: f32) -> Self {
        self.score = score;
        self
    }

    /// Sets `ctx`.
    #[must_use]
    pub const fn with_ctx(mut self, ctx: DefValue) -> Self {
        self.ctx = Some(ctx);
        self
    }

    /// Sets `state`.
    #[must_use]
    pub const fn with_state(mut self, state: DefValue) -> Self {
        self.state = Some(state);
        self
    }

    /// Attaches a cooperative cancellation flag.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: &'a std::sync::atomic::AtomicBool) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

/// Result of one Tier-0 script execution.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionOutput {
    /// Script return value converted to the 16-byte `DefValue` ABI.
    pub value: DefValue,
    /// Values emitted via `emit(...)` in derived-field contexts.
    pub emitted: Vec<DefValue>,
    /// Remaining loop fuel after execution.
    pub fuel_remaining: i64,
    /// Number of bytecode instructions executed.
    pub steps: u64,
}

/// Zero-trap Tier-0 bytecode interpreter configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier0Vm {
    /// Loop/fuel budget for one script execution.
    pub fuel: i64,
    /// Maximum nested user-function call depth.
    pub max_call_depth: u32,
}

impl Default for Tier0Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier0Vm {
    /// Creates an interpreter with the default fuel and call-depth limits.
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

    /// Executes `program` against `arena` and `inputs`.
    ///
    /// # Errors
    /// Returns a structured [`ScriptError`] for fuel exhaustion, call-depth
    /// overflow, division/modulo by zero, null dereference, type errors, index
    /// errors, user-thrown exceptions, and arena memory/string limits.
    pub fn execute<'a>(
        &self,
        program: &CompiledBytecode,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        arena.set_freeze_enabled(program.context.params_unmodifiable());
        let result = self.execute_frozen_params(program, arena, inputs);
        arena.thaw_maps();
        result
    }

    fn execute_frozen_params<'a>(
        &self,
        program: &CompiledBytecode,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        let vtable = ScriptHelperVtable::default_vtable();
        let mut ctx = ScriptVmCtx::new(arena, &vtable, self.fuel);
        ctx.max_call_depth = self.max_call_depth;
        ctx.cancel = inputs.cancel.map_or(std::ptr::null(), std::ptr::from_ref);
        if ctx.is_cancelled() {
            return Err(ScriptError::Cancelled);
        }
        let mut scratch = arena.scratch.take().unwrap_or_default();
        scratch.strings.clear();
        scratch.strings.resize(program.constants.len(), None);
        scratch.patterns.clear();
        scratch.patterns.resize(program.constants.len(), None);
        scratch.frames.clear();
        let mut executor = Executor {
            program,
            arena,
            inputs,
            security_default: &UNRESTRICTED,
            ctx,
            scratch,
            builders: Vec::new(),
            iterators: Vec::new(),
            matchers: Vec::new(),
            emitted: Vec::new(),
            pending_thrown: None,
            pending_error: None,
            steps: 0,
            native_call_depth: 0,
        };
        let mut value = executor.run()?;
        if program.extended || !executor.arena.natives.is_empty() {
            value = executor.finish_extended(value)?;
        }
        let fuel_remaining = executor.ctx.fuel;
        let emitted = std::mem::take(&mut executor.emitted);
        let steps = executor.steps;
        let value = match executor.box_return_value(value) {
            // A list or map that holds a function or itself is refused by whoever reads it.
            Ok(v) if v.tag() == ValueTag::Function => {
                return Err(ScriptError::IllegalArgumentMessage(
                    "cannot return or export a function value".to_owned(),
                ));
            }
            Ok(v) => v,
            Err(err @ ScriptError::IllegalArgumentMessage(_)) => return Err(err),
            Err(_) => DefValue::null(),
        };
        executor.arena.scratch = Some(executor.scratch);
        Ok(ExecutionOutput {
            value,
            emitted,
            fuel_remaining,
            steps,
        })
    }

    /// Alias for [`Self::execute`].
    pub fn run<'a>(
        &self,
        program: &CompiledBytecode,
        arena: &mut ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        self.execute(program, arena, inputs)
    }
}

#[derive(Clone)]
struct IterState {
    items: Vec<RegValue>,
    position: usize,
    /// List that `remove`, `set` and `add` of the iterator change.
    source: Option<DefValue>,
    /// Index of the element that the iterator returned last.
    last: Option<usize>,
}

impl IterState {
    fn new(items: Vec<RegValue>) -> Self {
        Self {
            items,
            position: 0,
            source: None,
            last: None,
        }
    }
}

#[derive(Clone)]
struct MatcherState {
    pattern: Arc<CompiledPattern>,
    input: String,
    next_start_utf16: usize,
    matched: bool,
    start_utf16: usize,
    end_utf16: usize,
    groups: Vec<Option<String>>,
    /// Start and end of each group of the last match.
    bounds: Vec<Option<(usize, usize)>>,
}

impl MatcherState {
    fn new(pattern: Arc<CompiledPattern>, input: String) -> Self {
        Self {
            pattern,
            input,
            next_start_utf16: 0,
            matched: false,
            start_utf16: 0,
            end_utf16: 0,
            groups: Vec::new(),
            bounds: Vec::new(),
        }
    }
}

/// Comparators one comparator may consist of. The parts are counted, not the levels: a comparator
/// that is chained to itself doubles with every step.
const MAX_COMPARATOR_PARTS: u32 = 64;
const MAX_COLLECTOR_DEPTH: u32 = 32;
const MAX_NATIVE_CALL_DEPTH: u32 = 8;

fn is_missing_static_method(err: &ScriptError) -> bool {
    matches!(
        err,
        ScriptError::IllegalArgumentMessage(msg)
            if msg.starts_with("unsupported static method ")
                || (msg.starts_with("unsupported ") && msg.contains(" static method '"))
    )
}

#[derive(Clone)]
enum ComparatorState {
    Natural,
    KeyExtractor(DefValue),
    Function(DefValue),
    Reversed(Box<ComparatorState>),
    ThenComparing(Box<ComparatorState>, Box<ComparatorState>),
    /// Compares what the function makes of the values.
    Keyed(DefValue, Box<ComparatorState>),
    /// Compares the keys (0) or the values (1) of map entries.
    EntryPart(usize, Box<ComparatorState>),
    /// Puts null before (`true`) or behind all other values.
    Nulls(bool, Box<ComparatorState>),
}

impl ComparatorState {
    fn parts(&self) -> u32 {
        match self {
            Self::Natural | Self::KeyExtractor(_) | Self::Function(_) => 1,
            Self::Reversed(inner)
            | Self::Keyed(_, inner)
            | Self::EntryPart(_, inner)
            | Self::Nulls(_, inner) => inner.parts().saturating_add(1),
            Self::ThenComparing(a, b) => a.parts().saturating_add(b.parts()).saturating_add(1),
        }
    }
}

#[derive(Clone)]
enum CollectorSpec {
    ToList,
    ToSet,
    Joining {
        delimiter: String,
        prefix: String,
        suffix: String,
    },
    Counting,
    SummingInt(DefValue),
    SummingLong(DefValue),
    SummingDouble(DefValue),
    GroupingBy {
        classifier: DefValue,
        downstream: Box<CollectorSpec>,
    },
    /// Collector of extended scripts: its name, its functions and the collector it passes to.
    Library {
        name: &'static str,
        parts: Vec<DefValue>,
        inner: Option<Box<CollectorSpec>>,
    },
}

impl CollectorSpec {
    fn depth(&self) -> u32 {
        match self {
            Self::GroupingBy { downstream, .. } => downstream.depth().saturating_add(1),
            Self::Library {
                inner: Some(inner), ..
            } => inner.depth().saturating_add(1),
            _ => 1,
        }
    }
}

#[derive(Clone)]
enum RegValue {
    Null,
    Bool(bool),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Def(DefValue),
    DocRoot,
    DocField(Arc<str>),
    Pattern(Arc<CompiledPattern>),
    /// Index into the matchers of the run; a matcher moves on with every `find`.
    Matcher(usize),
    /// Index into the iterators of the run.
    Iter(usize),
    /// Position of a `for` loop.
    Cursor(IterState),
    Stream(Vec<DefValue>),
    Comparator(Box<ComparatorState>),
    Collector(Box<CollectorSpec>),
    Optional(Option<DefValue>),
    Exception {
        kind: String,
        message: String,
    },
    GeoPoint(GeoPoint),
    /// Lucene `BytesRef` backed by raw bytes from a `binary` doc-values field.
    BytesRef(Vec<u8>),
    Builder(usize),
    Time(time_methods::TimeValue),
    /// Unsigned 64-bit doc value above `i64::MAX` (Java `BigInteger` in OpenSearch). Smaller
    /// unsigned values stay plain longs so existing numeric scripts keep working.
    UnsignedLong(u64),
}

impl RegValue {
    fn is_null(&self) -> bool {
        matches!(self, Self::Null) || matches!(self, Self::Def(d) if d.is_null())
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveHandler {
    catch_target: u32,
    finally_target: u32,
    exception_reg: u16,
}

struct Frame {
    chunk_id: usize,
    pc: usize,
    regs: Vec<RegValue>,
    handlers: Vec<ActiveHandler>,
    return_dst: Option<u16>,
    is_main: bool,
    is_closure_root: bool,
}

/// Buffers of a run that the next run on the same arena uses again. A script runs once per
/// document, so their allocations would be a large part of its time.
#[derive(Default)]
pub(crate) struct Scratch {
    frames: Vec<Frame>,
    strings: Vec<Option<DefValue>>,
    patterns: Vec<Option<Arc<CompiledPattern>>>,
    spare: Vec<Vec<RegValue>>,
    /// Names of the fields that the script read last.
    fields: Vec<Arc<str>>,
}

/// Register sets and field names kept for later calls.
const MAX_SPARE_REGISTERS: usize = 8;
const MAX_KEPT_FIELDS: usize = 16;

impl Scratch {
    fn registers(&mut self, count: usize) -> Vec<RegValue> {
        let mut regs = self.spare.pop().unwrap_or_default();
        regs.resize(count, RegValue::Null);
        regs
    }

    fn recycle(&mut self, mut regs: Vec<RegValue>) {
        if self.spare.len() < MAX_SPARE_REGISTERS {
            regs.clear();
            self.spare.push(regs);
        }
    }
}

static UNRESTRICTED: LazyLock<SecurityContext> = LazyLock::new(SecurityContext::unrestricted);

struct Executor<'a, 'i> {
    program: &'a CompiledBytecode,
    arena: &'a mut ScriptArena,
    inputs: &'i Tier0Inputs<'i>,
    security_default: &'static SecurityContext,
    ctx: ScriptVmCtx,
    scratch: Box<Scratch>,
    builders: Vec<String>,
    iterators: Vec<IterState>,
    matchers: Vec<MatcherState>,
    emitted: Vec<DefValue>,
    pending_thrown: Option<RegValue>,
    pending_error: Option<ScriptError>,
    steps: u64,
    native_call_depth: u32,
}

enum StepOutcome {
    Continue,
    MainReturn(RegValue),
}

fn constant_str(program: &CompiledBytecode, index: u32) -> Result<&str, ScriptError> {
    match program.constants.get(index as usize) {
        Some(Constant::Str(text)) => Ok(text.as_str()),
        _ => Err(ScriptError::IllegalState),
    }
}

impl<'a, 'i> Executor<'a, 'i> {
    fn run(&mut self) -> Result<RegValue, ScriptError> {
        let program = self.program;
        let main = program.chunks.first().ok_or(ScriptError::IllegalState)?;
        let registers = self.scratch.registers(usize::from(main.register_count));
        self.scratch.frames.push(Frame {
            chunk_id: 0,
            pc: 0,
            regs: registers,
            handlers: Vec::new(),
            return_dst: None,
            is_main: true,
            is_closure_root: false,
        });
        self.run_until_depth(0)
    }

    fn run_until_depth(&mut self, stop_depth: usize) -> Result<RegValue, ScriptError> {
        let program = self.program;
        loop {
            let (chunk_id, pc) = {
                let frame = self
                    .scratch
                    .frames
                    .last()
                    .ok_or(ScriptError::IllegalState)?;
                (frame.chunk_id, frame.pc)
            };
            let chunk = program
                .chunks
                .get(chunk_id)
                .ok_or(ScriptError::IllegalState)?;
            if pc >= chunk.instructions.len() {
                match self.do_return(RegValue::Null)? {
                    Some(value) => {
                        if stop_depth == 0 {
                            self.ctx.err_code = SCRIPT_OK;
                        }
                        return Ok(value);
                    }
                    None => continue,
                }
            }
            let instruction = chunk
                .instructions
                .get(pc)
                .ok_or(ScriptError::IllegalState)?;
            if let Some(frame) = self.scratch.frames.last_mut() {
                frame.pc = pc + 1;
            }
            self.steps = self.steps.saturating_add(1);
            match self.step(instruction) {
                Ok(StepOutcome::Continue) => {}
                Ok(StepOutcome::MainReturn(value)) => {
                    if stop_depth == 0 {
                        self.ctx.err_code = SCRIPT_OK;
                    }
                    return Ok(value);
                }
                Err(err) => {
                    self.arena
                        .set_error_offset(chunk.positions.get(pc).copied());
                    self.handle_error(err, stop_depth)?;
                }
            }
        }
    }

    fn handle_error(&mut self, err: ScriptError, stop_depth: usize) -> Result<(), ScriptError> {
        if is_uncatchable(&err) {
            self.unwind_to_depth(stop_depth);
            if stop_depth == 0 {
                self.ctx.set_error(err.clone());
            }
            return Err(err);
        }
        self.pending_error = Some(err.clone());
        loop {
            let handler = self
                .scratch
                .frames
                .last_mut()
                .and_then(|frame| frame.handlers.pop());
            if let Some(handler) = handler {
                let exception_value = self.take_exception_value(&err);
                let Some(frame) = self.scratch.frames.last_mut() else {
                    if stop_depth == 0 {
                        self.ctx.set_error(err);
                    }
                    return Err(ScriptError::IllegalState);
                };
                let Some(slot) = frame.regs.get_mut(usize::from(handler.exception_reg)) else {
                    self.unwind_to_depth(stop_depth);
                    if stop_depth == 0 {
                        self.ctx.set_error(ScriptError::IllegalState);
                    }
                    return Err(ScriptError::IllegalState);
                };
                *slot = exception_value;
                if handler.catch_target != NO_TARGET {
                    frame.pc = handler.catch_target as usize;
                    return Ok(());
                }
                if handler.finally_target != NO_TARGET {
                    frame.pc = handler.finally_target as usize;
                    return Ok(());
                }
                continue;
            }
            if self.scratch.frames.len() <= stop_depth {
                if stop_depth == 0 {
                    let err = self.surface_thrown(err);
                    self.ctx.set_error(err.clone());
                    return Err(err);
                }
                return Err(err);
            }
            let popped = self.scratch.frames.pop().ok_or(ScriptError::IllegalState)?;
            if !popped.is_main {
                self.ctx.exit_call();
            }
            if self.scratch.frames.len() <= stop_depth {
                if stop_depth == 0 {
                    let err = self.surface_thrown(err);
                    self.ctx.set_error(err.clone());
                    return Err(err);
                }
                return Err(err);
            }
        }
    }

    /// An uncaught `throw new X(msg)` leaves the script with the class and message of `X`.
    fn surface_thrown(&mut self, err: ScriptError) -> ScriptError {
        if !matches!(err, ScriptError::UserThrown) {
            return err;
        }
        match self.pending_thrown.take() {
            Some(RegValue::Exception { kind, message }) => {
                ScriptError::from_thrown(&kind, message).unwrap_or(err)
            }
            _ => err,
        }
    }

    fn take_exception_value(&mut self, err: &ScriptError) -> RegValue {
        if matches!(err, ScriptError::UserThrown)
            && let Some(thrown) = self.pending_thrown.take()
        {
            return thrown;
        }
        let (kind, message) = err.caught();
        RegValue::Exception {
            kind: kind.to_owned(),
            message,
        }
    }

    fn unwind_to_depth(&mut self, stop_depth: usize) {
        while self.scratch.frames.len() > stop_depth {
            if let Some(frame) = self.scratch.frames.pop()
                && !frame.is_main
            {
                self.ctx.exit_call();
            }
        }
    }

    fn do_return(&mut self, value: RegValue) -> Result<Option<RegValue>, ScriptError> {
        let mut frame = self.scratch.frames.pop().ok_or(ScriptError::IllegalState)?;
        self.scratch.recycle(std::mem::take(&mut frame.regs));
        if frame.is_main {
            return Ok(Some(value));
        }
        self.ctx.exit_call();
        if frame.is_closure_root {
            return Ok(Some(value));
        }
        let caller = self
            .scratch
            .frames
            .last_mut()
            .ok_or(ScriptError::IllegalState)?;
        if let Some(dst) = frame.return_dst {
            let slot = caller
                .regs
                .get_mut(usize::from(dst))
                .ok_or(ScriptError::IllegalState)?;
            *slot = value;
        }
        Ok(None)
    }

    fn reg(&self, idx: u16) -> Result<RegValue, ScriptError> {
        let frame = self
            .scratch
            .frames
            .last()
            .ok_or(ScriptError::IllegalState)?;
        let value = frame
            .regs
            .get(usize::from(idx))
            .ok_or(ScriptError::IllegalState)?;
        Ok(match value {
            RegValue::Bool(v) => RegValue::Bool(*v),
            RegValue::I32(v) => RegValue::I32(*v),
            RegValue::I64(v) => RegValue::I64(*v),
            RegValue::F64(v) => RegValue::F64(*v),
            other => other.clone(),
        })
    }

    fn set_reg(&mut self, idx: u16, value: RegValue) -> Result<(), ScriptError> {
        let frame = self
            .scratch
            .frames
            .last_mut()
            .ok_or(ScriptError::IllegalState)?;
        let slot = frame
            .regs
            .get_mut(usize::from(idx))
            .ok_or(ScriptError::IllegalState)?;
        *slot = value;
        Ok(())
    }

    fn load_string_constant(&mut self, index: u32) -> Result<DefValue, ScriptError> {
        if let Some(Some(cached)) = self.scratch.strings.get(index as usize) {
            return Ok(*cached);
        }
        let text = match self.program.constants.get(index as usize) {
            Some(Constant::Str(text)) => text.clone(),
            _ => return Err(ScriptError::IllegalState),
        };
        let value = self.arena.alloc_str(&text)?;
        if let Some(slot) = self.scratch.strings.get_mut(index as usize) {
            *slot = Some(value);
        }
        Ok(value)
    }

    fn load_pattern_constant(&mut self, index: u32) -> Result<Arc<CompiledPattern>, ScriptError> {
        if let Some(Some(cached)) = self.scratch.patterns.get(index as usize) {
            return Ok(Arc::clone(cached));
        }
        let (source, flags) = match self.program.constants.get(index as usize) {
            Some(Constant::Pattern { source, flags }) => (source.clone(), *flags),
            _ => return Err(ScriptError::IllegalState),
        };
        let compiled = cached_pattern(&source, flags)?;
        if let Some(slot) = self.scratch.patterns.get_mut(index as usize) {
            *slot = Some(Arc::clone(&compiled));
        }
        Ok(compiled)
    }

    fn security(&self) -> &SecurityContext {
        self.inputs.security.unwrap_or(self.security_default)
    }

    fn step(&mut self, instruction: &Instruction) -> Result<StepOutcome, ScriptError> {
        match *instruction {
            Instruction::LoadNull { dst } => {
                self.set_reg(dst, RegValue::Null)?;
            }
            Instruction::LoadBool { dst, value } => {
                self.set_reg(dst, RegValue::Bool(value))?;
            }
            Instruction::LoadI32 { dst, value } => {
                self.set_reg(dst, RegValue::I32(value))?;
            }
            Instruction::LoadI64 { dst, value } => {
                self.set_reg(dst, RegValue::I64(value))?;
            }
            Instruction::LoadF32 { dst, value } => {
                self.set_reg(dst, RegValue::F32(value))?;
            }
            Instruction::LoadF64 { dst, value } => {
                self.set_reg(dst, RegValue::F64(value))?;
            }
            Instruction::LoadStr { dst, constant } => {
                let value = self.load_string_constant(constant)?;
                self.set_reg(dst, from_def(value))?;
            }
            Instruction::LoadPattern { dst, constant } => {
                let pattern = self.load_pattern_constant(constant)?;
                self.set_reg(dst, RegValue::Pattern(pattern))?;
            }
            Instruction::Move { dst, src } => {
                let value = self.reg(src)?;
                self.set_reg(dst, value)?;
            }
            Instruction::Coerce { dst, src, kind } => {
                let value = self.reg(src)?;
                let coerced = self.coerce(value, kind)?;
                self.set_reg(dst, coerced)?;
            }
            Instruction::LoadGlobal { dst, global } => {
                let value = match global {
                    Global::Params => {
                        if let Some(params) = self.inputs.params
                            && params.tag() == ValueTag::Map
                            && let Some(handle) = params.as_chunk_ref()
                        {
                            self.arena.freeze_map(handle);
                        }
                        self.inputs.params.map_or(RegValue::Null, from_def)
                    }
                    Global::Doc => RegValue::DocRoot,
                    Global::Score => RegValue::F32(self.inputs.score),
                    Global::Ctx => self.inputs.ctx.map_or(RegValue::Null, from_def),
                    Global::State => self.inputs.state.map_or(RegValue::Null, from_def),
                };
                self.set_reg(dst, value)?;
            }
            Instruction::LoadStaticField { dst, owner, field } => {
                let owner = constant_str(self.program, owner)?;
                let field = constant_str(self.program, field)?;
                let value = self.static_field(owner, field)?;
                self.set_reg(dst, value)?;
            }
            Instruction::UnaryTyped { dst, op, kind, src } => {
                let value = self.reg(src)?;
                let result = self.unary_typed(op, kind, value)?;
                self.set_reg(dst, result)?;
            }
            Instruction::UnaryDynamic { dst, op, src } => {
                let value = self.reg(src)?;
                let result = self.unary_dynamic(op, value)?;
                self.set_reg(dst, result)?;
            }
            Instruction::NotBool { dst, src } => {
                let value = self.reg(src)?;
                let result = !self.truthy(&value)?;
                self.set_reg(dst, RegValue::Bool(result))?;
            }
            Instruction::BinaryTyped {
                dst,
                op,
                kind,
                lhs,
                rhs,
            } => {
                let left = self.reg(lhs)?;
                let right = self.reg(rhs)?;
                let result = self.binary_typed(op, kind, left, right)?;
                self.set_reg(dst, result)?;
            }
            Instruction::BinaryDynamic { dst, op, lhs, rhs } => {
                let left = self.reg(lhs)?;
                let right = self.reg(rhs)?;
                let result = self.binary_dynamic(op, left, right)?;
                self.set_reg(dst, result)?;
            }
            Instruction::Concat { dst, lhs, rhs } => {
                let left = self.reg(lhs)?;
                let right = self.reg(rhs)?;
                let result = self.concat(left, right)?;
                self.set_reg(dst, result)?;
            }
            Instruction::Compare { dst, op, lhs, rhs } => {
                let left = self.reg(lhs)?;
                let right = self.reg(rhs)?;
                let result = self.compare(op, left, right)?;
                self.set_reg(dst, RegValue::Bool(result))?;
            }
            Instruction::Jump { target } => {
                self.jump(target)?;
            }
            Instruction::JumpIfFalse { condition, target } => {
                let value = self.reg(condition)?;
                if !self.truthy(&value)? {
                    self.jump(target)?;
                }
            }
            Instruction::JumpIfTrue { condition, target } => {
                let value = self.reg(condition)?;
                if self.truthy(&value)? {
                    self.jump(target)?;
                }
            }
            Instruction::JumpIfNull { src, target } => {
                let value = self.reg(src)?;
                if value.is_null() {
                    self.jump(target)?;
                }
            }
            Instruction::JumpIfNotNull { src, target } => {
                let value = self.reg(src)?;
                if !value.is_null() {
                    self.jump(target)?;
                }
            }
            Instruction::LoopBackEdge { target } => {
                if self.ctx.check_fuel() != SCRIPT_OK {
                    let err = self.ctx.take_error().unwrap_or(ScriptError::FuelExhausted);
                    return Err(err);
                }
                self.jump(target)?;
            }
            Instruction::Return { value } => {
                let value = match value {
                    Some(reg) => self.reg(reg)?,
                    None => RegValue::Null,
                };
                return match self.do_return(value)? {
                    Some(value) => Ok(StepOutcome::MainReturn(value)),
                    None => Ok(StepOutcome::Continue),
                };
            }
            Instruction::CallUser {
                dst,
                function,
                ref args,
            } => {
                self.call_user(dst, function, args)?;
            }
            Instruction::CallStatic {
                dst,
                call,
                ref args,
            } => {
                let program = self.program;
                let site = program
                    .call_sites
                    .get(call as usize)
                    .ok_or(ScriptError::IllegalState)?;
                let mut values = Vec::with_capacity(args.len());
                for &arg in args {
                    values.push(self.reg(arg)?);
                }
                let result = self.invoke_static(site, &values)?;
                self.set_reg(dst, result)?;
            }
            Instruction::CallMethod {
                dst,
                call,
                receiver,
                ref args,
            } => {
                let program = self.program;
                let site = program
                    .call_sites
                    .get(call as usize)
                    .ok_or(ScriptError::IllegalState)?;
                let receiver_value = self.reg(receiver)?;
                let mut values = Vec::with_capacity(args.len());
                for &arg in args {
                    values.push(self.reg(arg)?);
                }
                if let RegValue::Def(def) = receiver_value
                    && def.tag() == ValueTag::Function
                    && matches!(
                        site.method.as_str(),
                        "apply"
                            | "applyAsInt"
                            | "applyAsLong"
                            | "applyAsDouble"
                            | "test"
                            | "accept"
                            | "get"
                            | "getAsInt"
                            | "getAsLong"
                            | "getAsDouble"
                            | "getAsBoolean"
                            | "compare"
                            | "call"
                    )
                {
                    if let Some(result) = self.call_function_tail(dst, def, &values)? {
                        self.set_reg(dst, result)?;
                    }
                    return Ok(StepOutcome::Continue);
                }
                let result = self.invoke_method(site, receiver_value, &values)?;
                self.set_reg(dst, result)?;
            }
            Instruction::MakeClosure {
                dst,
                function,
                ref captures,
            } => {
                let mut cap_values = Vec::with_capacity(captures.len());
                for &cap in captures {
                    let val = self.reg(cap)?;
                    cap_values.push(self.boxed(val)?);
                }
                let closure = self.arena.alloc_function(function, &cap_values)?;
                self.set_reg(dst, from_def(closure))?;
            }
            Instruction::GetMember { dst, object, name } => {
                let object_value = self.reg(object)?;
                let name = constant_str(self.program, name)?;
                let result = self.get_member(object_value, name)?;
                self.set_reg(dst, result)?;
            }
            Instruction::SetMember {
                object,
                name,
                value,
            } => {
                let object_value = self.reg(object)?;
                let name = constant_str(self.program, name)?;
                let value = self.reg(value)?;
                self.set_member(object_value, name, value)?;
            }
            Instruction::GetIndex { dst, object, index } => {
                let object_value = self.reg(object)?;
                let index_value = self.reg(index)?;
                let result = self.get_index(object_value, index_value)?;
                self.set_reg(dst, result)?;
            }
            Instruction::SetIndex {
                object,
                index,
                value,
            } => {
                let object_value = self.reg(object)?;
                let index_value = self.reg(index)?;
                let value = self.reg(value)?;
                self.set_index(object_value, index_value, value)?;
            }
            Instruction::ArrayLength { dst, array } => {
                let value = self.reg(array)?;
                let length = match &value {
                    RegValue::Null => return Err(ScriptError::NullPointer),
                    RegValue::Def(d) if d.tag() == ValueTag::List => {
                        let handle = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.arena
                            .list_len(handle)
                            .ok_or(ScriptError::IllegalState)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                self.set_reg(dst, RegValue::I32(length as i32))?;
            }
            Instruction::NewList { dst } => {
                let list = self.arena.alloc_list()?;
                self.set_reg(dst, from_def(list))?;
            }
            Instruction::ListPush { list, value } => {
                let list_value = self.reg(list)?;
                let element = self.reg(value)?;
                let handle = list_handle(&list_value)?;
                let boxed = self.boxed(element)?;
                self.arena.list_push(handle, boxed)?;
            }
            Instruction::NewMap { dst } => {
                let map = self.arena.alloc_map()?;
                self.set_reg(dst, from_def(map))?;
            }
            Instruction::MapPut { map, key, value } => {
                let map_value = self.reg(map)?;
                let key_value = self.reg(key)?;
                let value_value = self.reg(value)?;
                let handle = map_handle(&map_value)?;
                let boxed_key = self.boxed(key_value)?;
                let boxed_value = self.boxed(value_value)?;
                self.arena.map_insert(handle, boxed_key, boxed_value)?;
            }
            Instruction::NewArray { dst, size, fill } => {
                let size_value = self.reg(size)?;
                let length = self.to_i32(&size_value)?;
                if length < 0 {
                    return Err(ScriptError::IllegalArgument);
                }
                let length = usize::try_from(length).map_err(|_| ScriptError::IllegalArgument)?;
                if length > MAX_ARRAY_SIZE {
                    return Err(ScriptError::IllegalArgumentMessage(format!(
                        "array size {length} exceeds maximum {MAX_ARRAY_SIZE}"
                    )));
                }
                let list = self.arena.alloc_list()?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for _ in 0..length {
                    self.arena.list_push(handle, fill)?;
                }
                self.set_reg(dst, from_def(list))?;
            }
            Instruction::NewObject {
                dst,
                type_name,
                ref args,
            } => {
                let name = constant_str(self.program, type_name)?;
                let mut values = Vec::with_capacity(args.len());
                for &arg in args {
                    values.push(self.reg(arg)?);
                }
                let result = self.new_object(name, &values)?;
                self.set_reg(dst, result)?;
            }
            Instruction::InstanceOf {
                dst,
                src,
                type_name,
            } => {
                let value = self.reg(src)?;
                let type_name = constant_str(self.program, type_name)?;
                let result = self.instance_of(&value, type_name);
                self.set_reg(dst, RegValue::Bool(result))?;
            }
            Instruction::IterInit { dst, src } => {
                let source = self.reg(src)?;
                let items = self.iter_items(source)?;
                self.set_reg(dst, RegValue::Cursor(IterState::new(items)))?;
            }
            Instruction::IterNext {
                dst,
                iter,
                done_target,
            } => {
                let (next, done) = {
                    let frame = self
                        .scratch
                        .frames
                        .last_mut()
                        .ok_or(ScriptError::IllegalState)?;
                    let slot = frame
                        .regs
                        .get_mut(usize::from(iter))
                        .ok_or(ScriptError::IllegalState)?;
                    match slot {
                        RegValue::Cursor(state) => {
                            if state.position < state.items.len() {
                                let value = state.items[state.position].clone();
                                state.position += 1;
                                (Some(value), false)
                            } else {
                                (None, true)
                            }
                        }
                        _ => return Err(ScriptError::TypeError),
                    }
                };
                if done {
                    self.jump(done_target)?;
                } else if let Some(value) = next {
                    self.set_reg(dst, value)?;
                }
            }
            Instruction::Emit { value } => {
                let value = self.reg(value)?;
                let boxed = match &value {
                    // Date scripts emit epoch milliseconds, like the numeric doc value did.
                    RegValue::Time(time_methods::TimeValue::ZonedDateTime(zoned)) => {
                        DefValue::from_i64(zoned.to_epoch_milli())
                    }
                    RegValue::UnsignedLong(v) => self.arena.alloc_str(&v.to_string())?,
                    _ => self.boxed(value)?,
                };
                self.emitted.push(boxed);
            }
            Instruction::Throw { value } => {
                let thrown = self.reg(value)?;
                self.pending_thrown = Some(thrown);
                return Err(ScriptError::UserThrown);
            }
            Instruction::PushHandler {
                catch_target,
                finally_target,
                exception_reg,
            } => {
                let frame = self
                    .scratch
                    .frames
                    .last_mut()
                    .ok_or(ScriptError::IllegalState)?;
                frame.handlers.push(ActiveHandler {
                    catch_target,
                    finally_target,
                    exception_reg,
                });
            }
            Instruction::PopHandler => {
                let frame = self
                    .scratch
                    .frames
                    .last_mut()
                    .ok_or(ScriptError::IllegalState)?;
                frame.handlers.pop();
            }
            Instruction::Rethrow { value } => {
                if let Some(err) = self.pending_error.take() {
                    if matches!(err, ScriptError::UserThrown) {
                        self.pending_thrown = Some(self.reg(value)?);
                    }
                    return Err(err);
                }
                let thrown = self.reg(value)?;
                self.pending_thrown = Some(thrown);
                return Err(ScriptError::UserThrown);
            }
        }
        Ok(StepOutcome::Continue)
    }

    fn jump(&mut self, target: u32) -> Result<(), ScriptError> {
        let frame_id = self
            .scratch
            .frames
            .last()
            .ok_or(ScriptError::IllegalState)?
            .chunk_id;
        let chunk_len = self
            .program
            .chunks
            .get(frame_id)
            .map_or(0, |chunk| chunk.instructions.len());
        if target as usize >= chunk_len {
            return Err(ScriptError::IllegalState);
        }
        let frame = self
            .scratch
            .frames
            .last_mut()
            .ok_or(ScriptError::IllegalState)?;
        frame.pc = target as usize;
        Ok(())
    }

    fn call_user(&mut self, dst: u16, function: u32, args: &[u16]) -> Result<(), ScriptError> {
        let callee = self
            .program
            .chunks
            .get(function as usize)
            .ok_or(ScriptError::IllegalState)?;
        let register_count = usize::from(callee.register_count);
        let arity = callee.arity;
        if args.len() != arity {
            return Err(ScriptError::IllegalState);
        }
        let mut arg_values = Vec::with_capacity(args.len());
        for arg in args {
            arg_values.push(self.reg(*arg)?);
        }
        if self.ctx.enter_call() != SCRIPT_OK {
            let err = self
                .ctx
                .take_error()
                .unwrap_or(ScriptError::CallDepthExceeded);
            return Err(err);
        }
        let mut regs = self.scratch.registers(register_count);
        for (index, value) in arg_values.into_iter().enumerate() {
            if let Some(slot) = regs.get_mut(index) {
                *slot = value;
            }
        }
        self.scratch.frames.push(Frame {
            chunk_id: function as usize,
            pc: 0,
            regs,
            handlers: Vec::new(),
            return_dst: Some(dst),
            is_main: false,
            is_closure_root: false,
        });
        Ok(())
    }

    // ------------------------------------------------------------------
    // Conversions & boxing
    // ------------------------------------------------------------------

    fn coerce(&mut self, value: RegValue, kind: CoerceKind) -> Result<RegValue, ScriptError> {
        match kind {
            CoerceKind::I32 => Ok(RegValue::I32(self.to_i32(&value)?)),
            CoerceKind::I64 => Ok(RegValue::I64(self.to_i64(&value)?)),
            CoerceKind::F32 => Ok(RegValue::F32(self.to_f32(&value)?)),
            CoerceKind::F64 => Ok(RegValue::F64(self.to_f64(&value)?)),
            CoerceKind::Bool => Ok(RegValue::Bool(self.to_bool(&value)?)),
            CoerceKind::Char => {
                let code = self.to_i32(&value)? as u16;
                self.native(ext::Native::Char(code))
            }
            CoerceKind::Def => Ok(box_for_def(value)?),
            CoerceKind::Identity => Ok(value),
        }
    }

    fn to_i32(&self, value: &RegValue) -> Result<i32, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Bool(_) => Err(ScriptError::TypeError),
            RegValue::I32(v) => Ok(*v),
            RegValue::I64(v) => Ok(*v as i32),
            RegValue::F32(v) => Ok(*v as i32),
            RegValue::F64(v) => Ok(*v as i32),
            RegValue::Def(d) => match d.tag() {
                ValueTag::I32 => d.as_i32().ok_or(ScriptError::IllegalState),
                ValueTag::I64 => d
                    .as_i64()
                    .map(|v| v as i32)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::F64 => d
                    .as_f64()
                    .map(|v| v as i32)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::Object => match self.arena.native(*d) {
                    Some(ext::Native::Char(c)) => Ok(i32::from(*c)),
                    _ => Err(ScriptError::TypeError),
                },
                ValueTag::Null => Err(ScriptError::NullPointer),
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn to_i64(&self, value: &RegValue) -> Result<i64, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Bool(_) => Err(ScriptError::TypeError),
            RegValue::I32(v) => Ok(i64::from(*v)),
            RegValue::I64(v) => Ok(*v),
            RegValue::F32(v) => Ok(*v as i64),
            RegValue::F64(v) => Ok(*v as i64),
            RegValue::Def(d) => match d.tag() {
                ValueTag::I32 => d.as_i32().map(i64::from).ok_or(ScriptError::IllegalState),
                ValueTag::I64 => d.as_i64().ok_or(ScriptError::IllegalState),
                ValueTag::F64 => d
                    .as_f64()
                    .map(|v| v as i64)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::Object => match self.arena.native(*d) {
                    Some(ext::Native::Char(c)) => Ok(i64::from(*c)),
                    _ => Err(ScriptError::TypeError),
                },
                ValueTag::Null => Err(ScriptError::NullPointer),
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn to_f32(&self, value: &RegValue) -> Result<f32, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Bool(_) => Err(ScriptError::TypeError),
            RegValue::I32(v) => Ok(*v as f32),
            RegValue::I64(v) => Ok(*v as f32),
            RegValue::F32(v) => Ok(*v),
            RegValue::F64(v) => Ok(*v as f32),
            RegValue::Def(d) => match d.tag() {
                ValueTag::I32 => d
                    .as_i32()
                    .map(|v| v as f32)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::I64 => d
                    .as_i64()
                    .map(|v| v as f32)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::F64 => d
                    .as_f64()
                    .map(|v| v as f32)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::Object => match self.arena.native(*d) {
                    Some(ext::Native::Char(c)) => Ok(f32::from(*c)),
                    _ => Err(ScriptError::TypeError),
                },
                ValueTag::Null => Err(ScriptError::NullPointer),
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn to_f64(&self, value: &RegValue) -> Result<f64, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Bool(_) => Err(ScriptError::TypeError),
            RegValue::I32(v) => Ok(f64::from(*v)),
            RegValue::I64(v) => Ok(*v as f64),
            RegValue::F32(v) => Ok(f64::from(*v)),
            RegValue::F64(v) => Ok(*v),
            RegValue::Def(d) => match d.tag() {
                ValueTag::I32 => d.as_i32().map(f64::from).ok_or(ScriptError::IllegalState),
                ValueTag::I64 => d
                    .as_i64()
                    .map(|v| v as f64)
                    .ok_or(ScriptError::IllegalState),
                ValueTag::F64 => d.as_f64().ok_or(ScriptError::IllegalState),
                ValueTag::Object => match self.arena.native(*d) {
                    Some(ext::Native::Char(c)) => Ok(f64::from(*c)),
                    _ => Err(ScriptError::TypeError),
                },
                ValueTag::Null => Err(ScriptError::NullPointer),
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn to_bool(&self, value: &RegValue) -> Result<bool, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Bool(v) => Ok(*v),
            RegValue::Def(d) => match d.tag() {
                ValueTag::Bool => d.as_bool().ok_or(ScriptError::IllegalState),
                ValueTag::Null => Err(ScriptError::NullPointer),
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn truthy(&self, value: &RegValue) -> Result<bool, ScriptError> {
        self.to_bool(value)
    }

    fn numeric_kind_of(value: &RegValue) -> Option<NumericKind> {
        match value {
            RegValue::I32(_) => Some(NumericKind::I32),
            RegValue::I64(_) => Some(NumericKind::I64),
            RegValue::F32(_) => Some(NumericKind::F32),
            RegValue::F64(_) => Some(NumericKind::F64),
            RegValue::Def(d) => match d.tag() {
                ValueTag::I32 => Some(NumericKind::I32),
                ValueTag::I64 => Some(NumericKind::I64),
                ValueTag::F64 => Some(NumericKind::F64),
                _ => None,
            },
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // Unary/binary operations
    // ------------------------------------------------------------------

    fn unary_typed(
        &self,
        op: NumericUnaryOp,
        kind: NumericKind,
        value: RegValue,
    ) -> Result<RegValue, ScriptError> {
        match (op, kind) {
            (NumericUnaryOp::Neg, NumericKind::I32) => {
                Ok(RegValue::I32(self.to_i32(&value)?.wrapping_neg()))
            }
            (NumericUnaryOp::Neg, NumericKind::I64) => {
                Ok(RegValue::I64(self.to_i64(&value)?.wrapping_neg()))
            }
            (NumericUnaryOp::Neg, NumericKind::F32) => Ok(RegValue::F32(-self.to_f32(&value)?)),
            (NumericUnaryOp::Neg, NumericKind::F64) => Ok(RegValue::F64(-self.to_f64(&value)?)),
            (NumericUnaryOp::BitNot, NumericKind::I32) => Ok(RegValue::I32(!self.to_i32(&value)?)),
            (NumericUnaryOp::BitNot, NumericKind::I64) => Ok(RegValue::I64(!self.to_i64(&value)?)),
            (NumericUnaryOp::BitNot, _) => Err(ScriptError::TypeError),
        }
    }

    fn unary_dynamic(&self, op: NumericUnaryOp, value: RegValue) -> Result<RegValue, ScriptError> {
        let kind = Self::numeric_kind_of(&value).ok_or_else(|| {
            if value.is_null() {
                ScriptError::NullPointer
            } else {
                ScriptError::TypeError
            }
        })?;
        self.unary_typed(op, kind, value)
    }

    fn binary_typed(
        &self,
        op: NumericBinaryOp,
        kind: NumericKind,
        left: RegValue,
        right: RegValue,
    ) -> Result<RegValue, ScriptError> {
        match kind {
            NumericKind::I32 => {
                let a = self.to_i32(&left)?;
                let b = self.to_i32(&right)?;
                let result = match op {
                    NumericBinaryOp::Add => a.wrapping_add(b),
                    NumericBinaryOp::Sub => a.wrapping_sub(b),
                    NumericBinaryOp::Mul => a.wrapping_mul(b),
                    NumericBinaryOp::Div => {
                        if b == 0 {
                            return Err(ScriptError::DivisionByZero);
                        }
                        a.wrapping_div(b)
                    }
                    NumericBinaryOp::Mod => {
                        if b == 0 {
                            return Err(ScriptError::DivisionByZero);
                        }
                        a.wrapping_rem(b)
                    }
                    NumericBinaryOp::Shl => a.wrapping_shl(b as u32),
                    NumericBinaryOp::Shr => a.wrapping_shr(b as u32),
                    NumericBinaryOp::UShr => ((a as u32).wrapping_shr(b as u32)) as i32,
                    NumericBinaryOp::BitAnd => a & b,
                    NumericBinaryOp::BitOr => a | b,
                    NumericBinaryOp::BitXor => a ^ b,
                };
                Ok(RegValue::I32(result))
            }
            NumericKind::I64 => {
                let a = self.to_i64(&left)?;
                let b = self.to_i64(&right)?;
                let result = match op {
                    NumericBinaryOp::Add => a.wrapping_add(b),
                    NumericBinaryOp::Sub => a.wrapping_sub(b),
                    NumericBinaryOp::Mul => a.wrapping_mul(b),
                    NumericBinaryOp::Div => {
                        if b == 0 {
                            return Err(ScriptError::DivisionByZero);
                        }
                        a.wrapping_div(b)
                    }
                    NumericBinaryOp::Mod => {
                        if b == 0 {
                            return Err(ScriptError::DivisionByZero);
                        }
                        a.wrapping_rem(b)
                    }
                    NumericBinaryOp::Shl => a.wrapping_shl(b as u32),
                    NumericBinaryOp::Shr => a.wrapping_shr(b as u32),
                    NumericBinaryOp::UShr => ((a as u64).wrapping_shr(b as u32)) as i64,
                    NumericBinaryOp::BitAnd => a & b,
                    NumericBinaryOp::BitOr => a | b,
                    NumericBinaryOp::BitXor => a ^ b,
                };
                Ok(RegValue::I64(result))
            }
            NumericKind::F32 => {
                let a = self.to_f32(&left)?;
                let b = self.to_f32(&right)?;
                let result = match op {
                    NumericBinaryOp::Add => a + b,
                    NumericBinaryOp::Sub => a - b,
                    NumericBinaryOp::Mul => a * b,
                    NumericBinaryOp::Div => a / b,
                    NumericBinaryOp::Mod => a % b,
                    _ => return Err(ScriptError::TypeError),
                };
                Ok(RegValue::F32(result))
            }
            NumericKind::F64 => {
                let a = self.to_f64(&left)?;
                let b = self.to_f64(&right)?;
                let result = match op {
                    NumericBinaryOp::Add => a + b,
                    NumericBinaryOp::Sub => a - b,
                    NumericBinaryOp::Mul => a * b,
                    NumericBinaryOp::Div => a / b,
                    NumericBinaryOp::Mod => a % b,
                    _ => return Err(ScriptError::TypeError),
                };
                Ok(RegValue::F64(result))
            }
        }
    }

    fn binary_dynamic(
        &mut self,
        op: DynamicBinaryOp,
        left: RegValue,
        right: RegValue,
    ) -> Result<RegValue, ScriptError> {
        if matches!(op, DynamicBinaryOp::Add)
            && (matches!(&left, RegValue::Def(d) if d.tag() == ValueTag::Str)
                || matches!(&right, RegValue::Def(d) if d.tag() == ValueTag::Str))
        {
            return self.concat(left, right);
        }
        if matches!(
            op,
            DynamicBinaryOp::BitAnd | DynamicBinaryOp::BitOr | DynamicBinaryOp::BitXor
        ) {
            if let (RegValue::Bool(a), RegValue::Bool(b)) = (&left, &right) {
                let result = match op {
                    DynamicBinaryOp::BitAnd => *a & *b,
                    DynamicBinaryOp::BitOr => *a | *b,
                    DynamicBinaryOp::BitXor => *a ^ *b,
                    _ => return Err(ScriptError::TypeError),
                };
                return Ok(RegValue::Bool(result));
            }
            if let (RegValue::Def(a), RegValue::Def(b)) = (&left, &right)
                && a.tag() == ValueTag::Bool
                && b.tag() == ValueTag::Bool
            {
                let a = a.as_bool().ok_or(ScriptError::IllegalState)?;
                let b = b.as_bool().ok_or(ScriptError::IllegalState)?;
                let result = match op {
                    DynamicBinaryOp::BitAnd => a & b,
                    DynamicBinaryOp::BitOr => a | b,
                    DynamicBinaryOp::BitXor => a ^ b,
                    _ => return Err(ScriptError::TypeError),
                };
                return Ok(RegValue::Bool(result));
            }
        }
        let left_kind = Self::numeric_kind_of(&left).ok_or_else(|| {
            if left.is_null() {
                ScriptError::NullPointer
            } else {
                ScriptError::TypeError
            }
        })?;
        let right_kind = Self::numeric_kind_of(&right).ok_or_else(|| {
            if right.is_null() {
                ScriptError::NullPointer
            } else {
                ScriptError::TypeError
            }
        })?;
        let promoted = promote_kind(left_kind, right_kind);
        let numeric_op = match op {
            DynamicBinaryOp::Add => NumericBinaryOp::Add,
            DynamicBinaryOp::Sub => NumericBinaryOp::Sub,
            DynamicBinaryOp::Mul => NumericBinaryOp::Mul,
            DynamicBinaryOp::Div => NumericBinaryOp::Div,
            DynamicBinaryOp::Mod => NumericBinaryOp::Mod,
            DynamicBinaryOp::Shl => NumericBinaryOp::Shl,
            DynamicBinaryOp::Shr => NumericBinaryOp::Shr,
            DynamicBinaryOp::UShr => NumericBinaryOp::UShr,
            DynamicBinaryOp::BitAnd => NumericBinaryOp::BitAnd,
            DynamicBinaryOp::BitOr => NumericBinaryOp::BitOr,
            DynamicBinaryOp::BitXor => NumericBinaryOp::BitXor,
        };
        let is_shift = matches!(
            op,
            DynamicBinaryOp::Shl | DynamicBinaryOp::Shr | DynamicBinaryOp::UShr
        );
        let is_bitwise = matches!(
            op,
            DynamicBinaryOp::BitAnd | DynamicBinaryOp::BitOr | DynamicBinaryOp::BitXor
        );
        let result_kind = if is_shift || is_bitwise {
            match left_kind {
                NumericKind::I32 => NumericKind::I32,
                NumericKind::I64 => NumericKind::I64,
                _ => return Err(ScriptError::TypeError),
            }
        } else {
            promoted
        };
        self.binary_typed(numeric_op, result_kind, left, right)
    }

    fn concat(&mut self, left: RegValue, right: RegValue) -> Result<RegValue, ScriptError> {
        let left = self.stringify(&left)?;
        let right = self.stringify(&right)?;
        let text = format!("{left}{right}");
        let value = self.arena.alloc_str(&text)?;
        Ok(from_def(value))
    }

    /// Boxes the script result. Temporal and unsigned values have no `DefValue` form, so they
    /// leave the VM as strings, the way OpenSearch serialises them in a response.
    fn box_return_value(&mut self, value: RegValue) -> Result<DefValue, ScriptError> {
        if let RegValue::GeoPoint(point) = &value {
            // A geo point leaves as `{lat, lon}`.
            let map = self.arena.alloc_map()?;
            let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            for (name, degrees) in [("lat", point.lat), ("lon", point.lon)] {
                let key = self.arena.alloc_str(name)?;
                self.arena
                    .map_insert(handle, key, DefValue::from_f64(degrees))?;
            }
            return Ok(map);
        }
        if let RegValue::Def(def) = value
            && (self.program.extended || !self.arena.natives.is_empty())
        {
            return self.export(def, 0);
        }
        let text = match &value {
            RegValue::Time(time_methods::TimeValue::ZonedDateTime(zoned)) => {
                crate::stdlib_time::zoned_to_xcontent_text(zoned)
            }
            RegValue::Time(time) => match temporal::Temporal::from_time(time) {
                Some(value) => value
                    .shown()
                    .ok_or_else(|| ext::not_shown(value.class_name()))?,
                None => time.to_text(),
            },
            RegValue::UnsignedLong(v) => v.to_string(),
            RegValue::Comparator(_) => {
                return Err(ScriptError::IllegalArgumentMessage(
                    "cannot serialize Comparator result".to_owned(),
                ));
            }
            RegValue::Collector(_) => {
                return Err(ScriptError::IllegalArgumentMessage(
                    "cannot serialize Collector result".to_owned(),
                ));
            }
            RegValue::Optional(_) => {
                return Err(ext::not_shown("Optional"));
            }
            RegValue::Builder(_) => return Err(ext::not_shown("StringBuilder")),
            _ => return self.boxed(value),
        };
        self.arena.alloc_str(&text)
    }

    fn stringify(&self, value: &RegValue) -> Result<String, ScriptError> {
        match value {
            RegValue::Null => Ok("null".to_owned()),
            RegValue::Bool(v) => Ok(v.to_string()),
            RegValue::I32(v) => Ok(v.to_string()),
            RegValue::I64(v) => Ok(v.to_string()),
            RegValue::F32(v) => Ok(java_float_to_string(*v)),
            RegValue::F64(v) => Ok(java_double_to_string(*v)),
            RegValue::Def(d) => self.stringify_def(*d),
            RegValue::DocField(field) => self.doc_text(field),
            RegValue::Pattern(pattern) => Ok(pattern.source().to_owned()),
            RegValue::Exception { kind, message } => Ok(exception_text(kind, message)),
            RegValue::GeoPoint(point) => Ok(point.to_text()),
            RegValue::BytesRef(bytes) => Ok(format_bytes_ref_hex(bytes)),
            RegValue::Builder(id) => Ok(self
                .builders
                .get(*id)
                .cloned()
                .ok_or(ScriptError::IllegalState)?),
            RegValue::Time(time) => Ok(time.to_text()),
            RegValue::UnsignedLong(v) => Ok(v.to_string()),
            RegValue::Matcher(id) => {
                let state = self.matchers.get(*id).ok_or(ScriptError::IllegalState)?;
                Ok(format!(
                    "java.util.regex.Matcher[pattern={} region=0,{}]",
                    state.pattern.source(),
                    utf16_len(&state.input)
                ))
            }
            RegValue::Iter(_)
            | RegValue::Cursor(_)
            | RegValue::Stream(_)
            | RegValue::Comparator(_)
            | RegValue::Collector(_)
            | RegValue::DocRoot => Ok("...".to_owned()),
            RegValue::Optional(None) => Ok("Optional.empty".to_owned()),
            RegValue::Optional(Some(inner)) => {
                Ok(format!("Optional[{}]", self.stringify_def(*inner)?))
            }
        }
    }

    fn stringify_def(&self, def: DefValue) -> Result<String, ScriptError> {
        self.arena.check_walkable(def)?;
        self.stringify_walked(def)
    }

    fn stringify_walked(&self, def: DefValue) -> Result<String, ScriptError> {
        match def.tag() {
            ValueTag::Null => Ok("null".to_owned()),
            ValueTag::Bool => def
                .as_bool()
                .map(|v| v.to_string())
                .ok_or(ScriptError::IllegalState),
            ValueTag::I32 => def
                .as_i32()
                .map(|v| v.to_string())
                .ok_or(ScriptError::IllegalState),
            ValueTag::I64 => def
                .as_i64()
                .map(|v| v.to_string())
                .ok_or(ScriptError::IllegalState),
            ValueTag::F64 => def
                .as_f64()
                .map(java_double_to_string)
                .ok_or(ScriptError::IllegalState),
            ValueTag::Str => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                self.arena
                    .get_str(handle)
                    .map(str::to_owned)
                    .ok_or(ScriptError::IllegalState)
            }
            ValueTag::Pattern => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                self.arena
                    .get_str(handle)
                    .map(str::to_owned)
                    .ok_or(ScriptError::IllegalState)
            }
            ValueTag::Date => Ok(def.payload.to_string()),
            ValueTag::List => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let len = self
                    .arena
                    .list_len(handle)
                    .ok_or(ScriptError::IllegalState)?;
                let mut parts = Vec::with_capacity(len as usize);
                for index in 0..len {
                    let item = self
                        .arena
                        .list_get(handle, index)
                        .ok_or(ScriptError::IllegalState)?;
                    parts.push(self.stringify_walked(item)?);
                }
                if let [key, value] = &parts[..]
                    && self.is_entry(def)
                {
                    return Ok(format!("{key}={value}"));
                }
                Ok(format!("[{}]", parts.join(", ")))
            }
            ValueTag::Map => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                let mut parts = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    parts.push(format!(
                        "{}={}",
                        self.stringify_walked(key)?,
                        self.stringify_walked(value)?
                    ));
                }
                Ok(format!("{{{}}}", parts.join(", ")))
            }
            ValueTag::Function => Err(ScriptError::IllegalArgumentMessage(
                "function values cannot be serialized".to_owned(),
            )),
            ValueTag::Object => {
                let native = self.arena.native(def).ok_or(ScriptError::IllegalState)?;
                self.native_text(native)
            }
        }
    }

    fn compare(&self, op: CompareOp, left: RegValue, right: RegValue) -> Result<bool, ScriptError> {
        let op = match op {
            // Constants of an enum are the same object wherever they come from.
            CompareOp::RefEq if self.is_constant(&left) => CompareOp::Eq,
            CompareOp::RefNotEq if self.is_constant(&left) => CompareOp::NotEq,
            op => op,
        };
        match op {
            CompareOp::Eq => self.structural_eq(&left, &right),
            CompareOp::NotEq => Ok(!self.structural_eq(&left, &right)?),
            CompareOp::RefEq => Ok(reference_eq(&left, &right)),
            CompareOp::RefNotEq => Ok(!reference_eq(&left, &right)),
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                self.numeric_compare(op, &left, &right)
            }
            CompareOp::Match | CompareOp::FullMatch => self.regex_match(op, &left, &right),
        }
    }

    fn structural_eq(&self, left: &RegValue, right: &RegValue) -> Result<bool, ScriptError> {
        if left.is_null() || right.is_null() {
            return Ok(left.is_null() && right.is_null());
        }
        if let (Some(_), Some(_)) = (Self::numeric_kind_of(left), Self::numeric_kind_of(right)) {
            return self.numeric_eq(left, right);
        }
        let char_of = |v: &RegValue| match v {
            RegValue::Def(d) => match self.arena.native(*d) {
                Some(ext::Native::Char(c)) => Some(*c),
                _ => None,
            },
            _ => None,
        };
        if let (Some(a), Some(b)) = (char_of(left), char_of(right)) {
            return Ok(a == b);
        }
        if let (Some(c), Some(_)) = (char_of(left), Self::numeric_kind_of(right)) {
            return Ok(i64::from(c) == self.to_i64(right)?);
        }
        if let (Some(_), Some(c)) = (Self::numeric_kind_of(left), char_of(right)) {
            return Ok(self.to_i64(left)? == i64::from(c));
        }
        if let (Some(left), Some(right)) = (self.object_form(left), self.object_form(right)) {
            return Ok(left.same(&right, self.arena));
        }
        match (left, right) {
            (RegValue::Bool(a), RegValue::Bool(b)) => Ok(a == b),
            (RegValue::Bool(a), RegValue::Def(b)) if b.tag() == ValueTag::Bool => {
                Ok(b.as_bool() == Some(*a))
            }
            (RegValue::Def(a), RegValue::Bool(b)) if a.tag() == ValueTag::Bool => {
                Ok(a.as_bool() == Some(*b))
            }
            (RegValue::Def(a), RegValue::Def(b)) => Ok(a.structural_eq(b, self.arena)),
            (RegValue::Pattern(a), RegValue::Pattern(b)) => Ok(a.source() == b.source()),
            (RegValue::GeoPoint(a), RegValue::GeoPoint(b)) => {
                Ok(compare_f64(a.lat, b.lat) == 0 && compare_f64(a.lon, b.lon) == 0)
            }
            (RegValue::BytesRef(a), RegValue::BytesRef(b)) => Ok(a == b),
            (
                RegValue::Exception {
                    kind: ak,
                    message: am,
                },
                RegValue::Exception {
                    kind: bk,
                    message: bm,
                },
            ) => Ok(ak == bk && am == bm),
            (RegValue::Builder(a), RegValue::Builder(b)) => Ok(a == b),
            (RegValue::Time(a), RegValue::Time(b)) => Ok(a.to_text() == b.to_text()),
            (RegValue::UnsignedLong(a), RegValue::UnsignedLong(b)) => Ok(a == b),
            _ => Ok(false),
        }
    }

    fn numeric_eq(&self, left: &RegValue, right: &RegValue) -> Result<bool, ScriptError> {
        let left_kind = Self::numeric_kind_of(left).ok_or(ScriptError::TypeError)?;
        let right_kind = Self::numeric_kind_of(right).ok_or(ScriptError::TypeError)?;
        if is_float_kind(left_kind) || is_float_kind(right_kind) {
            let a = self.to_f64(left)?;
            let b = self.to_f64(right)?;
            Ok(a == b)
        } else {
            let a = self.to_i64(left)?;
            let b = self.to_i64(right)?;
            Ok(a == b)
        }
    }

    fn numeric_compare(
        &self,
        op: CompareOp,
        left: &RegValue,
        right: &RegValue,
    ) -> Result<bool, ScriptError> {
        let left_kind = Self::numeric_kind_of(left).ok_or_else(|| {
            if left.is_null() {
                ScriptError::NullPointer
            } else {
                ScriptError::TypeError
            }
        })?;
        let right_kind = Self::numeric_kind_of(right).ok_or_else(|| {
            if right.is_null() {
                ScriptError::NullPointer
            } else {
                ScriptError::TypeError
            }
        })?;
        let ordering = if is_float_kind(left_kind) || is_float_kind(right_kind) {
            let a = self.to_f64(left)?;
            let b = self.to_f64(right)?;
            if a.is_nan() || b.is_nan() {
                None
            } else {
                a.partial_cmp(&b)
            }
        } else {
            let a = self.to_i64(left)?;
            let b = self.to_i64(right)?;
            Some(a.cmp(&b))
        };
        let Some(ordering) = ordering else {
            return Ok(false);
        };
        Ok(match op {
            CompareOp::Lt => ordering == Ordering::Less,
            CompareOp::Le => ordering != Ordering::Greater,
            CompareOp::Gt => ordering == Ordering::Greater,
            CompareOp::Ge => ordering != Ordering::Less,
            _ => false,
        })
    }

    fn regex_match(
        &self,
        op: CompareOp,
        left: &RegValue,
        right: &RegValue,
    ) -> Result<bool, ScriptError> {
        let text = self.exact_string(left)?;
        match right {
            RegValue::Pattern(pattern) => {
                let mut matcher = pattern.matcher(&text);
                match op {
                    CompareOp::FullMatch => matcher.matches(),
                    _ => matcher.find(),
                }
            }
            RegValue::Def(d) if d.tag() == ValueTag::Str => {
                let pattern_text = self.def_string(*d)?;
                let pattern = cached_pattern(&pattern_text, 0)?;
                let mut matcher = pattern.matcher(&text);
                match op {
                    CompareOp::FullMatch => matcher.matches(),
                    _ => matcher.find(),
                }
            }
            RegValue::Null => Err(ScriptError::NullPointer),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn exact_string(&self, value: &RegValue) -> Result<String, ScriptError> {
        match value {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Def(d) if d.tag() == ValueTag::Str => self.def_string(*d),
            RegValue::Builder(id) => Ok(self
                .builders
                .get(*id)
                .cloned()
                .ok_or(ScriptError::IllegalState)?),
            _ => Err(ScriptError::TypeError),
        }
    }

    /// The name in `doc[name]`, shared with the last documents.
    fn doc_field_name(&mut self, value: &RegValue) -> Result<Arc<str>, ScriptError> {
        if let RegValue::Def(def) = value
            && def.tag() == ValueTag::Str
            && let Some(text) = def.as_chunk_ref().and_then(|h| self.arena.get_str(h))
        {
            let fields = &mut self.scratch.fields;
            if let Some(known) = fields.iter().find(|known| known.as_ref() == text) {
                return Ok(Arc::clone(known));
            }
            let name: Arc<str> = Arc::from(text);
            if fields.len() < MAX_KEPT_FIELDS {
                fields.push(Arc::clone(&name));
            }
            return Ok(name);
        }
        self.exact_string(value).map(Arc::from)
    }

    fn def_string(&self, def: DefValue) -> Result<String, ScriptError> {
        if def.tag() != ValueTag::Str {
            return Err(ScriptError::TypeError);
        }
        let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        self.arena
            .get_str(handle)
            .map(str::to_owned)
            .ok_or(ScriptError::IllegalState)
    }

    // ------------------------------------------------------------------
    // Fields, indices, objects
    // ------------------------------------------------------------------

    fn static_field(&mut self, owner: &str, field: &str) -> Result<RegValue, ScriptError> {
        let canonical = crate::allowlist::canonical_class_name(owner).unwrap_or(owner);
        if self.program.extended
            && let Some(value) = self.extended_field(canonical, field)?
        {
            return Ok(value);
        }
        let value = match (canonical, field) {
            ("Math", "PI") => RegValue::F64(Math::PI),
            ("Math", "E") => RegValue::F64(Math::E),
            ("Integer", "MAX_VALUE") => RegValue::I32(i32::MAX),
            ("Integer", "MIN_VALUE") => RegValue::I32(i32::MIN),
            ("Integer", "SIZE") => RegValue::I32(32),
            ("Integer", "BYTES") => RegValue::I32(4),
            ("Long", "MAX_VALUE") => RegValue::I64(i64::MAX),
            ("Long", "MIN_VALUE") => RegValue::I64(i64::MIN),
            ("Long", "SIZE") => RegValue::I32(64),
            ("Long", "BYTES") => RegValue::I32(8),
            ("Float", "MAX_VALUE") => RegValue::F32(f32::MAX),
            ("Float", "MIN_VALUE") => RegValue::F32(f32::from_bits(1)),
            ("Float", "POSITIVE_INFINITY") => RegValue::F32(f32::INFINITY),
            ("Float", "NEGATIVE_INFINITY") => RegValue::F32(f32::NEG_INFINITY),
            ("Float", "NaN") => RegValue::F32(f32::NAN),
            ("Double", "MAX_VALUE") => RegValue::F64(f64::MAX),
            ("Double", "MIN_VALUE") => RegValue::F64(f64::from_bits(1)),
            ("Double", "POSITIVE_INFINITY") => RegValue::F64(f64::INFINITY),
            ("Double", "NEGATIVE_INFINITY") => RegValue::F64(f64::NEG_INFINITY),
            ("Double", "NaN") => RegValue::F64(f64::NAN),
            ("Boolean", "TRUE") => RegValue::Bool(true),
            ("Boolean", "FALSE") => RegValue::Bool(false),
            ("Character", name) => match crate::character::static_int_field(name) {
                Some(v) => RegValue::I32(v),
                None => return Err(ScriptError::IllegalArgument),
            },
            _ => return Err(ScriptError::IllegalArgument),
        };
        Ok(value)
    }

    fn get_member(&mut self, object: RegValue, name: &str) -> Result<RegValue, ScriptError> {
        if (self.program.extended || self.native_of(&object).is_some())
            && !object.is_null()
            && let Some(value) = self.extended_member(&object, name)?
        {
            return Ok(value);
        }
        match object {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::DocField(field) => match name {
                "value" => self.doc_field_value(&field),
                "values" => self.doc_field_values(&field),
                "empty" => {
                    let size = self.doc_field_size(&field)?;
                    Ok(RegValue::Bool(size == 0))
                }
                "length" => Ok(RegValue::I32(self.doc_field_size(&field)? as i32)),
                "lat" | "latitude" | "lon" | "longitude" | "lats" | "lons"
                    if self.doc_kind(&field)? == Some(DocValuesFieldKind::GeoPoint) =>
                {
                    let getter = match name {
                        "lat" | "latitude" => "getLat",
                        "lon" | "longitude" => "getLon",
                        "lats" => "getLats",
                        _ => "getLons",
                    };
                    self.invoke_doc_method(&field, getter, &[])
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "Illegal list shortcut value [{name}]."
                ))),
            },
            RegValue::Time(_) => {
                // Painless getter shortcut: `value.millis` calls `getMillis()`.
                let mut getter = String::with_capacity(name.len() + 3);
                getter.push_str("get");
                let mut chars = name.chars();
                if let Some(first) = chars.next() {
                    getter.extend(first.to_uppercase());
                    getter.push_str(chars.as_str());
                }
                self.invoke_time_method(&object, &getter, &[])
            }
            RegValue::GeoPoint(point) => match name {
                "lat" => Ok(RegValue::F64(point.lat)),
                "lon" => Ok(RegValue::F64(point.lon)),
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "dynamic getter [org.opensearch.common.geo.GeoPoint, {name}] not found"
                ))),
            },
            RegValue::BytesRef(bytes) => match name {
                "length" => Ok(RegValue::I32(
                    i32::try_from(bytes.len()).unwrap_or(i32::MAX),
                )),
                "offset" => Ok(RegValue::I32(0)),
                "bytes" => {
                    let list = self.arena.alloc_list()?;
                    let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    for &b in &bytes {
                        self.arena
                            .list_push(handle, DefValue::from_i32(i32::from(b as i8)))?;
                    }
                    Ok(from_def(list))
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "dynamic getter [org.apache.lucene.util.BytesRef, {name}] not found"
                ))),
            },
            RegValue::Def(def) if def.tag() == ValueTag::Map => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let key = self.arena.alloc_str(name)?;
                let value = self.arena.map_get(handle, &key);
                Ok(value.map_or(RegValue::Null, from_def))
            }
            // `Map.entrySet()` entries are `[key, value]` pairs.
            RegValue::Def(def) if def.tag() == ValueTag::List => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let index = match name {
                    "key" => 0,
                    "value" => 1,
                    _ => return Err(ScriptError::TypeError),
                };
                self.arena
                    .map_entry_part(handle, index)
                    .map(from_def)
                    .ok_or(ScriptError::TypeError)
            }
            RegValue::Def(_) => Err(ScriptError::TypeError),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn set_member(
        &mut self,
        object: RegValue,
        name: &str,
        value: RegValue,
    ) -> Result<(), ScriptError> {
        match object {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Def(def) if def.tag() == ValueTag::Map => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let key = self.arena.alloc_str(name)?;
                let boxed = self.boxed(value)?;
                self.arena.map_insert(handle, key, boxed)?;
                Ok(())
            }
            RegValue::Def(def) if def.tag() == ValueTag::List => {
                let index = name.parse().map_err(|_| ScriptError::TypeError)?;
                self.set_index(object, RegValue::I32(index), value)
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    fn get_index(&mut self, object: RegValue, index: RegValue) -> Result<RegValue, ScriptError> {
        match object {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::DocRoot => {
                let field = self.doc_field_name(&index)?;
                Ok(RegValue::DocField(field))
            }
            RegValue::DocField(field) => self.invoke_doc_method(&field, "get", &[index]),
            RegValue::Def(def) => match def.tag() {
                ValueTag::List => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let index = self.to_i32(&index)?;
                    let idx = item_index(self.arena, handle, index)
                        .ok_or(ScriptError::IndexOutOfBounds)?;
                    let value = self
                        .arena
                        .list_get(handle, idx)
                        .ok_or(ScriptError::IndexOutOfBounds)?;
                    Ok(from_def(value))
                }
                ValueTag::Map => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let key = self.boxed(index)?;
                    let value = self.arena.map_get(handle, &key);
                    Ok(value.map_or(RegValue::Null, from_def))
                }
                ValueTag::Str => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let text = self
                        .arena
                        .get_str(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    let idx = self.to_i32(&index)?;
                    if idx < 0 {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    let s = PainlessString::new(text);
                    let code = s.char_at(idx as usize)?;
                    Ok(RegValue::I32(i32::from(code)))
                }
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn set_index(
        &mut self,
        object: RegValue,
        index: RegValue,
        value: RegValue,
    ) -> Result<(), ScriptError> {
        match object {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Def(def) => match def.tag() {
                ValueTag::List => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let index = self.to_i32(&index)?;
                    let idx = item_index(self.arena, handle, index)
                        .ok_or(ScriptError::IndexOutOfBounds)?;
                    let boxed = self.boxed(value)?;
                    self.arena.list_set(handle, idx, boxed)?;
                    Ok(())
                }
                ValueTag::Map => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let key = self.boxed(index)?;
                    let boxed = self.boxed(value)?;
                    self.arena.map_insert(handle, key, boxed)?;
                    Ok(())
                }
                _ => Err(ScriptError::TypeError),
            },
            _ => Err(ScriptError::TypeError),
        }
    }

    fn new_object(&mut self, name: &str, args: &[RegValue]) -> Result<RegValue, ScriptError> {
        let canonical = crate::allowlist::canonical_class_name(name).unwrap_or(name);
        if self.program.extended
            && let Some(value) = self.extended_new(canonical, args)?
        {
            return Ok(value);
        }
        match canonical {
            "ArrayList" | "List" => {
                let list = self.arena.alloc_list()?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                if let Some(source) = args.first() {
                    let items = self.iter_items(source.clone())?;
                    for item in items {
                        let boxed = self.boxed(item)?;
                        self.arena.list_push(handle, boxed)?;
                    }
                }
                Ok(from_def(list))
            }
            "HashMap" | "Map" => {
                let map = self.arena.alloc_map()?;
                let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                if let Some(source) = args.first() {
                    if let RegValue::Def(def) = source
                        && def.tag() == ValueTag::Map
                    {
                        let source_handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        let entries = self
                            .arena
                            .map_entries(source_handle)
                            .ok_or(ScriptError::IllegalState)?;
                        for (key, value) in entries {
                            self.arena.map_insert(handle, key, value)?;
                        }
                    } else {
                        return Err(ScriptError::TypeError);
                    }
                }
                Ok(from_def(map))
            }
            "HashSet" | "Set" => {
                let list = self.arena.alloc_list()?;
                let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                if let Some(source) = args.first() {
                    let items = self.iter_items(source.clone())?;
                    for item in items {
                        let boxed = self.boxed(item)?;
                        let existing = self
                            .arena
                            .list_len(handle)
                            .ok_or(ScriptError::IllegalState)?;
                        let mut found = false;
                        for index in 0..existing {
                            if let Some(current) = self.arena.list_get(handle, index)
                                && current.structural_eq(&boxed, self.arena)
                            {
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            self.arena.list_push(handle, boxed)?;
                        }
                    }
                }
                Ok(from_def(list))
            }
            "String" => {
                let text = match args.first() {
                    Some(value) => self.stringify(value)?,
                    None => String::new(),
                };
                let value = self.arena.alloc_str(&text)?;
                Ok(from_def(value))
            }
            "StringBuilder" => {
                let text = match args.first() {
                    Some(value) => self.stringify(value)?,
                    None => String::new(),
                };
                let id = self.builders.len();
                self.builders.push(text);
                Ok(RegValue::Builder(id))
            }
            "IllegalArgumentException" | "IllegalStateException" | "Exception" => {
                let message = match args.first() {
                    Some(value) => self.stringify(value)?,
                    None => String::new(),
                };
                Ok(RegValue::Exception {
                    kind: canonical.to_owned(),
                    message,
                })
            }
            "GeoPoint" => match args {
                [single] => {
                    let text = self.stringify(single)?;
                    let parts: Vec<&str> = text
                        .trim_matches(|c| c == '[' || c == ']')
                        .split(',')
                        .collect();
                    if parts.len() != 2 {
                        return Err(ScriptError::IllegalArgument);
                    }
                    let lat = parts[0]
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| ScriptError::IllegalArgument)?;
                    let lon = parts[1]
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| ScriptError::IllegalArgument)?;
                    Ok(RegValue::GeoPoint(GeoPoint::new(lat, lon)))
                }
                [lat, lon] => {
                    let lat = self.to_f64(lat)?;
                    let lon = self.to_f64(lon)?;
                    Ok(RegValue::GeoPoint(GeoPoint::new(lat, lon)))
                }
                _ => Err(ScriptError::IllegalArgument),
            },
            "Object" => {
                let map = self.arena.alloc_map()?;
                Ok(from_def(map))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported constructor for '{name}'"
            ))),
        }
    }

    fn instance_of(&self, value: &RegValue, type_name: &str) -> bool {
        if value.is_null() {
            return false;
        }
        let canonical = crate::allowlist::canonical_class_name(type_name).unwrap_or(type_name);
        if let RegValue::Exception { kind, .. } = value {
            return canonical == "def" || crate::runtime_error::is_exception(kind, canonical);
        }
        if self.program.extended
            && let Some(found) = self.extended_instance_of(value, canonical)
        {
            return found;
        }
        let def_tag = match value {
            RegValue::Def(def) => Some(def.tag()),
            _ => None,
        };
        match canonical {
            "String" | "CharSequence" => {
                matches!(value, RegValue::Builder(_)) || def_tag == Some(ValueTag::Str)
            }
            "List" | "ArrayList" | "Collection" => def_tag == Some(ValueTag::List),
            "Map" | "HashMap" => def_tag == Some(ValueTag::Map),
            "Set" | "HashSet" => def_tag == Some(ValueTag::List),
            "Map.Entry" => match value {
                RegValue::Def(def) if def.tag() == ValueTag::List => def
                    .as_chunk_ref()
                    .is_some_and(|entry| self.arena.list_len(entry) == Some(2)),
                _ => false,
            },
            "Integer" => matches!(value, RegValue::I32(_)) || def_tag == Some(ValueTag::I32),
            "Long" => matches!(value, RegValue::I64(_)) || def_tag == Some(ValueTag::I64),
            "Float" | "Double" => {
                matches!(value, RegValue::F32(_) | RegValue::F64(_))
                    || def_tag == Some(ValueTag::F64)
            }
            "Number" => Self::numeric_kind_of(value).is_some(),
            "Boolean" => matches!(value, RegValue::Bool(_)) || def_tag == Some(ValueTag::Bool),
            "Pattern" => {
                matches!(value, RegValue::Pattern(_)) || def_tag == Some(ValueTag::Pattern)
            }
            "Matcher" => matches!(value, RegValue::Matcher(_)),
            "GeoPoint" => matches!(value, RegValue::GeoPoint(_)),
            "BytesRef" => matches!(value, RegValue::BytesRef(_)),
            _ if matches!(value, RegValue::Time(time) if time.type_name() == canonical) => true,
            "Object" => true,
            "def" => true,
            _ => false,
        }
    }

    fn iter_items(&mut self, source: RegValue) -> Result<Vec<RegValue>, ScriptError> {
        match source {
            RegValue::Null => Err(ScriptError::NullPointer),
            RegValue::Def(def) => match def.tag() {
                ValueTag::List => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let len = self
                        .arena
                        .list_len(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    let mut items = Vec::with_capacity(len as usize);
                    for index in 0..len {
                        items.push(from_def(
                            self.arena
                                .list_get(handle, index)
                                .ok_or(ScriptError::IllegalState)?,
                        ));
                    }
                    Ok(items)
                }
                ValueTag::Map => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let entries = self
                        .arena
                        .map_entries(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    Ok(entries.into_iter().map(|(key, _)| from_def(key)).collect())
                }
                ValueTag::Str => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let text = self
                        .arena
                        .get_str(handle)
                        .ok_or(ScriptError::IllegalState)?
                        .to_owned();
                    Ok(text
                        .encode_utf16()
                        .map(|unit| RegValue::I32(i32::from(unit)))
                        .collect())
                }
                _ => Err(ScriptError::TypeError),
            },
            RegValue::DocField(field) => {
                let values: Vec<OwnedDocValue> = match self.inputs.doc_values {
                    Some(provider) => {
                        let security = self.inputs.security.unwrap_or(self.security_default);
                        let view = ScriptDocValues::new(provider, &field, security)?;
                        view.to_vec().into_iter().map(to_owned_doc_value).collect()
                    }
                    None => Vec::new(),
                };
                values
                    .into_iter()
                    .map(|value| self.owned_doc_value_to_reg(value))
                    .collect()
            }
            RegValue::Iter(id) => {
                let state = self.iterators.get(id).ok_or(ScriptError::IllegalState)?;
                Ok(state.items[state.position..].to_vec())
            }
            RegValue::Stream(items) => Ok(items.into_iter().map(from_def).collect()),
            _ => Err(ScriptError::TypeError),
        }
    }

    // ------------------------------------------------------------------
    // Doc values
    // ------------------------------------------------------------------

    fn doc_field_size(&self, field: &str) -> Result<usize, ScriptError> {
        let security = self.security();
        match self.inputs.doc_values {
            Some(provider) => {
                let view = ScriptDocValues::new(provider, field, security)?;
                Ok(view.size())
            }
            None => Ok(0),
        }
    }

    fn doc_field_value(&mut self, field: &str) -> Result<RegValue, ScriptError> {
        let security = self.inputs.security.unwrap_or(self.security_default);
        let value: DocValue<'_> = match self.inputs.doc_values {
            Some(provider) => {
                let view = ScriptDocValues::new(provider, field, security)?;
                view.value()?
            }
            None => {
                return Err(ScriptError::IllegalStateMessage(
                    EMPTY_FIELD_MESSAGE.to_owned(),
                ));
            }
        };
        match value {
            DocValue::Int(v) => Ok(RegValue::I32(v)),
            DocValue::Long(v) => Ok(RegValue::I64(v)),
            DocValue::Float(v) => Ok(RegValue::F32(v)),
            DocValue::Double(v) => Ok(RegValue::F64(v)),
            DocValue::DateMillis(v) => Ok(zoned_from_millis(v)?),
            DocValue::DateNanos(v) => Ok(zoned_from_nanos(v)?),
            DocValue::UnsignedLong(v) => Ok(unsigned_to_reg(v)),
            DocValue::Boolean(v) => Ok(RegValue::Bool(v)),
            DocValue::Keyword(text) => Ok(from_def(self.arena.alloc_str(text)?)),
            DocValue::Binary(bytes) => Ok(RegValue::BytesRef(bytes.to_vec())),
            DocValue::GeoPoint(point) => Ok(RegValue::GeoPoint(point)),
        }
    }

    fn doc_field_values(&mut self, field: &str) -> Result<RegValue, ScriptError> {
        let values: Vec<OwnedDocValue> = match self.inputs.doc_values {
            Some(provider) => {
                let security = self.inputs.security.unwrap_or(self.security_default);
                let view = ScriptDocValues::new(provider, field, security)?;
                view.to_vec().into_iter().map(to_owned_doc_value).collect()
            }
            None => Vec::new(),
        };
        self.owned_doc_values_to_list(&values)
    }
}

/// `doc['date'].value`: a UTC `ZonedDateTime` built from epoch milliseconds.
fn zoned_from_millis(millis: i64) -> Result<RegValue, ScriptError> {
    Ok(RegValue::Time(time_methods::TimeValue::ZonedDateTime(
        crate::stdlib_time::ZonedDateTime::of_epoch_millis_utc(millis)?,
    )))
}

/// `doc['date_nanos'].value`: a UTC `ZonedDateTime` built from epoch nanoseconds.
fn zoned_from_nanos(nanos: i64) -> Result<RegValue, ScriptError> {
    Ok(RegValue::Time(time_methods::TimeValue::ZonedDateTime(
        crate::stdlib_time::ZonedDateTime::of_epoch_nanos_utc(nanos)?,
    )))
}

/// Unsigned doc values that fit a signed long stay plain longs; larger ones keep their
/// unsigned identity so `toString()` prints the true decimal value.
fn unsigned_to_reg(value: u64) -> RegValue {
    match i64::try_from(value) {
        Ok(small) => RegValue::I64(small),
        Err(_) => RegValue::UnsignedLong(value),
    }
}

fn from_def(value: DefValue) -> RegValue {
    if value.is_null() {
        RegValue::Null
    } else {
        RegValue::Def(value)
    }
}

fn box_for_def(value: RegValue) -> Result<RegValue, ScriptError> {
    match value {
        RegValue::Null => Ok(RegValue::Null),
        RegValue::Bool(v) => Ok(from_def(DefValue::from_bool(v))),
        RegValue::I32(v) => Ok(from_def(DefValue::from_i32(v))),
        RegValue::I64(v) => Ok(from_def(DefValue::from_i64(v))),
        RegValue::F32(v) => Ok(from_def(DefValue::from_f64(f64::from(v)))),
        RegValue::F64(v) => Ok(from_def(DefValue::from_f64(v))),
        RegValue::Def(_) => Ok(value),
        RegValue::DocField(_)
        | RegValue::DocRoot
        | RegValue::Pattern(_)
        | RegValue::Matcher(_)
        | RegValue::Iter(_)
        | RegValue::Cursor(_)
        | RegValue::Stream(_)
        | RegValue::Comparator(_)
        | RegValue::Collector(_)
        | RegValue::Optional(_)
        | RegValue::Exception { .. }
        | RegValue::GeoPoint(_)
        | RegValue::BytesRef(_)
        | RegValue::Builder(_)
        | RegValue::UnsignedLong(_)
        | RegValue::Time(_) => Ok(value),
    }
}

fn box_value(value: RegValue) -> Result<DefValue, ScriptError> {
    match value {
        RegValue::Null => Ok(DefValue::null()),
        RegValue::Bool(v) => Ok(DefValue::from_bool(v)),
        RegValue::I32(v) => Ok(DefValue::from_i32(v)),
        RegValue::I64(v) => Ok(DefValue::from_i64(v)),
        RegValue::F32(v) => Ok(DefValue::from_f64(f64::from(v))),
        RegValue::F64(v) => Ok(DefValue::from_f64(v)),
        RegValue::Def(def) => Ok(def),
        _ => Err(ScriptError::TypeError),
    }
}

fn list_handle(value: &RegValue) -> Result<ChunkHandle, ScriptError> {
    match value {
        RegValue::Null => Err(ScriptError::NullPointer),
        RegValue::Def(def) if def.tag() == ValueTag::List => {
            def.as_chunk_ref().ok_or(ScriptError::IllegalState)
        }
        _ => Err(ScriptError::TypeError),
    }
}

fn map_handle(value: &RegValue) -> Result<ChunkHandle, ScriptError> {
    match value {
        RegValue::Null => Err(ScriptError::NullPointer),
        RegValue::Def(def) if def.tag() == ValueTag::Map => {
            def.as_chunk_ref().ok_or(ScriptError::IllegalState)
        }
        _ => Err(ScriptError::TypeError),
    }
}

fn promote_kind(left: NumericKind, right: NumericKind) -> NumericKind {
    if matches!(left, NumericKind::F64) || matches!(right, NumericKind::F64) {
        NumericKind::F64
    } else if matches!(left, NumericKind::F32) || matches!(right, NumericKind::F32) {
        NumericKind::F32
    } else if matches!(left, NumericKind::I64) || matches!(right, NumericKind::I64) {
        NumericKind::I64
    } else {
        NumericKind::I32
    }
}

fn is_float_kind(kind: NumericKind) -> bool {
    matches!(kind, NumericKind::F32 | NumericKind::F64)
}

fn reference_eq(left: &RegValue, right: &RegValue) -> bool {
    match (left, right) {
        (RegValue::Null, RegValue::Null) => true,
        (RegValue::Def(a), RegValue::Def(b)) => a.reference_eq(b),
        (RegValue::Bool(a), RegValue::Bool(b)) => a == b,
        (RegValue::I32(a), RegValue::I32(b)) => a == b,
        (RegValue::I64(a), RegValue::I64(b)) => a == b,
        (RegValue::F64(a), RegValue::F64(b)) => a == b,
        (RegValue::F32(a), RegValue::F32(b)) => a == b,
        (RegValue::Pattern(a), RegValue::Pattern(b)) => Arc::ptr_eq(a, b),
        (RegValue::Builder(a), RegValue::Builder(b)) => a == b,
        (RegValue::Time(a), RegValue::Time(b)) => a.to_text() == b.to_text(),
        _ => false,
    }
}

fn is_uncatchable(err: &ScriptError) -> bool {
    matches!(
        err,
        ScriptError::FuelExhausted
            | ScriptError::Cancelled
            | ScriptError::CallDepthExceeded
            | ScriptError::MemoryLimitExceeded { .. }
            | ScriptError::Compile(_)
    )
}

fn hash_f32(value: f32) -> i32 {
    if value.is_nan() {
        0x7fc0_0000
    } else {
        value.to_bits() as i32
    }
}

fn hash_f64(value: f64) -> i32 {
    let bits = if value.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else {
        value.to_bits()
    };
    (bits ^ (bits >> 32)) as i32
}

fn canonical_name(name: &str) -> &str {
    crate::allowlist::canonical_class_name(name).unwrap_or(name)
}

fn arg_at(args: &[RegValue], index: usize) -> Result<&RegValue, ScriptError> {
    args.get(index).ok_or(ScriptError::IllegalArgument)
}

static RANDOM_STATE: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

fn next_random_f64() -> f64 {
    let mut x = RANDOM_STATE.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (bits as f64) / ((1_u64 << 53) as f64)
}

impl<'a, 'i> Executor<'a, 'i> {
    fn alloc_str_value(&mut self, text: &str) -> Result<RegValue, ScriptError> {
        let def = self.arena.alloc_str(text)?;
        Ok(from_def(def))
    }

    fn list_from_items(
        &mut self,
        items: impl IntoIterator<Item = DefValue>,
    ) -> Result<RegValue, ScriptError> {
        let list = self.arena.alloc_list()?;
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for item in items {
            self.arena.list_push(handle, item)?;
        }
        Ok(from_def(list))
    }

    fn list_from_reg_values(
        &mut self,
        items: impl IntoIterator<Item = RegValue>,
    ) -> Result<RegValue, ScriptError> {
        let list = self.arena.alloc_list()?;
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for item in items {
            let boxed = self.boxed(item)?;
            self.arena.list_push(handle, boxed)?;
        }
        Ok(from_def(list))
    }

    fn list_items(&self, handle: ChunkHandle) -> Result<Vec<DefValue>, ScriptError> {
        let len = self
            .arena
            .list_len(handle)
            .ok_or(ScriptError::IllegalState)?;
        let mut items = Vec::with_capacity(len as usize);
        for index in 0..len {
            items.push(
                self.arena
                    .list_get(handle, index)
                    .ok_or(ScriptError::IllegalState)?,
            );
        }
        Ok(items)
    }

    fn rewrite_list(&mut self, handle: ChunkHandle, items: &[DefValue]) -> Result<(), ScriptError> {
        let current = self
            .arena
            .list_len(handle)
            .ok_or(ScriptError::IllegalState)?;
        if current > items.len() as u32 {
            let mut remove = current - items.len() as u32;
            while remove > 0 {
                let _ = self.arena.list_pop(handle)?;
                remove -= 1;
            }
        } else if current < items.len() as u32 {
            let mut add = items.len() as u32 - current;
            while add > 0 {
                self.arena.list_push(handle, DefValue::null())?;
                add -= 1;
            }
        }
        for (index, item) in items.iter().enumerate() {
            let index = u32::try_from(index).map_err(|_| ScriptError::IllegalState)?;
            self.arena.list_set(handle, index, *item)?;
        }
        Ok(())
    }

    fn sort_def_values(&mut self, items: &mut [DefValue]) -> Result<(), ScriptError> {
        if items.iter().any(|item| item.as_object().is_some()) {
            return self.merge_sort_with_cmp(items, &ComparatorState::Natural, None);
        }
        // Insertion sort keeps the helper independent of comparator callbacks and
        // propagates comparison errors cleanly.
        for i in 1..items.len() {
            let mut j = i;
            while j > 0 {
                let ordering = crate::stdlib_collections::compare_def_values(
                    &items[j - 1],
                    &items[j],
                    self.arena,
                )?;
                if ordering == Ordering::Greater {
                    items.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Static method dispatch
    // ------------------------------------------------------------------

    fn invoke_static(
        &mut self,
        site: &CallSite,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let error = match self.invoke_common_static(site, args) {
            Err(error) => error,
            value => return value,
        };
        let owner = canonical_name(&site.owner).to_owned();
        let time = matches!(
            owner.as_str(),
            "LocalDate"
                | "LocalTime"
                | "LocalDateTime"
                | "ZonedDateTime"
                | "Instant"
                | "Duration"
                | "Period"
                | "ZoneId"
                | "ZoneOffset"
        );
        let served = if time && !is_limit(&error) {
            self.refused_time_static(&owner, &site.method, args)?
        } else if !self.program.extended && is_unsupported(&error) {
            self.extended_static(&owner, &site.method, args)?
        } else {
            None
        };
        served.ok_or(error)
    }

    /// The static methods that need no table of the extended scripts.
    fn invoke_common_static(
        &mut self,
        site: &CallSite,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let owner = canonical_name(&site.owner).to_owned();
        if self.program.extended
            && let Some(value) = self.extended_static(&owner, &site.method, args)?
        {
            return Ok(value);
        }
        match owner.as_str() {
            "Math" => self.invoke_math_static(&site.method, &site.return_type, args),
            "System" => Ok(RegValue::I64(crate::system_clock::read(&site.method)?)),
            "String" => self.invoke_string_static(&site.method, args),
            "Character" => self.invoke_character_static(&site.method, args),
            "Integer" => self.invoke_integer_static(&site.method, args),
            "Long" => self.invoke_long_static(&site.method, args),
            "Float" => self.invoke_float_static(&site.method, args),
            "Double" => self.invoke_double_static(&site.method, args),
            "Boolean" => self.invoke_boolean_static(&site.method, args),
            "Objects" => self.invoke_objects_static(&site.method, args),
            "Arrays" => self.invoke_arrays_static(&site.method, args),
            "MovingFunctions" => self.invoke_moving_functions_static(&site.method, args),
            "Collections" => self.invoke_collections_static(&site.method, args),
            "Comparator" => self.invoke_comparator_static(&site.method, args),
            "Collectors" => self.invoke_collectors_static(&site.method, args),
            "Pattern" => self.invoke_pattern_static(&site.method, args),
            "Instant" => self.invoke_instant_static(&site.method, args),
            "LocalDate" => self.invoke_local_date_static(&site.method, args),
            "LocalTime" => self.invoke_local_time_static(&site.method, args),
            "LocalDateTime" => self.invoke_local_date_time_static(&site.method, args),
            "ZonedDateTime" => self.invoke_zoned_date_time_static(&site.method, args),
            "Duration" => self.invoke_duration_static(&site.method, args),
            "Period" => self.invoke_period_static(&site.method, args),
            "ZoneId" => self.invoke_zone_id_static(&site.method, args),
            "ZoneOffset" => self.invoke_zone_offset_static(&site.method, args),
            "ScoreHelpers" => self.invoke_score_helper_static(&site.method, args),
            "Processors" => self.invoke_processors_static(&site.method, args),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported static method {owner}.{}",
                site.method
            ))),
        }
    }

    fn invoke_processors_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "bytes" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::I64(crate::ingest_processors::parse_bytes(&text)?))
            }
            "lowercase" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                self.alloc_str_value(&text.to_lowercase())
            }
            "uppercase" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                self.alloc_str_value(&text.to_uppercase())
            }
            "urlDecode" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let decoded = crate::ingest_processors::url_decode(&text)?;
                self.alloc_str_value(&decoded)
            }
            "json" if args.len() == 1 => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let parsed = crate::ingest_processors::json_to_def(self.arena, &text)?;
                Ok(from_def(parsed))
            }
            "json" => {
                let map = map_handle(arg_at(args, 0)?)?;
                let field = self.exact_string(arg_at(args, 1)?)?;
                let key = self.arena.alloc_str(&field)?;
                let raw = self.arena.map_get(map, &key).ok_or_else(|| {
                    ScriptError::IllegalArgumentMessage(format!(
                        "field [{field}] not present as part of path [{field}]"
                    ))
                })?;
                let text = self.stringify_def(raw)?;
                let parsed = crate::ingest_processors::json_to_def(self.arena, &text)?;
                let Some(parsed_map) = parsed
                    .as_chunk_ref()
                    .filter(|_| parsed.tag() == ValueTag::Map)
                else {
                    return Err(ScriptError::IllegalArgumentMessage(
                        "cannot add non-map fields to root of document".to_owned(),
                    ));
                };
                let entries = self
                    .arena
                    .map_entries(parsed_map)
                    .ok_or(ScriptError::IllegalState)?;
                for (k, v) in entries {
                    self.arena.map_insert(map, k, v)?;
                }
                Ok(RegValue::Null)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Processors method '{method}'"
            ))),
        }
    }

    fn invoke_score_helper_static(
        &self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let value = match method {
            "decayNumericLinear" => {
                let origin = self.to_f64(arg_at(args, 0)?)?;
                let scale = self.to_f64(arg_at(args, 1)?)?;
                let offset = self.to_f64(arg_at(args, 2)?)?;
                let decay = self.to_f64(arg_at(args, 3)?)?;
                let doc_value = self.to_f64(arg_at(args, 4)?)?;
                let diff = (doc_value - origin).abs();
                if diff <= offset {
                    1.0
                } else {
                    let slope = (decay - 1.0) / scale;
                    (1.0 + slope * (diff - offset)).max(0.0)
                }
            }
            "decayNumericExp" => {
                let origin = self.to_f64(arg_at(args, 0)?)?;
                let scale = self.to_f64(arg_at(args, 1)?)?;
                let offset = self.to_f64(arg_at(args, 2)?)?;
                let decay = self.to_f64(arg_at(args, 3)?)?;
                let doc_value = self.to_f64(arg_at(args, 4)?)?;
                let diff = (doc_value - origin).abs();
                if diff <= offset {
                    1.0
                } else {
                    let lambda = decay.ln() / scale;
                    (lambda * (diff - offset)).exp()
                }
            }
            "decayNumericGauss" => {
                let origin = self.to_f64(arg_at(args, 0)?)?;
                let scale = self.to_f64(arg_at(args, 1)?)?;
                let offset = self.to_f64(arg_at(args, 2)?)?;
                let decay = self.to_f64(arg_at(args, 3)?)?;
                let doc_value = self.to_f64(arg_at(args, 4)?)?;
                let diff = (doc_value - origin).abs();
                if diff <= offset {
                    1.0
                } else {
                    let dist = diff - offset;
                    let sigma_sq = -(scale * scale) / (2.0 * decay.ln());
                    (-(dist * dist) / (2.0 * sigma_sq)).exp()
                }
            }
            "sigmoid" => {
                let val = self.to_f64(arg_at(args, 0)?)?;
                let k = self.to_f64(arg_at(args, 1)?)?;
                let a = self.to_f64(arg_at(args, 2)?)?;
                let val_a = val.powf(a);
                val_a / (k.powf(a) + val_a)
            }
            "saturation" => {
                let val = self.to_f64(arg_at(args, 0)?)?;
                let k = self.to_f64(arg_at(args, 1)?)?;
                val / (k + val)
            }
            "decayGeoLinear" | "decayGeoExp" | "decayGeoGauss" => {
                let origin = score_helpers::parse_geo_point(&self.exact_string(arg_at(args, 0)?)?)?;
                let scale =
                    score_helpers::parse_distance_meters(&self.exact_string(arg_at(args, 1)?)?)?;
                let offset =
                    score_helpers::parse_distance_meters(&self.exact_string(arg_at(args, 2)?)?)?;
                let decay = self.to_f64(arg_at(args, 3)?)?;
                let RegValue::GeoPoint(point) = arg_at(args, 4)? else {
                    return Err(ScriptError::IllegalArgumentMessage(
                        "the last argument of a geo decay function must be a geo point".to_owned(),
                    ));
                };
                let distance = crate::doc_values_bridge::haversin_meters(
                    origin.0, origin.1, point.lat, point.lon,
                );
                let shape = match method {
                    "decayGeoLinear" => score_helpers::DecayShape::Linear,
                    "decayGeoExp" => score_helpers::DecayShape::Exp,
                    _ => score_helpers::DecayShape::Gauss,
                };
                score_helpers::decay_value(shape, scale, decay, (distance - offset).max(0.0))
            }
            "decayDateLinear" | "decayDateExp" | "decayDateGauss" => {
                let origin =
                    score_helpers::parse_date_millis(&self.exact_string(arg_at(args, 0)?)?)?;
                let scale =
                    score_helpers::parse_time_millis(&self.exact_string(arg_at(args, 1)?)?)?;
                let offset =
                    score_helpers::parse_time_millis(&self.exact_string(arg_at(args, 2)?)?)?;
                let decay = self.to_f64(arg_at(args, 3)?)?;
                let RegValue::Time(time_methods::TimeValue::ZonedDateTime(zoned)) =
                    arg_at(args, 4)?
                else {
                    return Err(ScriptError::IllegalArgumentMessage(
                        "the last argument of a date decay function must be a date".to_owned(),
                    ));
                };
                let diff = (zoned.to_epoch_milli() - origin).abs() as f64;
                let shape = match method {
                    "decayDateLinear" => score_helpers::DecayShape::Linear,
                    "decayDateExp" => score_helpers::DecayShape::Exp,
                    _ => score_helpers::DecayShape::Gauss,
                };
                score_helpers::decay_value(shape, scale, decay, (diff - offset).max(0.0))
            }
            "termFreq" | "totalTermFreq" | "docFreq" | "sumTotalTermFreq" | "sumDocFreq" => {
                use crate::doc_values_bridge::TermStatistic;
                let statistic = match method {
                    "termFreq" => TermStatistic::TermFreq,
                    "totalTermFreq" => TermStatistic::TotalTermFreq,
                    "docFreq" => TermStatistic::DocFreq,
                    "sumTotalTermFreq" => TermStatistic::SumTotalTermFreq,
                    _ => TermStatistic::SumDocFreq,
                };
                let provider = self.inputs.doc_values.ok_or_else(|| {
                    ScriptError::IllegalStateMessage(format!("{method} needs a document"))
                })?;
                let field = self.exact_string(arg_at(args, 0)?)?;
                let term = if args.len() > 1 {
                    self.exact_string(arg_at(args, 1)?)?
                } else {
                    String::new()
                };
                provider
                    .term_statistic(statistic, &field, &term)
                    .ok_or_else(|| {
                        ScriptError::IllegalStateMessage(format!("{method} needs an index"))
                    })? as f64
            }
            "randomScore" => {
                let seed = self.to_i32(arg_at(args, 0)?)?;
                let provider = self.inputs.doc_values.ok_or_else(|| {
                    ScriptError::IllegalStateMessage("randomScore needs a document".to_owned())
                })?;
                let seed_value = if args.len() > 1 {
                    let field = self.exact_string(arg_at(args, 1)?)?;
                    let security = self.inputs.security.unwrap_or(self.security_default);
                    let view = ScriptDocValues::new(provider, &field, security)?;
                    match to_owned_doc_value(view.get(0)?) {
                        OwnedDocValue::Int(v) => v.to_string(),
                        OwnedDocValue::Long(v)
                        | OwnedDocValue::DateMillis(v)
                        | OwnedDocValue::DateNanos(v) => v.to_string(),
                        OwnedDocValue::Float(v) => java_float_to_string(v),
                        OwnedDocValue::Double(v) => java_double_to_string(v),
                        OwnedDocValue::UnsignedLong(v) => v.to_string(),
                        OwnedDocValue::Boolean(v) => v.to_string(),
                        OwnedDocValue::Keyword(text) => text,
                        OwnedDocValue::GeoPoint(point) => format!("{}, {}", point.lat, point.lon),
                        OwnedDocValue::Binary(bytes) => format_bytes_ref_hex(&bytes),
                    }
                } else {
                    provider.current_doc_id().to_string()
                };
                score_helpers::random_score(
                    provider.index_name(),
                    provider.shard_id(),
                    seed,
                    &seed_value,
                )
            }
            _ => {
                return Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported score helper '{method}'"
                )));
            }
        };
        Ok(RegValue::F64(value))
    }

    fn invoke_math_static(
        &self,
        method: &str,
        return_type: &crate::ir::PainlessType,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        use crate::ir::PainlessType;
        let first = arg_at(args, 0);
        let pick_numeric = || -> Result<RegValue, ScriptError> { Ok(RegValue::Null) };
        let _ = pick_numeric;
        match method {
            "abs" => {
                let value = first?;
                if matches!(value, RegValue::F64(_))
                    || matches!(value, RegValue::Def(d) if d.as_f64().is_some())
                {
                    return Ok(RegValue::F64(Math::abs_f64(self.to_f64(value)?)));
                }
                if matches!(value, RegValue::F32(_)) {
                    return Ok(RegValue::F32(Math::abs_f32(self.to_f32(value)?)));
                }
                match return_type {
                    PainlessType::Int => Ok(RegValue::I32(Math::abs_i32(self.to_i32(value)?))),
                    PainlessType::Long => Ok(RegValue::I64(Math::abs_i64(self.to_i64(value)?))),
                    PainlessType::Float => Ok(RegValue::F32(Math::abs_f32(self.to_f32(value)?))),
                    PainlessType::Double => Ok(RegValue::F64(Math::abs_f64(self.to_f64(value)?))),
                    _ => Ok(RegValue::F64(Math::abs_f64(self.to_f64(value)?))),
                }
            }
            "min" | "max" => {
                let a = arg_at(args, 0)?;
                let b = arg_at(args, 1)?;
                let is_min = method == "min";
                let either_f64 = matches!(a, RegValue::F64(_))
                    || matches!(b, RegValue::F64(_))
                    || matches!(a, RegValue::Def(d) if d.as_f64().is_some())
                    || matches!(b, RegValue::Def(d) if d.as_f64().is_some());
                let either_f32 = matches!(a, RegValue::F32(_)) || matches!(b, RegValue::F32(_));
                if either_f64 {
                    let a = self.to_f64(a)?;
                    let b = self.to_f64(b)?;
                    return Ok(RegValue::F64(if is_min {
                        Math::min_f64(a, b)
                    } else {
                        Math::max_f64(a, b)
                    }));
                }
                if either_f32 && !matches!(return_type, PainlessType::Double) {
                    let a = self.to_f32(a)?;
                    let b = self.to_f32(b)?;
                    return Ok(RegValue::F32(if is_min {
                        Math::min_f32(a, b)
                    } else {
                        Math::max_f32(a, b)
                    }));
                }
                match return_type {
                    PainlessType::Int => {
                        let a = self.to_i32(a)?;
                        let b = self.to_i32(b)?;
                        Ok(RegValue::I32(if is_min {
                            Math::min_i32(a, b)
                        } else {
                            Math::max_i32(a, b)
                        }))
                    }
                    PainlessType::Long => {
                        let a = self.to_i64(a)?;
                        let b = self.to_i64(b)?;
                        Ok(RegValue::I64(if is_min {
                            Math::min_i64(a, b)
                        } else {
                            Math::max_i64(a, b)
                        }))
                    }
                    PainlessType::Float => {
                        let a = self.to_f32(a)?;
                        let b = self.to_f32(b)?;
                        Ok(RegValue::F32(if is_min {
                            Math::min_f32(a, b)
                        } else {
                            Math::max_f32(a, b)
                        }))
                    }
                    _ => {
                        let a = self.to_f64(a)?;
                        let b = self.to_f64(b)?;
                        Ok(RegValue::F64(if is_min {
                            Math::min_f64(a, b)
                        } else {
                            Math::max_f64(a, b)
                        }))
                    }
                }
            }
            "sqrt" => Ok(RegValue::F64(Math::sqrt(self.to_f64(first?)?))),
            "cbrt" => Ok(RegValue::F64(Math::cbrt(self.to_f64(first?)?))),
            "pow" => Ok(RegValue::F64(Math::pow(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "exp" => Ok(RegValue::F64(Math::exp(self.to_f64(first?)?))),
            "expm1" => Ok(RegValue::F64(Math::expm1(self.to_f64(first?)?))),
            "log" => Ok(RegValue::F64(Math::log(self.to_f64(first?)?))),
            "log10" => Ok(RegValue::F64(Math::log10(self.to_f64(first?)?))),
            "log1p" => Ok(RegValue::F64(Math::log1p(self.to_f64(first?)?))),
            "floor" => Ok(RegValue::F64(Math::floor(self.to_f64(first?)?))),
            "ceil" => Ok(RegValue::F64(Math::ceil(self.to_f64(first?)?))),
            "rint" => Ok(RegValue::F64(Math::rint(self.to_f64(first?)?))),
            "round" => match return_type {
                PainlessType::Int => Ok(RegValue::I32(Math::round_f32(self.to_f32(first?)?))),
                _ => Ok(RegValue::I64(Math::round_f64(self.to_f64(first?)?))),
            },
            "random" => Ok(RegValue::F64(next_random_f64())),
            "sin" => Ok(RegValue::F64(Math::sin(self.to_f64(first?)?))),
            "cos" => Ok(RegValue::F64(Math::cos(self.to_f64(first?)?))),
            "tan" => Ok(RegValue::F64(Math::tan(self.to_f64(first?)?))),
            "asin" => Ok(RegValue::F64(Math::asin(self.to_f64(first?)?))),
            "acos" => Ok(RegValue::F64(Math::acos(self.to_f64(first?)?))),
            "atan" => Ok(RegValue::F64(Math::atan(self.to_f64(first?)?))),
            "atan2" => Ok(RegValue::F64(Math::atan2(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "sinh" => Ok(RegValue::F64(Math::sinh(self.to_f64(first?)?))),
            "cosh" => Ok(RegValue::F64(Math::cosh(self.to_f64(first?)?))),
            "tanh" => Ok(RegValue::F64(Math::tanh(self.to_f64(first?)?))),
            "hypot" => Ok(RegValue::F64(Math::hypot(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "toRadians" => Ok(RegValue::F64(Math::to_radians(self.to_f64(first?)?))),
            "toDegrees" => Ok(RegValue::F64(Math::to_degrees(self.to_f64(first?)?))),
            "floorDiv" => Ok(RegValue::I32(Math::floor_div_i32(
                self.to_i32(arg_at(args, 0)?)?,
                self.to_i32(arg_at(args, 1)?)?,
            )?)),
            "floorMod" => Ok(RegValue::I32(Math::floor_mod_i32(
                self.to_i32(arg_at(args, 0)?)?,
                self.to_i32(arg_at(args, 1)?)?,
            )?)),
            "signum" => Ok(RegValue::F64(Math::signum(self.to_f64(first?)?))),
            "copySign" => Ok(RegValue::F64(Math::copy_sign(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "ulp" => Ok(RegValue::F64(Math::ulp(self.to_f64(first?)?))),
            "addExact" => Ok(RegValue::I32(Math::add_exact_i32(
                self.to_i32(arg_at(args, 0)?)?,
                self.to_i32(arg_at(args, 1)?)?,
            )?)),
            "subtractExact" => Ok(RegValue::I32(Math::subtract_exact_i32(
                self.to_i32(arg_at(args, 0)?)?,
                self.to_i32(arg_at(args, 1)?)?,
            )?)),
            "multiplyExact" => Ok(RegValue::I32(Math::multiply_exact_i32(
                self.to_i32(arg_at(args, 0)?)?,
                self.to_i32(arg_at(args, 1)?)?,
            )?)),
            "toIntExact" => Ok(RegValue::I32(Math::to_int_exact(self.to_i64(first?)?)?)),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Math method '{method}'"
            ))),
        }
    }

    fn invoke_string_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "valueOf" => {
                let text = self.stringify(arg_at(args, 0)?)?;
                self.alloc_str_value(&text)
            }
            "format" => {
                let template = self.exact_string(arg_at(args, 0)?)?;
                let values = self.format_args(arg_at(args, 1)?)?;
                let text = crate::stdlib_format::format_text(&template, &values)?;
                self.arena.charge_native(text.len())?;
                self.alloc_str_value(&text)
            }
            "join" => {
                let sep = self.exact_string(arg_at(args, 0)?)?;
                let source = arg_at(args, 1)?.clone();
                let items = self.iter_items(source)?;
                let mut total_bytes = 0usize;
                let mut parts = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    self.spend_fuel()?;
                    let text = self.stringify(item)?;
                    let add = text
                        .len()
                        .saturating_add(if i > 0 { sep.len() } else { 0 })
                        .saturating_add(size_of::<String>());
                    self.arena.charge_native(add)?;
                    total_bytes =
                        total_bytes.saturating_add(text.len() + if i > 0 { sep.len() } else { 0 });
                    parts.push(text);
                }
                self.arena.charge_native(total_bytes)?;
                let joined = parts.join(&sep);
                self.alloc_str_value(&joined)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported String static method '{method}'"
            ))),
        }
    }

    fn invoke_character_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let a = self.to_i32(arg_at(args, 0)?)?;
        if args.len() == 1 {
            if let Some(b) = crate::character::bool_method(method, a) {
                return Ok(RegValue::Bool(b));
            }
            if let Some(v) = crate::character::int_method_1(method, a) {
                return Ok(RegValue::I32(v));
            }
            return match method {
                "valueOf" => Ok(RegValue::I32(a & 0xFFFF)),
                "toString" => Ok(RegValue::Def(
                    self.arena.alloc_str(&crate::character::char_to_string(a))?,
                )),
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported static method Character.{method}"
                ))),
            };
        }
        let b = self.to_i32(arg_at(args, 1)?)?;
        if method == "isSurrogatePair" {
            return Ok(RegValue::Bool(crate::character::is_surrogate_pair(a, b)));
        }
        if let Some(v) = crate::character::int_method_2(method, a, b) {
            return Ok(RegValue::I32(v));
        }
        Err(ScriptError::IllegalArgumentMessage(format!(
            "unsupported static method Character.{method}"
        )))
    }

    fn invoke_integer_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parseInt" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let value = if args.len() == 2 {
                    let radix = self.to_i32(arg_at(args, 1)?)? as u32;
                    Integer::parse_int_radix(&text, radix)?
                } else {
                    Integer::parse_int(&text)?
                };
                Ok(RegValue::I32(value))
            }
            "valueOf" => Ok(RegValue::I32(self.to_i32(arg_at(args, 0)?)?)),
            "compare" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?
                    .cmp(&self.to_i32(arg_at(args, 1)?)?) as i32,
            )),
            "max" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?
                    .max(self.to_i32(arg_at(args, 1)?)?),
            )),
            "min" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?
                    .min(self.to_i32(arg_at(args, 1)?)?),
            )),
            "sum" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?
                    .wrapping_add(self.to_i32(arg_at(args, 1)?)?),
            )),
            "abs" => Ok(RegValue::I32(self.to_i32(arg_at(args, 0)?)?.wrapping_abs())),
            "hashCode" => Ok(RegValue::I32(self.to_i32(arg_at(args, 0)?)?)),
            "toString" => {
                let value = self.to_i32(arg_at(args, 0)?)?;
                let text = if args.len() == 2 {
                    let radix = self.to_i32(arg_at(args, 1)?)? as u32;
                    Integer::to_string_radix(value, radix)?
                } else {
                    Integer::to_string(value)
                };
                self.alloc_str_value(&text)
            }
            "toHexString" => {
                let text = format!("{:x}", self.to_i32(arg_at(args, 0)?)? as u32);
                self.alloc_str_value(&text)
            }
            "toBinaryString" => {
                let text = format!("{:b}", self.to_i32(arg_at(args, 0)?)? as u32);
                self.alloc_str_value(&text)
            }
            "toOctalString" => {
                let text = format!("{:o}", self.to_i32(arg_at(args, 0)?)? as u32);
                self.alloc_str_value(&text)
            }
            "bitCount" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?.count_ones() as i32
            )),
            "numberOfLeadingZeros" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?.leading_zeros() as i32,
            )),
            "numberOfTrailingZeros" => Ok(RegValue::I32(
                self.to_i32(arg_at(args, 0)?)?.trailing_zeros() as i32,
            )),
            "highestOneBit" => Ok(RegValue::I32(match self.to_i32(arg_at(args, 0)?)? {
                0 => 0,
                value => (1_u32 << (31 - value.leading_zeros())) as i32,
            })),
            "lowestOneBit" => Ok(RegValue::I32({
                let value = self.to_i32(arg_at(args, 0)?)?;
                value.isolate_lowest_one()
            })),
            "rotateLeft" => Ok(RegValue::I32(
                (self.to_i32(arg_at(args, 0)?)? as u32)
                    .rotate_left(self.to_i32(arg_at(args, 1)?)? as u32) as i32,
            )),
            "rotateRight" => Ok(RegValue::I32(
                (self.to_i32(arg_at(args, 0)?)? as u32)
                    .rotate_right(self.to_i32(arg_at(args, 1)?)? as u32) as i32,
            )),
            "reverse" => Ok(RegValue::I32(
                (self.to_i32(arg_at(args, 0)?)? as u32).reverse_bits() as i32,
            )),
            "signum" => Ok(RegValue::I32(self.to_i32(arg_at(args, 0)?)?.signum())),
            "decode" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let value = Integer::decode(&text)?;
                Ok(RegValue::I32(value))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Integer static method '{method}'"
            ))),
        }
    }

    fn invoke_long_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parseLong" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let value = if args.len() == 2 {
                    let radix = self.to_i32(arg_at(args, 1)?)? as u32;
                    Long::parse_long_radix(&text, radix)?
                } else {
                    Long::parse_long(&text)?
                };
                Ok(RegValue::I64(value))
            }
            "parseUnsignedLong" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                let value = text
                    .parse::<u64>()
                    .or_else(|_| Long::parse_long(&text).map(|value| value as u64))?;
                Ok(RegValue::I64(value as i64))
            }
            "valueOf" => Ok(RegValue::I64(self.to_i64(arg_at(args, 0)?)?)),
            "compare" => Ok(RegValue::I32(
                self.to_i64(arg_at(args, 0)?)?
                    .cmp(&self.to_i64(arg_at(args, 1)?)?) as i32,
            )),
            "max" => Ok(RegValue::I64(
                self.to_i64(arg_at(args, 0)?)?
                    .max(self.to_i64(arg_at(args, 1)?)?),
            )),
            "min" => Ok(RegValue::I64(
                self.to_i64(arg_at(args, 0)?)?
                    .min(self.to_i64(arg_at(args, 1)?)?),
            )),
            "sum" => Ok(RegValue::I64(
                self.to_i64(arg_at(args, 0)?)?
                    .wrapping_add(self.to_i64(arg_at(args, 1)?)?),
            )),
            "abs" => Ok(RegValue::I64(self.to_i64(arg_at(args, 0)?)?.wrapping_abs())),
            "hashCode" => Ok(RegValue::I32(
                (self.to_i64(arg_at(args, 0)?)? ^ (self.to_i64(arg_at(args, 0)?)? >> 32)) as i32,
            )),
            "toString" => {
                let value = self.to_i64(arg_at(args, 0)?)?;
                let text = if args.len() == 2 {
                    let radix = self.to_i32(arg_at(args, 1)?)? as u32;
                    Long::to_string_radix(value, radix)?
                } else {
                    Long::to_string(value)
                };
                self.alloc_str_value(&text)
            }
            "toHexString" => {
                let text = format!("{:x}", self.to_i64(arg_at(args, 0)?)? as u64);
                self.alloc_str_value(&text)
            }
            "toBinaryString" => {
                let text = format!("{:b}", self.to_i64(arg_at(args, 0)?)? as u64);
                self.alloc_str_value(&text)
            }
            "toOctalString" => {
                let text = format!("{:o}", self.to_i64(arg_at(args, 0)?)? as u64);
                self.alloc_str_value(&text)
            }
            "bitCount" => Ok(RegValue::I32(
                self.to_i64(arg_at(args, 0)?)?.count_ones() as i32
            )),
            "numberOfLeadingZeros" => Ok(RegValue::I32(
                self.to_i64(arg_at(args, 0)?)?.leading_zeros() as i32,
            )),
            "numberOfTrailingZeros" => Ok(RegValue::I32(
                self.to_i64(arg_at(args, 0)?)?.trailing_zeros() as i32,
            )),
            "rotateLeft" => Ok(RegValue::I64(
                (self.to_i64(arg_at(args, 0)?)? as u64)
                    .rotate_left(self.to_i32(arg_at(args, 1)?)? as u32) as i64,
            )),
            "rotateRight" => Ok(RegValue::I64(
                (self.to_i64(arg_at(args, 0)?)? as u64)
                    .rotate_right(self.to_i32(arg_at(args, 1)?)? as u32) as i64,
            )),
            "signum" => Ok(RegValue::I32(self.to_i64(arg_at(args, 0)?)?.signum() as i32)),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Long static method '{method}'"
            ))),
        }
    }

    fn invoke_float_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parseFloat" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::F32(Float::parse_float(&text)?))
            }
            "valueOf" => {
                let value = arg_at(args, 0)?;
                if let RegValue::Def(d) = value
                    && d.tag() == ValueTag::Str
                {
                    let text = self.def_string(*d)?;
                    return Ok(RegValue::F32(Float::parse_float(&text)?));
                }
                Ok(RegValue::F32(self.to_f32(value)?))
            }
            "compare" => Ok(RegValue::I32(Float::compare(
                self.to_f32(arg_at(args, 0)?)?,
                self.to_f32(arg_at(args, 1)?)?,
            ))),
            "isNaN" => Ok(RegValue::Bool(self.to_f32(arg_at(args, 0)?)?.is_nan())),
            "isInfinite" => Ok(RegValue::Bool(self.to_f32(arg_at(args, 0)?)?.is_infinite())),
            "isFinite" => Ok(RegValue::Bool(self.to_f32(arg_at(args, 0)?)?.is_finite())),
            "max" => Ok(RegValue::F32(max_f32(
                self.to_f32(arg_at(args, 0)?)?,
                self.to_f32(arg_at(args, 1)?)?,
            ))),
            "min" => Ok(RegValue::F32(min_f32(
                self.to_f32(arg_at(args, 0)?)?,
                self.to_f32(arg_at(args, 1)?)?,
            ))),
            "sum" => Ok(RegValue::F32(
                self.to_f32(arg_at(args, 0)?)? + self.to_f32(arg_at(args, 1)?)?,
            )),
            "hashCode" => Ok(RegValue::I32(hash_f32(self.to_f32(arg_at(args, 0)?)?))),
            "toString" => {
                let text = Float::to_string(self.to_f32(arg_at(args, 0)?)?);
                self.alloc_str_value(&text)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Float static method '{method}'"
            ))),
        }
    }

    fn invoke_double_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parseDouble" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::F64(Double::parse_double(&text)?))
            }
            "valueOf" => {
                let value = arg_at(args, 0)?;
                if let RegValue::Def(d) = value
                    && d.tag() == ValueTag::Str
                {
                    let text = self.def_string(*d)?;
                    return Ok(RegValue::F64(Double::parse_double(&text)?));
                }
                Ok(RegValue::F64(self.to_f64(value)?))
            }
            "compare" => Ok(RegValue::I32(Double::compare(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "isNaN" => Ok(RegValue::Bool(self.to_f64(arg_at(args, 0)?)?.is_nan())),
            "isInfinite" => Ok(RegValue::Bool(self.to_f64(arg_at(args, 0)?)?.is_infinite())),
            "isFinite" => Ok(RegValue::Bool(self.to_f64(arg_at(args, 0)?)?.is_finite())),
            "max" => Ok(RegValue::F64(max_f64(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "min" => Ok(RegValue::F64(min_f64(
                self.to_f64(arg_at(args, 0)?)?,
                self.to_f64(arg_at(args, 1)?)?,
            ))),
            "sum" => Ok(RegValue::F64(
                self.to_f64(arg_at(args, 0)?)? + self.to_f64(arg_at(args, 1)?)?,
            )),
            "hashCode" => Ok(RegValue::I32(hash_f64(self.to_f64(arg_at(args, 0)?)?))),
            "toString" => {
                let text = Double::to_string(self.to_f64(arg_at(args, 0)?)?);
                self.alloc_str_value(&text)
            }
            "doubleToLongBits" => Ok(RegValue::I64(Double::double_to_long_bits(
                self.to_f64(arg_at(args, 0)?)?,
            ))),
            "doubleToRawLongBits" => Ok(RegValue::I64(Double::double_to_raw_long_bits(
                self.to_f64(arg_at(args, 0)?)?,
            ))),
            "longBitsToDouble" => Ok(RegValue::F64(Double::long_bits_to_double(
                self.to_i64(arg_at(args, 0)?)?,
            ))),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Double static method '{method}'"
            ))),
        }
    }

    fn invoke_boolean_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parseBoolean" => {
                let text = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::Bool(Boolean::parse_boolean(&text)))
            }
            "valueOf" => Ok(RegValue::Bool(self.to_bool(arg_at(args, 0)?)?)),
            "toString" => {
                let text = Boolean::to_string(self.to_bool(arg_at(args, 0)?)?);
                self.alloc_str_value(&text)
            }
            "compare" => Ok(RegValue::I32(Boolean::compare(
                self.to_bool(arg_at(args, 0)?)?,
                self.to_bool(arg_at(args, 1)?)?,
            ))),
            "logicalAnd" => Ok(RegValue::Bool(Boolean::logical_and(
                self.to_bool(arg_at(args, 0)?)?,
                self.to_bool(arg_at(args, 1)?)?,
            ))),
            "logicalOr" => Ok(RegValue::Bool(Boolean::logical_or(
                self.to_bool(arg_at(args, 0)?)?,
                self.to_bool(arg_at(args, 1)?)?,
            ))),
            "logicalXor" => Ok(RegValue::Bool(Boolean::logical_xor(
                self.to_bool(arg_at(args, 0)?)?,
                self.to_bool(arg_at(args, 1)?)?,
            ))),
            "hashCode" => Ok(RegValue::I32(if self.to_bool(arg_at(args, 0)?)? {
                1231
            } else {
                1237
            })),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Boolean static method '{method}'"
            ))),
        }
    }

    fn invoke_objects_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "equals" | "deepEquals" => Ok(RegValue::Bool(
                self.structural_eq(arg_at(args, 0)?, arg_at(args, 1)?)?,
            )),
            "hashCode" | "hash" => Ok(RegValue::I32(self.hash_value(arg_at(args, 0)?)?)),
            "toString" if args.len() == 2 && args[0].is_null() => Ok(args[1].clone()),
            "toString" => {
                let text = self.stringify(arg_at(args, 0)?)?;
                self.alloc_str_value(&text)
            }
            "requireNonNull" => {
                let value = arg_at(args, 0)?;
                if value.is_null() {
                    return Err(match args.get(1) {
                        Some(message) => {
                            ext::java_error("null_pointer_exception", self.stringify(message)?)
                        }
                        None => ScriptError::NullPointer,
                    });
                }
                Ok(value.clone())
            }
            "isNull" => Ok(RegValue::Bool(arg_at(args, 0)?.is_null())),
            "nonNull" => Ok(RegValue::Bool(!arg_at(args, 0)?.is_null())),
            "checkIndex" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                let length = self.to_i32(arg_at(args, 1)?)?;
                if index < 0 || index >= length {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                Ok(RegValue::I32(index))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Objects static method '{method}'"
            ))),
        }
    }

    fn arrays_items(
        &mut self,
        value: &RegValue,
    ) -> Result<(ChunkHandle, Vec<DefValue>), ScriptError> {
        let handle = list_handle(value)?;
        let items = self.list_items(handle)?;
        Ok((handle, items))
    }

    fn invoke_moving_functions_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        use crate::moving_functions as mf;
        let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            values.push(self.to_f64(&RegValue::Def(item))?);
        }
        let number = |index: usize| self.to_f64(arg_at(args, index)?);
        let result = match method {
            "max" => mf::max(&values),
            "min" => mf::min(&values),
            "sum" => mf::sum(&values),
            "unweightedAvg" => mf::unweighted_avg(&values),
            "linearWeightedAvg" => mf::linear_weighted_avg(&values),
            "stdDev" => mf::std_dev(&values, number(1)?),
            "ewma" => mf::ewma(&values, number(1)?),
            "holt" => mf::holt(&values, number(1)?, number(2)?),
            "holtWinters" => {
                let period = number(4)?;
                let multiplicative = matches!(arg_at(args, 5)?, RegValue::Bool(true));
                mf::holt_winters(
                    &values,
                    number(1)?,
                    number(2)?,
                    number(3)?,
                    if period >= 0.0 { period as usize } else { 0 },
                    multiplicative,
                )
                .map_err(|e| ScriptError::IllegalArgumentMessage(e.0))?
            }
            other => {
                return Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported static method MovingFunctions.{other}"
                )));
            }
        };
        Ok(RegValue::F64(result))
    }

    fn invoke_arrays_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "asList" => {
                let items = self.iter_items(arg_at(args, 0)?.clone())?;
                self.list_from_reg_values(items)
            }
            "toString" | "deepToString" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    parts.push(self.stringify_def(item)?);
                }
                let text = format!("[{}]", parts.join(", "));
                self.alloc_str_value(&text)
            }
            "sort" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let mut items = self.list_items(handle)?;
                self.sort_def_values(&mut items)?;
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "fill" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                let mut items = self.list_items(handle)?;
                if args.len() == 2 {
                    items.fill(value);
                } else {
                    let from = self.to_i32(arg_at(args, 1)?)?;
                    let to = self.to_i32(arg_at(args, 2)?)?;
                    let fill = self.boxed(arg_at(args, 3)?.clone())?;
                    if from < 0 || to < from || to as usize > items.len() {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    items[from as usize..to as usize].fill(fill);
                }
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "equals" | "deepEquals" => {
                let (_, left) = self.arrays_items(arg_at(args, 0)?)?;
                let (_, right) = self.arrays_items(arg_at(args, 1)?)?;
                if left.len() != right.len() {
                    return Ok(RegValue::Bool(false));
                }
                for (a, b) in left.iter().zip(right.iter()) {
                    if !a.structural_eq(b, self.arena) {
                        return Ok(RegValue::Bool(false));
                    }
                }
                Ok(RegValue::Bool(true))
            }
            "copyOf" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let len = self.to_i32(arg_at(args, 1)?)?;
                if len < 0 {
                    return Err(ScriptError::IllegalArgument);
                }
                let mut out = Vec::with_capacity(len as usize);
                for index in 0..len as usize {
                    out.push(items.get(index).copied().unwrap_or(DefValue::null()));
                }
                self.list_from_items(out)
            }
            "copyOfRange" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let from = self.to_i32(arg_at(args, 1)?)?;
                let to = self.to_i32(arg_at(args, 2)?)?;
                if from < 0 || to < from || to as usize > items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                self.list_from_items(items[from as usize..to as usize].to_vec())
            }
            "stream" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                Ok(RegValue::Stream(items))
            }
            "binarySearch" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let target = self.boxed(arg_at(args, 1)?.clone())?;
                let mut lo = 0_usize;
                let mut hi = items.len();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let ordering = crate::stdlib_collections::compare_def_values(
                        &items[mid],
                        &target,
                        self.arena,
                    )?;
                    match ordering {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => return Ok(RegValue::I32(mid as i32)),
                    }
                }
                Ok(RegValue::I32(-1))
            }
            "hashCode" => Ok(RegValue::I32(self.hash_value(arg_at(args, 0)?)?)),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Arrays static method '{method}'"
            ))),
        }
    }

    fn invoke_collections_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "emptyList" => self.list_from_items(Vec::new()),
            "emptySet" => self.list_from_items(Vec::new()),
            "emptyMap" => {
                let map = self.arena.alloc_map()?;
                Ok(from_def(map))
            }
            "singletonList" | "singletonSet" => {
                let item = self.boxed(arg_at(args, 0)?.clone())?;
                self.list_from_items([item])
            }
            "singletonMap" => {
                let map = self.arena.alloc_map()?;
                let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                self.arena.map_insert(handle, key, value)?;
                Ok(from_def(map))
            }
            "unmodifiableList" | "unmodifiableSet" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let list = self.list_from_items(items)?;
                self.with_kind(list, Kind::fixed(method == "unmodifiableSet"))
            }
            "unmodifiableMap" => {
                let source = arg_at(args, 0)?;
                let map_handle = map_handle(source)?;
                let entries = self
                    .arena
                    .map_entries(map_handle)
                    .ok_or(ScriptError::IllegalState)?;
                let map = self.arena.alloc_map()?;
                let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for (key, value) in entries {
                    self.arena.map_insert(handle, key, value)?;
                }
                Ok(from_def(map))
            }
            "sort" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let mut items = self.list_items(handle)?;
                self.sort_def_values(&mut items)?;
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "reverse" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let mut items = self.list_items(handle)?;
                items.reverse();
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "shuffle" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let mut items = self.list_items(handle)?;
                let len = items.len();
                for i in (1..len).rev() {
                    let j = ((next_random_f64() * (i + 1) as f64) as usize).min(i);
                    items.swap(i, j);
                }
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "max" | "min" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let Some(first) = items.first().copied() else {
                    return Ok(RegValue::Null);
                };
                let mut best = first;
                for item in items.iter().skip(1) {
                    let ordering =
                        crate::stdlib_collections::compare_def_values(item, &best, self.arena)?;
                    let take = if method == "max" {
                        ordering == Ordering::Greater
                    } else {
                        ordering == Ordering::Less
                    };
                    if take {
                        best = *item;
                    }
                }
                Ok(from_def(best))
            }
            "frequency" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let target = self.boxed(arg_at(args, 1)?.clone())?;
                let count = items
                    .iter()
                    .filter(|item| item.structural_eq(&target, self.arena))
                    .count();
                Ok(RegValue::I32(count as i32))
            }
            "copy" => {
                let dest = list_handle(arg_at(args, 0)?)?;
                let (_, src) = self.arrays_items(arg_at(args, 1)?)?;
                let mut items = self.list_items(dest)?;
                for (index, item) in src.into_iter().enumerate() {
                    if index < items.len() {
                        items[index] = item;
                    }
                }
                self.rewrite_list(dest, &items)?;
                Ok(RegValue::Null)
            }
            "fill" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                let mut items = self.list_items(handle)?;
                items.fill(value);
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "swap" => {
                let handle = list_handle(arg_at(args, 0)?)?;
                let i = self.to_i32(arg_at(args, 1)?)?;
                let j = self.to_i32(arg_at(args, 2)?)?;
                let mut items = self.list_items(handle)?;
                if i < 0 || j < 0 || i as usize >= items.len() || j as usize >= items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                items.swap(i as usize, j as usize);
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "binarySearch" => {
                let (_, items) = self.arrays_items(arg_at(args, 0)?)?;
                let target = self.boxed(arg_at(args, 1)?.clone())?;
                let mut lo = 0_usize;
                let mut hi = items.len();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let ordering = crate::stdlib_collections::compare_def_values(
                        &items[mid],
                        &target,
                        self.arena,
                    )?;
                    match ordering {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => return Ok(RegValue::I32(mid as i32)),
                    }
                }
                Ok(RegValue::I32(-1))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Collections static method '{method}'"
            ))),
        }
    }

    fn invoke_pattern_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "compile" => {
                let source = self.exact_string(arg_at(args, 0)?)?;
                let flags = if args.len() == 2 {
                    self.to_i32(arg_at(args, 1)?)? as u32
                } else {
                    0
                };
                let pattern = cached_pattern(&source, flags)?;
                Ok(RegValue::Pattern(pattern))
            }
            "quote" => {
                let source = self.exact_string(arg_at(args, 0)?)?;
                let quoted = regex::escape(&source);
                self.alloc_str_value(&quoted)
            }
            "matches" => {
                let source = self.exact_string(arg_at(args, 0)?)?;
                let input = self.exact_string(arg_at(args, 1)?)?;
                let pattern = cached_pattern(&source, 0)?;
                let mut matcher = pattern.matcher(&input);
                Ok(RegValue::Bool(matcher.matches()?))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Pattern static method '{method}'"
            ))),
        }
    }

    // ------------------------------------------------------------------
    // Instance method dispatch
    // ------------------------------------------------------------------

    fn invoke_method(
        &mut self,
        site: &CallSite,
        receiver: RegValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let error = match self.invoke_common_method(site, &receiver, args) {
            Err(error) => error,
            value => return value,
        };
        let served = if matches!(receiver, RegValue::Time(_)) && !is_limit(&error) {
            self.temporal_of_time(site, &receiver, args)?
        } else if !self.program.extended && is_unsupported(&error) {
            self.extended_method(site, &receiver, args)?
        } else {
            None
        };
        served.ok_or(error)
    }

    fn invoke_common_method(
        &mut self,
        site: &CallSite,
        receiver: &RegValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        if receiver.is_null() {
            return Err(ScriptError::NullPointer);
        }
        if !self.arena.kinds.is_empty()
            && let RegValue::Def(def) = receiver
            && self.kind_of(*def).is_some_and(|kind| kind.fixed)
            && matches!(
                site.method.as_str(),
                "add"
                    | "addAll"
                    | "clear"
                    | "remove"
                    | "removeAll"
                    | "removeIf"
                    | "replaceAll"
                    | "retainAll"
                    | "set"
                    | "sort"
            )
        {
            return Err(ScriptError::UnsupportedOperation);
        }
        if let RegValue::DocField(field) = receiver
            && self.program.extended
        {
            if site.owner == UNKNOWN_DOC_METHOD {
                return Err(self.no_doc_method(field, &site.method, args.len()));
            }
            if site.owner != "DocValues" && site.owner != "def" && site.owner != "Object" {
                // A method of `List`, on a copy that cannot be changed.
                let list = self.boxed(receiver.clone())?;
                let list = self.with_kind(from_def(list), Kind::fixed(false))?;
                return self.invoke_method(site, list, args);
            }
        }
        if self.program.extended
            && !matches!(
                (site.method.as_str(), args.len()),
                ("equals", 1) | ("hashCode" | "toString", 0)
            )
            && let Some(value) = self.extended_method(site, receiver, args)?
        {
            return Ok(value);
        }
        if matches!(receiver, RegValue::Time(_))
            && site.method == "compareTo"
            && let Some(value) = self.temporal_of_time(site, receiver, args)?
        {
            return Ok(value);
        }
        // Generic java.lang.Object methods handled for all receivers first.
        match (site.method.as_str(), args.len()) {
            ("equals", 1) => {
                return Ok(RegValue::Bool(self.structural_eq(receiver, &args[0])?));
            }
            ("hashCode", 0) => return Ok(RegValue::I32(self.hash_value(receiver)?)),
            ("toString", 0)
                if !matches!(receiver, RegValue::Builder(_) | RegValue::Exception { .. }) =>
            {
                let text = self.stringify(receiver)?;
                return self.alloc_str_value(&text);
            }
            _ => {}
        }
        match receiver {
            RegValue::Def(def) => match def.tag() {
                ValueTag::Object => self
                    .extended_method(site, receiver, args)?
                    .ok_or(ScriptError::TypeError),
                ValueTag::Str => self.invoke_string_method(site, receiver, args),
                ValueTag::List => {
                    let owner = canonical_name(&site.owner);
                    if matches!(owner, "Set" | "HashSet") {
                        self.invoke_set_method(site, *def, args)
                    } else {
                        self.invoke_list_method(site, *def, args)
                    }
                }
                ValueTag::Map => self.invoke_map_method(site, *def, args),
                ValueTag::I32 | ValueTag::I64 | ValueTag::F64 | ValueTag::Bool => {
                    self.invoke_number_method(site, receiver, args)
                }
                ValueTag::Pattern => self.invoke_pattern_method(receiver, &site.method, args),
                ValueTag::Function => self.invoke_function_method(*def, &site.method, args),
                _ => Err(ScriptError::TypeError),
            },
            RegValue::I32(_)
            | RegValue::I64(_)
            | RegValue::F32(_)
            | RegValue::F64(_)
            | RegValue::Bool(_) => self.invoke_number_method(site, receiver, args),
            RegValue::DocField(field) => self.invoke_doc_method(field, &site.method, args),
            RegValue::GeoPoint(point) => self.invoke_geo_method(*point, &site.method, args),
            RegValue::BytesRef(bytes) => self.invoke_bytes_ref_method(bytes, &site.method, args),
            RegValue::Exception { kind, message } => {
                self.invoke_exception_method(kind, message, &site.method, args)
            }
            RegValue::Pattern(_) => self.invoke_pattern_method(receiver, &site.method, args),
            RegValue::Matcher(_) => self.invoke_matcher_method(receiver, &site.method, args),
            RegValue::Builder(_) => self.invoke_builder_method(receiver, &site.method, args),
            RegValue::Iter(_) => self.invoke_iterator_method(receiver, &site.method, args),
            RegValue::Stream(_) => self.invoke_stream_method(receiver, &site.method, args),
            RegValue::Comparator(cmp) => self.invoke_comparator_method(cmp, &site.method, args),
            RegValue::Optional(opt) => self.invoke_optional_method(*opt, &site.method, args),
            RegValue::Time(_) => self.invoke_time_method(receiver, &site.method, args),
            RegValue::UnsignedLong(value) => {
                self.invoke_unsigned_method(*value, &site.method, args)
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    /// `BigInteger`-style methods for unsigned doc values above `i64::MAX`.
    fn invoke_unsigned_method(
        &self,
        value: u64,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "longValue" => Ok(RegValue::I64(value as i64)),
            "intValue" => Ok(RegValue::I32(value as i32)),
            "doubleValue" => Ok(RegValue::F64(value as f64)),
            "floatValue" => Ok(RegValue::F32(value as f32)),
            "signum" => Ok(RegValue::I32(i32::from(value != 0))),
            "compareTo" => match arg_at(args, 0)? {
                RegValue::UnsignedLong(other) => Ok(RegValue::I32(value.cmp(other) as i32)),
                other => {
                    // Any other numeric operand is at most `i64::MAX` here or negative.
                    let other = self.to_i64(other)?;
                    Ok(RegValue::I32(match u64::try_from(other) {
                        Ok(other) => value.cmp(&other) as i32,
                        Err(_) => 1,
                    }))
                }
            },
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported BigInteger method '{method}'"
            ))),
        }
    }

    fn hash_value(&self, value: &RegValue) -> Result<i32, ScriptError> {
        if let RegValue::Def(def) = value {
            self.arena.check_walkable(*def)?;
        }
        self.hash_walked(value)
    }

    fn hash_walked(&self, value: &RegValue) -> Result<i32, ScriptError> {
        let hash = match value {
            RegValue::Null => 0,
            RegValue::Bool(true) => 1231,
            RegValue::Bool(false) => 1237,
            RegValue::I32(v) => *v,
            RegValue::I64(v) => (*v ^ ((*v as u64) >> 32) as i64) as i32,
            RegValue::F32(v) => hash_f32(*v),
            RegValue::F64(v) => hash_f64(*v),
            RegValue::Def(def) => match def.tag() {
                ValueTag::Null => 0,
                ValueTag::Bool => {
                    if def.as_bool() == Some(true) {
                        1231
                    } else {
                        1237
                    }
                }
                ValueTag::I32 => def.as_i32().unwrap_or(0),
                ValueTag::I64 => {
                    let v = def.as_i64().unwrap_or(0);
                    (v ^ ((v as u64) >> 32) as i64) as i32
                }
                ValueTag::F64 => hash_f64(def.as_f64().unwrap_or(f64::NAN)),
                ValueTag::Str => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let text = self
                        .arena
                        .get_str(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    let mut h: i32 = 0;
                    for unit in text.encode_utf16() {
                        h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
                    }
                    h
                }
                ValueTag::List => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let items = self.list_items(handle)?;
                    if let [key, value] = items[..]
                        && self.is_entry(*def)
                    {
                        return Ok(self.hash_walked(&from_def(key))?
                            ^ self.hash_walked(&from_def(value))?);
                    }
                    let mut h: i32 = 1;
                    for item in items {
                        h = h
                            .wrapping_mul(31)
                            .wrapping_add(self.hash_walked(&from_def(item))?);
                    }
                    h
                }
                ValueTag::Map => {
                    let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let entries = self
                        .arena
                        .map_entries(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    let mut h: i32 = 0;
                    for (key, value) in entries {
                        h = h.wrapping_add(
                            self.hash_walked(&from_def(key))?
                                ^ self.hash_walked(&from_def(value))?,
                        );
                    }
                    h
                }
                ValueTag::Object => {
                    let native = self.arena.native(*def).ok_or(ScriptError::IllegalState)?;
                    self.native_hash(native)?
                }
                _ => def.payload as i32,
            },
            RegValue::DocField(field) => {
                let mut h: i32 = 0;
                for unit in field.encode_utf16() {
                    h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
                }
                h
            }
            RegValue::Pattern(pattern) => {
                let mut h: i32 = 0;
                for unit in pattern.source().encode_utf16() {
                    h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
                }
                h
            }
            RegValue::GeoPoint(point) => hash_f64(point.lat) ^ hash_f64(point.lon),
            RegValue::BytesRef(bytes) => {
                let mut h: i32 = 1;
                for &b in bytes {
                    h = h.wrapping_mul(31).wrapping_add(i32::from(b as i8));
                }
                h
            }
            RegValue::UnsignedLong(v) => (*v ^ (*v >> 32)) as i32,
            RegValue::Exception { kind, message } => {
                let mut h: i32 = 0;
                for unit in kind.encode_utf16().chain(message.encode_utf16()) {
                    h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
                }
                h
            }
            RegValue::Builder(id) => {
                let text = self.builders.get(*id).map(String::as_str).unwrap_or("");
                let mut h: i32 = 0;
                for unit in text.encode_utf16() {
                    h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
                }
                h
            }
            RegValue::Time(time) => time.hash_code(),
            _ => 0,
        };
        Ok(hash)
    }

    fn invoke_number_method(
        &mut self,
        site: &CallSite,
        receiver: &RegValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let _ = args;
        match site.method.as_str() {
            "intValue" | "byteValue" | "shortValue" => Ok(RegValue::I32(self.to_i32(receiver)?)),
            "longValue" => Ok(RegValue::I64(self.to_i64(receiver)?)),
            "floatValue" => Ok(RegValue::F32(self.to_f32(receiver)?)),
            "doubleValue" => Ok(RegValue::F64(self.to_f64(receiver)?)),
            "booleanValue" => Ok(RegValue::Bool(self.to_bool(receiver)?)),
            "isNaN" => Ok(RegValue::Bool(self.to_f64(receiver)?.is_nan())),
            "isInfinite" => Ok(RegValue::Bool(self.to_f64(receiver)?.is_infinite())),
            "compareTo" => {
                if args.len() != 1 {
                    return Err(ScriptError::IllegalArgument);
                }
                if matches!(receiver, RegValue::Bool(_)) {
                    return Ok(RegValue::I32(Boolean::compare(
                        self.to_bool(receiver)?,
                        self.to_bool(&args[0])?,
                    )));
                }
                if let Some(kind) = Self::numeric_kind_of(receiver) {
                    if is_float_kind(kind) {
                        Ok(RegValue::I32(compare_f64(
                            self.to_f64(receiver)?,
                            self.to_f64(&args[0])?,
                        )))
                    } else {
                        Ok(RegValue::I32(
                            self.to_i64(receiver)?.cmp(&self.to_i64(&args[0])?) as i32,
                        ))
                    }
                } else {
                    Err(ScriptError::TypeError)
                }
            }
            "getYear" | "getMonthValue" | "getDayOfMonth" | "getDayOfWeek" | "getHour"
            | "getMinute" | "getSecond" | "getNano" | "toInstant" | "toEpochMilli"
            | "toEpochSecond" | "toLocalDate" | "toLocalTime" | "toLocalDateTime" => {
                let millis = self.to_i64(receiver)?;
                let zdt = crate::stdlib_time::Instant::of_epoch_millis(millis)?
                    .at_zone(&crate::stdlib_time::ZoneId::utc());
                let tv = RegValue::Time(time_methods::TimeValue::ZonedDateTime(zdt));
                time_methods::invoke_time_method(self, &tv, &site.method, args)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported numeric method '{}'",
                site.method
            ))),
        }
    }

    fn invoke_string_method(
        &mut self,
        site: &CallSite,
        receiver: &RegValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let text = self.exact_string(receiver)?;
        let s = PainlessString::new(&text);
        match site.method.as_str() {
            "length" => Ok(RegValue::I32(s.length() as i32)),
            "isEmpty" => Ok(RegValue::Bool(s.is_empty())),
            "isBlank" => Ok(RegValue::Bool(text.chars().all(char::is_whitespace))),
            "charAt" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                Ok(RegValue::I32(i32::from(s.char_at(index as usize)?)))
            }
            "codePointAt" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let cp = s.code_point_at(index as usize)?;
                Ok(RegValue::I32(cp as i32))
            }
            "substring" => {
                let start = self.to_i32(arg_at(args, 0)?)?;
                if start < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let out = if args.len() == 2 {
                    let end = self.to_i32(arg_at(args, 1)?)?;
                    if end < start {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    s.substring_range(start as usize, end as usize)?
                } else {
                    s.substring(start as usize)?
                };
                self.alloc_str_value(&out)
            }
            "indexOf" | "lastIndexOf" => {
                let last = site.method == "lastIndexOf";
                let first = arg_at(args, 0)?;
                match first {
                    RegValue::Def(d) if d.tag() == ValueTag::Str => {
                        let needle = self.def_string(*d)?;
                        let from = if args.len() == 2 {
                            self.to_i32(arg_at(args, 1)?)? as i64
                        } else if last {
                            i64::MAX
                        } else {
                            0
                        };
                        let result = if last {
                            s.last_index_of(&needle, from)
                        } else {
                            s.index_of(&needle, from)
                        };
                        Ok(RegValue::I32(result as i32))
                    }
                    _ => {
                        if args.len() == 2 {
                            let needle = self.to_i32(arg_at(args, 0)?)?;
                            let from = self.to_i32(arg_at(args, 1)?)?;
                            let found = if last {
                                if from < 0 {
                                    -1
                                } else {
                                    utf16_last_index_of_code_point(
                                        &text,
                                        needle,
                                        Some(from as usize),
                                    ) as i32
                                }
                            } else {
                                utf16_index_of_code_point(&text, needle, from.max(0) as usize)
                                    as i32
                            };
                            Ok(RegValue::I32(found))
                        } else {
                            let needle = self.to_i32(arg_at(args, 0)?)?;
                            let found = if last {
                                utf16_last_index_of_code_point(&text, needle, None) as i32
                            } else {
                                utf16_index_of_code_point(&text, needle, 0) as i32
                            };
                            Ok(RegValue::I32(found))
                        }
                    }
                }
            }
            "contains" => {
                let needle = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::Bool(s.contains(&needle)))
            }
            "startsWith" => {
                let prefix = self.exact_string(arg_at(args, 0)?)?;
                let offset = if args.len() == 2 {
                    self.to_i32(arg_at(args, 1)?)? as usize
                } else {
                    0
                };
                Ok(RegValue::Bool(s.starts_with(&prefix, offset)))
            }
            "endsWith" => {
                let suffix = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::Bool(s.ends_with(&suffix)))
            }
            "equals" => Ok(RegValue::Bool(
                self.structural_eq(receiver, arg_at(args, 0)?)?,
            )),
            "equalsIgnoreCase" => {
                let other = self.exact_string(arg_at(args, 0)?)?;
                Ok(RegValue::Bool(text.to_lowercase() == other.to_lowercase()))
            }
            "compareTo" => {
                let other = self.exact_string(arg_at(args, 0)?)?;
                let ordering = text.encode_utf16().cmp(other.encode_utf16());
                Ok(RegValue::I32(match ordering {
                    Ordering::Less => -1,
                    Ordering::Equal => 0,
                    Ordering::Greater => 1,
                }))
            }
            "compareToIgnoreCase" => {
                let other = self.exact_string(arg_at(args, 0)?)?;
                let ordering = text
                    .to_lowercase()
                    .encode_utf16()
                    .cmp(other.to_lowercase().encode_utf16());
                Ok(RegValue::I32(match ordering {
                    Ordering::Less => -1,
                    Ordering::Equal => 0,
                    Ordering::Greater => 1,
                }))
            }
            "toLowerCase" => {
                let out = text.to_lowercase();
                self.alloc_str_value(&out)
            }
            "toUpperCase" => {
                let out = text.to_uppercase();
                self.alloc_str_value(&out)
            }
            "trim" => {
                let trimmed = text.trim_matches(|c: char| c <= ' ');
                self.alloc_str_value(trimmed)
            }
            "sha1" => {
                let out = quorix_common::hash::to_hex(&quorix_common::hash::sha1(text.as_bytes()));
                self.alloc_str_value(&out)
            }
            "sha256" => {
                let out =
                    quorix_common::hash::to_hex(&quorix_common::hash::sha256(text.as_bytes()));
                self.alloc_str_value(&out)
            }
            "strip" => {
                let trimmed = text.trim();
                self.alloc_str_value(trimmed)
            }
            "repeat" => {
                let count = self.to_i32(arg_at(args, 0)?)?;
                if count < 0 {
                    return Err(ScriptError::IllegalArgument);
                }
                let total = text
                    .len()
                    .checked_mul(count as usize)
                    .ok_or(ScriptError::StringTooLong)?;
                if total > self.arena.max_string_bytes() {
                    return Err(ScriptError::StringTooLong);
                }
                let out = text.repeat(count as usize);
                self.alloc_str_value(&out)
            }
            "replace" => {
                let target = self.exact_string(arg_at(args, 0)?)?;
                let replacement = self.exact_string(arg_at(args, 1)?)?;
                let out = s.replace_literal(&target, &replacement);
                self.alloc_str_value(&out)
            }
            "replaceAll" | "replaceFirst" => {
                let pattern_text = self.exact_string(arg_at(args, 0)?)?;
                let replacement = self.exact_string(arg_at(args, 1)?)?;
                let pattern = cached_pattern(&pattern_text, 0)?;
                let out = if site.method == "replaceAll" {
                    s.replace_all(&pattern, &replacement)?
                } else {
                    s.replace_first(&pattern, &replacement)?
                };
                self.alloc_str_value(&out)
            }
            "split" => {
                let pattern_text = self.exact_string(arg_at(args, 0)?)?;
                let pattern = cached_pattern(&pattern_text, 0)?;
                let limit = if args.len() == 2 {
                    self.to_i32(arg_at(args, 1)?)?
                } else {
                    0
                };
                let parts = s.split(&pattern, limit)?;
                self.arena
                    .charge_native(parts.len().saturating_mul(size_of::<DefValue>()))?;
                let mut defs = Vec::with_capacity(parts.len());
                for part in parts {
                    defs.push(self.arena.alloc_str(&part)?);
                }
                self.list_from_items(defs)
            }
            "concat" => {
                let other = self.exact_string(arg_at(args, 0)?)?;
                let out = format!("{text}{other}");
                self.alloc_str_value(&out)
            }
            "matches" => {
                let pattern_text = self.exact_string(arg_at(args, 0)?)?;
                let pattern = cached_pattern(&pattern_text, 0)?;
                let mut matcher = pattern.matcher(&text);
                Ok(RegValue::Bool(matcher.matches()?))
            }
            "getBytes" => {
                let bytes: Vec<DefValue> = text
                    .as_bytes()
                    .iter()
                    .map(|b| DefValue::from_i32(i32::from(*b)))
                    .collect();
                self.list_from_items(bytes)
            }
            "toCharArray" => {
                let chars: Vec<DefValue> = text
                    .encode_utf16()
                    .map(|u| DefValue::from_i32(i32::from(u)))
                    .collect();
                self.list_from_items(chars)
            }
            "intern" => Ok(receiver.clone()),
            "toString" => Ok(receiver.clone()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported String method '{}'",
                site.method
            ))),
        }
    }

    fn invoke_list_method(
        &mut self,
        site: &CallSite,
        def: DefValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        match site.method.as_str() {
            "size" => Ok(RegValue::I32(
                self.arena
                    .list_len(handle)
                    .ok_or(ScriptError::IllegalState)? as i32,
            )),
            "isEmpty" => Ok(RegValue::Bool(
                self.arena
                    .list_len(handle)
                    .ok_or(ScriptError::IllegalState)?
                    == 0,
            )),
            "get" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let value = self
                    .arena
                    .list_get(handle, index as u32)
                    .ok_or(ScriptError::IndexOutOfBounds)?;
                Ok(from_def(value))
            }
            "set" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let old = self
                    .arena
                    .list_get(handle, index as u32)
                    .ok_or(ScriptError::IndexOutOfBounds)?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                self.arena.list_set(handle, index as u32, value)?;
                Ok(from_def(old))
            }
            "add" => {
                if args.len() == 2 {
                    let index = self.to_i32(arg_at(args, 0)?)?;
                    if index < 0 {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    let mut items = self.list_items(handle)?;
                    let index_usize = index as usize;
                    if index_usize > items.len() {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    items.insert(index_usize, self.boxed(arg_at(args, 1)?.clone())?);
                    self.rewrite_list(handle, &items)?;
                    Ok(RegValue::Null)
                } else {
                    let value = self.boxed(arg_at(args, 0)?.clone())?;
                    self.arena.list_push(handle, value)?;
                    Ok(RegValue::Bool(true))
                }
            }
            "remove" => {
                let mut items = self.list_items(handle)?;
                if matches!(site.return_type, crate::ir::PainlessType::Boolean) {
                    let target = self.boxed(arg_at(args, 0)?.clone())?;
                    if let Some(index) = items
                        .iter()
                        .position(|item| item.structural_eq(&target, self.arena))
                    {
                        items.remove(index);
                        self.rewrite_list(handle, &items)?;
                        Ok(RegValue::Bool(true))
                    } else {
                        Ok(RegValue::Bool(false))
                    }
                } else {
                    let index = self.to_i32(arg_at(args, 0)?)?;
                    if index < 0 || index as usize >= items.len() {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    let removed = items.remove(index as usize);
                    self.rewrite_list(handle, &items)?;
                    Ok(from_def(removed))
                }
            }
            "contains" => {
                let target = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                Ok(RegValue::Bool(
                    items
                        .iter()
                        .any(|item| item.structural_eq(&target, self.arena)),
                ))
            }
            "indexOf" | "lastIndexOf" => {
                let target = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                let found = if site.method == "indexOf" {
                    items
                        .iter()
                        .position(|item| item.structural_eq(&target, self.arena))
                } else {
                    items
                        .iter()
                        .rposition(|item| item.structural_eq(&target, self.arena))
                };
                Ok(RegValue::I32(found.map_or(-1, |index| index as i32)))
            }
            "subList" => {
                let from = self.to_i32(arg_at(args, 0)?)?;
                let to = self.to_i32(arg_at(args, 1)?)?;
                if from < 0 || to < from {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let items = self.list_items(handle)?;
                if to as usize > items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                self.list_from_items(items[from as usize..to as usize].to_vec())
            }
            "addAll" => {
                let (insert_at, source_arg) = if args.len() == 2 {
                    (Some(self.to_i32(arg_at(args, 0)?)?), arg_at(args, 1)?)
                } else {
                    (None, arg_at(args, 0)?)
                };
                let source = match source_arg {
                    RegValue::Def(d) if d.tag() == ValueTag::List => {
                        let h = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.list_items(h)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                let mut items = self.list_items(handle)?;
                self.arena.charge_native(
                    items
                        .len()
                        .saturating_add(source.len())
                        .saturating_mul(size_of::<DefValue>()),
                )?;
                for _ in &source {
                    self.spend_fuel()?;
                }
                match insert_at {
                    Some(index) => {
                        if index < 0 || index as usize > items.len() {
                            return Err(ScriptError::IndexOutOfBounds);
                        }
                        items.splice(index as usize..index as usize, source);
                    }
                    None => items.extend(source),
                }
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Bool(true))
            }
            "containsAll" => {
                let source = match arg_at(args, 0)? {
                    RegValue::Def(d) if d.tag() == ValueTag::List => {
                        let h = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.list_items(h)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                let items = self.list_items(handle)?;
                let all = source.iter().all(|needle| {
                    items
                        .iter()
                        .any(|item| item.structural_eq(needle, self.arena))
                });
                Ok(RegValue::Bool(all))
            }
            "removeAll" | "retainAll" => {
                let source = match arg_at(args, 0)? {
                    RegValue::Def(d) if d.tag() == ValueTag::List => {
                        let h = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.list_items(h)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                let mut items = self.list_items(handle)?;
                let before = items.len();
                let retain = site.method == "retainAll";
                items.retain(|item| {
                    let contains = source
                        .iter()
                        .any(|needle| needle.structural_eq(item, self.arena));
                    if retain { contains } else { !contains }
                });
                let changed = items.len() != before;
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Bool(changed))
            }
            "clear" => {
                self.rewrite_list(handle, &[])?;
                Ok(RegValue::Null)
            }
            "sort" => {
                let mut items = self.list_items(handle)?;
                let start_len = items.len();
                self.arena
                    .charge_native(start_len.saturating_mul(size_of::<DefValue>()))?;
                if let Some(cmp_arg) = args.first()
                    && !cmp_arg.is_null()
                {
                    let cmp = self.as_comparator(cmp_arg)?;
                    self.merge_sort_with_cmp(&mut items, &cmp, Some((handle, start_len)))?;
                } else {
                    self.sort_def_values(&mut items)?;
                }
                if self.arena.list_len(handle) != Some(start_len as u32) {
                    return Err(ScriptError::IllegalStateMessage(
                        "ConcurrentModificationException".to_owned(),
                    ));
                }
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "removeIf" => {
                let pred = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                let start_len = items.len();
                self.arena
                    .charge_native(start_len.saturating_mul(size_of::<DefValue>()))?;
                let mut kept = Vec::with_capacity(items.len());
                let mut removed = false;
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(pred, &[from_def(item)])?;
                    if self.arena.list_len(handle) != Some(start_len as u32) {
                        return Err(ScriptError::IllegalStateMessage(
                            "ConcurrentModificationException".to_owned(),
                        ));
                    }
                    if self.to_bool(&res)? {
                        removed = true;
                    } else {
                        kept.push(item);
                    }
                }
                if removed {
                    self.rewrite_list(handle, &kept)?;
                }
                Ok(RegValue::Bool(removed))
            }
            "replaceAll" => {
                let op = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                let start_len = items.len();
                self.arena
                    .charge_native(start_len.saturating_mul(size_of::<DefValue>()))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(op, &[from_def(item)])?;
                    if self.arena.list_len(handle) != Some(start_len as u32) {
                        return Err(ScriptError::IllegalStateMessage(
                            "ConcurrentModificationException".to_owned(),
                        ));
                    }
                    out.push(self.boxed(res)?);
                }
                self.rewrite_list(handle, &out)?;
                Ok(RegValue::Null)
            }
            "reverse" => {
                let mut items = self.list_items(handle)?;
                items.reverse();
                self.rewrite_list(handle, &items)?;
                Ok(RegValue::Null)
            }
            "toArray" => {
                let items = self.list_items(handle)?;
                if let Some(RegValue::Def(d)) = args.first()
                    && d.tag() == ValueTag::List
                {
                    let target = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    for (index, item) in items
                        .iter()
                        .enumerate()
                        .take(self.arena.list_len(target).unwrap_or(0) as usize)
                    {
                        self.arena.list_set(target, index as u32, *item)?;
                    }
                    return Ok(RegValue::Def(*d));
                }
                self.list_from_items(items)
            }
            "iterator" => {
                let items = self.list_items(handle)?.into_iter().map(from_def).collect();
                self.iterator(IterState {
                    source: Some(def),
                    ..IterState::new(items)
                })
            }
            "stream" | "parallelStream" => {
                let items = self.list_items(handle)?;
                Ok(RegValue::Stream(items))
            }
            "forEach" => {
                let action = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                let start_len = items.len();
                for item in items {
                    self.spend_fuel()?;
                    let _ = self.invoke_closure(action, &[from_def(item)])?;
                    if self.arena.list_len(handle) != Some(start_len as u32) {
                        return Err(ScriptError::IllegalStateMessage(
                            "ConcurrentModificationException".to_owned(),
                        ));
                    }
                }
                Ok(RegValue::Null)
            }
            "getKey" | "getValue" if self.arena.list_len(handle) == Some(2) => self
                .arena
                .map_entry_part(handle, u32::from(site.method == "getValue"))
                .map(from_def)
                .ok_or(ScriptError::IllegalState),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported List method '{}'",
                site.method
            ))),
        }
    }

    fn invoke_set_method(
        &mut self,
        site: &CallSite,
        def: DefValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        match site.method.as_str() {
            "size" => Ok(RegValue::I32(
                self.arena
                    .list_len(handle)
                    .ok_or(ScriptError::IllegalState)? as i32,
            )),
            "isEmpty" => Ok(RegValue::Bool(
                self.arena
                    .list_len(handle)
                    .ok_or(ScriptError::IllegalState)?
                    == 0,
            )),
            "contains" => {
                let target = self.boxed(arg_at(args, 0)?.clone())?;
                let items = self.list_items(handle)?;
                Ok(RegValue::Bool(
                    items
                        .iter()
                        .any(|item| item.structural_eq(&target, self.arena)),
                ))
            }
            "add" => {
                let value = self.boxed(arg_at(args, 0)?.clone())?;
                let mut items = self.list_items(handle)?;
                if items
                    .iter()
                    .any(|item| item.structural_eq(&value, self.arena))
                {
                    Ok(RegValue::Bool(false))
                } else {
                    items.push(value);
                    self.rewrite_list(handle, &items)?;
                    Ok(RegValue::Bool(true))
                }
            }
            "remove" => {
                let target = self.boxed(arg_at(args, 0)?.clone())?;
                let mut items = self.list_items(handle)?;
                if let Some(index) = items
                    .iter()
                    .position(|item| item.structural_eq(&target, self.arena))
                {
                    items.remove(index);
                    self.rewrite_list(handle, &items)?;
                    Ok(RegValue::Bool(true))
                } else {
                    Ok(RegValue::Bool(false))
                }
            }
            "clear" => {
                self.rewrite_list(handle, &[])?;
                Ok(RegValue::Null)
            }
            "toArray" => {
                let items = self.list_items(handle)?;
                self.list_from_items(items)
            }
            "iterator" => {
                let items = self.list_items(handle)?.into_iter().map(from_def).collect();
                self.iterator(IterState {
                    source: Some(def),
                    ..IterState::new(items)
                })
            }
            "stream" | "parallelStream" => {
                let items = self.list_items(handle)?;
                Ok(RegValue::Stream(items))
            }
            "addAll" | "removeAll" | "retainAll" | "containsAll" => {
                // Reuse List semantics for the shared set operations; sets are
                // arena lists whose `add` path enforces uniqueness.
                let mut items = self.list_items(handle)?;
                let source = match arg_at(args, 0)? {
                    RegValue::Def(d) if d.tag() == ValueTag::List => {
                        let h = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.list_items(h)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                match site.method.as_str() {
                    "containsAll" => {
                        let all = source.iter().all(|needle| {
                            items
                                .iter()
                                .any(|item| item.structural_eq(needle, self.arena))
                        });
                        Ok(RegValue::Bool(all))
                    }
                    "addAll" => {
                        let mut changed = false;
                        for item in source {
                            self.spend_fuel()?;
                            if !items
                                .iter()
                                .any(|existing| existing.structural_eq(&item, self.arena))
                            {
                                self.arena.charge_native(size_of::<DefValue>())?;
                                items.push(item);
                                changed = true;
                            }
                        }
                        self.rewrite_list(handle, &items)?;
                        Ok(RegValue::Bool(changed))
                    }
                    "removeAll" => {
                        let before = items.len();
                        items.retain(|item| {
                            !source
                                .iter()
                                .any(|needle| needle.structural_eq(item, self.arena))
                        });
                        let changed = items.len() != before;
                        self.rewrite_list(handle, &items)?;
                        Ok(RegValue::Bool(changed))
                    }
                    _ => {
                        let before = items.len();
                        items.retain(|item| {
                            source
                                .iter()
                                .any(|needle| needle.structural_eq(item, self.arena))
                        });
                        let changed = items.len() != before;
                        self.rewrite_list(handle, &items)?;
                        Ok(RegValue::Bool(changed))
                    }
                }
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Set method '{}'",
                site.method
            ))),
        }
    }

    fn invoke_map_method(
        &mut self,
        site: &CallSite,
        def: DefValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        match site.method.as_str() {
            "size" => Ok(RegValue::I32(
                self.arena
                    .map_len(handle)
                    .ok_or(ScriptError::IllegalState)? as i32,
            )),
            "isEmpty" => Ok(RegValue::Bool(
                self.arena
                    .map_len(handle)
                    .ok_or(ScriptError::IllegalState)?
                    == 0,
            )),
            "containsKey" => {
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                Ok(RegValue::Bool(self.arena.map_contains_key(handle, &key)))
            }
            "containsValue" => {
                let target = self.boxed(arg_at(args, 0)?.clone())?;
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                Ok(RegValue::Bool(entries.iter().any(|(_, value)| {
                    value.structural_eq(&target, self.arena)
                })))
            }
            "get" => {
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let value = self.arena.map_get(handle, &key);
                Ok(value.map_or(RegValue::Null, from_def))
            }
            "getOrDefault" => {
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                if let Some(value) = self.arena.map_get(handle, &key) {
                    Ok(from_def(value))
                } else {
                    Ok(arg_at(args, 1)?.clone())
                }
            }
            "put" => {
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                let previous = self.arena.map_get(handle, &key);
                self.arena.map_insert(handle, key, value)?;
                Ok(previous.map_or(RegValue::Null, from_def))
            }
            "putIfAbsent" => {
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                if let Some(existing) = self.arena.map_get(handle, &key) {
                    Ok(from_def(existing))
                } else {
                    self.arena.map_insert(handle, key, value)?;
                    Ok(RegValue::Null)
                }
            }
            "putAll" => {
                let source = match arg_at(args, 0)? {
                    RegValue::Def(d) if d.tag() == ValueTag::Map => {
                        let h = d.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                        self.arena.map_entries(h).ok_or(ScriptError::IllegalState)?
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                for (key, value) in source {
                    self.arena.map_insert(handle, key, value)?;
                }
                Ok(RegValue::Null)
            }
            "remove" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                if args.len() == 2 {
                    let key = self.boxed(arg_at(args, 0)?.clone())?;
                    let expected = self.boxed(arg_at(args, 1)?.clone())?;
                    if let Some(existing) = self.arena.map_get(handle, &key)
                        && existing.structural_eq(&expected, self.arena)
                    {
                        let _ = self.arena.map_remove(handle, &key);
                        return Ok(RegValue::Bool(true));
                    }
                    return Ok(RegValue::Bool(false));
                }
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let removed = self.arena.map_remove(handle, &key);
                Ok(removed.map_or(RegValue::Null, from_def))
            }
            "clear" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                for (key, _) in entries {
                    let _ = self.arena.map_remove(handle, &key);
                }
                Ok(RegValue::Null)
            }
            "keySet" => {
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                self.list_from_items(entries.into_iter().map(|(key, _)| key))
            }
            "values" => {
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                self.list_from_items(entries.into_iter().map(|(_, value)| value))
            }
            "entrySet" => {
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                let list = self.arena.alloc_list()?;
                let list_handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for (key, value) in entries {
                    let entry = self.arena.alloc_list()?;
                    let entry_handle = entry.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    self.arena.list_push(entry_handle, key)?;
                    self.arena.list_push(entry_handle, value)?;
                    if self.program.extended {
                        self.with_kind(from_def(entry), Kind::ENTRY)?;
                    }
                    self.arena.list_push(list_handle, entry)?;
                }
                Ok(from_def(list))
            }
            "stream" => {
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                Ok(RegValue::Stream(
                    entries.into_iter().map(|(_, value)| value).collect(),
                ))
            }
            "forEach" => {
                let action = self.boxed(arg_at(args, 0)?.clone())?;
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                let start_len = entries.len();
                for (key, value) in entries {
                    self.spend_fuel()?;
                    let _ = self.invoke_closure(action, &[from_def(key), from_def(value)])?;
                    if self.arena.map_len(handle) != Some(start_len as u32) {
                        return Err(ScriptError::IllegalStateMessage(
                            "ConcurrentModificationException".to_owned(),
                        ));
                    }
                }
                Ok(RegValue::Null)
            }
            "computeIfAbsent" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let mapper = self.boxed(arg_at(args, 1)?.clone())?;
                if let Some(existing) = self.arena.map_get(handle, &key)
                    && !existing.is_null()
                {
                    return Ok(from_def(existing));
                }
                let computed = self.invoke_closure(mapper, &[from_def(key)])?;
                let boxed = self.boxed(computed)?;
                if !boxed.is_null() {
                    self.arena.map_insert(handle, key, boxed)?;
                }
                Ok(from_def(boxed))
            }
            "computeIfPresent" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let remapper = self.boxed(arg_at(args, 1)?.clone())?;
                let Some(existing) = self.arena.map_get(handle, &key) else {
                    return Ok(RegValue::Null);
                };
                if existing.is_null() {
                    return Ok(RegValue::Null);
                }
                let computed =
                    self.invoke_closure(remapper, &[from_def(key), from_def(existing)])?;
                let boxed = self.boxed(computed)?;
                if boxed.is_null() {
                    let _ = self.arena.map_remove(handle, &key);
                    Ok(RegValue::Null)
                } else {
                    self.arena.map_insert(handle, key, boxed)?;
                    Ok(from_def(boxed))
                }
            }
            "compute" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let remapper = self.boxed(arg_at(args, 1)?.clone())?;
                let existing = self
                    .arena
                    .map_get(handle, &key)
                    .unwrap_or_else(DefValue::null);
                let computed =
                    self.invoke_closure(remapper, &[from_def(key), from_def(existing)])?;
                let boxed = self.boxed(computed)?;
                if boxed.is_null() {
                    let _ = self.arena.map_remove(handle, &key);
                    Ok(RegValue::Null)
                } else {
                    self.arena.map_insert(handle, key, boxed)?;
                    Ok(from_def(boxed))
                }
            }
            "merge" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let value = self.boxed(arg_at(args, 1)?.clone())?;
                let remapper = self.boxed(arg_at(args, 2)?.clone())?;
                if value.is_null() {
                    return Err(ScriptError::NullPointer);
                }
                let old = self.arena.map_get(handle, &key);
                let new_val = match old {
                    None => value,
                    Some(v) if v.is_null() => value,
                    Some(existing) => {
                        let res =
                            self.invoke_closure(remapper, &[from_def(existing), from_def(value)])?;
                        self.boxed(res)?
                    }
                };
                if new_val.is_null() {
                    let _ = self.arena.map_remove(handle, &key);
                    Ok(RegValue::Null)
                } else {
                    self.arena.map_insert(handle, key, new_val)?;
                    Ok(from_def(new_val))
                }
            }
            "replaceAll" => {
                if self.arena.is_frozen_map(handle) {
                    return Err(ScriptError::UnsupportedOperation);
                }
                let func = self.boxed(arg_at(args, 0)?.clone())?;
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                for (key, value) in entries {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(func, &[from_def(key), from_def(value)])?;
                    let boxed = self.boxed(res)?;
                    self.arena.map_insert(handle, key, boxed)?;
                }
                Ok(RegValue::Null)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Map method '{}'",
                site.method
            ))),
        }
    }

    fn invoke_doc_method(
        &mut self,
        field: &str,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let owned_field = field.to_owned();
        let security = self.inputs.security;
        let provider = self.inputs.doc_values;
        let result: Result<RegValue, ScriptError> = match provider {
            Some(provider) => {
                let security = match security {
                    Some(security) => security,
                    None => self.security_default,
                };
                let view = ScriptDocValues::new(provider, &owned_field, security)?;
                match method {
                    "size" => Ok(RegValue::I32(view.size() as i32)),
                    "isEmpty" => Ok(RegValue::Bool(view.is_empty())),
                    "getValue" | "get" => {
                        let value = if args.is_empty() {
                            view.value()?
                        } else {
                            let index = self.to_i32(arg_at(args, 0)?)?;
                            if index < 0 {
                                return Err(ScriptError::IndexOutOfBounds);
                            }
                            view.get(index as usize)?
                        };
                        let owned = to_owned_doc_value(value);
                        self.owned_doc_value_to_reg(owned)
                    }
                    "getValues" => {
                        let values = view.to_vec();
                        let owned: Vec<OwnedDocValue> =
                            values.into_iter().map(to_owned_doc_value).collect();
                        self.owned_doc_values_to_list(&owned)
                    }
                    "contains" => {
                        let candidate = arg_at(args, 0)?.clone();
                        let found = self.doc_contains(&view, &candidate)?;
                        Ok(RegValue::Bool(found))
                    }
                    "getLat"
                    | "getLon"
                    | "getLatitude"
                    | "getLongitude"
                    | "getLats"
                    | "getLons"
                    | "arcDistance"
                    | "arcDistanceWithDefault"
                    | "planeDistance"
                    | "planeDistanceWithDefault"
                    | "geohashDistance"
                    | "geohashDistanceWithDefault"
                        if view
                            .kind()
                            .is_some_and(|kind| kind != DocValuesFieldKind::GeoPoint) =>
                    {
                        Err(self.no_doc_method(field, method, args.len()))
                    }
                    "getLats" | "getLons" => {
                        let points = view.as_geo_points().unwrap_or_default();
                        self.list_from_items(points.iter().map(|point| {
                            DefValue::from_f64(if method == "getLats" {
                                point.lat
                            } else {
                                point.lon
                            })
                        }))
                    }
                    "geohashDistanceWithDefault" if view.is_empty() => {
                        Ok(RegValue::F64(self.to_f64(arg_at(args, 1)?)?))
                    }
                    "geohashDistance" | "geohashDistanceWithDefault" => {
                        let hash = arg_at(args, 0)?;
                        if hash.is_null() {
                            return Err(ScriptError::NullPointer);
                        }
                        Ok(RegValue::F64(
                            view.geohash_distance(&self.stringify(hash)?)?,
                        ))
                    }
                    "getLat" | "getLatitude" => Ok(RegValue::F64(view.get_lat()?)),
                    "getLon" | "getLongitude" => Ok(RegValue::F64(view.get_lon()?)),
                    "arcDistance" => {
                        let lat = self.to_f64(arg_at(args, 0)?)?;
                        let lon = self.to_f64(arg_at(args, 1)?)?;
                        Ok(RegValue::F64(view.arc_distance(lat, lon)?))
                    }
                    "arcDistanceWithDefault" => {
                        let lat = self.to_f64(arg_at(args, 0)?)?;
                        let lon = self.to_f64(arg_at(args, 1)?)?;
                        let default = self.to_f64(arg_at(args, 2)?)?;
                        Ok(RegValue::F64(
                            view.arc_distance_with_default(lat, lon, default)?,
                        ))
                    }
                    "planeDistance" => {
                        let lat = self.to_f64(arg_at(args, 0)?)?;
                        let lon = self.to_f64(arg_at(args, 1)?)?;
                        Ok(RegValue::F64(view.plane_distance(lat, lon)?))
                    }
                    "planeDistanceWithDefault" => {
                        let lat = self.to_f64(arg_at(args, 0)?)?;
                        let lon = self.to_f64(arg_at(args, 1)?)?;
                        let default = self.to_f64(arg_at(args, 2)?)?;
                        Ok(RegValue::F64(
                            view.plane_distance_with_default(lat, lon, default)?,
                        ))
                    }
                    _ => Err(self.no_doc_method(field, method, args.len())),
                }
            }
            None => match method {
                "size" => Ok(RegValue::I32(0)),
                "isEmpty" => Ok(RegValue::Bool(true)),
                "getValue" | "get" => Err(ScriptError::IllegalStateMessage(
                    EMPTY_FIELD_MESSAGE.to_owned(),
                )),
                "getValues" => self.list_from_items(Vec::new()),
                "contains" => Ok(RegValue::Bool(false)),
                _ => Err(self.no_doc_method(field, method, args.len())),
            },
        };
        result
    }

    /// The values of a field, as OpenSearch prints the list that they are.
    fn doc_text(&self, field: &str) -> Result<String, ScriptError> {
        let Some(provider) = self.inputs.doc_values else {
            return Ok("[]".to_owned());
        };
        let security = self.inputs.security.unwrap_or(self.security_default);
        let view = ScriptDocValues::new(provider, field, security)?;
        let mut parts = Vec::with_capacity(view.size());
        for value in view.iter() {
            parts.push(match value {
                DocValue::Int(v) => v.to_string(),
                DocValue::Long(v) => v.to_string(),
                DocValue::Float(v) => java_float_to_string(v),
                DocValue::Double(v) => java_double_to_string(v),
                DocValue::DateMillis(v) => self.stringify(&zoned_from_millis(v)?)?,
                DocValue::DateNanos(v) => self.stringify(&zoned_from_nanos(v)?)?,
                DocValue::UnsignedLong(v) => v.to_string(),
                DocValue::Boolean(v) => v.to_string(),
                DocValue::Keyword(text) => text.to_owned(),
                DocValue::GeoPoint(point) => point.to_text(),
                DocValue::Binary(bytes) => format_bytes_ref_hex(bytes),
            });
        }
        Ok(format!("[{}]", parts.join(", ")))
    }

    fn doc_kind(&self, field: &str) -> Result<Option<DocValuesFieldKind>, ScriptError> {
        let Some(provider) = self.inputs.doc_values else {
            return Ok(None);
        };
        let security = self.inputs.security.unwrap_or(self.security_default);
        Ok(ScriptDocValues::new(provider, field, security)?.kind())
    }

    /// The error of a method that the doc values of `field` do not have.
    fn no_doc_method(&self, field: &str, method: &str, arity: usize) -> ScriptError {
        let security = self.inputs.security.unwrap_or(self.security_default);
        let class = match self.inputs.doc_values {
            Some(provider) => match ScriptDocValues::new(provider, field, security) {
                Ok(view) => view.class_name(),
                Err(error) => return error,
            },
            None => "org.opensearch.index.fielddata.ScriptDocValues",
        };
        ScriptError::IllegalArgumentMessage(format!(
            "dynamic method [{class}, {method}/{arity}] not found"
        ))
    }

    fn doc_contains(
        &self,
        view: &ScriptDocValues<'_>,
        candidate: &RegValue,
    ) -> Result<bool, ScriptError> {
        if candidate.is_null() {
            return Ok(false);
        }
        if let RegValue::Time(time_methods::TimeValue::ZonedDateTime(zoned)) = candidate {
            let millis = zoned.to_epoch_milli();
            let nanos =
                i128::from(zoned.to_epoch_second()) * 1_000_000_000 + i128::from(zoned.get_nano());
            for index in 0..view.size() {
                let hit = match view.get(index)? {
                    DocValue::DateMillis(v) => v == millis,
                    DocValue::DateNanos(v) => i128::from(v) == nanos,
                    _ => false,
                };
                if hit {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if Self::numeric_kind_of(candidate).is_some() {
            for index in 0..view.size() {
                let value = view.get(index)?;
                match value {
                    DocValue::Int(v) if self.to_i64(candidate).ok() == Some(i64::from(v)) => {
                        return Ok(true);
                    }
                    DocValue::Long(v) | DocValue::DateMillis(v) | DocValue::DateNanos(v)
                        if self.to_i64(candidate).ok() == Some(v) =>
                    {
                        return Ok(true);
                    }
                    DocValue::Float(v)
                        if compare_f64(self.to_f64(candidate)?, f64::from(v)) == 0 =>
                    {
                        return Ok(true);
                    }
                    DocValue::Double(v) if compare_f64(self.to_f64(candidate)?, v) == 0 => {
                        return Ok(true);
                    }
                    _ => {}
                }
            }
            return Ok(false);
        }
        if let RegValue::Def(def) = candidate {
            if def.tag() == ValueTag::Str {
                let text = self.def_string(*def)?;
                for index in 0..view.size() {
                    if let Ok(DocValue::Keyword(value)) = view.get(index)
                        && value == text
                    {
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
            if def.tag() == ValueTag::Bool {
                let flag = def.as_bool().unwrap_or(false);
                for index in 0..view.size() {
                    if let Ok(DocValue::Boolean(value)) = view.get(index)
                        && value == flag
                    {
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
        }
        Ok(false)
    }

    fn owned_doc_value_to_reg(&mut self, value: OwnedDocValue) -> Result<RegValue, ScriptError> {
        match value {
            OwnedDocValue::Int(v) => Ok(RegValue::I32(v)),
            OwnedDocValue::Long(v) => Ok(RegValue::I64(v)),
            OwnedDocValue::Float(v) => Ok(RegValue::F32(v)),
            OwnedDocValue::Double(v) => Ok(RegValue::F64(v)),
            OwnedDocValue::DateMillis(v) => zoned_from_millis(v),
            OwnedDocValue::DateNanos(v) => zoned_from_nanos(v),
            OwnedDocValue::UnsignedLong(v) => Ok(unsigned_to_reg(v)),
            OwnedDocValue::Boolean(v) => Ok(RegValue::Bool(v)),
            OwnedDocValue::Keyword(text) => self.alloc_str_value(&text),
            OwnedDocValue::Binary(bytes) => Ok(RegValue::BytesRef(bytes)),
            OwnedDocValue::GeoPoint(point) => Ok(RegValue::GeoPoint(point)),
        }
    }

    fn owned_doc_values_to_list(
        &mut self,
        values: &[OwnedDocValue],
    ) -> Result<RegValue, ScriptError> {
        let list = self.arena.alloc_list()?;
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for value in values {
            let boxed = match value {
                OwnedDocValue::Int(v) => DefValue::from_i32(*v),
                OwnedDocValue::Long(v) => DefValue::from_i64(*v),
                OwnedDocValue::Float(v) => DefValue::from_f64(f64::from(*v)),
                OwnedDocValue::Double(v) => DefValue::from_f64(*v),
                OwnedDocValue::DateMillis(v) | OwnedDocValue::DateNanos(v) => {
                    DefValue::from_i64(*v)
                }
                OwnedDocValue::UnsignedLong(v) => match i64::try_from(*v) {
                    Ok(small) => DefValue::from_i64(small),
                    Err(_) => self.arena.alloc_str(&v.to_string())?,
                },
                OwnedDocValue::Boolean(v) => DefValue::from_bool(*v),
                OwnedDocValue::Keyword(text) => self.arena.alloc_str(text)?,
                OwnedDocValue::Binary(bytes) => {
                    self.arena.alloc_str(&String::from_utf8_lossy(bytes))?
                }
                OwnedDocValue::GeoPoint(point) => self.arena.alloc_str(&point.to_text())?,
            };
            self.arena.list_push(handle, boxed)?;
        }
        Ok(from_def(list))
    }

    fn invoke_bytes_ref_method(
        &mut self,
        bytes: &[u8],
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "utf8ToString" if args.is_empty() => {
                let text = String::from_utf8_lossy(bytes).into_owned();
                self.alloc_str_value(&text)
            }
            "toString" if args.is_empty() => {
                let text = format_bytes_ref_hex(bytes);
                self.alloc_str_value(&text)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "dynamic method [org.apache.lucene.util.BytesRef, {method}/{}] not found",
                args.len()
            ))),
        }
    }

    fn invoke_geo_method(
        &self,
        point: GeoPoint,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "getLat" | "getLatitude" => Ok(RegValue::F64(point.lat)),
            "getLon" | "getLongitude" => Ok(RegValue::F64(point.lon)),
            "arcDistance" => {
                let lat = self.to_f64(arg_at(args, 0)?)?;
                let lon = self.to_f64(arg_at(args, 1)?)?;
                Ok(RegValue::F64(crate::doc_values_bridge::haversin_meters(
                    point.lat, point.lon, lat, lon,
                )))
            }
            "arcDistanceWithDefault" => {
                let lat = self.to_f64(arg_at(args, 0)?)?;
                let lon = self.to_f64(arg_at(args, 1)?)?;
                let default = self.to_f64(arg_at(args, 2)?)?;
                if point.lat == 0.0 && point.lon == 0.0 {
                    Ok(RegValue::F64(default))
                } else {
                    Ok(RegValue::F64(crate::doc_values_bridge::haversin_meters(
                        point.lat, point.lon, lat, lon,
                    )))
                }
            }
            "planeDistance" => {
                let lat = self.to_f64(arg_at(args, 0)?)?;
                let lon = self.to_f64(arg_at(args, 1)?)?;
                Ok(RegValue::F64(
                    crate::doc_values_bridge::plane_distance_meters(point.lat, point.lon, lat, lon),
                ))
            }
            "planeDistanceWithDefault" => {
                let lat = self.to_f64(arg_at(args, 0)?)?;
                let lon = self.to_f64(arg_at(args, 1)?)?;
                let default = self.to_f64(arg_at(args, 2)?)?;
                if point.lat == 0.0 && point.lon == 0.0 {
                    Ok(RegValue::F64(default))
                } else {
                    Ok(RegValue::F64(
                        crate::doc_values_bridge::plane_distance_meters(
                            point.lat, point.lon, lat, lon,
                        ),
                    ))
                }
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported GeoPoint method '{method}'"
            ))),
        }
    }

    fn invoke_exception_method(
        &mut self,
        kind: &str,
        message: &str,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let _ = args;
        match method {
            "getMessage" | "getLocalizedMessage" => {
                if message.is_empty() {
                    return Ok(RegValue::Null);
                }
                self.alloc_str_value(message)
            }
            "toString" => self.alloc_str_value(&exception_text(kind, message)),
            "getCause" => Ok(RegValue::Null),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported exception method '{method}'"
            ))),
        }
    }

    fn invoke_pattern_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let pattern = match receiver {
            RegValue::Pattern(pattern) => Arc::clone(pattern),
            RegValue::Def(def) if def.tag() == ValueTag::Pattern => {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let source = self
                    .arena
                    .get_str(handle)
                    .ok_or(ScriptError::IllegalState)?
                    .to_owned();
                cached_pattern(&source, 0)?
            }
            _ => return Err(ScriptError::TypeError),
        };
        match method {
            "pattern" => Ok(RegValue::Pattern(pattern)),
            "toString" => {
                let text = pattern.source().to_owned();
                self.alloc_str_value(&text)
            }
            "matcher" => {
                let input = self.exact_string(arg_at(args, 0)?)?;
                self.matcher(MatcherState::new(pattern, input))
            }
            "split" => {
                let input = self.exact_string(arg_at(args, 0)?)?;
                let limit = if args.len() == 2 {
                    self.to_i32(arg_at(args, 1)?)?
                } else {
                    0
                };
                let parts = PainlessString::new(&input).split(&pattern, limit)?;
                self.arena
                    .charge_native(parts.len().saturating_mul(size_of::<DefValue>()))?;
                let mut defs = Vec::with_capacity(parts.len());
                for part in parts {
                    defs.push(self.arena.alloc_str(&part)?);
                }
                self.list_from_items(defs)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Pattern method '{method}'"
            ))),
        }
    }

    fn invoke_matcher_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let RegValue::Matcher(id) = receiver else {
            return Err(ScriptError::TypeError);
        };
        let id = *id;
        let mut state = self
            .matchers
            .get(id)
            .cloned()
            .ok_or(ScriptError::IllegalState)?;
        let pattern = Arc::clone(&state.pattern);
        match method {
            "find" => {
                let found = self.find_next(&mut state)?;
                self.matchers[id] = state;
                Ok(RegValue::Bool(found))
            }
            "matches" | "lookingAt" => {
                let input = state.input.clone();
                let mut matcher = pattern.matcher(&input);
                let found = if method == "matches" {
                    matcher.matches()?
                } else {
                    matcher.looking_at()?
                };
                Self::note_match(&mut state, &matcher, found)?;
                self.matchers[id] = state;
                Ok(RegValue::Bool(found))
            }
            "reset" => {
                let input = match args.first() {
                    Some(input) => self.exact_string(input)?,
                    None => state.input,
                };
                self.matchers[id] = MatcherState::new(pattern, input);
                Ok(RegValue::Matcher(id))
            }
            "group" => {
                if let Some(arg) = args.first() {
                    match arg {
                        RegValue::Def(def) if def.tag() == ValueTag::Str => {
                            let name = self.def_string(*def)?;
                            if let Some(index) = pattern.group_names().get(&name) {
                                match state.groups.get(*index).and_then(|g| g.clone()) {
                                    Some(text) => self.alloc_str_value(&text),
                                    None => Ok(RegValue::Null),
                                }
                            } else {
                                Err(ScriptError::IllegalArgumentMessage(format!(
                                    "No group with name <{name}>"
                                )))
                            }
                        }
                        _ => {
                            let index = self.to_i32(arg)?;
                            if index < 0 {
                                return Err(ScriptError::IndexOutOfBounds);
                            }
                            match state.groups.get(index as usize).and_then(|g| g.clone()) {
                                Some(text) => self.alloc_str_value(&text),
                                None => Ok(RegValue::Null),
                            }
                        }
                    }
                } else {
                    match state.groups.first().and_then(|g| g.clone()) {
                        Some(text) => self.alloc_str_value(&text),
                        None => Err(ScriptError::IllegalState),
                    }
                }
            }
            "namedGroup" => {
                let name = self.exact_string(arg_at(args, 0)?)?;
                let Some(index) = pattern.group_names().get(&name).copied() else {
                    return Err(ScriptError::IllegalArgumentMessage(format!(
                        "No group with name <{name}>"
                    )));
                };
                match state.groups.get(index).and_then(|g| g.clone()) {
                    Some(text) => self.alloc_str_value(&text),
                    None => Ok(RegValue::Null),
                }
            }
            "start" => Ok(RegValue::I32(state.start_utf16 as i32)),
            "end" => Ok(RegValue::I32(state.end_utf16 as i32)),
            "pattern" => Ok(RegValue::Pattern(pattern)),
            "replaceAll" | "replaceFirst" => {
                let replacement = self.exact_string(arg_at(args, 0)?)?;
                let input = state.input.clone();
                let out = if method == "replaceAll" {
                    PainlessString::new(&input).replace_all(&pattern, &replacement)?
                } else {
                    PainlessString::new(&input).replace_first(&pattern, &replacement)?
                };
                self.alloc_str_value(&out)
            }
            "regionEnd" => Ok(RegValue::I32(utf16_len(&state.input) as i32)),
            "toString" => {
                let text = format!(
                    "java.util.regex.Matcher[pattern={} region=0,{}]",
                    pattern.source(),
                    utf16_len(&state.input)
                );
                self.alloc_str_value(&text)
            }
            "usePattern" => {
                let new_pattern = match arg_at(args, 0)? {
                    RegValue::Pattern(pattern) => Arc::clone(pattern),
                    _ => return Err(ScriptError::TypeError),
                };
                state.pattern = new_pattern;
                self.matchers[id] = state;
                Ok(receiver.clone())
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Matcher method '{method}'"
            ))),
        }
    }

    /// Moves the matcher to its next match.
    fn find_next(&mut self, state: &mut MatcherState) -> Result<bool, ScriptError> {
        self.spend_fuel()?;
        let pattern = Arc::clone(&state.pattern);
        let input = std::mem::take(&mut state.input);
        let result = if state.next_start_utf16 > utf16_len(&input) {
            state.matched = false;
            state.groups.clear();
            state.bounds.clear();
            Ok(false)
        } else {
            let mut matcher = pattern.matcher(&input);
            let found = if state.next_start_utf16 > 0 {
                matcher.find_from(state.next_start_utf16)
            } else {
                matcher.find()
            };
            found.and_then(|found| Self::note_match(state, &matcher, found).map(|()| found))
        };
        state.input = input;
        result
    }

    fn note_match(
        state: &mut MatcherState,
        matcher: &crate::regex_engine::PainlessMatcher<'_>,
        found: bool,
    ) -> Result<(), ScriptError> {
        state.matched = found;
        state.groups.clear();
        state.bounds.clear();
        if !found {
            state.next_start_utf16 = usize::MAX;
            return Ok(());
        }
        state.start_utf16 = matcher.start();
        state.end_utf16 = matcher.end();
        for index in 0..state.pattern.captures_len() {
            state.groups.push(matcher.group(index)?.map(str::to_owned));
            let bounds = matcher.start_group(index)?.zip(matcher.end_group(index)?);
            state.bounds.push(bounds);
        }
        state.next_start_utf16 = if matcher.end() == matcher.start() {
            matcher.end().saturating_add(1)
        } else {
            matcher.end()
        };
        Ok(())
    }

    fn invoke_builder_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let RegValue::Builder(id) = receiver else {
            return Err(ScriptError::TypeError);
        };
        let id = *id;
        let mut text = self
            .builders
            .get(id)
            .cloned()
            .ok_or(ScriptError::IllegalState)?;
        match method {
            "append" => {
                let suffix = self.stringify(arg_at(args, 0)?)?;
                text.push_str(&suffix);
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "appendCodePoint" => {
                let cp = self.to_i32(arg_at(args, 0)?)? as u32;
                if let Some(ch) = char::from_u32(cp) {
                    text.push(ch);
                }
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "insert" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let byte = s.utf16_offset_to_utf8_byte(index as usize)?;
                let inserted = self.stringify(arg_at(args, 1)?)?;
                text.insert_str(byte, &inserted);
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "delete" => {
                let start = self.to_i32(arg_at(args, 0)?)?;
                let end = self.to_i32(arg_at(args, 1)?)?;
                if start < 0 || end < start {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let start_byte = s.utf16_offset_to_utf8_byte(start as usize)?;
                let end_byte = s.utf16_offset_to_utf8_byte(end as usize)?;
                text.replace_range(start_byte..end_byte, "");
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "deleteCharAt" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let start_byte = s.utf16_offset_to_utf8_byte(index as usize)?;
                let end_byte = s.utf16_offset_to_utf8_byte(index as usize + 1)?;
                text.replace_range(start_byte..end_byte, "");
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "replace" => {
                let start = self.to_i32(arg_at(args, 0)?)?;
                let end = self.to_i32(arg_at(args, 1)?)?;
                let replacement = self.exact_string(arg_at(args, 2)?)?;
                if start < 0 || end < start {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let start_byte = s.utf16_offset_to_utf8_byte(start as usize)?;
                let end_byte = s.utf16_offset_to_utf8_byte(end as usize)?;
                text.replace_range(start_byte..end_byte, &replacement);
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "reverse" => {
                text = text.chars().rev().collect();
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "length" => Ok(RegValue::I32(utf16_len(&text) as i32)),
            "capacity" => Ok(RegValue::I32(text.capacity() as i32)),
            "isEmpty" => Ok(RegValue::Bool(text.is_empty())),
            "charAt" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                Ok(RegValue::I32(i32::from(s.char_at(index as usize)?)))
            }
            "setCharAt" => {
                let index = self.to_i32(arg_at(args, 0)?)?;
                let code = self.to_i32(arg_at(args, 1)?)?;
                if index < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let start_byte = s.utf16_offset_to_utf8_byte(index as usize)?;
                let end_byte = s.utf16_offset_to_utf8_byte(index as usize + 1)?;
                if let Some(ch) = char::from_u32(code as u32) {
                    text.replace_range(start_byte..end_byte, &ch.to_string());
                } else {
                    text.replace_range(start_byte..end_byte, "\u{FFFD}");
                }
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "setLength" => {
                let length = self.to_i32(arg_at(args, 0)?)?;
                if length < 0 {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let s = PainlessString::new(&text);
                let byte = s
                    .utf16_offset_to_utf8_byte(length as usize)
                    .unwrap_or(text.len());
                if byte < text.len() {
                    text.truncate(byte);
                } else {
                    for _ in utf16_len(&text)..length as usize {
                        text.push('\0');
                    }
                }
                self.builders[id] = text;
                Ok(RegValue::Builder(id))
            }
            "substring" => {
                let start = self.to_i32(arg_at(args, 0)?)?;
                let s = PainlessString::new(&text);
                let out = if args.len() == 2 {
                    let end = self.to_i32(arg_at(args, 1)?)?;
                    if end < start {
                        return Err(ScriptError::IndexOutOfBounds);
                    }
                    s.substring_range(start as usize, end as usize)?
                } else {
                    s.substring(start as usize)?
                };
                self.alloc_str_value(&out)
            }
            "indexOf" | "lastIndexOf" => {
                let needle = self.exact_string(arg_at(args, 0)?)?;
                let from = if args.len() == 2 {
                    self.to_i32(arg_at(args, 1)?)? as i64
                } else if method == "lastIndexOf" {
                    i64::MAX
                } else {
                    0
                };
                let s = PainlessString::new(&text);
                let index = if method == "lastIndexOf" {
                    s.last_index_of(&needle, from)
                } else {
                    s.index_of(&needle, from)
                };
                Ok(RegValue::I32(index as i32))
            }
            "toString" => {
                let out = text;
                self.alloc_str_value(&out)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported StringBuilder method '{method}'"
            ))),
        }
    }

    fn invoke_iterator_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        _args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let RegValue::Iter(id) = receiver else {
            return Err(ScriptError::TypeError);
        };
        let state = self
            .iterators
            .get_mut(*id)
            .ok_or(ScriptError::IllegalState)?;
        match method {
            "hasNext" => Ok(RegValue::Bool(state.position < state.items.len())),
            "next" => {
                let value = state
                    .items
                    .get(state.position)
                    .cloned()
                    .ok_or_else(|| ext::java_error("no_such_element_exception", ""))?;
                state.last = Some(state.position);
                state.position += 1;
                Ok(value)
            }
            "remove" => Err(ScriptError::IllegalState),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Iterator method '{method}'"
            ))),
        }
    }

    fn invoke_stream_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let RegValue::Stream(items) = receiver else {
            return Err(ScriptError::TypeError);
        };
        match method {
            "count" => {
                for _ in items {
                    self.spend_fuel()?;
                }
                Ok(RegValue::I64(items.len() as i64))
            }
            "sorted" => {
                self.arena
                    .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
                let mut items = items.clone();
                if let Some(cmp_arg) = args.first()
                    && !cmp_arg.is_null()
                {
                    let cmp = self.as_comparator(cmp_arg)?;
                    self.merge_sort_with_cmp(&mut items, &cmp, None)?;
                } else {
                    self.sort_def_values(&mut items)?;
                }
                Ok(RegValue::Stream(items))
            }
            "distinct" => {
                let unique = self.dedup_def_values(items)?;
                Ok(RegValue::Stream(unique))
            }
            "limit" => {
                let max = self.to_i64(arg_at(args, 0)?)?;
                let max = usize::try_from(max.max(0)).unwrap_or(usize::MAX);
                let out: Vec<DefValue> = items.iter().take(max).copied().collect();
                self.arena
                    .charge_native(out.len().saturating_mul(size_of::<DefValue>()))?;
                Ok(RegValue::Stream(out))
            }
            "skip" => {
                let count = self.to_i64(arg_at(args, 0)?)?;
                let count = usize::try_from(count.max(0)).unwrap_or(usize::MAX);
                let out: Vec<DefValue> = items.iter().skip(count).copied().collect();
                self.arena
                    .charge_native(out.len().saturating_mul(size_of::<DefValue>()))?;
                Ok(RegValue::Stream(out))
            }
            "findFirst" | "findAny" => Ok(RegValue::Optional(items.first().copied())),
            "map" | "mapToObj" => {
                let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                self.arena
                    .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    self.spend_fuel()?;
                    let mapped = self.invoke_closure(mapper, &[from_def(*item)])?;
                    out.push(self.boxed(mapped)?);
                }
                Ok(RegValue::Stream(out))
            }
            "mapToInt" => {
                let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                self.arena
                    .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    self.spend_fuel()?;
                    let mapped = self.invoke_closure(mapper, &[from_def(*item)])?;
                    out.push(DefValue::from_i32(self.to_i32(&mapped)?));
                }
                Ok(RegValue::Stream(out))
            }
            "mapToLong" => {
                let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                self.arena
                    .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    self.spend_fuel()?;
                    let mapped = self.invoke_closure(mapper, &[from_def(*item)])?;
                    out.push(DefValue::from_i64(self.to_i64(&mapped)?));
                }
                Ok(RegValue::Stream(out))
            }
            "mapToDouble" => {
                let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                self.arena
                    .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    self.spend_fuel()?;
                    let mapped = self.invoke_closure(mapper, &[from_def(*item)])?;
                    out.push(DefValue::from_f64(self.to_f64(&mapped)?));
                }
                Ok(RegValue::Stream(out))
            }
            "sum" => {
                if items.is_empty() {
                    return Ok(RegValue::I64(0));
                }
                let has_float = items.iter().any(|v| v.tag() == ValueTag::F64);
                if has_float {
                    let mut sum = 0.0_f64;
                    for item in items {
                        self.spend_fuel()?;
                        sum += self.to_f64(&from_def(*item))?;
                    }
                    Ok(RegValue::F64(sum))
                } else {
                    let mut sum = 0_i64;
                    for item in items {
                        self.spend_fuel()?;
                        sum = sum.wrapping_add(self.to_i64(&from_def(*item))?);
                    }
                    Ok(RegValue::I64(sum))
                }
            }
            "filter" => {
                let pred = self.boxed(arg_at(args, 0)?.clone())?;
                let mut out = Vec::new();
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(pred, &[from_def(*item)])?;
                    if self.to_bool(&res)? {
                        self.arena.charge_native(size_of::<DefValue>())?;
                        out.push(*item);
                    }
                }
                Ok(RegValue::Stream(out))
            }
            "flatMap" => {
                let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                let mut out = Vec::new();
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(mapper, &[from_def(*item)])?;
                    match res {
                        RegValue::Stream(sub) => {
                            self.arena
                                .charge_native(sub.len().saturating_mul(size_of::<DefValue>()))?;
                            out.extend(sub);
                        }
                        RegValue::Null => {}
                        other => {
                            for sub in self.iter_items(other)? {
                                self.spend_fuel()?;
                                self.arena.charge_native(size_of::<DefValue>())?;
                                out.push(self.boxed(sub)?);
                            }
                        }
                    }
                }
                Ok(RegValue::Stream(out))
            }
            "anyMatch" => {
                let pred = self.boxed(arg_at(args, 0)?.clone())?;
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(pred, &[from_def(*item)])?;
                    if self.to_bool(&res)? {
                        return Ok(RegValue::Bool(true));
                    }
                }
                Ok(RegValue::Bool(false))
            }
            "allMatch" => {
                let pred = self.boxed(arg_at(args, 0)?.clone())?;
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(pred, &[from_def(*item)])?;
                    if !self.to_bool(&res)? {
                        return Ok(RegValue::Bool(false));
                    }
                }
                Ok(RegValue::Bool(true))
            }
            "noneMatch" => {
                let pred = self.boxed(arg_at(args, 0)?.clone())?;
                for item in items {
                    self.spend_fuel()?;
                    let res = self.invoke_closure(pred, &[from_def(*item)])?;
                    if self.to_bool(&res)? {
                        return Ok(RegValue::Bool(false));
                    }
                }
                Ok(RegValue::Bool(true))
            }
            "forEach" | "forEachOrdered" => {
                let action = self.boxed(arg_at(args, 0)?.clone())?;
                for item in items {
                    self.spend_fuel()?;
                    let _ = self.invoke_closure(action, &[from_def(*item)])?;
                }
                Ok(RegValue::Null)
            }
            "reduce" => {
                if args.len() == 1 {
                    let op = self.boxed(arg_at(args, 0)?.clone())?;
                    let mut iter = items.iter().copied();
                    let Some(mut acc) = iter.next() else {
                        return Ok(RegValue::Optional(None));
                    };
                    for item in iter {
                        self.spend_fuel()?;
                        let res = self.invoke_closure(op, &[from_def(acc), from_def(item)])?;
                        acc = self.boxed(res)?;
                    }
                    Ok(RegValue::Optional(Some(acc)))
                } else {
                    let mut acc = self.boxed(arg_at(args, 0)?.clone())?;
                    let op = self.boxed(arg_at(args, 1)?.clone())?;
                    for item in items {
                        self.spend_fuel()?;
                        let res = self.invoke_closure(op, &[from_def(acc), from_def(*item)])?;
                        acc = self.boxed(res)?;
                    }
                    Ok(from_def(acc))
                }
            }
            "collect" => {
                let collector = match arg_at(args, 0)? {
                    RegValue::Collector(spec) => spec.as_ref().clone(),
                    _ => return Err(ScriptError::TypeError),
                };
                self.collect_stream(items, &collector)
            }
            "toList" => self.list_from_items(items.clone()),
            "toArray" => self.list_from_items(items.clone()),
            "iterator" => {
                let items = items.iter().copied().map(from_def).collect();
                self.iterator(IterState::new(items))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Stream method '{method}'"
            ))),
        }
    }

    fn spend_fuel(&mut self) -> Result<(), ScriptError> {
        if self.ctx.check_fuel() != SCRIPT_OK {
            let err = self.ctx.take_error().unwrap_or(ScriptError::FuelExhausted);
            return Err(err);
        }
        Ok(())
    }

    fn push_closure_frame(
        &mut self,
        chunk_id: usize,
        captures: Vec<DefValue>,
        args: &[RegValue],
        return_dst: Option<u16>,
        is_closure_root: bool,
    ) -> Result<(), ScriptError> {
        let callee = self
            .program
            .chunks
            .get(chunk_id)
            .ok_or(ScriptError::IllegalState)?;
        let register_count = usize::from(callee.register_count);
        let arity = callee.arity;
        if captures.len() + args.len() != arity {
            return Err(ScriptError::IllegalArgumentMessage(format!(
                "lambda expected {} argument(s), got {}",
                arity.saturating_sub(captures.len()),
                args.len()
            )));
        }
        if self.ctx.enter_call() != SCRIPT_OK {
            let err = self
                .ctx
                .take_error()
                .unwrap_or(ScriptError::CallDepthExceeded);
            return Err(err);
        }
        let mut regs = self.scratch.registers(register_count);
        for (idx, cap) in captures.into_iter().enumerate() {
            if let Some(slot) = regs.get_mut(idx) {
                *slot = from_def(cap);
            }
        }
        let base = arity.saturating_sub(args.len());
        for (idx, arg) in args.iter().enumerate() {
            if let Some(slot) = regs.get_mut(base + idx) {
                *slot = arg.clone();
            }
        }
        self.scratch.frames.push(Frame {
            chunk_id,
            pc: 0,
            regs,
            handlers: Vec::new(),
            return_dst,
            is_main: false,
            is_closure_root,
        });
        Ok(())
    }

    fn find_script_function(&self, name: &str, arity: usize) -> Result<usize, ScriptError> {
        self.program
            .chunks
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, c)| c.name == name && c.arity == arity)
            .map(|(idx, _)| idx)
            .ok_or_else(|| {
                ScriptError::IllegalArgumentMessage(format!(
                    "unknown helper function '{name}' with {arity} argument(s)"
                ))
            })
    }

    fn dedup_def_values(&mut self, items: &[DefValue]) -> Result<Vec<DefValue>, ScriptError> {
        let mut unique: Vec<DefValue> = Vec::new();
        let mut buckets: std::collections::HashMap<i32, Vec<usize>> =
            std::collections::HashMap::new();
        for item in items {
            self.spend_fuel()?;
            let h = self.hash_walked(&from_def(*item))?;
            let entry = buckets.entry(h).or_default();
            let exists = entry
                .iter()
                .any(|&idx| unique[idx].structural_eq(item, self.arena));
            if !exists {
                self.arena
                    .charge_native(size_of::<DefValue>() + size_of::<usize>())?;
                let idx = unique.len();
                unique.push(*item);
                entry.push(idx);
            }
        }
        Ok(unique)
    }

    fn call_function_tail(
        &mut self,
        dst: u16,
        closure: DefValue,
        args: &[RegValue],
    ) -> Result<Option<RegValue>, ScriptError> {
        if closure.is_null() {
            return Err(ScriptError::NullPointer);
        }
        if closure.tag() == ValueTag::Object {
            return self.call_native(closure, args).map(Some);
        }
        if closure.tag() != ValueTag::Function {
            return Err(ScriptError::TypeError);
        }
        let handle = closure.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let (func_idx, captures) = self
            .arena
            .get_function(handle)
            .ok_or(ScriptError::IllegalState)?;
        if func_idx & METHOD_REF_FLAG != 0 {
            let ref_idx = (func_idx & !METHOD_REF_FLAG) as usize;
            let target = self
                .program
                .method_refs
                .get(ref_idx)
                .cloned()
                .ok_or(ScriptError::IllegalState)?;
            if let MethodRefTarget::ScriptFunction { name } = &target {
                let chunk_id = self.find_script_function(name, args.len())?;
                self.push_closure_frame(chunk_id, Vec::new(), args, Some(dst), false)?;
                return Ok(None);
            }
            return self.invoke_method_ref(&target, &captures, args).map(Some);
        }
        self.push_closure_frame(func_idx as usize, captures, args, Some(dst), false)?;
        Ok(None)
    }

    fn invoke_closure(
        &mut self,
        closure: DefValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        if closure.is_null() {
            return Err(ScriptError::NullPointer);
        }
        if closure.tag() == ValueTag::Object {
            return self.call_native(closure, args);
        }
        if closure.tag() != ValueTag::Function {
            return Err(ScriptError::TypeError);
        }
        let handle = closure.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let (func_idx, captures) = self
            .arena
            .get_function(handle)
            .ok_or(ScriptError::IllegalState)?;
        if func_idx & METHOD_REF_FLAG != 0 {
            let ref_idx = (func_idx & !METHOD_REF_FLAG) as usize;
            let target = self
                .program
                .method_refs
                .get(ref_idx)
                .cloned()
                .ok_or(ScriptError::IllegalState)?;
            return self.invoke_method_ref(&target, &captures, args);
        }
        if self.native_call_depth >= MAX_NATIVE_CALL_DEPTH {
            return Err(ScriptError::CallDepthExceeded);
        }
        let caller_depth = self.scratch.frames.len();
        self.push_closure_frame(func_idx as usize, captures, args, None, true)?;
        self.native_call_depth += 1;
        let result = self.run_until_depth(caller_depth);
        self.native_call_depth -= 1;
        result
    }

    fn invoke_method_ref(
        &mut self,
        target: &MethodRefTarget,
        captures: &[DefValue],
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        if self.native_call_depth >= MAX_NATIVE_CALL_DEPTH {
            return Err(ScriptError::CallDepthExceeded);
        }
        match target {
            MethodRefTarget::ScriptFunction { name } => {
                let chunk_id = self.find_script_function(name, args.len())?;
                let caller_depth = self.scratch.frames.len();
                self.push_closure_frame(chunk_id, Vec::new(), args, None, true)?;
                self.native_call_depth += 1;
                let result = self.run_until_depth(caller_depth);
                self.native_call_depth -= 1;
                result
            }
            MethodRefTarget::Constructor { class } => {
                if self.ctx.enter_call() != SCRIPT_OK {
                    let err = self
                        .ctx
                        .take_error()
                        .unwrap_or(ScriptError::CallDepthExceeded);
                    return Err(err);
                }
                self.native_call_depth += 1;
                let result = self.new_object(class, args);
                self.native_call_depth -= 1;
                self.ctx.exit_call();
                result
            }
            MethodRefTarget::Instance { method } => {
                let recv = captures.first().copied().ok_or(ScriptError::IllegalState)?;
                let site = CallSite {
                    owner: String::new(),
                    method: method.clone(),
                    arity: args.len(),
                    return_type: crate::ir::PainlessType::Def,
                    is_static: false,
                };
                if self.ctx.enter_call() != SCRIPT_OK {
                    let err = self
                        .ctx
                        .take_error()
                        .unwrap_or(ScriptError::CallDepthExceeded);
                    return Err(err);
                }
                self.native_call_depth += 1;
                let result = self.invoke_method(&site, from_def(recv), args);
                self.native_call_depth -= 1;
                self.ctx.exit_call();
                result
            }
            MethodRefTarget::TypeMethod { class, method } => {
                if self.ctx.enter_call() != SCRIPT_OK {
                    let err = self
                        .ctx
                        .take_error()
                        .unwrap_or(ScriptError::CallDepthExceeded);
                    return Err(err);
                }
                self.native_call_depth += 1;
                let result = (|| {
                    let static_site = CallSite {
                        owner: class.clone(),
                        method: method.clone(),
                        arity: args.len(),
                        return_type: crate::ir::PainlessType::Def,
                        is_static: true,
                    };
                    match self.invoke_static(&static_site, args) {
                        Ok(value) => Ok(value),
                        Err(err) if is_missing_static_method(&err) => {
                            let Some((recv, rest)) = args.split_first() else {
                                return Err(ScriptError::IllegalArgumentMessage(format!(
                                    "method reference {class}::{method} missing receiver argument"
                                )));
                            };
                            let site = CallSite {
                                owner: class.clone(),
                                method: method.clone(),
                                arity: rest.len(),
                                return_type: crate::ir::PainlessType::Def,
                                is_static: false,
                            };
                            self.invoke_method(&site, recv.clone(), rest)
                        }
                        Err(err) => Err(err),
                    }
                })();
                self.native_call_depth -= 1;
                self.ctx.exit_call();
                result
            }
        }
    }

    fn invoke_function_method(
        &mut self,
        closure: DefValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "apply" | "applyAsInt" | "applyAsLong" | "applyAsDouble" | "test" | "accept"
            | "get" | "getAsInt" | "getAsLong" | "getAsDouble" | "getAsBoolean" | "compare"
            | "call" => self.invoke_closure(closure, args),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Function method '{method}'"
            ))),
        }
    }

    fn as_comparator(&self, value: &RegValue) -> Result<ComparatorState, ScriptError> {
        match value {
            RegValue::Comparator(cmp) => Ok(cmp.as_ref().clone()),
            RegValue::Def(def) if def.tag() == ValueTag::Object => match self.arena.native(*def) {
                Some(Native::Boxed(RegValue::Comparator(cmp))) => Ok(cmp.as_ref().clone()),
                Some(Native::Function(_)) => Ok(ComparatorState::Function(*def)),
                _ => Err(ScriptError::TypeError),
            },
            RegValue::Def(def) if def.tag() == ValueTag::Function => {
                Ok(ComparatorState::Function(*def))
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    fn eval_comparator(
        &mut self,
        cmp: &ComparatorState,
        left: DefValue,
        right: DefValue,
    ) -> Result<Ordering, ScriptError> {
        match cmp {
            ComparatorState::Natural => self.natural_order(left, right),
            ComparatorState::Keyed(key, order) => {
                let left = self.invoke_closure(*key, &[from_def(left)])?;
                let left = self.boxed(left)?;
                let right = self.invoke_closure(*key, &[from_def(right)])?;
                let right = self.boxed(right)?;
                self.eval_comparator(order, left, right)
            }
            ComparatorState::EntryPart(part, order) => {
                let read = |entry: DefValue| {
                    let handle = entry.as_chunk_ref()?;
                    self.arena.map_entry_part(handle, *part as u32)
                };
                match (read(left), read(right)) {
                    (Some(left), Some(right)) => self.eval_comparator(order, left, right),
                    _ => Err(ScriptError::TypeError),
                }
            }
            ComparatorState::Nulls(first, order) => match (left.is_null(), right.is_null()) {
                (true, true) => Ok(Ordering::Equal),
                (false, false) => self.eval_comparator(order, left, right),
                (left_null, _) => Ok(if left_null == *first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }),
            },
            ComparatorState::KeyExtractor(key_fn) => {
                let key = self.invoke_closure(*key_fn, &[from_def(left)])?;
                let kl = self.boxed(key)?;
                let key = self.invoke_closure(*key_fn, &[from_def(right)])?;
                let kr = self.boxed(key)?;
                self.natural_order(kl, kr)
            }
            ComparatorState::Function(func) => {
                let res = self.invoke_closure(*func, &[from_def(left), from_def(right)])?;
                Ok(self.to_i32(&res)?.cmp(&0))
            }
            ComparatorState::Reversed(inner) => {
                Ok(self.eval_comparator(inner, left, right)?.reverse())
            }
            ComparatorState::ThenComparing(first, second) => {
                let ord = self.eval_comparator(first, left, right)?;
                if ord == Ordering::Equal {
                    self.eval_comparator(second, left, right)
                } else {
                    Ok(ord)
                }
            }
        }
    }

    fn merge_sort_with_cmp(
        &mut self,
        values: &mut [DefValue],
        cmp: &ComparatorState,
        guard: Option<(ChunkHandle, usize)>,
    ) -> Result<(), ScriptError> {
        let len = values.len();
        if len <= 1 {
            return Ok(());
        }
        let mid = len / 2;
        self.merge_sort_with_cmp(&mut values[..mid], cmp, guard)?;
        self.merge_sort_with_cmp(&mut values[mid..], cmp, guard)?;
        let mut merged = Vec::with_capacity(len);
        let mut i = 0usize;
        let mut j = mid;
        while i < mid && j < len {
            self.spend_fuel()?;
            let ord = self.eval_comparator(cmp, values[i], values[j])?;
            if let Some((handle, expected_len)) = guard
                && self.arena.list_len(handle) != Some(expected_len as u32)
            {
                return Err(ScriptError::IllegalStateMessage(
                    "ConcurrentModificationException".to_owned(),
                ));
            }
            if ord == Ordering::Greater {
                merged.push(values[j]);
                j += 1;
            } else {
                merged.push(values[i]);
                i += 1;
            }
        }
        merged.extend_from_slice(&values[i..mid]);
        merged.extend_from_slice(&values[j..len]);
        values.copy_from_slice(&merged);
        Ok(())
    }

    fn invoke_comparator_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "naturalOrder" => Ok(RegValue::Comparator(Box::new(ComparatorState::Natural))),
            "reverseOrder" => Ok(RegValue::Comparator(Box::new(ComparatorState::Reversed(
                Box::new(ComparatorState::Natural),
            )))),
            "comparing" | "comparingInt" | "comparingLong" | "comparingDouble" => {
                let key_fn = self.boxed(arg_at(args, 0)?.clone())?;
                Ok(RegValue::Comparator(Box::new(
                    ComparatorState::KeyExtractor(key_fn),
                )))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Comparator static method '{method}'"
            ))),
        }
    }

    fn invoke_comparator_method(
        &mut self,
        cmp: &ComparatorState,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "compare" => {
                let left = self.boxed(arg_at(args, 0)?.clone())?;
                let right = self.boxed(arg_at(args, 1)?.clone())?;
                let ord = self.eval_comparator(cmp, left, right)?;
                Ok(RegValue::I32(ord as i32))
            }
            "reversed" => {
                if cmp.parts() >= MAX_COMPARATOR_PARTS {
                    return Err(ScriptError::IllegalArgumentMessage(format!(
                        "comparator consists of more than {MAX_COMPARATOR_PARTS} parts"
                    )));
                }
                Ok(RegValue::Comparator(Box::new(ComparatorState::Reversed(
                    Box::new(cmp.clone()),
                ))))
            }
            "thenComparing" | "thenComparingInt" | "thenComparingLong" | "thenComparingDouble" => {
                let second = match arg_at(args, 0)? {
                    RegValue::Comparator(other) => other.as_ref().clone(),
                    RegValue::Def(def) if def.tag() == ValueTag::Function => {
                        ComparatorState::KeyExtractor(*def)
                    }
                    _ => return Err(ScriptError::TypeError),
                };
                if cmp.parts().saturating_add(second.parts()) >= MAX_COMPARATOR_PARTS {
                    return Err(ScriptError::IllegalArgumentMessage(format!(
                        "comparator consists of more than {MAX_COMPARATOR_PARTS} parts"
                    )));
                }
                Ok(RegValue::Comparator(Box::new(
                    ComparatorState::ThenComparing(Box::new(cmp.clone()), Box::new(second)),
                )))
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Comparator method '{method}'"
            ))),
        }
    }

    fn invoke_collectors_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let spec = match method {
            "toList" => CollectorSpec::ToList,
            "toSet" => CollectorSpec::ToSet,
            "counting" => CollectorSpec::Counting,
            "joining" => {
                let delimiter = match args.first() {
                    Some(v) => self.exact_string(v)?,
                    None => String::new(),
                };
                let prefix = match args.get(1) {
                    Some(v) => self.exact_string(v)?,
                    None => String::new(),
                };
                let suffix = match args.get(2) {
                    Some(v) => self.exact_string(v)?,
                    None => String::new(),
                };
                CollectorSpec::Joining {
                    delimiter,
                    prefix,
                    suffix,
                }
            }
            "summingInt" => CollectorSpec::SummingInt(self.boxed(arg_at(args, 0)?.clone())?),
            "summingLong" => CollectorSpec::SummingLong(self.boxed(arg_at(args, 0)?.clone())?),
            "summingDouble" => CollectorSpec::SummingDouble(self.boxed(arg_at(args, 0)?.clone())?),
            "groupingBy" => {
                let classifier = self.boxed(arg_at(args, 0)?.clone())?;
                let downstream = match args.get(1) {
                    Some(RegValue::Collector(inner)) => inner.as_ref().clone(),
                    None => CollectorSpec::ToList,
                    Some(_) => return Err(ScriptError::TypeError),
                };
                if downstream.depth() >= MAX_COLLECTOR_DEPTH {
                    return Err(ScriptError::IllegalArgumentMessage(format!(
                        "collector nesting exceeds limit of {MAX_COLLECTOR_DEPTH}"
                    )));
                }
                CollectorSpec::GroupingBy {
                    classifier,
                    downstream: Box::new(downstream),
                }
            }
            _ => {
                return Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported Collectors method '{method}'"
                )));
            }
        };
        Ok(RegValue::Collector(Box::new(spec)))
    }

    fn collect_stream(
        &mut self,
        items: &[DefValue],
        spec: &CollectorSpec,
    ) -> Result<RegValue, ScriptError> {
        match spec {
            CollectorSpec::ToList => self.list_from_items(items.to_vec()),
            CollectorSpec::Library { name, parts, inner } => {
                self.collect_library(items, name, parts, inner.as_deref())
            }
            CollectorSpec::ToSet => {
                let unique = self.dedup_def_values(items)?;
                self.list_from_items(unique)
            }
            CollectorSpec::Counting => {
                for _ in items {
                    self.spend_fuel()?;
                }
                Ok(RegValue::I64(items.len() as i64))
            }
            CollectorSpec::Joining {
                delimiter,
                prefix,
                suffix,
            } => {
                let mut total_bytes = prefix.len().saturating_add(suffix.len());
                self.arena.charge_native(total_bytes)?;
                let mut parts = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    self.spend_fuel()?;
                    let text = self.exact_string(&from_def(*item))?;
                    let add = text
                        .len()
                        .saturating_add(if i > 0 { delimiter.len() } else { 0 })
                        .saturating_add(size_of::<String>());
                    self.arena.charge_native(add)?;
                    total_bytes = total_bytes
                        .saturating_add(text.len())
                        .saturating_add(if i > 0 { delimiter.len() } else { 0 });
                    parts.push(text);
                }
                self.arena.charge_native(total_bytes)?;
                let joined = format!("{prefix}{}{suffix}", parts.join(delimiter));
                Ok(from_def(self.arena.alloc_str(&joined)?))
            }
            CollectorSpec::SummingInt(mapper) => {
                let mut sum = 0_i32;
                for item in items {
                    self.spend_fuel()?;
                    let v = self.invoke_closure(*mapper, &[from_def(*item)])?;
                    sum = sum.wrapping_add(self.to_i32(&v)?);
                }
                Ok(RegValue::I32(sum))
            }
            CollectorSpec::SummingLong(mapper) => {
                let mut sum = 0_i64;
                for item in items {
                    self.spend_fuel()?;
                    let v = self.invoke_closure(*mapper, &[from_def(*item)])?;
                    sum = sum.wrapping_add(self.to_i64(&v)?);
                }
                Ok(RegValue::I64(sum))
            }
            CollectorSpec::SummingDouble(mapper) => {
                let mut sum = 0.0_f64;
                for item in items {
                    self.spend_fuel()?;
                    let v = self.invoke_closure(*mapper, &[from_def(*item)])?;
                    sum += self.to_f64(&v)?;
                }
                Ok(RegValue::F64(sum))
            }
            CollectorSpec::GroupingBy {
                classifier,
                downstream,
            } => {
                let mut groups: Vec<(DefValue, Vec<DefValue>)> = Vec::new();
                let mut buckets: std::collections::HashMap<i32, Vec<usize>> =
                    std::collections::HashMap::new();
                for item in items {
                    self.spend_fuel()?;
                    let key = self.invoke_closure(*classifier, &[from_def(*item)])?;
                    let key = self.boxed(key)?;
                    if key.is_null() {
                        return Err(ScriptError::NullPointer);
                    }
                    let h = self.hash_walked(&from_def(key))?;
                    let bucket_indices = buckets.entry(h).or_default();
                    if let Some(&idx) = bucket_indices
                        .iter()
                        .find(|&&idx| groups[idx].0.structural_eq(&key, self.arena))
                    {
                        self.arena.charge_native(size_of::<DefValue>())?;
                        groups[idx].1.push(*item);
                    } else {
                        self.arena.charge_native(
                            size_of::<(DefValue, Vec<DefValue>)>()
                                + size_of::<DefValue>()
                                + size_of::<usize>(),
                        )?;
                        let idx = groups.len();
                        groups.push((key, vec![*item]));
                        bucket_indices.push(idx);
                    }
                }
                let map = self.arena.alloc_map()?;
                let map_handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for (key, bucket) in groups {
                    let collected = self.collect_stream(&bucket, downstream)?;
                    let boxed = self.boxed(collected)?;
                    self.arena.map_insert(map_handle, key, boxed)?;
                }
                Ok(from_def(map))
            }
        }
    }

    fn invoke_optional_method(
        &mut self,
        opt: Option<DefValue>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "isPresent" => Ok(RegValue::Bool(opt.is_some())),
            "isEmpty" => Ok(RegValue::Bool(opt.is_none())),
            "get" => opt.map(from_def).ok_or_else(|| {
                ScriptError::IllegalStateMessage("NoSuchElementException".to_owned())
            }),
            "orElse" => match opt {
                Some(v) => Ok(from_def(v)),
                None => Ok(arg_at(args, 0)?.clone()),
            },
            "orElseGet" => match opt {
                Some(v) => Ok(from_def(v)),
                None => {
                    let supplier = self.boxed(arg_at(args, 0)?.clone())?;
                    self.invoke_closure(supplier, &[])
                }
            },
            "ifPresent" => {
                if let Some(v) = opt {
                    let consumer = self.boxed(arg_at(args, 0)?.clone())?;
                    let _ = self.invoke_closure(consumer, &[from_def(v)])?;
                }
                Ok(RegValue::Null)
            }
            "map" => match opt {
                Some(v) => {
                    let mapper = self.boxed(arg_at(args, 0)?.clone())?;
                    let res = self.invoke_closure(mapper, &[from_def(v)])?;
                    let res = self.boxed(res)?;
                    Ok(RegValue::Optional((!res.is_null()).then_some(res)))
                }
                None => Ok(RegValue::Optional(None)),
            },
            "filter" => match opt {
                Some(v) => {
                    let pred = self.boxed(arg_at(args, 0)?.clone())?;
                    let res = self.invoke_closure(pred, &[from_def(v)])?;
                    Ok(RegValue::Optional(self.to_bool(&res)?.then_some(v)))
                }
                None => Ok(RegValue::Optional(None)),
            },
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Optional method '{method}'"
            ))),
        }
    }

    // Time methods live in a small helper module below; these placeholders are
    // replaced by the real implementations.
    fn invoke_time_method(
        &mut self,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_time_method(self, receiver, method, args)
    }

    fn invoke_instant_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_instant_static(self, method, args)
    }

    fn invoke_local_date_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_local_date_static(self, method, args)
    }

    fn invoke_local_time_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_local_time_static(self, method, args)
    }

    fn invoke_local_date_time_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_local_date_time_static(self, method, args)
    }

    fn invoke_zoned_date_time_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_zoned_date_time_static(self, method, args)
    }

    fn invoke_duration_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_duration_static(self, method, args)
    }

    fn invoke_period_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_period_static(self, method, args)
    }

    fn invoke_zone_id_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_zone_id_static(self, method, args)
    }

    fn invoke_zone_offset_static(
        &mut self,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        time_methods::invoke_zone_offset_static(self, method, args)
    }
}

#[derive(Debug, Clone)]
enum OwnedDocValue {
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    DateMillis(i64),
    DateNanos(i64),
    UnsignedLong(u64),
    Boolean(bool),
    Keyword(String),
    Binary(Vec<u8>),
    GeoPoint(GeoPoint),
}

fn format_bytes_ref_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 + bytes.len() * 3);
    out.push('[');
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out.push(']');
    out
}

fn to_owned_doc_value(value: DocValue<'_>) -> OwnedDocValue {
    match value {
        DocValue::Int(v) => OwnedDocValue::Int(v),
        DocValue::Long(v) => OwnedDocValue::Long(v),
        DocValue::Float(v) => OwnedDocValue::Float(v),
        DocValue::Double(v) => OwnedDocValue::Double(v),
        DocValue::DateMillis(v) => OwnedDocValue::DateMillis(v),
        DocValue::DateNanos(v) => OwnedDocValue::DateNanos(v),
        DocValue::UnsignedLong(v) => OwnedDocValue::UnsignedLong(v),
        DocValue::Boolean(v) => OwnedDocValue::Boolean(v),
        DocValue::Keyword(text) => OwnedDocValue::Keyword(text.to_owned()),
        DocValue::Binary(bytes) => OwnedDocValue::Binary(bytes.to_vec()),
        DocValue::GeoPoint(point) => OwnedDocValue::GeoPoint(point),
    }
}

/// Whether the error is a limit of the script, which ends it whatever else could serve the call.
fn is_limit(error: &ScriptError) -> bool {
    matches!(
        error,
        ScriptError::MemoryLimitExceeded { .. }
            | ScriptError::FuelExhausted
            | ScriptError::Cancelled
            | ScriptError::CallDepthExceeded
            | ScriptError::NullPointer
    )
}

/// Whether the common code does not know the method.
fn is_unsupported(error: &ScriptError) -> bool {
    matches!(error, ScriptError::IllegalArgumentMessage(message) if message.starts_with("unsupported "))
}

/// `Throwable.toString`.
pub(crate) fn exception_text(kind: &str, message: &str) -> String {
    let kind = ext::java_class_name(&crate::runtime_error::java_class(kind));
    if message.is_empty() {
        kind
    } else {
        format!("{kind}: {message}")
    }
}

/// Index of an item: a negative one counts from the end.
pub(crate) fn item_index(arena: &ScriptArena, list: ChunkHandle, index: i32) -> Option<u32> {
    if index >= 0 {
        return Some(index as u32);
    }
    let len = i64::from(arena.list_len(list)?);
    u32::try_from(len + i64::from(index)).ok()
}

fn utf16_index_of_code_point(text: &str, needle: i32, from_utf16: usize) -> i64 {
    let Some(needle) = u32::try_from(needle).ok().and_then(char::from_u32) else {
        return -1;
    };
    let mut offset = 0_usize;
    for ch in text.chars() {
        if offset >= from_utf16 && ch == needle {
            return i64::try_from(offset).unwrap_or(i64::MAX);
        }
        offset += ch.len_utf16();
    }
    -1
}

fn utf16_last_index_of_code_point(text: &str, needle: i32, max_utf16: Option<usize>) -> i64 {
    let Some(needle) = u32::try_from(needle).ok().and_then(char::from_u32) else {
        return -1;
    };
    let mut offset = 0_usize;
    let mut found = -1_i64;
    for ch in text.chars() {
        if let Some(limit) = max_utf16
            && offset > limit
        {
            break;
        }
        if ch == needle {
            found = i64::try_from(offset).unwrap_or(i64::MAX);
        }
        offset += ch.len_utf16();
    }
    found
}

mod time_methods {
    use super::*;
    use crate::stdlib_time::{
        ChronoUnit, DateTimeFormatter, DayOfWeek, Duration, Instant, LocalDate, LocalDateTime,
        LocalTime, Month, Period, ZoneId, ZoneOffset, ZonedDateTime,
    };

    #[derive(Debug, Clone)]
    #[allow(dead_code)]
    pub(super) enum TimeValue {
        Instant(Instant),
        LocalDate(LocalDate),
        LocalTime(LocalTime),
        LocalDateTime(LocalDateTime),
        ZonedDateTime(ZonedDateTime),
        Duration(Duration),
        Period(Period),
        ZoneId(ZoneId),
        ZoneOffset(ZoneOffset),
        Month(Month),
        DayOfWeek(DayOfWeek),
        Formatter(DateTimeFormatter),
        ChronoUnit(ChronoUnit),
    }

    impl TimeValue {
        pub(super) fn type_name(&self) -> &'static str {
            match self {
                Self::Instant(_) => "Instant",
                Self::LocalDate(_) => "LocalDate",
                Self::LocalTime(_) => "LocalTime",
                Self::LocalDateTime(_) => "LocalDateTime",
                Self::ZonedDateTime(_) => "ZonedDateTime",
                Self::Duration(_) => "Duration",
                Self::Period(_) => "Period",
                Self::ZoneId(_) => "ZoneId",
                Self::ZoneOffset(_) => "ZoneOffset",
                Self::Month(_) => "Month",
                Self::DayOfWeek(_) => "DayOfWeek",
                Self::Formatter(_) => "DateTimeFormatter",
                Self::ChronoUnit(_) => "ChronoUnit",
            }
        }

        pub(super) fn to_text(&self) -> String {
            match self {
                Self::Instant(v) => v.to_string(),
                Self::LocalDate(v) => v.to_string(),
                Self::LocalTime(v) => v.to_string(),
                Self::LocalDateTime(v) => v.to_string(),
                Self::ZonedDateTime(v) => v.to_string(),
                Self::Duration(v) => v.to_iso_string(),
                Self::Period(v) => v.to_string(),
                Self::ZoneId(v) => v.id().to_owned(),
                Self::ZoneOffset(v) => v.id(),
                Self::Month(v) => v.name().to_owned(),
                Self::DayOfWeek(v) => format!("{v:?}").to_uppercase(),
                Self::Formatter(v) => v.pattern().to_owned(),
                Self::ChronoUnit(v) => format!("{v:?}").to_uppercase(),
            }
        }

        pub(super) fn hash_code(&self) -> i32 {
            if let Some(value) = temporal::Temporal::from_time(self) {
                return value.hash_code();
            }
            let text = self.to_text();
            let mut h: i32 = 0;
            for unit in text.encode_utf16() {
                h = h.wrapping_mul(31).wrapping_add(i32::from(unit));
            }
            h
        }
    }

    impl From<TimeValue> for RegValue {
        fn from(value: TimeValue) -> Self {
            RegValue::Time(value)
        }
    }

    fn string_arg(
        executor: &Executor<'_, '_>,
        args: &[RegValue],
        index: usize,
    ) -> Result<String, ScriptError> {
        executor.exact_string(arg_at(args, index)?)
    }

    fn int_arg(
        executor: &Executor<'_, '_>,
        args: &[RegValue],
        index: usize,
    ) -> Result<i32, ScriptError> {
        executor.to_i32(arg_at(args, index)?)
    }

    fn long_arg(
        executor: &Executor<'_, '_>,
        args: &[RegValue],
        index: usize,
    ) -> Result<i64, ScriptError> {
        executor.to_i64(arg_at(args, index)?)
    }

    fn expect_instant(value: &RegValue) -> Result<&Instant, ScriptError> {
        match value {
            RegValue::Time(TimeValue::Instant(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_local_date(value: &RegValue) -> Result<&LocalDate, ScriptError> {
        match value {
            RegValue::Time(TimeValue::LocalDate(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_local_time(value: &RegValue) -> Result<&LocalTime, ScriptError> {
        match value {
            RegValue::Time(TimeValue::LocalTime(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_local_date_time(value: &RegValue) -> Result<&LocalDateTime, ScriptError> {
        match value {
            RegValue::Time(TimeValue::LocalDateTime(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_zoned(value: &RegValue) -> Result<&ZonedDateTime, ScriptError> {
        match value {
            RegValue::Time(TimeValue::ZonedDateTime(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_duration(value: &RegValue) -> Result<&Duration, ScriptError> {
        match value {
            RegValue::Time(TimeValue::Duration(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn expect_period(value: &RegValue) -> Result<&Period, ScriptError> {
        match value {
            RegValue::Time(TimeValue::Period(v)) => Ok(v),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn to_zone_id(value: &RegValue) -> Result<ZoneId, ScriptError> {
        match value {
            RegValue::Time(TimeValue::ZoneId(zone)) => Ok(zone.clone()),
            RegValue::Time(TimeValue::ZoneOffset(offset)) => ZoneId::of(&offset.id()),
            _ => Err(ScriptError::TypeError),
        }
    }

    pub(super) fn invoke_time_method(
        executor: &mut Executor<'_, '_>,
        receiver: &RegValue,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let RegValue::Time(time) = receiver else {
            return Err(ScriptError::TypeError);
        };
        match time {
            TimeValue::Instant(value) => match method {
                "getEpochSecond" => Ok(RegValue::I64(value.get_epoch_second())),
                "getNano" => Ok(RegValue::I32(value.get_nano())),
                "toEpochMilli" => Ok(RegValue::I64(value.to_epoch_milli())),
                "plusSeconds" => Ok(TimeValue::Instant(
                    value.plus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusSeconds" => Ok(TimeValue::Instant(
                    value.minus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusMillis" => {
                    Ok(TimeValue::Instant(value.plus_millis(long_arg(executor, args, 0)?)?).into())
                }
                "minusMillis" => Ok(TimeValue::Instant(
                    value.minus_millis(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusNanos" => {
                    Ok(TimeValue::Instant(value.plus_nanos(long_arg(executor, args, 0)?)?).into())
                }
                "plus" => {
                    Ok(TimeValue::Instant(value.plus(expect_duration(arg_at(args, 0)?)?)?).into())
                }
                "minus" => {
                    Ok(TimeValue::Instant(value.minus(expect_duration(arg_at(args, 0)?)?)?).into())
                }
                "atZone" => {
                    let zone = to_zone_id(arg_at(args, 0)?)?;
                    Ok(TimeValue::ZonedDateTime(value.at_zone(&zone)).into())
                }
                "isBefore" => Ok(RegValue::Bool(
                    value.is_before(expect_instant(arg_at(args, 0)?)?),
                )),
                "isAfter" => Ok(RegValue::Bool(
                    value.is_after(expect_instant(arg_at(args, 0)?)?),
                )),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_instant(arg_at(args, 0)?)?),
                )),
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported Instant method '{method}'"
                ))),
            },
            TimeValue::LocalDate(value) => match method {
                "getYear" => Ok(RegValue::I32(value.get_year())),
                "getMonthValue" => Ok(RegValue::I32(value.get_month_value())),
                "getDayOfMonth" => Ok(RegValue::I32(value.get_day_of_month())),
                "getDayOfYear" => Ok(RegValue::I32(value.get_day_of_year())),
                "toEpochDay" => Ok(RegValue::I64(value.to_epoch_day())),
                "plusDays" => {
                    Ok(TimeValue::LocalDate(value.plus_days(long_arg(executor, args, 0)?)?).into())
                }
                "plusWeeks" => Ok(TimeValue::LocalDate(
                    value.plus_weeks(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusMonths" => Ok(TimeValue::LocalDate(
                    value.plus_months(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusYears" => Ok(TimeValue::LocalDate(
                    value.plus_years(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusDays" => Ok(TimeValue::LocalDate(
                    value.minus_days(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusMonths" => Ok(TimeValue::LocalDate(
                    value.minus_months(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusYears" => Ok(TimeValue::LocalDate(
                    value.minus_years(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "withYear" => {
                    Ok(TimeValue::LocalDate(value.with_year(int_arg(executor, args, 0)?)?).into())
                }
                "withMonth" => {
                    Ok(TimeValue::LocalDate(value.with_month(int_arg(executor, args, 0)?)?).into())
                }
                "withDayOfMonth" => Ok(TimeValue::LocalDate(
                    value.with_day_of_month(int_arg(executor, args, 0)?)?,
                )
                .into()),
                "atStartOfDay" => Ok(TimeValue::LocalDateTime(value.at_start_of_day()).into()),
                "atTime" => Ok(TimeValue::LocalDateTime(
                    value.at_time(int_arg(executor, args, 0)?, int_arg(executor, args, 1)?)?,
                )
                .into()),
                "isBefore" => Ok(RegValue::Bool(
                    value.is_before(expect_local_date(arg_at(args, 0)?)?),
                )),
                "isAfter" => Ok(RegValue::Bool(
                    value.is_after(expect_local_date(arg_at(args, 0)?)?),
                )),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_local_date(arg_at(args, 0)?)?),
                )),
                "format" => {
                    let pattern = string_arg(executor, args, 0)?;
                    let text = value.format(&pattern)?;
                    executor.alloc_str_value(&text)
                }
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported LocalDate method '{method}'"
                ))),
            },
            TimeValue::LocalTime(value) => match method {
                "getHour" => Ok(RegValue::I32(value.get_hour())),
                "getMinute" => Ok(RegValue::I32(value.get_minute())),
                "getSecond" => Ok(RegValue::I32(value.get_second())),
                "getNano" => Ok(RegValue::I32(value.get_nano())),
                "isBefore" => Ok(RegValue::Bool(
                    value.is_before(expect_local_time(arg_at(args, 0)?)?),
                )),
                "isAfter" => Ok(RegValue::Bool(
                    value.is_after(expect_local_time(arg_at(args, 0)?)?),
                )),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_local_time(arg_at(args, 0)?)?),
                )),
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported LocalTime method '{method}'"
                ))),
            },
            TimeValue::LocalDateTime(value) => match method {
                "getYear" => Ok(RegValue::I32(value.get_year())),
                "getMonthValue" => Ok(RegValue::I32(value.get_month_value())),
                "getDayOfMonth" => Ok(RegValue::I32(value.get_day_of_month())),
                "getHour" => Ok(RegValue::I32(value.get_hour())),
                "getMinute" => Ok(RegValue::I32(value.get_minute())),
                "getSecond" => Ok(RegValue::I32(value.get_second())),
                "getNano" => Ok(RegValue::I32(value.get_nano())),
                "toLocalDate" => Ok(TimeValue::LocalDate(value.to_local_date()).into()),
                "toLocalTime" => Ok(TimeValue::LocalTime(value.to_local_time()).into()),
                "plusDays" => Ok(TimeValue::LocalDateTime(
                    value.plus_days(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusDays" => Ok(TimeValue::LocalDateTime(
                    value.minus_days(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_local_date_time(arg_at(args, 0)?)?),
                )),
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported LocalDateTime method '{method}'"
                ))),
            },
            TimeValue::ZonedDateTime(value) => match method {
                "getYear" => Ok(RegValue::I32(value.get_year())),
                "getMonthValue" => Ok(RegValue::I32(value.get_month_value())),
                "getDayOfMonth" => Ok(RegValue::I32(value.get_day_of_month())),
                "getDayOfWeek" | "getDayOfWeekEnum" => {
                    Ok(TimeValue::DayOfWeek(value.get_day_of_week()).into())
                }
                "getMonth" => Ok(TimeValue::Month(value.get_month()?).into()),
                "getDayOfYear" => Ok(RegValue::I32(value.get_day_of_year())),
                "getMillis" => Ok(RegValue::I64(value.to_epoch_milli())),
                "getHour" => Ok(RegValue::I32(value.get_hour())),
                "getMinute" => Ok(RegValue::I32(value.get_minute())),
                "getSecond" => Ok(RegValue::I32(value.get_second())),
                "getNano" => Ok(RegValue::I32(value.get_nano())),
                "toInstant" => Ok(TimeValue::Instant(value.to_instant()).into()),
                "toLocalDate" => Ok(TimeValue::LocalDate(value.to_local_date()).into()),
                "toLocalTime" => Ok(TimeValue::LocalTime(value.to_local_time()).into()),
                "toLocalDateTime" => {
                    Ok(TimeValue::LocalDateTime(value.to_local_date_time()).into())
                }
                "toEpochSecond" => Ok(RegValue::I64(value.to_epoch_second())),
                "toEpochMilli" => Ok(RegValue::I64(value.to_epoch_milli())),
                "getZone" => Ok(TimeValue::ZoneId(value.get_zone()).into()),
                "getOffset" => Ok(TimeValue::ZoneOffset(value.get_offset()).into()),
                "plusDays" => Ok(TimeValue::ZonedDateTime(
                    value.plus_days(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusDays" => Ok(TimeValue::ZonedDateTime(
                    value.minus_days(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusHours" => Ok(TimeValue::ZonedDateTime(
                    value.plus_hours(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusMinutes" => Ok(TimeValue::ZonedDateTime(
                    value.plus_minutes(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusSeconds" => Ok(TimeValue::ZonedDateTime(
                    value.plus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusWeeks" => Ok(TimeValue::ZonedDateTime(
                    value.plus_weeks(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusMonths" => Ok(TimeValue::ZonedDateTime(
                    value.plus_months(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusYears" => Ok(TimeValue::ZonedDateTime(
                    value.plus_years(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusHours" => Ok(TimeValue::ZonedDateTime(
                    value.minus_hours(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusMinutes" => Ok(TimeValue::ZonedDateTime(
                    value.minus_minutes(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusSeconds" => Ok(TimeValue::ZonedDateTime(
                    value.minus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusWeeks" => Ok(TimeValue::ZonedDateTime(
                    value.minus_weeks(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "isEqual" => Ok(RegValue::Bool(
                    value.is_equal(expect_zoned(arg_at(args, 0)?)?),
                )),
                "isBefore" => Ok(RegValue::Bool(
                    value.is_before(expect_zoned(arg_at(args, 0)?)?),
                )),
                "isAfter" => Ok(RegValue::Bool(
                    value.is_after(expect_zoned(arg_at(args, 0)?)?),
                )),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_zoned(arg_at(args, 0)?)?),
                )),
                "format" => {
                    let pattern = string_arg(executor, args, 0)?;
                    let text = value.format(&pattern)?;
                    executor.alloc_str_value(&text)
                }
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported ZonedDateTime method '{method}'"
                ))),
            },
            TimeValue::Duration(value) => match method {
                "getSeconds" => Ok(RegValue::I64(value.get_seconds())),
                "getNano" => Ok(RegValue::I32(value.get_nano())),
                "toMillis" => Ok(RegValue::I64(value.to_millis())),
                "toSeconds" => Ok(RegValue::I64(value.to_seconds())),
                "toMinutes" => Ok(RegValue::I64(value.to_minutes())),
                "toHours" => Ok(RegValue::I64(value.to_hours())),
                "toDays" => Ok(RegValue::I64(value.to_days())),
                "isZero" => Ok(RegValue::Bool(value.is_zero())),
                "isNegative" => Ok(RegValue::Bool(value.is_negative())),
                "plus" => {
                    Ok(TimeValue::Duration(value.plus(expect_duration(arg_at(args, 0)?)?)?).into())
                }
                "minus" => Ok(TimeValue::Duration(
                    value.minus(expect_duration(arg_at(args, 0)?)?)?,
                )
                .into()),
                "plusSeconds" => Ok(TimeValue::Duration(
                    value.plus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "minusSeconds" => Ok(TimeValue::Duration(
                    value.minus_seconds(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "plusMillis" => Ok(TimeValue::Duration(
                    value.plus_millis(long_arg(executor, args, 0)?)?,
                )
                .into()),
                "compareTo" => Ok(RegValue::I32(
                    value.compare_to(expect_duration(arg_at(args, 0)?)?),
                )),
                "toString" => {
                    let text = value.to_iso_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported Duration method '{method}'"
                ))),
            },
            TimeValue::Period(value) => match method {
                "getYears" => Ok(RegValue::I32(value.get_years())),
                "getMonths" => Ok(RegValue::I32(value.get_months())),
                "getDays" => Ok(RegValue::I32(value.get_days())),
                "plus" => {
                    Ok(TimeValue::Period(value.plus(expect_period(arg_at(args, 0)?)?)?).into())
                }
                "minus" => {
                    Ok(TimeValue::Period(value.minus(expect_period(arg_at(args, 0)?)?)?).into())
                }
                "toString" => {
                    let text = value.to_string();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported Period method '{method}'"
                ))),
            },
            TimeValue::ZoneId(value) => match method {
                "getId" | "getDisplayName" => {
                    let text = value.id().to_owned();
                    executor.alloc_str_value(&text)
                }
                "normalized" => Ok(TimeValue::ZoneId(value.normalized()).into()),
                "toString" => {
                    let text = value.id().to_owned();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported ZoneId method '{method}'"
                ))),
            },
            TimeValue::ZoneOffset(value) => match method {
                "id" | "toString" => {
                    let text = value.id();
                    executor.alloc_str_value(&text)
                }
                "getTotalSeconds" => Ok(RegValue::I32(value.get_total_seconds())),
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported ZoneOffset method '{method}'"
                ))),
            },
            TimeValue::Month(value) => match method {
                "getValue" => Ok(RegValue::I32(value.value())),
                "name" => {
                    let text = value.name().to_owned();
                    executor.alloc_str_value(&text)
                }
                "toString" => {
                    let text = value.name().to_owned();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported Month method '{method}'"
                ))),
            },
            TimeValue::DayOfWeek(value) => match method {
                "getValue" => Ok(RegValue::I32(value.value())),
                "name" => {
                    let text = format!("{value:?}").to_uppercase();
                    executor.alloc_str_value(&text)
                }
                "toString" => {
                    let text = format!("{value:?}").to_uppercase();
                    executor.alloc_str_value(&text)
                }
                _ => Err(ScriptError::IllegalArgumentMessage(format!(
                    "unsupported DayOfWeek method '{method}'"
                ))),
            },
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported time method '{method}' on {}",
                time.type_name()
            ))),
        }
    }

    pub(super) fn invoke_instant_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "now" => Ok(TimeValue::Instant(Instant::now()).into()),
            "parse" => {
                Ok(TimeValue::Instant(Instant::parse(&string_arg(executor, args, 0)?)?).into())
            }
            "ofEpochSecond" => {
                let seconds = long_arg(executor, args, 0)?;
                let instant = if args.len() == 2 {
                    Instant::of_epoch_second_nano(seconds, long_arg(executor, args, 1)?)?
                } else {
                    Instant::of_epoch_second(seconds)?
                };
                Ok(TimeValue::Instant(instant).into())
            }
            "ofEpochMilli" => Ok(TimeValue::Instant(Instant::of_epoch_millis(long_arg(
                executor, args, 0,
            )?)?)
            .into()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Instant static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_local_date_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "now" => Ok(TimeValue::LocalDate(LocalDate::now()).into()),
            "parse" => {
                Ok(TimeValue::LocalDate(LocalDate::parse(&string_arg(executor, args, 0)?)?).into())
            }
            "of" => Ok(TimeValue::LocalDate(LocalDate::of(
                int_arg(executor, args, 0)?,
                int_arg(executor, args, 1)?,
                int_arg(executor, args, 2)?,
            )?)
            .into()),
            "ofEpochDay" => Ok(TimeValue::LocalDate(LocalDate::of_epoch_day(long_arg(
                executor, args, 0,
            )?)?)
            .into()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported LocalDate static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_local_time_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "now" => Ok(TimeValue::LocalTime(LocalTime::now()).into()),
            "parse" => {
                Ok(TimeValue::LocalTime(LocalTime::parse(&string_arg(executor, args, 0)?)?).into())
            }
            "of" => Ok(TimeValue::LocalTime(LocalTime::of(
                int_arg(executor, args, 0)?,
                int_arg(executor, args, 1)?,
            )?)
            .into()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported LocalTime static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_local_date_time_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "now" => Ok(TimeValue::LocalDateTime(LocalDateTime::now()).into()),
            "parse" => Ok(TimeValue::LocalDateTime(LocalDateTime::parse(&string_arg(
                executor, args, 0,
            )?)?)
            .into()),
            "of" => Ok(TimeValue::LocalDateTime(LocalDateTime::of(
                int_arg(executor, args, 0)?,
                int_arg(executor, args, 1)?,
                int_arg(executor, args, 2)?,
                int_arg(executor, args, 3)?,
                int_arg(executor, args, 4)?,
            )?)
            .into()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported LocalDateTime static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_zoned_date_time_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "now" => Ok(TimeValue::ZonedDateTime(ZonedDateTime::now()).into()),
            "parse" => Ok(TimeValue::ZonedDateTime(ZonedDateTime::parse(&string_arg(
                executor, args, 0,
            )?)?)
            .into()),
            "of" => {
                let zone = ZoneId::system_default();
                Ok(TimeValue::ZonedDateTime(ZonedDateTime::of(
                    int_arg(executor, args, 0)?,
                    int_arg(executor, args, 1)?,
                    int_arg(executor, args, 2)?,
                    0,
                    0,
                    0,
                    0,
                    &zone,
                )?)
                .into())
            }
            "ofInstant" => {
                let instant = expect_instant(arg_at(args, 0)?)?;
                let zone = to_zone_id(arg_at(args, 1)?)?;
                Ok(TimeValue::ZonedDateTime(ZonedDateTime::of_instant(*instant, &zone)).into())
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported ZonedDateTime static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_duration_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "ofSeconds" => {
                let seconds = long_arg(executor, args, 0)?;
                let duration = if args.len() == 2 {
                    Duration::of_seconds_nanos(seconds, long_arg(executor, args, 1)?)?
                } else {
                    Duration::of_seconds(seconds)?
                };
                Ok(TimeValue::Duration(duration).into())
            }
            "ofMillis" => {
                Ok(TimeValue::Duration(Duration::of_millis(long_arg(executor, args, 0)?)?).into())
            }
            "ofMinutes" => {
                Ok(TimeValue::Duration(Duration::of_minutes(long_arg(executor, args, 0)?)?).into())
            }
            "ofHours" => {
                Ok(TimeValue::Duration(Duration::of_hours(long_arg(executor, args, 0)?)?).into())
            }
            "ofDays" => {
                Ok(TimeValue::Duration(Duration::of_days(long_arg(executor, args, 0)?)?).into())
            }
            "parse" => {
                Ok(TimeValue::Duration(Duration::parse(&string_arg(executor, args, 0)?)?).into())
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Duration static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_period_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "parse" => {
                Ok(TimeValue::Period(Period::parse(&string_arg(executor, args, 0)?)?).into())
            }
            "ofWeeks" => {
                Ok(TimeValue::Period(Period::of_weeks(int_arg(executor, args, 0)?)?).into())
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported Period static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_zone_id_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "of" => Ok(TimeValue::ZoneId(ZoneId::of(&string_arg(executor, args, 0)?)?).into()),
            "systemDefault" => Ok(TimeValue::ZoneId(ZoneId::system_default()).into()),
            "getAvailableZoneIds" => {
                let zones = ZoneId::available_zone_ids();
                let mut defs = Vec::with_capacity(zones.len());
                for zone in zones {
                    defs.push(executor.arena.alloc_str(&zone)?);
                }
                executor.list_from_items(defs)
            }
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported ZoneId static method '{method}'"
            ))),
        }
    }

    pub(super) fn invoke_zone_offset_static(
        executor: &mut Executor<'_, '_>,
        method: &str,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        match method {
            "of" | "parse" => Ok(TimeValue::ZoneOffset(ZoneOffset::parse(&string_arg(
                executor, args, 0,
            )?)?)
            .into()),
            "ofHours" => Ok(TimeValue::ZoneOffset(ZoneOffset::of_hours(int_arg(
                executor, args, 0,
            )?)?)
            .into()),
            "ofTotalSeconds" => Ok(TimeValue::ZoneOffset(ZoneOffset::of_total_seconds(int_arg(
                executor, args, 0,
            )?)?)
            .into()),
            "ofHoursMinutes" => Ok(TimeValue::ZoneOffset(ZoneOffset::of_hours_minutes(
                int_arg(executor, args, 0)?,
                int_arg(executor, args, 1)?,
            )?)
            .into()),
            _ => Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported ZoneOffset static method '{method}'"
            ))),
        }
    }
}
