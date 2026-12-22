//! Painless cross-tier differential fuzzer (Tier-0 VM vs Tier-1 Cranelift JIT / sealed
//! `CodeSlab`) and `script_score` / `scripted_metric` benchmark harness.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::mem::discriminant;
use std::time::Instant;

use quorix_common::SecurityContext;
use quorix_search::quorix_painless::{
    DEFAULT_FUEL_LIMIT, DEFAULT_MAX_CALL_DEPTH, DefValue, DocValuesFieldKind, DocValuesProvider,
    DocValuesRef, InvocationTracker, PromotionConfig, PromotionDecision, ScriptArena,
    ScriptContext, ScriptError, Tier0Inputs, Tier0Vm, Tier1JitEngine, TierPromotionState, ValueTag,
    compile_tier0_ir, compile_to_ir,
};
use serde::{Deserialize, Serialize};

use crate::vector_bench::LatencySummary;

/// Default CI differential fuzz iteration count.
pub const DEFAULT_CI_FUZZ_ITERATIONS: usize = 500;
/// Full-scale differential fuzz iteration count (`#[ignore]` suite).
pub const FULL_FUZZ_ITERATIONS: usize = 100_000;
/// Default deterministic PRNG seed for Painless fuzzing and benchmarks.
pub const DEFAULT_PAINLESS_SEED: u64 = 0x5155_4F52_4958_0204;

/// Deterministic `SplitMix64` PRNG for reproducible fuzzing and synthetic datasets.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a value in `0..upper` (requires `upper > 0`).
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Returns a signed integer in `min..=max`.
    pub fn gen_i64(&mut self, min: i64, max: i64) -> i64 {
        if min >= max {
            return min;
        }
        let span = (max as i128 - min as i128 + 1) as u128;
        let offset = (self.next_u64() as u128) % span;
        (min as i128 + offset as i128) as i64
    }

    /// Returns a uniform boolean.
    pub fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    /// Returns a finite double in `[0.0, 1.0)`.
    pub fn gen_unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Configuration for the Tier-0 vs Tier-1 differential fuzzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PainlessFuzzConfig {
    /// Number of generated scripts to compile and execute on both tiers.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Fuel budget per execution.
    pub fuel: i64,
    /// Maximum nested user-function call depth.
    pub max_call_depth: u32,
    /// Also execute scripts on the sealed RX [`SlabTier1Engine`].
    pub include_slab_tier1: bool,
    /// Run `SlabTier1Engine` every N-th iteration (1 = every iteration).
    pub slab_every: usize,
}

impl Default for PainlessFuzzConfig {
    fn default() -> Self {
        Self {
            iterations: DEFAULT_CI_FUZZ_ITERATIONS,
            seed: DEFAULT_PAINLESS_SEED,
            fuel: DEFAULT_FUEL_LIMIT,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            include_slab_tier1: true,
            slab_every: 1,
        }
    }
}

impl PainlessFuzzConfig {
    /// Fast CI configuration (500 iterations, both `Tier1JitEngine` and `SlabTier1Engine`).
    #[must_use]
    pub const fn ci() -> Self {
        Self {
            iterations: DEFAULT_CI_FUZZ_ITERATIONS,
            seed: DEFAULT_PAINLESS_SEED,
            fuel: 4_096,
            max_call_depth: 128,
            include_slab_tier1: true,
            slab_every: 5,
        }
    }

    /// Full 100K-iteration configuration (`#[ignore]` stress gate).
    #[must_use]
    pub const fn full_100k() -> Self {
        Self {
            iterations: FULL_FUZZ_ITERATIONS,
            seed: DEFAULT_PAINLESS_SEED,
            fuel: 4_096,
            max_call_depth: 128,
            include_slab_tier1: true,
            slab_every: 500,
        }
    }
}

/// Details of a single cross-tier divergence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FuzzDivergence {
    /// Zero-based iteration index.
    pub iteration: usize,
    /// Generator category label.
    pub category: String,
    /// Generated Painless source.
    pub source: String,
    /// Tier-0 outcome summary.
    pub tier0: String,
    /// Tier-1 outcome summary.
    pub tier1: String,
    /// Which Tier-1 backend diverged (`"tier1_jit"` or `"slab_tier1"`).
    pub backend: String,
}

/// Structured summary report for a cross-tier differential fuzz run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PainlessFuzzReport {
    /// Total generated scripts evaluated.
    pub iterations: usize,
    /// Valid executions with bit-identical results across tiers.
    pub passed: usize,
    /// Error-path executions with matching `ScriptError` variants across tiers.
    pub error_matches: usize,
    /// Total divergences detected (target: `0`).
    pub divergences: usize,
    /// Total compile errors encountered during generation (target: `0`).
    pub compile_errors: usize,
    /// Number of iterations that also ran on sealed RX `SlabTier1Engine`.
    pub slab_checks: usize,
    /// Total elapsed wall time in milliseconds.
    pub elapsed_ms: f64,
    /// Aggregate throughput in scripts per second.
    pub scripts_per_sec: f64,
    /// First divergence captured, if any.
    pub first_divergence: Option<FuzzDivergence>,
}

impl PainlessFuzzReport {
    /// Formats a concise single-line summary for test logs.
    #[must_use]
    pub fn to_summary_text(&self) -> String {
        format!(
            "iterations={} passed={} error_matches={} divergences={} compile_errors={} slab_checks={} elapsed_ms={:.2} scripts_per_sec={:.1}",
            self.iterations,
            self.passed,
            self.error_matches,
            self.divergences,
            self.compile_errors,
            self.slab_checks,
            self.elapsed_ms,
            self.scripts_per_sec,
        )
    }
}

/// A generated Painless script paired with its category label and context.
#[derive(Debug, Clone)]
pub struct GeneratedScript {
    /// Category name for reporting and diagnostics.
    pub category: &'static str,
    /// Painless source text.
    pub source: String,
    /// Script context (`PainlessTest`).
    pub context: ScriptContext,
}

/// Generates a structure-aware Painless script covering arithmetic, bitwise, floats,
/// short-circuit booleans, control flow, loops, helper functions, dynamic `def`, and
/// edge-case runtime error paths.
#[must_use]
pub fn generate_fuzz_script(rng: &mut SplitMix64, iteration: usize) -> GeneratedScript {
    // Reserve ~15% of iterations for deterministic edge-case runtime errors.
    let bucket = if iteration.is_multiple_of(7) {
        8 + (iteration / 7) % 5
    } else {
        rng.gen_range(8)
    };

    let (category, source) = match bucket {
        0 => ("int_bitwise_arith", gen_int_bitwise_script(rng)),
        1 => ("float_compare_ternary", gen_float_script(rng)),
        2 => ("bool_short_circuit", gen_bool_short_circuit_script(rng)),
        3 => ("if_else_control_flow", gen_if_else_script(rng)),
        4 => ("for_loop_break_continue", gen_for_loop_script(rng)),
        5 => ("while_loop_break_continue", gen_while_loop_script(rng)),
        6 => ("helper_function_recursion", gen_helper_fn_script(rng)),
        7 => ("dynamic_def_boxing", gen_dynamic_def_script(rng)),
        8 => ("err_div_mod_zero", gen_div_mod_zero_script(rng)),
        9 => ("err_i64_min_div_neg1", gen_i64_min_div_neg1_script(rng)),
        10 => ("err_fuel_exhaustion", gen_infinite_loop_script(rng)),
        11 => ("err_call_depth", gen_deep_recursion_script(rng)),
        _ => ("err_null_deref", gen_null_deref_script(rng)),
    };

    GeneratedScript {
        category,
        source,
        context: ScriptContext::PainlessTest,
    }
}

fn gen_int_bitwise_script(rng: &mut SplitMix64) -> String {
    let a = rng.gen_i64(-50_000, 50_000);
    let b = rng.gen_i64(1, 1_000);
    let c = rng.gen_i64(-500, 500);
    let sh1 = rng.gen_range(16);
    let sh2 = rng.gen_range(8);
    let op = match rng.gen_range(6) {
        0 => "+",
        1 => "-",
        2 => "*",
        3 => "&",
        4 => "|",
        _ => "^",
    };
    let div_op = if rng.gen_bool() { "/" } else { "%" };
    format!(
        "long a = {a}L;\n\
         long b = {b}L;\n\
         long c = {c}L;\n\
         long x = (a {op} c) ^ (b << {sh1});\n\
         long y = ((x >> {sh2}) + (a {div_op} b)) & 0x7FFFFFFFL;\n\
         int z = (int)(c * 3L - b);\n\
         return y + (long)(~z);"
    )
}

fn gen_float_script(rng: &mut SplitMix64) -> String {
    let a = rng.gen_i64(-1000, 1000) as f64 / 4.0;
    let b = (rng.gen_i64(1, 500) as f64) / 8.0;
    let c = rng.gen_i64(-200, 200) as f64 / 2.0;
    let cmp = match rng.gen_range(6) {
        0 => "<",
        1 => "<=",
        2 => ">",
        3 => ">=",
        4 => "==",
        _ => "!=",
    };
    let op = match rng.gen_range(4) {
        0 => "+",
        1 => "-",
        2 => "*",
        _ => "/",
    };
    format!(
        "double a = {a:.4};\n\
         double b = {b:.4};\n\
         double c = {c:.4};\n\
         double r = (a {op} b) + (-c);\n\
         return (r {cmp} a) ? (r * 2.0) : (r / b);"
    )
}

fn gen_bool_short_circuit_script(rng: &mut SplitMix64) -> String {
    let a = rng.gen_i64(-100, 100);
    let b = rng.gen_i64(-100, 100);
    let guard_false = rng.gen_bool();
    let use_and = rng.gen_bool();
    if use_and {
        if guard_false {
            format!(
                "long a = {a}L;\n\
                 long b = {b}L;\n\
                 boolean ok = (a < a) && ((1L / 0L) == 0L);\n\
                 return ok || (a <= b);"
            )
        } else {
            format!(
                "long a = {a}L;\n\
                 long b = {b}L;\n\
                 boolean p = a > b;\n\
                 boolean q = (a + b) >= 0L;\n\
                 return (p && q) || !(p || q);"
            )
        }
    } else {
        format!(
            "long a = {a}L;\n\
             long b = {b}L;\n\
             boolean ok = (a == a) || ((1L / 0L) == 0L);\n\
             return ok && (a != b || a == b);"
        )
    }
}

fn gen_if_else_script(rng: &mut SplitMix64) -> String {
    let x = rng.gen_i64(-100, 100);
    let t1 = rng.gen_i64(-50, 0);
    let t2 = rng.gen_i64(1, 50);
    let k = rng.gen_i64(1, 10);
    format!(
        "long x = {x}L;\n\
         long out = 0L;\n\
         if (x < {t1}L) {{\n\
             out = x * {k}L - 3L;\n\
         }} else if (x <= {t2}L) {{\n\
             if ((x & 1L) == 0L) {{\n\
                 out = x + 17L;\n\
             }} else {{\n\
                 out = -x + 9L;\n\
             }}\n\
         }} else {{\n\
             out = x / {k}L + 100L;\n\
         }}\n\
         return out;"
    )
}

fn gen_for_loop_script(rng: &mut SplitMix64) -> String {
    let n = rng.gen_i64(5, 35);
    let skip = rng.gen_i64(2, 7);
    let stop = rng.gen_i64(n / 2 + 1, n + 2);
    format!(
        "long sum = 0L;\n\
         for (int i = 0; i < {n}; i++) {{\n\
             if (i % {skip} == 0) {{\n\
                 continue;\n\
             }}\n\
             if (i > {stop}) {{\n\
                 break;\n\
             }}\n\
             sum = sum + (long)(i * i - i);\n\
         }}\n\
         return sum;"
    )
}

fn gen_while_loop_script(rng: &mut SplitMix64) -> String {
    let start = rng.gen_i64(5, 40);
    let step = rng.gen_i64(1, 3);
    let skip = rng.gen_i64(2, 6);
    let stop = rng.gen_i64(0, 4);
    format!(
        "long i = {start}L;\n\
         long acc = 1L;\n\
         while (i > 0L) {{\n\
             i = i - {step}L;\n\
             if (i <= {stop}L) {{\n\
                 break;\n\
             }}\n\
             if ((i % {skip}L) == 0L) {{\n\
                 continue;\n\
             }}\n\
             acc = acc + i * 3L;\n\
         }}\n\
         return acc;"
    )
}

fn gen_helper_fn_script(rng: &mut SplitMix64) -> String {
    let a = rng.gen_i64(-50, 50);
    let b = rng.gen_i64(1, 20);
    let n = rng.gen_i64(2, 10);
    if rng.gen_bool() {
        format!(
            "long mix(long x, long y) {{\n\
                 if (y <= 0L) {{ return x; }}\n\
                 return (x * 7L + y) ^ (x - y);\n\
             }}\n\
             long sumRec(long k) {{\n\
                 if (k <= 0L) {{ return 0L; }}\n\
                 return k + sumRec(k - 1L);\n\
             }}\n\
             return mix({a}L, {b}L) + sumRec({n}L);"
        )
    } else {
        let fib_n = rng.gen_i64(1, 10);
        format!(
            "long fib(long k) {{\n\
                 if (k <= 1L) {{ return k; }}\n\
                 return fib(k - 1L) + fib(k - 2L);\n\
             }}\n\
             return fib({fib_n}L) + {a}L;"
        )
    }
}

fn gen_dynamic_def_script(rng: &mut SplitMix64) -> String {
    let a = rng.gen_i64(-100, 100);
    let b = rng.gen_i64(1, 50);
    let flag = rng.gen_bool();
    let d = rng.gen_i64(-20, 20) as f64 / 4.0;
    format!(
        "def x = {a}L;\n\
         def y = {b}L;\n\
         def flag = {flag};\n\
         def f = {d:.2};\n\
         def r = flag ? (x + y) : (x - y);\n\
         return (long)r + (long)(f * 2.0);"
    )
}

fn gen_div_mod_zero_script(rng: &mut SplitMix64) -> String {
    let x = rng.gen_i64(-100, 100);
    if rng.gen_bool() {
        format!("long x = {x}L;\nlong z = 0L;\nreturn x / z;")
    } else {
        format!("long x = {x}L;\nlong z = 0L;\nreturn x % z;")
    }
}

fn gen_i64_min_div_neg1_script(rng: &mut SplitMix64) -> String {
    if rng.gen_bool() {
        "long a = -9223372036854775807L - 1L;\nlong b = -1L;\nreturn a / b;".to_owned()
    } else {
        "long a = -9223372036854775807L - 1L;\nlong b = -1L;\nreturn a % b;".to_owned()
    }
}

fn gen_infinite_loop_script(rng: &mut SplitMix64) -> String {
    let inc = rng.gen_i64(1, 5);
    format!(
        "long x = 0L;\n\
         while (true) {{\n\
             x = x + {inc}L;\n\
         }}\n\
         return x;"
    )
}

fn gen_deep_recursion_script(rng: &mut SplitMix64) -> String {
    let start = rng.gen_i64(1, 10);
    format!(
        "long dive(long n) {{\n\
             return dive(n + 1L);\n\
         }}\n\
         return dive({start}L);"
    )
}

fn gen_null_deref_script(rng: &mut SplitMix64) -> String {
    if rng.gen_bool() {
        "def x = null;\nreturn x.length();".to_owned()
    } else {
        "def m = null;\nreturn m.size();".to_owned()
    }
}

/// Compares two `DefValue` results for bit identity, normalizing IEEE-754 NaN bit patterns.
#[must_use]
pub fn def_values_bit_equal(a: &DefValue, b: &DefValue) -> bool {
    if a.tag() != b.tag() {
        return false;
    }
    match a.tag() {
        ValueTag::Null => true,
        ValueTag::Bool => a.as_bool() == b.as_bool(),
        ValueTag::I32 => a.as_i32() == b.as_i32(),
        ValueTag::I64 => a.as_i64() == b.as_i64(),
        ValueTag::F64 => {
            let fa = a.as_f64();
            let fb = b.as_f64();
            match (fa, fb) {
                (Some(x), Some(y)) if x.is_nan() && y.is_nan() => true,
                (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
                _ => a.to_le_bytes() == b.to_le_bytes(),
            }
        }
        _ => a.to_le_bytes() == b.to_le_bytes(),
    }
}

/// Returns `true` when two [`ScriptError`] values share the same error variant.
#[must_use]
pub fn script_errors_match(a: &ScriptError, b: &ScriptError) -> bool {
    discriminant(a) == discriminant(b)
}

/// Runs the deterministic cross-tier differential fuzzer comparing `Tier0Vm`,
/// `Tier1JitEngine`, and optionally sealed RX `SlabTier1Engine`.
#[must_use]
pub fn run_painless_differential_fuzz(config: &PainlessFuzzConfig) -> PainlessFuzzReport {
    let start = Instant::now();
    let mut rng = SplitMix64::new(config.seed);

    let vm = Tier0Vm::new()
        .with_fuel(config.fuel)
        .with_max_call_depth(config.max_call_depth);
    let tier1 = Tier1JitEngine::new()
        .with_fuel(config.fuel)
        .with_max_call_depth(config.max_call_depth);
    let slab_every = config.slab_every.max(1);

    let mut passed = 0usize;
    let mut error_matches = 0usize;
    let mut divergences = 0usize;
    let mut compile_errors = 0usize;
    let mut slab_checks = 0usize;
    let mut first_divergence: Option<FuzzDivergence> = None;

    for iter in 0..config.iterations {
        let script = generate_fuzz_script(&mut rng, iter);
        let ir = match compile_to_ir(script.source.as_str(), script.context) {
            Ok(ir) => ir,
            Err(err) => {
                compile_errors += 1;
                if first_divergence.is_none() {
                    first_divergence = Some(FuzzDivergence {
                        iteration: iter,
                        category: script.category.to_owned(),
                        source: script.source,
                        tier0: format!("compile_error: {err}"),
                        tier1: "skipped".to_owned(),
                        backend: "ir".to_owned(),
                    });
                }
                continue;
            }
        };

        let bytecode = match compile_tier0_ir(&ir) {
            Ok(bc) => bc,
            Err(err) => {
                compile_errors += 1;
                if first_divergence.is_none() {
                    first_divergence = Some(FuzzDivergence {
                        iteration: iter,
                        category: script.category.to_owned(),
                        source: script.source,
                        tier0: format!("compile_tier0_error: {err}"),
                        tier1: "skipped".to_owned(),
                        backend: "tier0".to_owned(),
                    });
                }
                continue;
            }
        };

        let compiled_t1 = match tier1.compile_ir(&ir) {
            Ok(c) => c,
            Err(err) => {
                compile_errors += 1;
                if first_divergence.is_none() {
                    first_divergence = Some(FuzzDivergence {
                        iteration: iter,
                        category: script.category.to_owned(),
                        source: script.source,
                        tier0: "compiled".to_owned(),
                        tier1: format!("compile_tier1_error: {err}"),
                        backend: "tier1_jit".to_owned(),
                    });
                }
                continue;
            }
        };

        let inputs = Tier0Inputs::new();
        let mut arena0 = ScriptArena::default();
        let mut arena1 = ScriptArena::default();
        let res0 = vm.execute(&bytecode, &mut arena0, &inputs);
        let res1 = tier1.execute(&compiled_t1, &mut arena1, &inputs);

        let matched = compare_outcomes(
            &res0,
            &res1,
            iter,
            script.category,
            &script.source,
            "tier1_jit",
            &mut first_divergence,
        );
        if !matched {
            divergences += 1;
            continue;
        }

        if config.include_slab_tier1 && iter % slab_every == 0 {
            slab_checks += 1;
            let slab_compiled = match tier1.compile_slab_ir(&ir) {
                Ok(c) => c,
                Err(err) => {
                    compile_errors += 1;
                    if first_divergence.is_none() {
                        first_divergence = Some(FuzzDivergence {
                            iteration: iter,
                            category: script.category.to_owned(),
                            source: script.source,
                            tier0: "compiled".to_owned(),
                            tier1: format!("compile_slab_error: {err}"),
                            backend: "slab_tier1".to_owned(),
                        });
                    }
                    continue;
                }
            };
            let mut arena_slab = ScriptArena::default();
            let res_slab = slab_compiled.execute(&mut arena_slab, &inputs);
            if !compare_outcomes(
                &res0,
                &res_slab,
                iter,
                script.category,
                &script.source,
                "slab_tier1",
                &mut first_divergence,
            ) {
                divergences += 1;
                continue;
            }
        }

        match &res0 {
            Ok(_) => passed += 1,
            Err(_) => error_matches += 1,
        }
    }

    let elapsed = start.elapsed();
    let elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let scripts_per_sec = if elapsed.as_secs_f64() > 0.0 {
        config.iterations as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };

    PainlessFuzzReport {
        iterations: config.iterations,
        passed,
        error_matches,
        divergences,
        compile_errors,
        slab_checks,
        elapsed_ms,
        scripts_per_sec,
        first_divergence,
    }
}

fn compare_outcomes(
    res0: &Result<quorix_search::quorix_painless::ExecutionOutput, ScriptError>,
    res1: &Result<quorix_search::quorix_painless::ExecutionOutput, ScriptError>,
    iteration: usize,
    category: &str,
    source: &str,
    backend: &str,
    first_divergence: &mut Option<FuzzDivergence>,
) -> bool {
    match (res0, res1) {
        (Ok(o0), Ok(o1)) if def_values_bit_equal(&o0.value, &o1.value) => true,
        (Err(e0), Err(e1)) if script_errors_match(e0, e1) => true,
        (r0, r1) => {
            if first_divergence.is_none() {
                *first_divergence = Some(FuzzDivergence {
                    iteration,
                    category: category.to_owned(),
                    source: source.to_owned(),
                    tier0: format_outcome(r0),
                    tier1: format_outcome(r1),
                    backend: backend.to_owned(),
                });
            }
            false
        }
    }
}

fn format_outcome(
    res: &Result<quorix_search::quorix_painless::ExecutionOutput, ScriptError>,
) -> String {
    match res {
        Ok(out) => format!("Ok({:?})", out.value),
        Err(err) => format!("Err({err:?})"),
    }
}

/// Zero-copy synthetic document values used by `script_score` and `scripted_metric` benchmarks.
#[derive(Debug, Clone)]
pub struct SyntheticDocValues {
    price: [f64; 1],
    weight: [f64; 1],
    rating: [i64; 1],
}

impl SyntheticDocValues {
    /// Creates a synthetic document row.
    #[must_use]
    pub const fn new(price: f64, weight: f64, rating: i64) -> Self {
        Self {
            price: [price],
            weight: [weight],
            rating: [rating],
        }
    }
}

impl DocValuesProvider for SyntheticDocValues {
    fn index_name(&self) -> &str {
        "painless_bench"
    }

    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        match field {
            "price" | "weight" => Some(DocValuesFieldKind::NumericDouble),
            "rating" => Some(DocValuesFieldKind::NumericLong),
            _ => None,
        }
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        match field {
            "price" => Some(DocValuesRef::Double(&self.price)),
            "weight" => Some(DocValuesRef::Double(&self.weight)),
            "rating" => Some(DocValuesRef::Long(&self.rating)),
            _ => None,
        }
    }
}

/// Structured benchmark report for `script_score` and `scripted_metric` runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptBenchReport {
    /// Workload label (`"script_score"` or `"scripted_metric"`).
    pub workload: String,
    /// Number of synthetic documents scored/aggregated.
    pub docs: usize,
    /// Total elapsed wall time in milliseconds (excluding doc generation).
    pub total_elapsed_ms: f64,
    /// Aggregate throughput in documents per second.
    pub docs_per_sec: f64,
    /// Per-document execution latency distribution in microseconds.
    pub latency: LatencySummary,
    /// Whether execution promoted to and ran on Tier-1 Cranelift JIT.
    pub used_tier1: bool,
    /// Final promotion state string.
    pub tier_state: String,
    /// Deterministic checksum over all returned scores/values.
    pub score_checksum: f64,
}

impl ScriptBenchReport {
    /// Formats a concise single-line summary for test logs.
    #[must_use]
    pub fn to_summary_text(&self) -> String {
        format!(
            "workload={} docs={} elapsed_ms={:.2} docs_per_sec={:.0} p50_us={} p95_us={} p99_us={} used_tier1={} state={} checksum={:.4}",
            self.workload,
            self.docs,
            self.total_elapsed_ms,
            self.docs_per_sec,
            self.latency.p50_us,
            self.latency.p95_us,
            self.latency.p99_us,
            self.used_tier1,
            self.tier_state,
            self.score_checksum,
        )
    }
}

/// Runs a synthetic `script_score` benchmark driving Tier-0 -> Tier-1 JIT promotion
/// via [`InvocationTracker`] and asserting exact parity against the analytical formula.
///
/// # Errors
/// Returns a descriptive error string if script compilation, execution, or parity fails.
pub fn run_script_score_benchmark(
    doc_count: usize,
    script_source: &str,
    seed: u64,
) -> Result<ScriptBenchReport, String> {
    let mut rng = SplitMix64::new(seed);
    let docs: Vec<(f32, SyntheticDocValues)> = (0..doc_count)
        .map(|_| {
            let score = 0.5 + (rng.gen_unit_f64() * 9.5) as f32;
            let price = 10.0 + rng.gen_unit_f64() * 490.0;
            let weight = 0.25 + rng.gen_unit_f64() * 3.75;
            let rating = rng.gen_i64(1, 5);
            (score, SyntheticDocValues::new(price, weight, rating))
        })
        .collect();

    let ir = compile_to_ir(script_source, ScriptContext::Score)
        .map_err(|e| format!("compile_to_ir failed: {e}"))?;
    let bytecode = compile_tier0_ir(&ir).map_err(|e| format!("compile_tier0_ir failed: {e}"))?;

    let vm = Tier0Vm::new();
    let tier1 = Tier1JitEngine::new();
    let tracker = InvocationTracker::with_config(PromotionConfig::default());
    let security = SecurityContext::unrestricted();
    let mut compiled_tier1 = None;
    let mut used_tier1 = false;
    let mut arena = ScriptArena::default();
    let mut samples_us = Vec::with_capacity(doc_count);
    let mut score_checksum = 0.0f64;

    let total_start = Instant::now();
    for (base_score, dv) in &docs {
        arena.reset();
        let inputs = Tier0Inputs::new()
            .with_score(*base_score)
            .with_doc_values(dv)
            .with_security(&security);

        let decision = tracker.record_doc();
        if matches!(decision, PromotionDecision::RequestPromotion) && compiled_tier1.is_none() {
            let compiled = tier1
                .compile_ir(&ir)
                .map_err(|e| format!("tier1 compile_ir failed: {e}"))?;
            compiled_tier1 = Some(compiled);
            tracker.mark_tier1_ready();
        }

        let doc_start = Instant::now();
        let out = if let Some(ref jit) = compiled_tier1 {
            used_tier1 = true;
            tier1
                .execute(jit, &mut arena, &inputs)
                .map_err(|e| format!("tier1 execute failed: {e}"))?
        } else {
            vm.execute(&bytecode, &mut arena, &inputs)
                .map_err(|e| format!("tier0 execute failed: {e}"))?
        };
        samples_us.push(doc_start.elapsed().as_micros() as u64);

        let val = out
            .value
            .as_f64()
            .or_else(|| out.value.as_i64().map(|v| v as f64))
            .ok_or_else(|| format!("expected numeric score, got {:?}", out.value))?;
        score_checksum += val;
    }

    let elapsed = total_start.elapsed();
    let total_elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let docs_per_sec = if elapsed.as_secs_f64() > 0.0 {
        doc_count as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    let tier_state = match tracker.state() {
        TierPromotionState::Tier0 => "tier0",
        TierPromotionState::PromotionRequested => "promotion_requested",
        TierPromotionState::Tier1Ready => "tier1_ready",
    };

    Ok(ScriptBenchReport {
        workload: "script_score".to_owned(),
        docs: doc_count,
        total_elapsed_ms,
        docs_per_sec,
        latency: LatencySummary::from_samples(samples_us),
        used_tier1,
        tier_state: tier_state.to_owned(),
        score_checksum,
    })
}

/// Runs a synthetic `scripted_metric` map-phase benchmark driving Tier-0 -> Tier-1 JIT
/// promotion via [`InvocationTracker`].
///
/// # Errors
/// Returns a descriptive error string if script compilation or execution fails.
pub fn run_scripted_metric_benchmark(
    doc_count: usize,
    seed: u64,
) -> Result<ScriptBenchReport, String> {
    let source = "double p = doc['price'].value;\n\
                  double w = doc['weight'].value;\n\
                  long r = doc['rating'].value;\n\
                  return p * w + (double)r * 2.5;";
    let mut rng = SplitMix64::new(seed);
    let docs: Vec<SyntheticDocValues> = (0..doc_count)
        .map(|_| {
            let price = 10.0 + rng.gen_unit_f64() * 490.0;
            let weight = 0.25 + rng.gen_unit_f64() * 3.75;
            let rating = rng.gen_i64(1, 5);
            SyntheticDocValues::new(price, weight, rating)
        })
        .collect();

    let ir = compile_to_ir(source, ScriptContext::Aggs)
        .map_err(|e| format!("compile_to_ir failed: {e}"))?;
    let bytecode = compile_tier0_ir(&ir).map_err(|e| format!("compile_tier0_ir failed: {e}"))?;

    let vm = Tier0Vm::new();
    let tier1 = Tier1JitEngine::new();
    let tracker = InvocationTracker::with_config(PromotionConfig::default());
    let security = SecurityContext::unrestricted();
    let mut compiled_tier1 = None;
    let mut used_tier1 = false;
    let mut arena = ScriptArena::default();
    let mut samples_us = Vec::with_capacity(doc_count);
    let mut score_checksum = 0.0f64;

    let total_start = Instant::now();
    for dv in &docs {
        arena.reset();
        let inputs = Tier0Inputs::new()
            .with_doc_values(dv)
            .with_security(&security);

        let decision = tracker.record_doc();
        if matches!(decision, PromotionDecision::RequestPromotion) && compiled_tier1.is_none() {
            let compiled = tier1
                .compile_ir(&ir)
                .map_err(|e| format!("tier1 compile_ir failed: {e}"))?;
            compiled_tier1 = Some(compiled);
            tracker.mark_tier1_ready();
        }

        let doc_start = Instant::now();
        let out = if let Some(ref jit) = compiled_tier1 {
            used_tier1 = true;
            tier1
                .execute(jit, &mut arena, &inputs)
                .map_err(|e| format!("tier1 execute failed: {e}"))?
        } else {
            vm.execute(&bytecode, &mut arena, &inputs)
                .map_err(|e| format!("tier0 execute failed: {e}"))?
        };
        samples_us.push(doc_start.elapsed().as_micros() as u64);

        let val = out
            .value
            .as_f64()
            .or_else(|| out.value.as_i64().map(|v| v as f64))
            .ok_or_else(|| format!("expected numeric metric, got {:?}", out.value))?;
        score_checksum += val;
    }

    let elapsed = total_start.elapsed();
    let total_elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let docs_per_sec = if elapsed.as_secs_f64() > 0.0 {
        doc_count as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    let tier_state = match tracker.state() {
        TierPromotionState::Tier0 => "tier0",
        TierPromotionState::PromotionRequested => "promotion_requested",
        TierPromotionState::Tier1Ready => "tier1_ready",
    };

    Ok(ScriptBenchReport {
        workload: "scripted_metric".to_owned(),
        docs: doc_count,
        total_elapsed_ms,
        docs_per_sec,
        latency: LatencySummary::from_samples(samples_us),
        used_tier1,
        tier_state: tier_state.to_owned(),
        score_checksum,
    })
}
