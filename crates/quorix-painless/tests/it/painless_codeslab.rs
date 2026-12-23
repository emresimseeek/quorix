//! Sealed RX `CodeSlab` allocator, relocation-safe compaction, ceiling
//! enforcement, and Tier-0 bit-for-bit parity tests.

use std::sync::{Arc, Barrier};

use quorix_common::SecurityContext;
use quorix_painless::{
    CodeSlabConfig, CodeSlabError, CompiledClifModule, DefValue, DocValuesFieldKind,
    DocValuesProvider, DocValuesRef, GeoPoint, ScriptArena, ScriptContext, ScriptError,
    SlabTier1Engine, Tier0Inputs, Tier0Vm, ValueTag, compile_clif_module_for_host, compile_tier0,
    compile_to_ir,
};

fn assert_values_equal(
    source: &str,
    arena0: &ScriptArena,
    out0: &quorix_painless::ExecutionOutput,
    arena1: &ScriptArena,
    out1: &quorix_painless::ExecutionOutput,
) {
    if out0.value.tag == ValueTag::Str as u64 {
        let h0 = out0.value.as_chunk_ref().expect("tier0 string handle");
        let h1 = out1.value.as_chunk_ref().expect("slab string handle");
        assert_eq!(
            out0.value.tag, out1.value.tag,
            "tag mismatch for `{source}`"
        );
        assert_eq!(
            arena0.get_str(h0),
            arena1.get_str(h1),
            "string mismatch for `{source}`"
        );
    } else {
        assert_eq!(
            (out0.value.tag, out0.value.payload),
            (out1.value.tag, out1.value.payload),
            "value mismatch for `{source}`\ntier0={out0:?}\nslab={out1:?}"
        );
    }
    assert_eq!(
        out0.fuel_remaining, out1.fuel_remaining,
        "fuel mismatch for `{source}`"
    );
    let emitted0: Vec<_> = out0.emitted.iter().map(|v| (v.tag, v.payload)).collect();
    let emitted1: Vec<_> = out1.emitted.iter().map(|v| (v.tag, v.payload)).collect();
    assert_eq!(emitted0, emitted1, "emitted mismatch for `{source}`");
}

fn assert_slab_parity_with_inputs(
    engine: &SlabTier1Engine,
    source: &str,
    context: ScriptContext,
    inputs: &Tier0Inputs<'_>,
) {
    let tier0 = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("tier0 compile failed for `{source}`: {err}"));
    let script = engine
        .compile(source, context)
        .unwrap_or_else(|err| panic!("slab compile failed for `{source}`: {err}"));
    assert_eq!(script.machine_trap_records(), 0);
    assert_eq!(script.context(), context);
    assert_ne!(script.entry_address(), 0);
    let slab = script.slab().expect("live slab handle");
    assert!(slab.is_sealed(), "slab must be sealed RX before execution");
    assert_eq!(slab.base_address() % quorix_painless::page_size(), 0);

    let mut arena0 = ScriptArena::with_default_limits();
    let out0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, inputs)
        .unwrap_or_else(|err| panic!("tier0 execution failed for `{source}`: {err}"));
    let mut arena1 = ScriptArena::with_default_limits();
    let out1 = engine
        .execute(&script, &mut arena1, inputs)
        .unwrap_or_else(|err| panic!("slab execution failed for `{source}`: {err}"));
    assert_values_equal(source, &arena0, &out0, &arena1, &out1);
}

fn assert_slab_parity(engine: &SlabTier1Engine, source: &str) {
    assert_slab_parity_with_inputs(
        engine,
        source,
        ScriptContext::PainlessTest,
        &Tier0Inputs::default(),
    );
}

fn assert_slab_error_parity(
    engine: &SlabTier1Engine,
    vm: Tier0Vm,
    source: &str,
    context: ScriptContext,
) -> ScriptError {
    let tier0 = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("tier0 compile failed for `{source}`: {err}"));
    let script = engine
        .compile(source, context)
        .unwrap_or_else(|err| panic!("slab compile failed for `{source}`: {err}"));
    assert_eq!(script.machine_trap_records(), 0);
    let mut arena0 = ScriptArena::with_default_limits();
    let err0 = vm
        .execute(&tier0, &mut arena0, &Tier0Inputs::default())
        .expect_err("tier0 should fail");
    let mut arena1 = ScriptArena::with_default_limits();
    let err1 = script
        .execute(&mut arena1, &Tier0Inputs::default())
        .expect_err("slab script should fail");
    assert_eq!(err0, err1, "error mismatch for `{source}`");
    err1
}

#[test]
fn sealed_slab_parity_arithmetic_loops_functions_recursion_floats_def() {
    let engine = SlabTier1Engine::new();
    let scripts = [
        "return 1 + 2 * 3;",
        "return 5 / 2;",
        "return 7 % 4;",
        "return (5 & 3) | (1 << 4);",
        "return 5000000000L + 2L;",
        "return 1.5 + 2.25 * 2.0;",
        "return 3.141592653589793 + 2.718281828459045;",
        "return Math.PI;",
        "return Math.E + Math.sqrt(2.0);",
        "double half(double d) { return d / 2.0; } return half(9.0);",
        "float f = 1.25f; double d = f; return d;",
        "return 1.0 / 0.0;",
        "int sum = 0; for (int i = 0; i < 5; i++) { sum += i; } return sum;",
        "int i = 0; while (i < 4) { i++; } return i;",
        "int s = 0; for (int i = 0; i < 10; i++) { if (i % 2 == 0) continue; if (i > 7) break; s += i; } return s;",
        "int add(int a, int b) { return a + b; } return add(2, 3);",
        "int fact(int n) { if (n <= 1) return 1; return n * fact(n - 1); } return fact(6);",
        "int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } return fib(10);",
        "String twice(String s) { return s + s; } return twice('ab');",
        "def choose(boolean b, int a, long c) { if (b) return a; return c; } return choose(false, 1, 5000000000L);",
        "def x = 1 + 2; def y = x + 10; return y;",
        "def a = 1; def b = 'x'; return a + b;",
        "def x = 10L; def y = 3; return x / y;",
        "def x = 10.5; def y = 2; return x / y;",
        "def x = null; return x ?: 42;",
        "List l = [1, 2, 3]; l.add(4); return l.size() * 10 + l.get(2);",
        "Map m = ['a': 1, 'b': 2]; return m['a'] + m['b'];",
        "return 'héllo'.length();",
        "return 'abc'.substring(1, 3);",
    ];
    for source in scripts {
        assert_slab_parity(&engine, source);
    }
    assert!(engine.stats().total_mapped_bytes > 0);
    assert_eq!(engine.stats().dead_code_bytes, 0);
}

#[test]
fn sealed_slab_params_and_doc_values_parity() {
    let engine = SlabTier1Engine::new();
    let provider = MockDocValues::new();
    let security = SecurityContext::unrestricted();
    let inputs = Tier0Inputs::new()
        .with_doc_values(&provider)
        .with_security(&security)
        .with_score(2.5);
    for source in [
        "return doc['likes'].value * 2;",
        "return doc['likes'].size() + doc['missing'].size();",
        "return doc['price'].value + doc['counts'].value + _score;",
        "return doc['likes'].values.size();",
        "return doc['location'].getLat();",
    ] {
        assert_slab_parity_with_inputs(&engine, source, ScriptContext::Score, &inputs);
    }
    assert_slab_parity_with_inputs(
        &engine,
        "return doc['name'].value + '-' + doc['active'].value;",
        ScriptContext::Field,
        &inputs,
    );

    let source = "return params.factor * params['base'] + params.offset;";
    let tier0 = compile_tier0(source, ScriptContext::Score).expect("tier0 params compile");
    let script = engine
        .compile(source, ScriptContext::Score)
        .expect("slab params compile");
    let mut arena0 = ScriptArena::with_default_limits();
    let params0 = build_params(
        &mut arena0,
        &[
            ("factor", DefValue::from_i64(3)),
            ("base", DefValue::from_i64(4)),
            ("offset", DefValue::from_i64(2)),
        ],
    );
    let inputs0 = Tier0Inputs::new().with_params(params0);
    let out0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, &inputs0)
        .expect("tier0 params execute");
    let mut arena1 = ScriptArena::with_default_limits();
    let params1 = build_params(
        &mut arena1,
        &[
            ("factor", DefValue::from_i64(3)),
            ("base", DefValue::from_i64(4)),
            ("offset", DefValue::from_i64(2)),
        ],
    );
    let inputs1 = Tier0Inputs::new().with_params(params1);
    let out1 = engine
        .execute(&script, &mut arena1, &inputs1)
        .expect("slab params execute");
    assert_eq!(
        (out0.value.tag, out0.value.payload),
        (out1.value.tag, out1.value.payload)
    );
    assert_eq!(out1.value.as_i64(), Some(14));
    assert_eq!(out0.fuel_remaining, out1.fuel_remaining);
}

#[test]
fn sealed_slab_zero_trap_error_exits_parity() {
    let engine = SlabTier1Engine::new();
    assert_eq!(
        assert_slab_error_parity(
            &engine,
            Tier0Vm::new(),
            "int x = 0; return 1 / x;",
            ScriptContext::PainlessTest
        ),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        assert_slab_error_parity(
            &engine,
            Tier0Vm::new(),
            "def x = null; return x.length();",
            ScriptContext::PainlessTest
        ),
        ScriptError::NullPointer
    );
    assert_eq!(
        assert_slab_error_parity(
            &engine,
            Tier0Vm::new(),
            "List l = [1]; return l.get(5);",
            ScriptContext::PainlessTest
        ),
        ScriptError::IndexOutOfBounds
    );
    assert_eq!(
        assert_slab_error_parity(
            &engine,
            Tier0Vm::new().with_fuel(127).with_max_call_depth(128),
            "while (true) { int x = 1; }",
            ScriptContext::PainlessTest
        ),
        ScriptError::FuelExhausted
    );
    let bounded = SlabTier1Engine::new()
        .with_fuel(100_000)
        .with_max_call_depth(128);
    assert_eq!(
        assert_slab_error_parity(
            &bounded,
            Tier0Vm::new().with_fuel(100_000).with_max_call_depth(128),
            "int f(int n) { return f(n + 1); } return f(0);",
            ScriptContext::PainlessTest
        ),
        ScriptError::CallDepthExceeded
    );
}

#[test]
fn sealed_slab_compaction_relinks_survivors_and_unmaps_old_slab() {
    let config = CodeSlabConfig::new()
        .with_slab_bytes(64 * 1024)
        .with_max_bytes(4 * 1024 * 1024)
        .with_compaction_threshold(0.5);
    let engine = SlabTier1Engine::with_config(config);
    let manager = engine.manager_arc();

    let mut scripts = Vec::new();
    for i in 0..8 {
        let source = format!("return {i};");
        let script = engine
            .compile(source.as_str(), ScriptContext::PainlessTest)
            .expect("compile compaction script");
        assert_eq!(
            script
                .execute(
                    &mut ScriptArena::with_default_limits(),
                    &Tier0Inputs::default()
                )
                .expect("execute initial")
                .value
                .as_i64(),
            Some(i)
        );
        scripts.push(script);
    }
    let original_slab = scripts[0].slab().expect("initial slab");
    let original_base = original_slab.base_address();
    let original_len = original_slab.len();
    drop(original_slab);
    for script in &scripts {
        assert_eq!(
            script.slab().expect("same slab").base_address(),
            original_base
        );
    }
    let initial_stats = manager.stats();
    assert_eq!(initial_stats.active_slabs, 1);
    assert_eq!(initial_stats.total_mapped_bytes, original_len);

    // Remove five of eight scripts: dead bytes cross the 50% compaction
    // threshold, relinking scripts 5..7 into a fresh sealed slab.
    let mut removed_ids = Vec::new();
    for script in scripts.iter().take(5) {
        let id = script.script_id();
        removed_ids.push(id);
        assert!(manager.remove_script(id));
    }
    let after_remove = manager.stats();
    assert!(
        after_remove.compactions_run >= 1,
        "compaction should have run"
    );
    assert!(
        after_remove.slabs_unmapped >= 1,
        "old slab should be unmapped"
    );
    assert_eq!(after_remove.active_slabs, 1);
    assert_eq!(after_remove.total_mapped_bytes, original_len);
    assert_eq!(after_remove.dead_code_bytes, 0);
    assert!(after_remove.live_code_bytes > 0);

    let new_base = scripts[5].slab().expect("relinked slab").base_address();
    assert_ne!(
        new_base, original_base,
        "survivors must move to a fresh slab"
    );
    for script in scripts.iter().skip(5) {
        assert_eq!(
            script.slab().expect("relinked slab").base_address(),
            new_base
        );
        assert!(script.slab().expect("sealed").is_sealed());
    }
    for (i, script) in scripts.iter().skip(5).enumerate() {
        let out = script
            .execute(
                &mut ScriptArena::with_default_limits(),
                &Tier0Inputs::default(),
            )
            .expect("survivor executes after compaction");
        assert_eq!(out.value.as_i64(), Some((i + 5) as i64));
    }
    for script in scripts.iter().take(5) {
        assert!(script.is_evicted());
        assert!(!manager.contains_script(script.script_id()));
        assert!(matches!(
            script.execute(&mut ScriptArena::with_default_limits(), &Tier0Inputs::default()),
            Err(ScriptError::IllegalStateMessage(message)) if message.contains("evicted")
        ));
    }
    assert!(!removed_ids.is_empty());

    // Evict remaining survivors and verify every slab is unmapped.
    for script in scripts.iter().skip(5) {
        assert!(manager.remove_script(script.script_id()));
    }
    let final_stats = manager.stats();
    assert_eq!(final_stats.active_slabs, 0);
    assert_eq!(final_stats.total_mapped_bytes, 0);
    assert_eq!(final_stats.live_code_bytes, 0);
    assert_eq!(final_stats.dead_code_bytes, 0);
    assert!(final_stats.compactions_run >= 2);
    assert!(final_stats.slabs_unmapped >= 2);
    drop(scripts);
    drop(engine);
    let manager_stats = manager.stats();
    assert_eq!(manager_stats.active_slabs, 0);
    assert_eq!(manager_stats.total_mapped_bytes, 0);
}

#[test]
fn sealed_slab_ceiling_is_never_exceeded_under_churn() {
    let max_bytes = 64 * 1024;
    let config = CodeSlabConfig::new()
        .with_slab_bytes(32 * 1024)
        .with_max_bytes(max_bytes)
        .with_compaction_threshold(0.5);
    let manager = quorix_painless::CodeSlabManager::with_config(config);
    let module = {
        let ir = compile_to_ir(
            "int x = 1; for (int i = 0; i < 4; i++) { x += i; } return x;",
            ScriptContext::PainlessTest,
        )
        .expect("ir");
        compile_clif_module_for_host(&ir).expect("clif")
    };

    let mut live = Vec::new();
    let mut saw_rejection = false;
    for i in 0..2048u64 {
        match manager.compile_clif_module(module.clone()) {
            Ok(script) => live.push(script),
            Err(CodeSlabError::CeilingExceeded {
                required,
                max_bytes: max,
            }) => {
                assert_eq!(max, max_bytes);
                assert!(required > 0);
                saw_rejection = true;
                break;
            }
            Err(err) => panic!("unexpected compile error at iteration {i}: {err}"),
        }
        let stats = manager.stats();
        assert!(
            stats.total_mapped_bytes <= max_bytes,
            "mapped {} exceeded ceiling {max_bytes} at iteration {i}",
            stats.total_mapped_bytes
        );
    }
    assert!(saw_rejection, "must hit the configured ceiling");
    assert!(manager.stats().ceiling_rejections > 0);

    // Continuous churn while pinned at the ceiling: evict + recompile must
    // keep `total_mapped_bytes <= max_bytes` at every point.
    for i in 0..128usize {
        if !live.is_empty() {
            let index = i % live.len();
            let victim = live.remove(index);
            assert!(manager.remove_script(victim.script_id()));
        }
        match manager.compile_clif_module(module.clone()) {
            Ok(script) => live.push(script),
            Err(CodeSlabError::CeilingExceeded { .. }) => {}
            Err(err) => panic!("unexpected churn compile error at iteration {i}: {err}"),
        }
        let stats = manager.stats();
        assert!(
            stats.total_mapped_bytes <= max_bytes,
            "mapped {} exceeded ceiling {max_bytes} during churn iteration {i}",
            stats.total_mapped_bytes
        );
        assert!(stats.dead_code_bytes + stats.live_code_bytes <= stats.total_mapped_bytes);
    }
    if let Some(script) = live.last() {
        let out = script
            .execute(
                &mut ScriptArena::with_default_limits(),
                &Tier0Inputs::default(),
            )
            .expect("churn script executes");
        assert_eq!(out.value.as_i64(), Some(7));
    }
    drop(live);
    manager.clear();
    let stats = manager.stats();
    assert_eq!(stats.active_slabs, 0);
    assert_eq!(stats.total_mapped_bytes, 0);
    assert!(stats.ceiling_rejections > 0);
}

#[test]
fn sealed_slab_concurrent_compile_execute_evict_compact_stress() {
    let config = CodeSlabConfig::new()
        .with_slab_bytes(64 * 1024)
        .with_max_bytes(4 * 1024 * 1024)
        .with_compaction_threshold(0.5);
    let engine = Arc::new(SlabTier1Engine::with_config(config));
    let manager = engine.manager_arc();

    let templates: Arc<Vec<CompiledClifModule>> = Arc::new(
        ["return 11;", "return 22;", "return 33;", "return 44;"]
            .iter()
            .map(|source| {
                let ir = compile_to_ir(*source, ScriptContext::PainlessTest).expect("ir");
                compile_clif_module_for_host(&ir).expect("clif")
            })
            .collect(),
    );
    let permanent = Arc::new(
        engine
            .compile(
                "int acc = 0; for (int i = 0; i < 10; i++) { acc += i; } return acc;",
                ScriptContext::PainlessTest,
            )
            .expect("permanent compile"),
    );
    assert_eq!(
        permanent
            .execute(
                &mut ScriptArena::with_default_limits(),
                &Tier0Inputs::default()
            )
            .expect("permanent execute")
            .value
            .as_i64(),
        Some(45)
    );

    let threads = 4usize;
    let iterations_per_thread = 2_500usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::new();
    for thread_index in 0..threads {
        let engine = Arc::clone(&engine);
        let manager = Arc::clone(&manager);
        let templates = Arc::clone(&templates);
        let permanent = Arc::clone(&permanent);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            // Each action counts as one operation: 4 threads * 2500 = 10K ops.
            let mut active: Vec<(quorix_painless::CompiledSlabScript, i64)> = Vec::new();
            for iter in 0..iterations_per_thread {
                let template = &templates[(thread_index + iter) % templates.len()];
                let expected = ((thread_index + iter) % templates.len() + 1) as i64 * 11;
                match iter % 4 {
                    0 => match manager.compile_clif_module(template.clone()) {
                        Ok(script) => active.push((script, expected)),
                        Err(CodeSlabError::CeilingExceeded { .. }) => {}
                        Err(err) => panic!("thread {thread_index} compile failed: {err}"),
                    },
                    1 => {
                        let out = engine
                            .execute(
                                &permanent,
                                &mut ScriptArena::with_default_limits(),
                                &Tier0Inputs::default(),
                            )
                            .expect("permanent executes");
                        assert_eq!(out.value.as_i64(), Some(45));
                        if let Some((script, expected)) = active.get(iter % active.len().max(1)) {
                            let out = script
                                .execute(
                                    &mut ScriptArena::with_default_limits(),
                                    &Tier0Inputs::default(),
                                )
                                .expect("active script executes");
                            assert_eq!(out.value.as_i64(), Some(*expected));
                        }
                    }
                    2 => {
                        if !active.is_empty() {
                            let victim = active.remove(iter % active.len());
                            assert!(
                                manager.remove_script(victim.0.script_id())
                                    || victim.0.is_evicted()
                            );
                        }
                        let stats = manager.stats();
                        assert!(stats.total_mapped_bytes <= 4 * 1024 * 1024);
                    }
                    _ => {
                        let out = engine
                            .execute(
                                &permanent,
                                &mut ScriptArena::with_default_limits(),
                                &Tier0Inputs::default(),
                            )
                            .expect("permanent executes");
                        assert_eq!(out.value.as_i64(), Some(45));
                        if !active.is_empty() {
                            let (script, expected) = &active[iter % active.len()];
                            let out = script
                                .execute(
                                    &mut ScriptArena::with_default_limits(),
                                    &Tier0Inputs::default(),
                                )
                                .expect("active script executes concurrently");
                            assert_eq!(out.value.as_i64(), Some(*expected));
                        }
                        let _ = manager.maybe_compact();
                    }
                }
            }
            drop(active);
        }));
    }
    for handle in handles {
        handle.join().expect("stress worker panicked");
    }
    let stats = manager.stats();
    assert!(stats.evictions > 0);
    assert!(stats.compactions_run > 0, "stress must exercise compaction");
    assert!(stats.total_mapped_bytes <= 4 * 1024 * 1024);
    drop(permanent);
    manager.clear();
    drop(engine);
    let final_stats = manager.stats();
    assert_eq!(final_stats.active_slabs, 0);
    assert_eq!(final_stats.total_mapped_bytes, 0);
    assert_eq!(final_stats.live_code_bytes, 0);
    assert_eq!(final_stats.dead_code_bytes, 0);
}

struct MockDocValues {
    index: String,
}

impl MockDocValues {
    fn new() -> Self {
        Self {
            index: "test-index".to_owned(),
        }
    }
}

impl DocValuesProvider for MockDocValues {
    fn index_name(&self) -> &str {
        &self.index
    }

    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        match field {
            "likes" => Some(DocValuesFieldKind::NumericLong),
            "counts" => Some(DocValuesFieldKind::NumericLong),
            "price" => Some(DocValuesFieldKind::NumericDouble),
            "name" => Some(DocValuesFieldKind::Keyword),
            "active" => Some(DocValuesFieldKind::Boolean),
            "location" => Some(DocValuesFieldKind::GeoPoint),
            _ => None,
        }
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        const LONGS: &[i64] = &[30, 10, 20];
        const PRICES: &[f64] = &[-1.25, 2.5];
        const NAMES: &[&str] = &["zeta", "alpha", "mu"];
        const FLAGS: &[bool] = &[true, false];
        const GEO: &[GeoPoint] = &[GeoPoint::new(40.7128, -74.0060)];
        match field {
            "likes" | "counts" => Some(DocValuesRef::Long(LONGS)),
            "price" => Some(DocValuesRef::Double(PRICES)),
            "name" => Some(DocValuesRef::Keyword(NAMES)),
            "active" => Some(DocValuesRef::Boolean(FLAGS)),
            "location" => Some(DocValuesRef::GeoPoint(GEO)),
            _ => None,
        }
    }
}

fn build_params(arena: &mut ScriptArena, pairs: &[(&str, DefValue)]) -> DefValue {
    let map = arena.alloc_map().expect("map");
    let handle = map.as_chunk_ref().expect("map handle");
    for (key, value) in pairs {
        let key = arena.alloc_str(key).expect("key");
        arena.map_insert(handle, key, *value).expect("insert");
    }
    map
}
