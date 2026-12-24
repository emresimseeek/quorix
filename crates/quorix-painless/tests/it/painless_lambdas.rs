//! Integration and safety tests for Painless lambdas and method references in Tier-0 VM.

use quorix_painless::arena::ScriptArena;
use quorix_painless::compile_tier0;
use quorix_painless::context::ScriptContext;
use quorix_painless::jit::compile_tier1;
use quorix_painless::runtime_error::ScriptError;
use quorix_painless::value::DefValue;
use quorix_painless::vm::{DEFAULT_FUEL_LIMIT, Tier0Inputs, Tier0Vm};

fn run(source: &str) -> Result<quorix_painless::vm::ExecutionOutput, (ScriptError, Option<u32>)> {
    let bytecode = compile_tier0(source, ScriptContext::PainlessTest).expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let inputs = Tier0Inputs::new();
    match Tier0Vm::new().execute(&bytecode, &mut arena, &inputs) {
        Ok(out) => Ok(out),
        Err(err) => Err((err, arena.error_offset())),
    }
}

fn run_with_list(source: &str, items: &[i64]) -> Result<Vec<i64>, ScriptError> {
    let bytecode = compile_tier0(source, ScriptContext::PainlessTest).expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let list = arena.alloc_list().expect("list");
    let h = list.as_chunk_ref().expect("handle");
    for item in items {
        arena.list_push(h, DefValue::from_i64(*item)).expect("push");
    }
    let params = arena.alloc_map().expect("map");
    let mh = params.as_chunk_ref().expect("map handle");
    let key = arena.alloc_str("a").expect("key");
    arena.map_insert(mh, key, list).expect("insert");
    let inputs = Tier0Inputs::new().with_params(params);
    let out = Tier0Vm::new().execute(&bytecode, &mut arena, &inputs)?;
    let out_h = out.value.as_chunk_ref().expect("out list");
    let len = arena.list_len(out_h).expect("len");
    let mut res = Vec::with_capacity(len as usize);
    for i in 0..len {
        let v = arena.list_get(out_h, i).expect("get");
        res.push(v.as_i64().or_else(|| v.as_i32().map(i64::from)).expect("int"));
    }
    Ok(res)
}

#[test]
fn list_map_stream_comparator_collectors_and_method_refs() {
    assert_eq!(
        run_with_list(
            "def l = new ArrayList(params.a); l.sort((x, y) -> y - x); return l;",
            &[3, 1, 4, 2]
        )
        .unwrap(),
        vec![4, 3, 2, 1]
    );
    assert_eq!(
        run_with_list(
            "def l = new ArrayList(params.a); l.removeIf(x -> x % 2 == 0); return l;",
            &[1, 2, 3, 4, 5]
        )
        .unwrap(),
        vec![1, 3, 5]
    );
    assert_eq!(
        run_with_list(
            "def l = new ArrayList(params.a); l.replaceAll(x -> x * 10); return l;",
            &[1, 2, 3]
        )
        .unwrap(),
        vec![10, 20, 30]
    );
    assert_eq!(
        run_with_list(
            "int k = 2; return params.a.stream().filter(x -> x > 1).map(x -> x * k).collect(Collectors.toList());",
            &[1, 2, 3]
        )
        .unwrap(),
        vec![4, 6]
    );
    assert_eq!(
        run("return ['a', 'bb', 'ccc'].stream().map(String::length).collect(Collectors.toList()).size();")
            .unwrap()
            .value
            .as_i32(),
        Some(3)
    );
    assert_eq!(
        run("def f = ArrayList::new; return f.get().size();")
            .unwrap()
            .value
            .as_i32(),
        Some(0)
    );
    assert_eq!(
        run("int dbl(int x) { return x * 2; } return [1, 2, 3].stream().map(this::dbl).mapToInt(x -> x).sum();")
            .unwrap()
            .value
            .as_i64(),
        Some(12)
    );
    assert_eq!(
        run("def m = new HashMap(); m.computeIfAbsent('k', k -> 7); m.merge('k', 5, (o, n) -> o + n); return m.get('k');")
            .unwrap()
            .value
            .as_i32(),
        Some(12)
    );
    assert_eq!(
        run("return ['a', 'bb', 'c'].stream().collect(Collectors.groupingBy(s -> s.length(), Collectors.counting())).get(1);")
            .unwrap()
            .value
            .as_i64(),
        Some(2)
    );
}

#[test]
fn captures_must_be_effectively_final() {
    let err_after = compile_tier0(
        "int x = 1; def f = a -> a + x; x = 2; return f.apply(3);",
        ScriptContext::PainlessTest,
    )
    .expect_err("must reject reassigned capture");
    assert!(err_after.reason.contains("effectively final"));

    let err_before = compile_tier0(
        "int x = 1; x = 2; def f = a -> a + x; return f.apply(3);",
        ScriptContext::PainlessTest,
    )
    .expect_err("must reject previously mutated capture");
    assert!(err_before.reason.contains("effectively final"));
}

#[test]
fn endless_loop_in_lambda_hits_fuel_limit() {
    let bytecode = compile_tier0(
        "def f = () -> { boolean keep = true; while (keep) {} return 0; }; return f.get();",
        ScriptContext::PainlessTest,
    )
    .expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let inputs = Tier0Inputs::new();
    let err = Tier0Vm::new()
        .with_fuel(DEFAULT_FUEL_LIMIT.min(500))
        .execute(&bytecode, &mut arena, &inputs)
        .expect_err("must stop infinite loop inside lambda");
    assert!(matches!(err, ScriptError::FuelExhausted));
}

#[test]
fn recursion_through_stored_function_hits_call_depth_limit() {
    let src = "def holder = new ArrayList(); def f = (n) -> holder.get(0).apply(n + 1); holder.add(f); return f.apply(0);";
    let err = run(src).expect_err("must stop unbounded recursion through stored lambda");
    assert!(matches!(err.0, ScriptError::CallDepthExceeded));
}

#[test]
fn contradictory_and_throwing_comparators_are_safe() {
    let res = run("def l = [1, 2, 3, 4, 5]; l.sort((a, b) -> 1); return l.size();");
    assert_eq!(res.unwrap().value.as_i32(), Some(5));

    let thrown = run("def l = [1, 2, 3]; l.sort((a, b) -> { throw new IllegalArgumentException('boom'); }); return l;");
    assert!(thrown.is_err());

    let caught = run(
        "def l = [1, 2, 3]; try { l.sort((a, b) -> { throw new IllegalArgumentException('boom'); }); return 'no'; } catch (IllegalArgumentException e) { return e.getMessage(); }",
    );
    assert!(caught.is_ok());
}

#[test]
fn mutating_list_during_sort_or_walk_is_rejected() {
    let err_foreach = run("def l = [1, 2, 3]; l.forEach(x -> l.add(9)); return l;");
    assert!(err_foreach.is_err());

    let err_sort = run("def l = [1, 2, 3]; l.sort((a, b) -> { l.add(9); return a - b; }); return l;");
    assert!(err_sort.is_err());

    let err_replace = run("def l = [1, 2, 3]; l.replaceAll(x -> { l.add(9); return x; }); return l;");
    assert!(err_replace.is_err());

    let err_remove_if = run("def l = [1, 2, 3]; l.removeIf(x -> { l.add(9); return false; }); return l;");
    assert!(err_remove_if.is_err());
}

#[test]
fn returning_function_or_putting_in_params_is_rejected() {
    assert!(run("return x -> x + 1;").is_err());
    assert!(run("def f = x -> x + 1; return [f];").is_err());

    let bytecode = compile_tier0(
        "params.put('fn', x -> x + 1); return 1;",
        ScriptContext::PainlessTest,
    )
    .expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let params = arena.alloc_map().expect("map");
    let inputs = Tier0Inputs::new().with_params(params);
    assert!(Tier0Vm::new().execute(&bytecode, &mut arena, &inputs).is_err());
}

#[test]
fn error_offset_inside_lambda_and_score_global() {
    let src = "def f = x -> x.toString(); return f.apply(null);";
    let (err, offset) = run(src).expect_err("must fail with NPE inside lambda");
    assert!(matches!(err, ScriptError::NullPointer));
    assert!(offset.is_some());

    let bytecode = compile_tier0(
        "return [1, 2, 3].stream().mapToDouble(x -> x * _score).sum();",
        ScriptContext::Score,
    )
    .expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let inputs = Tier0Inputs::new().with_score(2.5);
    let out = Tier0Vm::new()
        .execute(&bytecode, &mut arena, &inputs)
        .expect("exec");
    assert_eq!(out.value.as_f64(), Some(15.0));
}

#[test]
fn hot_lambda_script_stays_in_vm_after_jit_refusal() {
    let source = "return [1, 2, 3].stream().map(x -> x * 2).mapToInt(x -> x).sum();";
    assert!(compile_tier1(source, ScriptContext::PainlessTest).is_err());

    let bytecode = compile_tier0(source, ScriptContext::PainlessTest).expect("tier0 compile");
    for _ in 0..5 {
        let mut arena = ScriptArena::with_default_limits();
        let inputs = Tier0Inputs::new();
        let out = Tier0Vm::new()
            .execute(&bytecode, &mut arena, &inputs)
            .expect("exec");
        assert_eq!(out.value.as_i64(), Some(12));
    }
}
