//! Tier-0 register bytecode compiler and zero-trap bytecode interpreter tests.

use quorix_common::SecurityContext;
use quorix_painless::{
    DefValue, DocValuesFieldKind, DocValuesProvider, DocValuesRef, EMPTY_FIELD_MESSAGE,
    ExecutionOutput, GeoPoint, Instruction, NumericKind, ScriptArena, ScriptContext, ScriptError,
    Tier0Inputs, Tier0Vm, ValueTag, compile_tier0,
};

fn run(source: &str, context: ScriptContext) -> Result<ExecutionOutput, ScriptError> {
    let compiled = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("compilation failed for `{source}`: {err}"));
    let mut arena = ScriptArena::with_default_limits();
    Tier0Vm::new().execute(&compiled, &mut arena, &Tier0Inputs::default())
}

fn ok(source: &str, context: ScriptContext) -> DefValue {
    match run(source, context) {
        Ok(output) => output.value,
        Err(err) => panic!("runtime error for `{source}`: {err}"),
    }
}

fn int(source: &str) -> i32 {
    let value = ok(source, ScriptContext::PainlessTest);
    value
        .as_i32()
        .or_else(|| value.as_i64().and_then(|v| i32::try_from(v).ok()))
        .unwrap_or_else(|| panic!("expected integer result for `{source}`, got {value:?}"))
}

fn long(source: &str) -> i64 {
    let value = ok(source, ScriptContext::PainlessTest);
    value
        .as_i64()
        .unwrap_or_else(|| panic!("expected long result for `{source}`, got {value:?}"))
}

fn float(source: &str) -> f64 {
    let value = ok(source, ScriptContext::PainlessTest);
    value
        .as_f64()
        .unwrap_or_else(|| panic!("expected float result for `{source}`, got {value:?}"))
}

fn bool_result(source: &str) -> bool {
    let value = ok(source, ScriptContext::PainlessTest);
    value
        .as_bool()
        .unwrap_or_else(|| panic!("expected bool result for `{source}`, got {value:?}"))
}

fn string_result(source: &str) -> String {
    let compiled = compile_tier0(source, ScriptContext::PainlessTest)
        .unwrap_or_else(|err| panic!("compilation failed for `{source}`: {err}"));
    let mut arena = ScriptArena::with_default_limits();
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .unwrap_or_else(|err| panic!("runtime error for `{source}`: {err}"));
    assert_eq!(
        output.value.tag(),
        ValueTag::Str,
        "expected string for `{source}`"
    );
    let handle = output.value.as_chunk_ref().expect("string handle");
    arena.get_str(handle).expect("string payload").to_owned()
}

fn error(source: &str, context: ScriptContext) -> ScriptError {
    let compiled = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("compilation failed for `{source}`: {err}"));
    let mut arena = ScriptArena::with_default_limits();
    Tier0Vm::new()
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .expect_err(&format!("expected runtime error for `{source}`"))
}

// ---------------------------------------------------------------------------
// Compiler structure / bytecode shape
// ---------------------------------------------------------------------------

#[test]
fn compiled_bytecode_contains_register_stream_and_functions() {
    let compiled = compile_tier0(
        "int add(int a, int b) { return a + b; } return add(1, 2);",
        ScriptContext::PainlessTest,
    )
    .expect("compile");
    assert_eq!(compiled.context, ScriptContext::PainlessTest);
    assert_eq!(compiled.chunk_count(), 2);
    assert_eq!(compiled.main_chunk().expect("main").name, "<main>");
    assert_eq!(compiled.chunks[1].name, "add");
    assert_eq!(compiled.chunks[1].arity, 2);
    assert!(compiled.instruction_count() > 5);
    assert!(compiled.register_count() > 0);
}

// ---------------------------------------------------------------------------
// Arithmetic, comparisons, boolean logic, branches, loops, functions
// ---------------------------------------------------------------------------

#[test]
fn typed_primitive_arithmetic_and_coercions() {
    assert_eq!(int("return 1 + 2 * 3;"), 7);
    assert_eq!(int("return (1 + 2) * 3;"), 9);
    assert_eq!(int("return 5 / 2;"), 2);
    assert_eq!(int("return 7 % 4;"), 3);
    assert_eq!(int("return -5 + ~0;"), -6);
    assert_eq!(int("return (5 & 3) | (1 << 4);"), 17);
    assert_eq!(int("return 16 >> 2;"), 4);
    assert_eq!(int("return (-1) >>> 28;"), 15);
    assert_eq!(int("return 2147483647 + 1;"), i32::MIN);

    assert_eq!(long("return 5L / 2L;"), 2);
    assert_eq!(long("return 5000000000L + 2L;"), 5_000_000_002);
    assert_eq!(long("return 1L << 40;"), 1_i64 << 40);

    let d = float("return 1.5 + 2.25 * 2.0;");
    assert!((d - 6.0).abs() < 1e-12);
    let f = float("return 1.5f + 2.25f;");
    assert!((f - 3.75).abs() < 1e-6);
    assert!(float("return 1.0 / 0.0;").is_infinite());
    assert!(float("return 0.0 / 0.0;").is_nan());

    assert_eq!(int("int x = 1; x *= 5; x -= 2; x /= 2; return x;"), 1);
    assert_eq!(
        int("int i = 1; int a = i++; int b = ++i; return a * 10 + b * 100 + i;"),
        10 + 300 + 3
    );
    assert_eq!(int("long x = 3; return (int) (x + 4);"), 7);
    assert_eq!(int("double d = 3.9; return (int) d;"), 3);
}

#[test]
fn comparisons_boolean_logic_and_branches() {
    assert!(bool_result("return 3 < 5;"));
    assert!(bool_result("return 5 <= 5;"));
    assert!(bool_result("return 6 > 5;"));
    assert!(!bool_result("return 5 >= 6;"));
    assert!(bool_result("return 1 == 1.0;"));
    assert!(bool_result("return 'a' != 'b';"));
    assert!(bool_result("return !(2 == 3) && (4 > 1);"));
    assert!(bool_result("return true || (1 / 0 == 0);"));
    assert!(!bool_result("return false && (1 / 0 == 0);"));
    assert!(bool_result("return !false;"));

    assert_eq!(
        int("int x = 3; if (x > 2) { x = x + 1; } else { x = 0; } return x;"),
        4
    );
    assert_eq!(int("int x = 1; return x > 0 ? x * 10 : -1;"), 10);
    assert_eq!(int("def x = null; return x ?: 42;"), 42);
    assert_eq!(int("def x = 7; return x ?: 42;"), 7);
}

#[test]
fn loops_break_continue_and_foreach() {
    assert_eq!(
        int("int sum = 0; for (int i = 0; i < 5; i++) { sum += i; } return sum;"),
        10
    );
    assert_eq!(int("int i = 0; while (i < 4) { i++; } return i;"), 4);
    assert_eq!(int("int i = 0; do { i++; } while (i < 3); return i;"), 3);
    assert_eq!(
        int(
            "int s = 0; for (int i = 0; i < 10; i++) { if (i % 2 == 0) continue; if (i > 7) break; s += i; } return s;"
        ),
        16
    );
    assert_eq!(
        int("int sum = 0; for (int x : [1, 2, 3, 4]) { sum += x; } return sum;"),
        10
    );
    assert_eq!(
        int("int sum = 0; for (x in [1, 2, 3, 4]) { if (x == 2) continue; sum += x; } return sum;"),
        8
    );
    assert_eq!(
        int(
            "def m = ['a': 4, 'b': 5]; int s = 0; for (e in m.entrySet()) { s += e.getValue() + e.value; } return s;"
        ),
        18
    );
    assert_eq!(
        int(
            "def m = ['a': 4, 'b': 5]; int s = 0; for (Map.Entry e : m.entrySet()) { s += e.getValue() + e.value + e.getKey().length(); } return s;"
        ),
        20
    );
    assert_eq!(
        int(
            "int s = 0; for (int i = 0; i < 3; i++) { s += i; } for (int i = 5; i < 7; i++) { s += i; } int i = 100; return s + i;"
        ),
        114
    );
    assert_eq!(
        int(
            "int i = 0; int sum = 0; while (true) { i++; if (i > 5) break; sum += i; } return sum;"
        ),
        15
    );
}

#[test]
fn user_functions_and_recursion() {
    assert_eq!(
        int("int add(int a, int b) { return a + b; } return add(2, 3);"),
        5
    );
    assert_eq!(
        int("int fact(int n) { if (n <= 1) return 1; return n * fact(n - 1); } return fact(5);"),
        120
    );
    assert_eq!(
        int(
            "int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } return fib(10);"
        ),
        55
    );
    assert_eq!(
        string_result("String twice(String s) { return s + s; } return twice('ab');"),
        "abab"
    );
}

// ---------------------------------------------------------------------------
// Dynamic def, boxing/unboxing, null handling, strings, collections
// ---------------------------------------------------------------------------

#[test]
fn dynamic_def_boxing_and_unboxing() {
    assert_eq!(int("def x = 1 + 2; def y = x + 10; return y;"), 13);
    assert_eq!(
        int("List l = [1, 2, 3]; def x = l.get(1); return x + 1;"),
        3
    );
    assert_eq!(int("def x = 2; x += 3; x++; return x;"), 6);
    assert_eq!(string_result("def a = 1; def b = 'x'; return a + b;"), "1x");
    assert!(bool_result("def x = null; return x == null;"));
    assert!(!bool_result("def x = null; return x != null;"));
    let null_value = ok("def x = null; return x;", ScriptContext::PainlessTest);
    assert!(null_value.is_null());
}

#[test]
fn null_dereference_returns_structured_error() {
    let err = error(
        "def x = null; return x.length();",
        ScriptContext::PainlessTest,
    );
    assert!(matches!(err, ScriptError::NullPointer));
    let err = error("def x = null; x.foo = 1;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::NullPointer));
    let err = error("def x = null; return x + 1;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::NullPointer));
}

#[test]
fn strings_use_utf16_semantics_and_stdlib() {
    assert_eq!(int("return 'hello'.length();"), 5);
    assert_eq!(int("return 'héllo'.length();"), 5);
    assert_eq!(int("return '😀'.length();"), 2);
    assert_eq!(string_result("return 'abc'.substring(1, 3);"), "bc");
    assert_eq!(string_result("return 'abc'.substring(1);"), "bc");
    assert_eq!(int("return 'abc'.charAt(1);"), 98);
    assert_eq!(int("return 'hello'.indexOf('ll');"), 2);
    assert_eq!(int("return 'hello'.lastIndexOf('l');"), 3);
    assert!(bool_result("return 'hello'.contains('ell');"));
    assert!(bool_result("return 'hello'.startsWith('he');"));
    assert!(bool_result("return 'hello'.endsWith('lo');"));
    assert!(!bool_result("return 'hello'.isEmpty();"));
    assert_eq!(string_result("return 'abc'.toUpperCase();"), "ABC");
    assert_eq!(string_result("return 'ABC'.toLowerCase();"), "abc");
    assert_eq!(string_result("return '  x  '.trim();"), "x");
    assert_eq!(string_result("return 'ab'.repeat(3);"), "ababab");
    assert_eq!(string_result("return 'a-b-c'.replace('-', ':');"), "a:b:c");
    assert_eq!(int("return 'a,b,c'.split(',').length;"), 3);
    assert_eq!(int("return 'abc'.compareTo('abd');"), -1);
    assert!(bool_result("return 'abc'.equalsIgnoreCase('ABC');"));
}

#[test]
fn list_map_and_set_operations() {
    assert_eq!(
        int("List l = new ArrayList(); l.add(1); l.add(2); return l.size() * 10 + l.get(0);"),
        21
    );
    assert_eq!(
        int("List l = [1, 2, 3]; l.remove(1); l.add(0, 9); return l.size() * 10 + l.get(0);"),
        39
    );
    assert_eq!(
        int("List l = [3, 1, 2]; l.sort(); return l.get(0) * 100 + l.get(2);"),
        103
    );
    assert!(bool_result(
        "List l = [1, 2, 3]; return l.contains(2) && !l.contains(9);"
    ));
    assert_eq!(
        int("Map m = new HashMap(); m.put('a', 1); m.put('b', 2); return m.get('a') + m.get('b');"),
        3
    );
    assert_eq!(int("Map m = ['a': 1, 'b': 2]; return m['a'] + m['b'];"), 3);
    assert!(bool_result(
        "Map m = ['a': 1]; return m.containsKey('a') && !m.containsKey('b');"
    ));
    assert_eq!(
        int("Map m = ['a': 1, 'b': 2]; return m.values().size();"),
        2
    );
}

// ---------------------------------------------------------------------------
// params, ctx, doc values
// ---------------------------------------------------------------------------

fn build_params(arena: &mut ScriptArena, pairs: &[(&str, DefValue)]) -> DefValue {
    let map = arena.alloc_map().expect("map");
    let handle = map.as_chunk_ref().expect("map handle");
    for (key, value) in pairs {
        let key = arena.alloc_str(key).expect("key");
        arena.map_insert(handle, key, *value).expect("insert");
    }
    map
}

#[test]
fn params_and_ctx_are_bound() {
    let compiled = compile_tier0(
        "return params.factor * params['base'] + params.offset;",
        ScriptContext::Score,
    )
    .expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let params = build_params(
        &mut arena,
        &[
            ("factor", DefValue::from_i64(3)),
            ("base", DefValue::from_i64(4)),
            ("offset", DefValue::from_i64(2)),
        ],
    );
    let inputs = Tier0Inputs::new().with_params(params);
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    assert_eq!(output.value.as_i64(), Some(14));

    let compiled_update = compile_tier0(
        "ctx._source.likes += params.count; ctx.op = 'index';",
        ScriptContext::Update,
    )
    .expect("compile update");
    let mut arena = ScriptArena::with_default_limits();
    let source_map = arena.alloc_map().expect("source");
    let source_handle = source_map.as_chunk_ref().expect("source handle");
    let likes_key = arena.alloc_str("likes").expect("likes");
    arena
        .map_insert(source_handle, likes_key, DefValue::from_i64(10))
        .expect("insert likes");
    let ctx = arena.alloc_map().expect("ctx");
    let ctx_handle = ctx.as_chunk_ref().expect("ctx handle");
    let source_key = arena.alloc_str("_source").expect("_source");
    arena
        .map_insert(ctx_handle, source_key, source_map)
        .expect("insert source");
    let params = build_params(&mut arena, &[("count", DefValue::from_i64(5))]);
    let inputs = Tier0Inputs::new().with_params(params).with_ctx(ctx);
    Tier0Vm::new()
        .execute(&compiled_update, &mut arena, &inputs)
        .expect("execute update");
    let updated = arena
        .map_get(source_handle, &likes_key)
        .expect("likes entry");
    assert_eq!(updated.as_i64(), Some(15));
    let op_key = arena.alloc_str("op").expect("op");
    let op_value = arena.map_get(ctx_handle, &op_key).expect("op value");
    let op_handle = op_value.as_chunk_ref().expect("op str handle");
    assert_eq!(arena.get_str(op_handle), Some("index"));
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
            "text_body" => Some(DocValuesFieldKind::Text),
            "location" => Some(DocValuesFieldKind::GeoPoint),
            _ => None,
        }
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        const LONGS: &[i64] = &[30, 10, 20];
        const PRICES: &[f64] = &[-1.25, 2.5];
        const NAMES: &[&str] = &["zeta", "alpha", "mu"];
        const FLAGS: &[bool] = &[true, false];
        const TEXT: &[&str] = &["lorem ipsum"];
        const GEO: &[GeoPoint] = &[GeoPoint::new(40.7128, -74.0060)];
        match field {
            "likes" | "counts" => Some(DocValuesRef::Long(LONGS)),
            "price" => Some(DocValuesRef::Double(PRICES)),
            "name" => Some(DocValuesRef::Keyword(NAMES)),
            "active" => Some(DocValuesRef::Boolean(FLAGS)),
            "text_body" => Some(DocValuesRef::Text(TEXT)),
            "location" => Some(DocValuesRef::GeoPoint(GEO)),
            _ => None,
        }
    }
}

#[test]
fn doc_values_field_access_and_errors() {
    let provider = MockDocValues::new();
    let security = SecurityContext::unrestricted();
    let inputs = Tier0Inputs::new()
        .with_doc_values(&provider)
        .with_security(&security)
        .with_score(2.5);

    let mut arena = ScriptArena::with_default_limits();
    let compiled =
        compile_tier0("return doc['likes'].value * 2;", ScriptContext::Score).expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    // Multi-valued `.value` returns sorted minimum (10).
    assert_eq!(output.value.as_i64(), Some(20));

    let mut arena = ScriptArena::with_default_limits();
    let compiled = compile_tier0(
        "return doc['likes'].size() + doc['missing'].size();",
        ScriptContext::Score,
    )
    .expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    assert_eq!(
        output
            .value
            .as_i64()
            .or_else(|| output.value.as_i32().map(i64::from)),
        Some(3)
    );

    let mut arena = ScriptArena::with_default_limits();
    let compiled = compile_tier0(
        "return doc['price'].value + doc['counts'].value + _score;",
        ScriptContext::Score,
    )
    .expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    let total = output.value.as_f64().expect("double score");
    assert!((total - (-1.25 + 10.0 + 2.5)).abs() < 1e-9);

    let mut arena = ScriptArena::with_default_limits();
    let compiled = compile_tier0(
        "return doc['name'].value + '-' + doc['active'].value;",
        ScriptContext::Field,
    )
    .expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    let handle = output.value.as_chunk_ref().expect("string");
    assert_eq!(arena.get_str(handle), Some("alpha-false"));

    let mut arena = ScriptArena::with_default_limits();
    let compiled =
        compile_tier0("return doc['missing'].value;", ScriptContext::Score).expect("compile");
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect_err("missing field value");
    assert!(matches!(
        err,
        ScriptError::IllegalStateMessage(ref message) if message == EMPTY_FIELD_MESSAGE
    ));

    let mut arena = ScriptArena::with_default_limits();
    let compiled =
        compile_tier0("return doc['text_body'].size();", ScriptContext::Score).expect("compile");
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect_err("text fielddata");
    assert!(
        matches!(err, ScriptError::IllegalArgumentMessage(ref message) if message.contains("Fielddata is disabled"))
    );

    let mut arena = ScriptArena::with_default_limits();
    let compiled =
        compile_tier0("return doc['location'].getLat();", ScriptContext::Score).expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute geo");
    let lat = output.value.as_f64().expect("lat");
    assert!((lat - 40.7128).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// Math, regex, try/catch
// ---------------------------------------------------------------------------

#[test]
fn math_stdlib_calls() {
    assert!((float("return Math.sqrt(16.0);") - 4.0).abs() < 1e-12);
    assert_eq!(int("return Math.max(2, 7);"), 7);
    assert_eq!(int("return Math.min(2, 7);"), 2);
    assert_eq!(int("return Math.abs(-5);"), 5);
    assert_eq!(long("return Math.abs(-5000000000L);"), 5_000_000_000);
    assert!((float("return Math.pow(2.0, 3.0);") - 8.0).abs() < 1e-12);
    assert!((float("return Math.floor(2.9);") - 2.0).abs() < 1e-12);
    assert!((float("return Math.ceil(2.1);") - 3.0).abs() < 1e-12);
    assert_eq!(long("return Math.round(2.5);"), 3);
    assert!((float("return Math.PI;") - std::f64::consts::PI).abs() < 1e-15);
    assert_eq!(int("return Math.floorDiv(-7, 3);"), -3);
    assert_eq!(int("return Math.floorMod(-7, 3);"), 2);
    assert_eq!(int("return Integer.parseInt('42');"), 42);
    assert_eq!(string_result("return Integer.toHexString(255);"), "ff");
    assert!((float("return Double.parseDouble('1.5');") - 1.5).abs() < 1e-12);
    assert!(bool_result("return Boolean.parseBoolean('TRUE');"));
}

#[test]
fn regex_operators_and_string_regex_methods() {
    assert!(bool_result("return 'abc123' ==~ /[a-z]+[0-9]+/;"));
    assert!(!bool_result("return 'abc123x' ==~ /[a-z]+[0-9]+/;"));
    assert!(bool_result("return 'xxabc123' =~ /[a-z]+[0-9]+/;"));
    assert!(bool_result("return 'xyz@example.com' =~ /@example\\.com/;"));
    assert!(bool_result("return 'abc'.matches('[a-z]+');"));
    assert_eq!(
        string_result("return 'a1b2'.replaceAll('[0-9]', '#');"),
        "a#b#"
    );
    assert!(bool_result(
        "return 'abc'.replaceFirst('b', 'X').equals('aXc');"
    ));
}

#[test]
fn try_catch_and_finally() {
    assert_eq!(
        string_result(
            "try { throw new IllegalArgumentException('bad'); } catch (IllegalArgumentException e) { return e.getMessage(); }"
        ),
        "bad"
    );
    assert_eq!(
        int(
            "int x = 0; try { x = 1; } catch (Exception e) { x = 2; } finally { x += 10; } return x;"
        ),
        11
    );
}

// ---------------------------------------------------------------------------
// Sandbox invariants: fuel, call depth, divide-by-zero
// ---------------------------------------------------------------------------

#[test]
fn infinite_loop_aborts_via_fuel_exhaustion() {
    let compiled = compile_tier0("while (true) { int x = 1; }", ScriptContext::PainlessTest)
        .expect("compile infinite loop");
    let mut arena = ScriptArena::with_default_limits();
    let err = Tier0Vm::new()
        .with_fuel(127)
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .expect_err("fuel must be exhausted");
    assert!(matches!(err, ScriptError::FuelExhausted));

    // Default fuel budget also aborts cleanly.
    let mut arena = ScriptArena::with_default_limits();
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .expect_err("default fuel must be exhausted");
    assert!(matches!(err, ScriptError::FuelExhausted));

    // `for (;;) {}` compiles, so an empty body must burn fuel too.
    let err = error("for (;;) {}", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::FuelExhausted));
}

#[test]
fn infinite_recursion_aborts_via_call_depth() {
    let compiled = compile_tier0(
        "int f(int n) { return f(n + 1); } return f(0);",
        ScriptContext::PainlessTest,
    )
    .expect("compile recursion");
    let mut arena = ScriptArena::with_default_limits();
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .expect_err("depth must overflow");
    assert!(matches!(err, ScriptError::CallDepthExceeded));
}

#[test]
fn division_and_modulo_by_zero_return_structured_errors() {
    let err = error("int x = 0; return 1 / x;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::DivisionByZero));
    let err = error("int x = 0; return 1 % x;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::DivisionByZero));
    let err = error("long x = 0L; return 5L / x;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::DivisionByZero));
    let err = error("long x = 0L; return 5L % x;", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::DivisionByZero));
}

#[test]
fn typed_fast_paths_and_dynamic_def_use_distinct_instructions() {
    let typed = compile_tier0("return 1 + 2;", ScriptContext::PainlessTest).expect("compile");
    assert!(typed.chunks[0].instructions.iter().any(|instr| matches!(
        instr,
        Instruction::BinaryTyped {
            kind: NumericKind::I32,
            ..
        }
    )));

    let dynamic =
        compile_tier0("def x = 1; return x + 2;", ScriptContext::PainlessTest).expect("compile");
    assert!(dynamic.chunks[0].instructions.iter().any(|instr| matches!(
        instr,
        Instruction::Coerce {
            kind: quorix_painless::CoerceKind::Def,
            ..
        }
    )));
    assert!(
        dynamic.chunks[0]
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instruction::BinaryDynamic { .. }))
    );
}

#[test]
fn set_and_time_stdlib_calls() {
    assert_eq!(
        int("Set s = new HashSet(); s.add(1); s.add(2); s.add(1); return s.size();"),
        2
    );
    assert!(bool_result(
        "Set s = new HashSet(); s.add('a'); return s.contains('a') && !s.contains('b');"
    ));
    assert_eq!(
        long("return Instant.parse('2024-01-01T00:00:00Z').getEpochSecond();"),
        1_704_067_200
    );
    assert_eq!(long("return Duration.ofSeconds(90).toMinutes();"), 1);
    assert_eq!(
        long("return Instant.parse('2024-01-01T00:00:00Z').plusSeconds(60).toEpochMilli();"),
        1_704_067_260_000
    );
    assert!(bool_result(
        "return LocalDate.of(2024, 3, 10).plusDays(1).isAfter(LocalDate.of(2024, 3, 10));"
    ));
    assert_eq!(
        int("return LocalDate.parse('2024-02-29').getDayOfMonth();"),
        29
    );
    assert_eq!(
        string_result("return Duration.parse('PT1H30M').toString();"),
        "PT1H30M"
    );
}

#[test]
fn string_length_cap_returns_structured_error() {
    let err = error("return 'x'.repeat(100000);", ScriptContext::PainlessTest);
    assert!(matches!(err, ScriptError::StringTooLong));
}

// ---------------------------------------------------------------------------
// Tier promotion tracker integration
// ---------------------------------------------------------------------------

#[test]
fn invocation_tracker_promotes_after_thresholds() {
    use quorix_painless::{InvocationTracker, PromotionDecision, TierPromotionState};
    let tracker = InvocationTracker::new();
    for _ in 0..64 {
        assert_eq!(tracker.record_call(), PromotionDecision::StayTier0);
    }
    assert_eq!(tracker.record_call(), PromotionDecision::RequestPromotion);
    assert_eq!(tracker.state(), TierPromotionState::PromotionRequested);
    assert!(tracker.mark_tier1_ready());
    assert_eq!(tracker.state(), TierPromotionState::Tier1Ready);

    let tracker = InvocationTracker::new();
    assert_eq!(tracker.record_docs(1_000), PromotionDecision::StayTier0);
    assert_eq!(tracker.record_doc(), PromotionDecision::RequestPromotion);
}

#[test]
fn params_cannot_be_modified_by_a_script() {
    let compiled = compile_tier0("params.that = 3;", ScriptContext::Update)
        .expect("assignment to params compiles");
    let mut arena = ScriptArena::with_default_limits();
    let params = arena.alloc_map().expect("map");
    let inputs = Tier0Inputs::default().with_params(params);
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect_err("params is unmodifiable");
    assert_eq!(err, ScriptError::UnsupportedOperation);
    // The map is writable again once the script is done.
    let handle = params.as_chunk_ref().expect("map handle");
    let key = arena.alloc_str("k").expect("key");
    arena
        .map_insert(handle, key, DefValue::from_i32(1))
        .expect("host can write after the run");
}

#[test]
fn params_cannot_be_emptied_by_a_script() {
    for source in ["params.remove('a');", "params.clear();"] {
        let compiled = compile_tier0(source, ScriptContext::Update).expect("compiles");
        let mut arena = ScriptArena::with_default_limits();
        let params = arena.alloc_map().expect("map");
        let inputs = Tier0Inputs::default().with_params(params);
        let err = Tier0Vm::new()
            .execute(&compiled, &mut arena, &inputs)
            .expect_err("params is unmodifiable");
        assert_eq!(err, ScriptError::UnsupportedOperation, "{source}");
    }
}

#[test]
fn params_stay_writable_in_score_and_aggregation_contexts() {
    for context in [
        ScriptContext::Score,
        ScriptContext::Aggs,
        ScriptContext::Field,
    ] {
        let compiled = compile_tier0("params.that = 3; return 1;", context).expect("compiles");
        let mut arena = ScriptArena::with_default_limits();
        let params = arena.alloc_map().expect("map");
        let inputs = Tier0Inputs::default().with_params(params);
        Tier0Vm::new()
            .execute(&compiled, &mut arena, &inputs)
            .unwrap_or_else(|err| panic!("{context:?} copies params: {err:?}"));
    }
}

#[test]
fn uncaught_thrown_exception_keeps_its_class_and_message() {
    let compiled = compile_tier0(
        "throw new IllegalArgumentException('Cats!');",
        ScriptContext::Filter,
    )
    .expect("compiles");
    let mut arena = ScriptArena::with_default_limits();
    let err = Tier0Vm::new()
        .execute(&compiled, &mut arena, &Tier0Inputs::default())
        .expect_err("throws");
    assert_eq!(err, ScriptError::IllegalArgumentMessage("Cats!".to_owned()));
    assert_eq!(
        err.java_cause(),
        ("illegal_argument_exception", "Cats!".to_owned())
    );
}

#[test]
fn ctx_accepts_any_key_and_null_in_update_scripts() {
    for source in [
        "ctx.junk = 'stuff';",
        "ctx._version = null;",
        "ctx.junk = 'stuff'; return;",
    ] {
        compile_tier0(source, ScriptContext::Update).expect(source);
    }
    // `UpdateScript.execute` is void, so a returned value does not compile.
    let err = compile_tier0("ctx.junk = 'stuff'; return 1;", ScriptContext::Update)
        .expect_err("an update script returns nothing");
    assert_eq!(err.position, 20);
}
