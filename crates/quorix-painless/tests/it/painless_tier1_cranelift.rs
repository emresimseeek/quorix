//! Tier-1 Cranelift JIT zero-trap verification and bit-for-bit parity tests
//! against the Tier-0 register VM.

use quorix_common::SecurityContext;
use quorix_painless::{
    DefValue, DocValuesFieldKind, DocValuesProvider, DocValuesRef, EMPTY_FIELD_MESSAGE, GeoPoint,
    ScriptArena, ScriptContext, ScriptError, Tier0Inputs, Tier0Vm, Tier1JitEngine,
    compile_clif_module_for_host, compile_tier0, compile_tier1, compile_to_ir, verify_zero_traps,
};

fn assert_output_parity(source: &str, context: ScriptContext, inputs: &Tier0Inputs<'_>) {
    let tier0 = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("tier0 compile failed for `{source}`: {err}"));
    let tier1 = compile_tier1(source, context)
        .unwrap_or_else(|err| panic!("tier1 compile failed for `{source}`: {err}"));
    assert_eq!(
        tier1.machine_trap_records(),
        0,
        "machine trap metadata found for `{source}`"
    );
    let mut arena0 = ScriptArena::with_default_limits();
    let out0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, inputs)
        .unwrap_or_else(|err| panic!("tier0 execution failed for `{source}`: {err}"));
    let mut arena1 = ScriptArena::with_default_limits();
    let out1 = tier1
        .execute(&mut arena1, inputs)
        .unwrap_or_else(|err| panic!("tier1 execution failed for `{source}`: {err}"));
    if out0.value.tag == quorix_painless::ValueTag::Str as u64 {
        let h0 = out0.value.as_chunk_ref().expect("tier0 string handle");
        let h1 = out1.value.as_chunk_ref().expect("tier1 string handle");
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
            "value mismatch for `{source}`\ntier0={out0:?}\ntier1={out1:?}"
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

fn check(source: &str) {
    assert_output_parity(source, ScriptContext::PainlessTest, &Tier0Inputs::default());
}

fn check_error(source: &str, context: ScriptContext) -> ScriptError {
    let tier0 = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("tier0 compile failed for `{source}`: {err}"));
    let tier1 = compile_tier1(source, context)
        .unwrap_or_else(|err| panic!("tier1 compile failed for `{source}`: {err}"));
    let mut arena0 = ScriptArena::with_default_limits();
    let err0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, &Tier0Inputs::default())
        .expect_err(&format!("tier0 unexpectedly succeeded for `{source}`"));
    let mut arena1 = ScriptArena::with_default_limits();
    let err1 = tier1
        .execute(&mut arena1, &Tier0Inputs::default())
        .expect_err(&format!("tier1 unexpectedly succeeded for `{source}`"));
    assert_eq!(
        err0, err1,
        "error mismatch for `{source}`: tier0={err0:?} tier1={err1:?}"
    );
    err1
}

fn check_error_with_fuel(source: &str, fuel: i64, max_call_depth: u32) -> ScriptError {
    let tier0 = compile_tier0(source, ScriptContext::PainlessTest).expect("tier0 compile");
    let engine = Tier1JitEngine::new()
        .with_fuel(fuel)
        .with_max_call_depth(max_call_depth);
    let tier1 = engine
        .compile(source, ScriptContext::PainlessTest)
        .expect("tier1 compile");
    let mut arena0 = ScriptArena::with_default_limits();
    let err0 = Tier0Vm::new()
        .with_fuel(fuel)
        .with_max_call_depth(max_call_depth)
        .execute(&tier0, &mut arena0, &Tier0Inputs::default())
        .expect_err("tier0 should fail");
    let mut arena1 = ScriptArena::with_default_limits();
    let err1 = tier1
        .execute(&mut arena1, &Tier0Inputs::default())
        .expect_err("tier1 should fail");
    assert_eq!(err0, err1, "error mismatch for `{source}`");
    err1
}

fn parity_scripts() -> Vec<&'static str> {
    vec![
        // Arithmetic, coercions, overflow, bitwise, shifts.
        "return 1 + 2 * 3;",
        "return (1 + 2) * 3;",
        "return 5 / 2;",
        "return 7 % 4;",
        "return -5 + ~0;",
        "return (5 & 3) | (1 << 4);",
        "return 16 >> 2;",
        "return (-1) >>> 28;",
        "return 2147483647 + 1;",
        "return 5L / 2L;",
        "return 5000000000L + 2L;",
        "return 1L << 40;",
        "return -9223372036854775807L - 1L;",
        "long m = Long.MIN_VALUE; return m / -1L;",
        "long m = Long.MIN_VALUE; return m % -1L;",
        "return 1.5 + 2.25 * 2.0;",
        "return 1.5f + 2.25f;",
        "return 1.0 / 0.0;",
        "return 0.0 / 0.0;",
        "return 5.5 % 2.0;",
        "int x = 1; x *= 5; x -= 2; x /= 2; return x;",
        "int i = 1; int a = i++; int b = ++i; return a * 10 + b * 100 + i;",
        "long x = 3; return (int) (x + 4);",
        "double d = 3.9; return (int) d;",
        "int x = 300; return (byte) x + (short) x;",
        "float f = 1.25f; double d = f; return d;",
        "double d = 3.14159; float f = (float) d; return f;",
        "return 1 == 1.0;",
        "return 3 < 5 && 5 <= 5 && 6 > 5 && !(5 >= 6);",
        "return !(2 == 3) && (4 > 1);",
        "return true || (1 / 0 == 0);",
        "return false && (1 / 0 == 0);",
        "return !false;",
        // Control flow.
        "int x = 3; if (x > 2) { x = x + 1; } else { x = 0; } return x;",
        "int x = 1; return x > 0 ? x * 10 : -1;",
        "def x = null; return x ?: 42;",
        "def x = 7; return x ?: 42;",
        "int sum = 0; for (int i = 0; i < 5; i++) { sum += i; } return sum;",
        "int i = 0; while (i < 4) { i++; } return i;",
        "int i = 0; do { i++; } while (i < 3); return i;",
        "int s = 0; for (int i = 0; i < 10; i++) { if (i % 2 == 0) continue; if (i > 7) break; s += i; } return s;",
        "int sum = 0; for (int x : [1, 2, 3, 4]) { sum += x; } return sum;",
        "int i = 0; int sum = 0; while (true) { i++; if (i > 5) break; sum += i; } return sum;",
        "int sum = 0; for (int i = 0; i < 3; i++) { for (int j = 0; j < 4; j++) { if (j == 2) continue; sum += i * 10 + j; } } return sum;",
        "int x = 0; if (true) { x = 1; return x; } return 2;",
        // Functions & recursion.
        "int add(int a, int b) { return a + b; } return add(2, 3);",
        "long widen(int a) { return a; } return widen(40) + 2L;",
        "double half(double d) { return d / 2.0; } return half(9.0);",
        "void bump(int x) { x = x + 1; } int y = 4; bump(y); return y;",
        "int fact(int n) { if (n <= 1) return 1; return n * fact(n - 1); } return fact(6);",
        "int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } return fib(10);",
        "String twice(String s) { return s + s; } return twice('ab');",
        "def choose(boolean b, int a, long c) { if (b) return a; return c; } return choose(false, 1, 5000000000L);",
        "def join(def a, def b) { return a + b; } return join(join('a', 'b'), join('c', join('d', 'e')));",
        "def join(def a, def b) { return a + b; } def x = join(1, 2); def y = join(x, 3); return x * y;",
        // Dynamic def boxing, strings, collections, stdlib.
        "def x = 1 + 2; def y = x + 10; return y;",
        "def x = 2; x += 3; x++; return x;",
        "def a = 1; def b = 'x'; return a + b;",
        "def x = null; return x == null;",
        "def x = null; return x != null;",
        "def x = null; return x;",
        "def x = 10L; def y = 3; return x / y;",
        "def x = 10.5; def y = 2; return x / y;",
        "def x = true; def y = true; return x & y;",
        "return 'hello'.length();",
        "return 'héllo'.length();",
        "return '😀'.length();",
        "return 'abc'.substring(1, 3);",
        "return 'abc'.substring(1);",
        "return 'abc'.charAt(1);",
        "return 'hello'.indexOf('ll');",
        "return 'hello'.lastIndexOf('l');",
        "return 'hello'.contains('ell');",
        "return 'hello'.startsWith('he');",
        "return 'hello'.endsWith('lo');",
        "return !'hello'.isEmpty();",
        "return 'abc'.toUpperCase();",
        "return 'ABC'.toLowerCase();",
        "return '  x  '.trim();",
        "return 'ab'.repeat(3);",
        "return 'a-b-c'.replace('-', ':');",
        "return 'a,b,c'.split(',').length;",
        "return 'abc'.compareTo('abd');",
        "return 'abc'.equalsIgnoreCase('ABC');",
        "List l = new ArrayList(); l.add(1); l.add(2); return l.size() * 10 + l.get(0);",
        "List l = [1, 2, 3]; l.remove(1); l.add(0, 9); return l.size() * 10 + l.get(0);",
        "List l = [3, 1, 2]; l.sort(); return l.get(0) * 100 + l.get(2);",
        "List l = [1, 2, 3]; return l.contains(2) && !l.contains(9);",
        "Map m = new HashMap(); m.put('a', 1); m.put('b', 2); return m.get('a') + m.get('b');",
        "Map m = ['a': 1, 'b': 2]; return m['a'] + m['b'];",
        "Map m = ['a': 1]; return m.containsKey('a') && !m.containsKey('b');",
        "Map m = ['a': 1, 'b': 2]; return m.values().size();",
        "return Math.sqrt(16.0);",
        "return Math.max(2, 7);",
        "return Math.min(2, 7);",
        "return Math.abs(-5);",
        "return Math.abs(-5000000000L);",
        "return Math.pow(2.0, 3.0);",
        "return Math.floor(2.9);",
        "return Math.ceil(2.1);",
        "return Math.round(2.5);",
        "return Math.PI;",
        "return Math.floorDiv(-7, 3);",
        "return Math.floorMod(-7, 3);",
        "return Integer.parseInt('42');",
        "return Integer.toHexString(255);",
        "return Double.parseDouble('1.5');",
        "return Boolean.parseBoolean('TRUE');",
        "Set s = new HashSet(); s.add(1); s.add(2); s.add(1); return s.size();",
        "Set s = new HashSet(); s.add('a'); return s.contains('a') && !s.contains('b');",
        // Regex.
        "return 'abc123' ==~ /[a-z]+[0-9]+/;",
        "return !('abc123x' ==~ /[a-z]+[0-9]+/);",
        "return 'xxabc123' =~ /[a-z]+[0-9]+/;",
        "return 'xyz@example.com' =~ /@example\\.com/;",
        "return 'abc'.matches('[a-z]+');",
        "return 'a1b2'.replaceAll('[0-9]', '#');",
        "return 'abc'.replaceFirst('b', 'X').equals('aXc');",
        // Arrays.
        "int[] a = new int[3]; a[1] = 7; return a.length * 10 + a[1];",
        "int[] a = new int[3]; a[0] = 4; a[1] = 5; a[2] = 6; int s = 0; for (int x : a) { s += x; } return s;",
        // More arithmetic edge cases and static fields.
        "int x = 2147483647; return x + 1;",
        "int x = Integer.MIN_VALUE; return x - 1;",
        "int x = 65536; return x * x;",
        "long x = 9223372036854775807L; return x + 1L;",
        "int x = Integer.MIN_VALUE; return x / -1;",
        "int x = Integer.MIN_VALUE; return x % -1;",
        "return 1 << 33;",
        "return 1L << 65;",
        "return (-1) >> 33;",
        "return (-1L) >>> 65;",
        "return (int) 3000000000.0;",
        "return (int) -3000000000.0;",
        "return (long) (0.0 / 0.0);",
        "return 0.0 / 0.0 == 0.0 / 0.0;",
        "return 1.0 / 0.0 > 1.0;",
        "return Integer.MAX_VALUE;",
        "return Integer.MIN_VALUE;",
        "return Long.MAX_VALUE;",
        "return Long.MIN_VALUE;",
        "return Float.MAX_VALUE;",
        "return Float.POSITIVE_INFINITY;",
        "return Double.MAX_VALUE;",
        "return Double.NaN;",
        "return Boolean.TRUE;",
        "return Boolean.FALSE;",
        "return Math.E;",
        "int a = 1, b = 2; a += b; b *= a; return a * 100 + b;",
        "int x = 1; x <<= 5; x >>= 1; x ^= 3; x |= 8; x &= 31; return x;",
        "int x; long y; boolean b; return x + y + (b ? 1 : 0);",
        "String s; return s == null;",
        "int i = 0; for (;;) { i++; if (i == 7) break; } return i;",
        "int i = 0; int s = 0; do { i++; if (i % 2 == 0) continue; s += i; } while (i < 6); return s;",
        "int sum = 0; for (String k : ['a' : 1, 'b' : 2]) { sum++; } return sum;",
        "int f(int a) { return a + 1; } int f(int a, int b) { return a + b; } return f(4) * 100 + f(2, 3);",
        "void noop() { } noop(); return 9;",
        "def x = 'a'; return x == 'a';",
        "def x = 10; def y = 20; return x + y;",
        "def x = 5; int y = x; def z = y; return z;",
        "def m = ['a': 1]; m.b = 2; return m.a + m.b;",
        "return 1 instanceof Integer;",
        "def x = 'hello'; return x instanceof String;",
        "Object o = ['a': 1]; return o instanceof Map;",
        "return ''.isEmpty() && !'x'.isEmpty();",
        "return 'AbCd'.toUpperCase().equals('ABCD');",
        "return Math.max(2L, 9L) + Math.min(2.5, 1.5);",
        "return Math.abs(-2.5f);",
        "return Math.sin(0.0) + Math.cos(0.0);",
        "return Math.signum(-3.0);",
        "return Math.toDegrees(Math.PI);",
        "return Math.copySign(2.0, -1.0);",
        "return Integer.toBinaryString(10);",
        "return Long.toHexString(255L);",
        "return Float.parseFloat('1.5') + 0.5;",
        "return String.valueOf(123);",
        "return Objects.isNull(null) && Objects.nonNull(1);",
        "return Arrays.asList([1, 2, 3]).size();",
        "List l = new ArrayList(); l.add(1); l.add(2); l.add(3); return l.indexOf(2) * 10 + l.lastIndexOf(3);",
        "List l = [3, 1, 2]; l.add(0, 9); return l.subList(1, 3).size();",
        "Map m = ['a': 1, 'b': 2]; m.putIfAbsent('c', 3); return m.size();",
        "Map m = ['a': 1, 'b': 2]; return m.keySet().size() * 10 + (m.containsValue(2) ? 1 : 0);",
        "List l = [1, 2, 3]; l.remove(1); l.add(1, 8); return l.get(1);",
        "try { int z = 0; return 1 / z; } catch (Exception e) { return 7; }",
        "int div(int z) { return 1 / z; } try { return div(0); } catch (Exception e) { return 7; }",
        "int div(int z) { return 1 / z; } int n = 0; for (int i = 0; i < 2000; i++) { try { div(0); } catch (Exception e) { n++; } } return n;",
        "int div(int z) { return 1 / z; } int safe(int z) { try { return div(z); } catch (Exception e) { return -1; } } return safe(0) + safe(1);",
        "void fail() { throw new IllegalArgumentException('bad'); } try { fail(); } catch (Exception e) { return e.getMessage(); } return 'none';",
        "String div(int z) { return 'v' + 1 / z; } try { return div(0); } catch (Exception e) { return 'caught'; }",
        // Exceptions / try-catch-finally.
        "try { throw new IllegalArgumentException('bad'); } catch (Exception e) { return e.getMessage(); }",
        "int x = 0; try { x = 1; } catch (Exception e) { x = 2; } finally { x += 10; } return x;",
        "int x = 0; try { x = 1; } catch (Exception e) { x = 2; } return x;",
    ]
}

#[test]
fn arithmetic_control_flow_functions_dynamic_and_stdlib_parity() {
    for source in parity_scripts() {
        check(source);
    }
}

#[test]
fn zero_trap_ir_verifier_rejects_and_accepts_all_scripts() {
    for source in parity_scripts() {
        let ir = compile_to_ir(source, ScriptContext::PainlessTest)
            .unwrap_or_else(|err| panic!("compile failed for `{source}`: {err}"));
        let module = compile_clif_module_for_host(&ir)
            .unwrap_or_else(|err| panic!("clif lowering failed for `{source}`: {err}"));
        for (name, function) in module.function_refs() {
            verify_zero_traps(function).unwrap_or_else(|violation| {
                panic!("zero-trap violation in `{name}` for `{source}`: {violation}")
            });
        }
        let compiled = compile_tier1(source, ScriptContext::PainlessTest)
            .unwrap_or_else(|err| panic!("tier1 compile failed for `{source}`: {err}"));
        assert_eq!(compiled.machine_trap_records(), 0);
        assert_ne!(compiled.entry_address(), 0);
    }
}

#[test]
fn verifier_rejects_explicit_cranelift_trap_opcode() {
    use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, Signature, TrapCode, types};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_module::Module as _;

    let builder =
        cranelift_jit::JITBuilder::with_flags(&[], cranelift_module::default_libcall_names())
            .expect("jit builder");
    let module = cranelift_jit::JITModule::new(builder);
    let target = module.target_config();
    let mut func = Function::new();
    func.signature = Signature::new(target.default_call_conv);
    func.signature.returns.push(AbiParam::new(types::I32));
    let mut ctx = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut func, &mut ctx);
        let block = builder.create_block();
        builder.switch_to_block(block);
        let _ = builder.ins().trap(TrapCode::INTEGER_OVERFLOW);
        builder.seal_all_blocks();
        builder.finalize(target);
    }
    assert!(verify_zero_traps(&func).is_err());
}

#[test]
fn whole_number_division_parity() {
    let ints = [
        i64::from(i32::MIN),
        i64::from(i32::MIN) + 1,
        -46_341,
        -3,
        -1,
        1,
        2,
        3,
        7,
        46_341,
        i64::from(i32::MAX) - 1,
        i64::from(i32::MAX),
    ];
    let longs = [
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        -1,
        3,
        i64::from(i32::MAX) + 1,
        9_007_199_254_740_993,
        i64::MAX,
        -i64::MAX,
    ];
    let mut cases = Vec::new();
    for (kind, values) in [("int", ints.as_slice()), ("long", longs.as_slice())] {
        for a in values {
            for b in values {
                cases.push((kind, *a, *b));
            }
        }
    }
    for (kind, a, b) in cases {
        for op in ["/", "%"] {
            // The operands change in the loop, so nothing is known about them at compile time.
            let source = format!(
                "{kind} a = 0; {kind} b = 0; \
                 for (int i = 0; i < 2; i++) {{ a = ({kind}) {a}L; b = ({kind}) {b}L }} \
                 return a {op} b"
            );
            assert_output_parity(
                &source,
                ScriptContext::PainlessTest,
                &Tier0Inputs::default(),
            );
        }
    }
}

#[test]
fn error_exits_parity() {
    assert_eq!(
        check_error("int x = 0; return 1 / x;", ScriptContext::PainlessTest),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        check_error("int x = 0; return 1 % x;", ScriptContext::PainlessTest),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        check_error("long x = 0L; return 5L / x;", ScriptContext::PainlessTest),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        check_error("long x = 0L; return 5L % x;", ScriptContext::PainlessTest),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        check_error(
            "def x = null; return x.length();",
            ScriptContext::PainlessTest
        ),
        ScriptError::NullPointer
    );
    assert_eq!(
        check_error("def x = null; x.foo = 1;", ScriptContext::PainlessTest),
        ScriptError::NullPointer
    );
    assert_eq!(
        check_error("def x = null; return x + 1;", ScriptContext::PainlessTest),
        ScriptError::NullPointer
    );
    assert_eq!(
        check_error(
            "List l = [1]; return l.get(5);",
            ScriptContext::PainlessTest
        ),
        ScriptError::IndexOutOfBounds
    );
    assert_eq!(
        check_error(
            "int[] a = new int[2]; a[0] = 1; a[1] = 2; return a[2];",
            ScriptContext::PainlessTest
        ),
        ScriptError::IndexOutOfBounds
    );
    assert_eq!(
        check_error(
            "int[] a = new int[2]; a[0] = 1; a[1] = 2; return a[-3];",
            ScriptContext::PainlessTest
        ),
        ScriptError::IndexOutOfBounds
    );
    assert_eq!(
        check_error(
            "int x = 0; try { int z = 0; x = 1 / z; } finally { x = 9; } return x;",
            ScriptContext::PainlessTest,
        ),
        ScriptError::DivisionByZero
    );
    assert_eq!(
        check_error_with_fuel("while (true) { int x = 1; }", 127, 128),
        ScriptError::FuelExhausted
    );
    assert_eq!(
        check_error_with_fuel("while (true) { int x = 1; }", 100_000, 128),
        ScriptError::FuelExhausted
    );
    assert_eq!(
        check_error_with_fuel("for (;;) {}", 127, 128),
        ScriptError::FuelExhausted
    );
    assert_eq!(
        check_error_with_fuel(
            "int f(int n) { return f(n + 1); } return f(0);",
            100_000,
            128
        ),
        ScriptError::CallDepthExceeded
    );
    assert_eq!(
        check_error_with_fuel(
            "int f(int n) { if (n == 0) return 0; return f(n - 1) + 1; } return f(1000);",
            100_000,
            128
        ),
        ScriptError::CallDepthExceeded
    );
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
fn params_ctx_and_doc_values_parity() {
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
        assert_output_parity(source, ScriptContext::Score, &inputs);
    }
    assert_output_parity(
        "return doc['name'].value + '-' + doc['active'].value;",
        ScriptContext::Field,
        &inputs,
    );
    assert_output_parity(
        "return doc['likes'].isEmpty();",
        ScriptContext::Field,
        &inputs,
    );
    let err = check_error_ctx(
        "return doc['missing'].value;",
        ScriptContext::Score,
        &inputs,
    );
    assert!(matches!(
        err,
        ScriptError::IllegalStateMessage(ref message) if message == EMPTY_FIELD_MESSAGE
    ));
    let err = check_error_ctx(
        "return doc['text_body'].size();",
        ScriptContext::Score,
        &inputs,
    );
    assert!(matches!(
        err,
        ScriptError::IllegalArgumentMessage(ref message) if message.contains("Fielddata is disabled")
    ));

    let source = "return params.factor * params['base'] + params.offset;";
    let tier0 = compile_tier0(source, ScriptContext::Score).expect("tier0 params compile");
    let tier1 = compile_tier1(source, ScriptContext::Score).expect("tier1 params compile");
    let mut arena0 = ScriptArena::with_default_limits();
    let params = build_params(
        &mut arena0,
        &[
            ("factor", DefValue::from_i64(3)),
            ("base", DefValue::from_i64(4)),
            ("offset", DefValue::from_i64(2)),
        ],
    );
    let inputs = Tier0Inputs::new().with_params(params);
    let out0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, &inputs)
        .expect("tier0 execute");
    let mut arena1 = ScriptArena::with_default_limits();
    let params = build_params(
        &mut arena1,
        &[
            ("factor", DefValue::from_i64(3)),
            ("base", DefValue::from_i64(4)),
            ("offset", DefValue::from_i64(2)),
        ],
    );
    let inputs = Tier0Inputs::new().with_params(params);
    let out1 = tier1.execute(&mut arena1, &inputs).expect("tier1 execute");
    assert_eq!(
        (out0.value.tag, out0.value.payload),
        (out1.value.tag, out1.value.payload)
    );
    assert_eq!(out1.value.as_i64(), Some(14));

    let update_source = "ctx._source.likes += params.count; ctx.op = 'index';";
    let tier0 = compile_tier0(update_source, ScriptContext::Update).expect("tier0 update compile");
    let tier1 = compile_tier1(update_source, ScriptContext::Update).expect("tier1 update compile");
    let run_update = |tier1_mode: bool| -> (i64, String) {
        let mut arena = ScriptArena::with_default_limits();
        let source_map = arena.alloc_map().expect("source");
        let source_handle = source_map.as_chunk_ref().expect("source handle");
        let likes_key = arena.alloc_str("likes").expect("likes");
        arena
            .map_insert(source_handle, likes_key, DefValue::from_i64(10))
            .expect("insert likes");
        let ctx_map = arena.alloc_map().expect("ctx");
        let ctx_handle = ctx_map.as_chunk_ref().expect("ctx handle");
        let source_key = arena.alloc_str("_source").expect("_source");
        arena
            .map_insert(ctx_handle, source_key, source_map)
            .expect("insert source");
        let params = build_params(&mut arena, &[("count", DefValue::from_i64(5))]);
        let inputs = Tier0Inputs::new().with_params(params).with_ctx(ctx_map);
        if tier1_mode {
            tier1.execute(&mut arena, &inputs).expect("execute update");
        } else {
            Tier0Vm::new()
                .execute(&tier0, &mut arena, &inputs)
                .expect("execute update");
        }
        let updated = arena
            .map_get(source_handle, &likes_key)
            .expect("likes entry");
        let op_key = arena.alloc_str("op").expect("op key");
        let op_value = arena.map_get(ctx_handle, &op_key).expect("op value");
        let op_handle = op_value.as_chunk_ref().expect("op str handle");
        (
            updated.as_i64().expect("updated i64"),
            arena.get_str(op_handle).expect("op str").to_owned(),
        )
    };
    assert_eq!(run_update(false), run_update(true));
    assert_eq!(run_update(true), (15, "index".to_owned()));
}

fn check_error_ctx(source: &str, context: ScriptContext, inputs: &Tier0Inputs<'_>) -> ScriptError {
    let tier0 = compile_tier0(source, context)
        .unwrap_or_else(|err| panic!("tier0 compile failed for `{source}`: {err}"));
    let tier1 = compile_tier1(source, context)
        .unwrap_or_else(|err| panic!("tier1 compile failed for `{source}`: {err}"));
    let mut arena0 = ScriptArena::with_default_limits();
    let err0 = Tier0Vm::new()
        .execute(&tier0, &mut arena0, inputs)
        .expect_err("tier0 should fail");
    let mut arena1 = ScriptArena::with_default_limits();
    let err1 = tier1
        .execute(&mut arena1, inputs)
        .expect_err("tier1 should fail");
    assert_eq!(err0, err1);
    err1
}

#[test]
fn error_exits_without_trap_or_panic_under_infinite_work() {
    let compiled =
        compile_tier1("while (true) { int x = 1; }", ScriptContext::PainlessTest).expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let result = compiled.execute(&mut arena, &Tier0Inputs::default());
    assert!(matches!(result, Err(ScriptError::FuelExhausted)));

    let compiled = compile_tier1(
        "int f(int n) { return f(n + 1); } return f(0);",
        ScriptContext::PainlessTest,
    )
    .expect("compile");
    let mut arena = ScriptArena::with_default_limits();
    let result = compiled.execute(&mut arena, &Tier0Inputs::default());
    assert!(matches!(result, Err(ScriptError::CallDepthExceeded)));
    assert_eq!(compiled.machine_trap_records(), 0);
}

#[test]
fn uncaught_thrown_exception_parity() {
    assert_eq!(
        check_error(
            "throw new IllegalArgumentException('a');",
            ScriptContext::PainlessTest
        ),
        ScriptError::IllegalArgumentMessage("a".to_owned())
    );
    assert_eq!(
        check_error(
            "throw new IllegalStateException('b');",
            ScriptContext::PainlessTest
        ),
        ScriptError::IllegalStateMessage("b".to_owned())
    );
    assert_eq!(
        check_error("throw new Exception('c');", ScriptContext::PainlessTest),
        ScriptError::GenericException("c".to_owned())
    );
}

#[test]
fn cancel_stops_loops_and_bypasses_catch_in_both_tiers() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let src = "try { long s = 1; for (int i = 0; i < 999999; i++) { s = (s * 31 + i) % 1000003; } return s; } catch (Exception e) { return -1L; }";
    let tier0 = compile_tier0(src, ScriptContext::PainlessTest).expect("tier0");
    let tier1 = compile_tier1(src, ScriptContext::PainlessTest).expect("tier1");

    // Pre-cancelled token exits immediately before running any loop iteration.
    let pre = AtomicBool::new(true);
    let inputs = Tier0Inputs::new().with_cancel(&pre);
    let mut arena0 = ScriptArena::with_default_limits();
    let mut arena1 = ScriptArena::with_default_limits();
    assert!(matches!(
        Tier0Vm::new().execute(&tier0, &mut arena0, &inputs),
        Err(ScriptError::Cancelled)
    ));
    assert!(matches!(
        tier1.execute(&mut arena1, &inputs),
        Err(ScriptError::Cancelled)
    ));

    // Mid-loop cancellation aborts both Tier-0 and Tier-1 JIT without being caught.
    for is_tier1 in [false, true] {
        let cancel = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&cancel);
        let started = Arc::new(AtomicBool::new(false));
        let started_bg = Arc::clone(&started);
        let loop_src = "try { while (true) { int x = 1; } } catch (Exception e) { return -1; }";
        let handle = std::thread::spawn(move || {
            let mut arena = ScriptArena::with_default_limits();
            let inputs = Tier0Inputs::new().with_cancel(&cancel);
            if is_tier1 {
                let compiled = Tier1JitEngine::new()
                    .with_fuel(i64::MAX / 2)
                    .compile(loop_src, ScriptContext::PainlessTest)
                    .expect("t1");
                started_bg.store(true, Ordering::Release);
                compiled.execute(&mut arena, &inputs)
            } else {
                let compiled = compile_tier0(loop_src, ScriptContext::PainlessTest).expect("t0");
                started_bg.store(true, Ordering::Release);
                Tier0Vm::new()
                    .with_fuel(i64::MAX / 2)
                    .execute(&compiled, &mut arena, &inputs)
            }
        });
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        trigger.store(true, Ordering::Release);
        let res = handle.join().expect("join");
        assert!(
            matches!(res, Err(ScriptError::Cancelled)),
            "expected Cancelled (tier1={is_tier1}), got {res:?}"
        );
    }
}
