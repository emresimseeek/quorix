//! Tests for `Character`, char casts, runtime error offsets, and loop fuel limits.

use quorix_painless::arena::ScriptArena;
use quorix_painless::compile_tier0;
use quorix_painless::context::ScriptContext;
use quorix_painless::runtime_error::ScriptError;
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

#[test]
fn character_static_methods_and_char_casts() {
    assert_eq!(
        run("return Character.isDigit((char)'1');")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        run("return Character.isDigit((char)'a');")
            .unwrap()
            .value
            .as_bool(),
        Some(false)
    );
    assert_eq!(
        run("return Character.isLetter((char)'Z');")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        run("return Character.isWhitespace((char)' ');")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        run("return Character.toLowerCase((char)'A') == (char)'a';")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        run("return Character.digit((char)'f', 16);")
            .unwrap()
            .value
            .as_i32(),
        Some(15)
    );
    assert_eq!(
        run("return Character.isSurrogatePair((char)0xD83D, (char)0xDE00);")
            .unwrap()
            .value
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        run("return Character.BYTES;").unwrap().value.as_i32(),
        Some(2)
    );
    assert_eq!(
        run("return (int)(char)'A';").unwrap().value.as_i32(),
        Some(65)
    );
}

#[test]
fn bytecode_positions_match_instructions_and_report_runtime_offset() {
    let source = "String s = null;\nreturn s.length();";
    let bytecode = compile_tier0(source, ScriptContext::PainlessTest).expect("compile");
    for chunk in &bytecode.chunks {
        assert_eq!(chunk.instructions.len(), chunk.positions.len());
    }
    let (err, offset) = run(source).expect_err("null deref");
    assert!(matches!(err, ScriptError::NullPointer));
    let offset = offset.expect("error offset") as usize;
    assert_eq!(&source[offset..offset + 1], ".");
}

#[test]
fn default_fuel_limit_matches_opensearch_and_bounds_nested_loops() {
    assert_eq!(DEFAULT_FUEL_LIMIT, 1_000_000);
    let source = r#"
        int total = 0;
        for (int i = 0; i < 2000; i++) {
            for (int j = 0; j < 2000; j++) {
                total++;
            }
        }
        return total;
    "#;
    let (err, _) = run(source).expect_err("nested loop must exhaust fuel");
    assert!(matches!(err, ScriptError::FuelExhausted));
}

#[test]
fn jit_tier_recovers_runtime_error_position() {
    use quorix_painless::script_cache::ScriptCache;
    use quorix_painless::value::DefValue;

    let source = "if (params.fail) { String s = null; return s.length(); } return 1;";
    let cache = ScriptCache::default();
    let lookup = cache
        .get_or_compile(source, ScriptContext::PainlessTest, "fail:boolean")
        .expect("compile");

    let mut arena = ScriptArena::with_default_limits();
    for _ in 0..1_050 {
        arena.reset();
        let params = arena.alloc_map().expect("params");
        let h = params.as_chunk_ref().expect("handle");
        let k = arena.alloc_str("fail").expect("key");
        arena
            .map_insert(h, k, DefValue::from_bool(false))
            .expect("insert");
        let inputs = Tier0Inputs::new().with_params(params);
        let out = lookup
            .script
            .execute(cache.slab_engine(), &mut arena, &inputs)
            .expect("succeeds");
        assert_eq!(out.value.as_i32(), Some(1));
    }

    arena.reset();
    let params = arena.alloc_map().expect("params");
    let h = params.as_chunk_ref().expect("handle");
    let k = arena.alloc_str("fail").expect("key");
    arena
        .map_insert(h, k, DefValue::from_bool(true))
        .expect("insert");
    let inputs = Tier0Inputs::new().with_params(params);
    let err = lookup
        .script
        .execute(cache.slab_engine(), &mut arena, &inputs)
        .expect_err("must fail with null deref");
    assert!(matches!(err, ScriptError::NullPointer));
    let offset = arena
        .error_offset()
        .expect("error offset from JIT fallback") as usize;
    assert_eq!(&source[offset..offset + 1], ".");
}
