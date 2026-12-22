#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_painless::{
    ScriptArena, ScriptContext, Tier0Inputs, Tier0Vm, compile_tier0_ir, compile_to_ir,
};

const MAX_SOURCE_LEN: usize = 8 * 1024;
const FUZZ_FUEL_LIMIT: i64 = 10_000;
const FUZZ_MAX_CALL_DEPTH: u32 = 32;

const CONTEXTS: [ScriptContext; 5] = [
    ScriptContext::Score,
    ScriptContext::Filter,
    ScriptContext::Field,
    ScriptContext::Update,
    ScriptContext::Ingest,
];

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_SOURCE_LEN {
        return;
    }

    let ctx = CONTEXTS[usize::from(data[0]) % CONTEXTS.len()];
    let Ok(source) = std::str::from_utf8(&data[1..]) else {
        return;
    };

    let Ok(ir) = compile_to_ir(source, ctx) else {
        return;
    };
    let Ok(bytecode) = compile_tier0_ir(&ir) else {
        return;
    };

    let vm = Tier0Vm::new()
        .with_fuel(FUZZ_FUEL_LIMIT)
        .with_max_call_depth(FUZZ_MAX_CALL_DEPTH);
    let mut arena = ScriptArena::default();
    let inputs = Tier0Inputs::new();
    let _ = vm.execute(&bytecode, &mut arena, &inputs);
});
