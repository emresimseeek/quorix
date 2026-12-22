#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_plugins::wasm::config::WasmHostConfig;
use quorix_plugins::wasm::host::validate_raw_wasm_payload;

const MAX_INPUT_LEN: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }

    let _ = validate_raw_wasm_payload(data);

    // Exercise descriptor bounds validation with adversarial fuel/memory values derived from input.
    if data.len() >= 16 {
        let max_fuel = u64::from_le_bytes(data[0..8].try_into().unwrap_or([0; 8]));
        let max_memory_bytes = usize::try_from(u64::from_le_bytes(
            data[8..16].try_into().unwrap_or([0; 8]),
        ))
        .unwrap_or(usize::MAX);
        let mut cfg = WasmHostConfig::default();
        cfg.max_fuel = max_fuel;
        cfg.max_memory_bytes = max_memory_bytes;
        let _ = cfg.validate();
    }
});
