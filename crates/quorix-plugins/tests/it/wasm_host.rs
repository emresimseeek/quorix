//! Integration and adversarial tests for the hardened `wasmtime` WIT host.

#![cfg(feature = "plugin-wasm")]
#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use quorix_common::{Principal, SecurityContext};
use quorix_plugins::wasm::{
    QUORIX_WIT_CONTRACT, QUORIX_WIT_HOST_FUNCTIONS, QUORIX_WIT_HOST_INTERFACE,
    WASM_HOST_API_OPERATIONS, WasmExecutionRequest, WasmHost, WasmHostConfig, WasmHostError,
    WasmHostLogEntry, WasmHostPluginRouter, WitHostContext, validate_raw_wasm_payload,
};
use quorix_plugins::{PluginRegistry, PluginRequest, PluginResponse, PluginRouter};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal hand-written WebAssembly binary encoder (no extra dev-dependencies).
// ---------------------------------------------------------------------------

const I32: u8 = 0x7F;
const F64: u8 = 0x7C;
const DROP: u8 = 0x1A;
const END: u8 = 0x0B;

fn uleb(mut value: u32) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

fn sleb_i32(mut value: i32) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        let sign_bit = byte & 0x40 != 0;
        let done = (value == 0 && !sign_bit) || (value == -1 && sign_bit);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
    out
}

fn section(id: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![id];
    out.extend(uleb(
        u32::try_from(payload.len()).expect("payload fits u32"),
    ));
    out.extend_from_slice(payload);
    out
}

fn vec_bytes(items: Vec<Vec<u8>>) -> Vec<u8> {
    let mut out = uleb(u32::try_from(items.len()).expect("vec len fits u32"));
    for item in items {
        out.extend(item);
    }
    out
}

fn name_bytes(name: &str) -> Vec<u8> {
    let mut out = uleb(u32::try_from(name.len()).expect("name fits u32"));
    out.extend_from_slice(name.as_bytes());
    out
}

fn wasm_bytes(sections: Vec<Vec<u8>>) -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    for section in sections {
        out.extend(section);
    }
    out
}

fn functype(params: &[u8], results: &[u8]) -> Vec<u8> {
    let mut out = vec![0x60];
    out.extend(uleb(u32::try_from(params.len()).expect("params fit u32")));
    out.extend_from_slice(params);
    out.extend(uleb(u32::try_from(results.len()).expect("results fit u32")));
    out.extend_from_slice(results);
    out
}

fn type_section(types: Vec<Vec<u8>>) -> Vec<u8> {
    section(1, &vec_bytes(types))
}

fn import_func(module: &str, field: &str, type_index: u32) -> Vec<u8> {
    let mut out = name_bytes(module);
    out.extend(name_bytes(field));
    out.push(0x00);
    out.extend(uleb(type_index));
    out
}

fn import_section(imports: Vec<Vec<u8>>) -> Vec<u8> {
    section(2, &vec_bytes(imports))
}

fn function_section(type_indices: &[u32]) -> Vec<u8> {
    let mut payload = uleb(u32::try_from(type_indices.len()).expect("func count fits u32"));
    for &idx in type_indices {
        payload.extend(uleb(idx));
    }
    section(3, &payload)
}

fn memory_section(min_pages: u32) -> Vec<u8> {
    let mut payload = uleb(1);
    payload.push(0x00);
    payload.extend(uleb(min_pages));
    section(5, &payload)
}

fn export_func(name: &str, index: u32) -> Vec<u8> {
    let mut out = name_bytes(name);
    out.push(0x00);
    out.extend(uleb(index));
    out
}

fn export_memory(name: &str, index: u32) -> Vec<u8> {
    let mut out = name_bytes(name);
    out.push(0x02);
    out.extend(uleb(index));
    out
}

fn export_section(exports: Vec<Vec<u8>>) -> Vec<u8> {
    section(7, &vec_bytes(exports))
}

fn code_section(bodies: Vec<Vec<u8>>) -> Vec<u8> {
    let mut items = Vec::new();
    for instructions in bodies {
        let mut body = vec![0x00]; // zero local declarations
        body.extend(instructions);
        body.push(END);
        let mut item = uleb(u32::try_from(body.len()).expect("body fits u32"));
        item.extend(body);
        items.push(item);
    }
    section(10, &vec_bytes(items))
}

fn data_section(segments: Vec<(u32, Vec<u8>)>) -> Vec<u8> {
    let mut items = Vec::new();
    for (offset, bytes) in segments {
        let mut item = vec![0x00];
        item.push(0x41);
        item.extend(sleb_i32(i32::try_from(offset).expect("offset fits i32")));
        item.push(END);
        item.extend(uleb(u32::try_from(bytes.len()).expect("data fits u32")));
        item.extend(bytes);
        items.push(item);
    }
    section(11, &vec_bytes(items))
}

fn i32_const(value: i32) -> Vec<u8> {
    let mut out = vec![0x41];
    out.extend(sleb_i32(value));
    out
}

fn f64_const(value: f64) -> Vec<u8> {
    let mut out = vec![0x44];
    out.extend(value.to_le_bytes());
    out
}

fn call(index: u32) -> Vec<u8> {
    let mut out = vec![0x10];
    out.extend(uleb(index));
    out
}

fn ops(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(part);
    }
    out
}

// ---------------------------------------------------------------------------
// Test WASM modules.
// ---------------------------------------------------------------------------

/// `fn quorix_eval() -> f64 { 0.75 }`
fn valid_score_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64])]),
        function_section(&[0]),
        export_section(vec![export_func("quorix_eval", 0)]),
        code_section(vec![f64_const(0.75)]),
    ])
}

/// Valid module using all four WIT host capabilities: `log_event`, `emit_score`,
/// `transform_doc`, and `read_field`.
fn valid_capability_module() -> Vec<u8> {
    let host = QUORIX_WIT_HOST_INTERFACE;
    let body = ops(&[
        // log_event(1, "hello")
        i32_const(1),
        i32_const(0),
        i32_const(5),
        call(0),
        vec![DROP],
        // emit_score(0.875)
        f64_const(0.875),
        call(2),
        vec![DROP],
        // transform_doc("hello", out=0, cap=16)
        i32_const(0),
        i32_const(5),
        i32_const(0),
        i32_const(16),
        call(3),
        vec![DROP],
        // read_field("env", out=32, cap=16)
        i32_const(16),
        i32_const(3),
        i32_const(32),
        i32_const(16),
        call(1),
        vec![DROP],
        // log_event(2, out=32, 4 bytes = "prod")
        i32_const(2),
        i32_const(32),
        i32_const(4),
        call(0),
        vec![DROP],
        f64_const(0.875),
    ]);
    wasm_bytes(vec![
        type_section(vec![
            functype(&[], &[F64]),
            functype(&[I32, I32, I32], &[I32]),
            functype(&[F64], &[I32]),
            functype(&[I32, I32, I32, I32], &[I32]),
        ]),
        import_section(vec![
            import_func(host, "log_event", 1),
            import_func(host, "read_field", 3),
            import_func(host, "emit_score", 2),
            import_func(host, "transform_doc", 3),
        ]),
        function_section(&[0]),
        memory_section(1),
        export_section(vec![
            export_func("quorix_eval", 4),
            export_memory("memory", 0),
        ]),
        code_section(vec![body]),
        data_section(vec![(0, b"hello".to_vec()), (16, b"env".to_vec())]),
    ])
}

/// `fn quorix_eval() -> f64 { loop { br 0 } }`
fn infinite_loop_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64])]),
        function_section(&[0]),
        export_section(vec![export_func("quorix_eval", 0)]),
        code_section(vec![ops(&[
            vec![0x03, 0x40, 0x0C, 0x00, END], // loop; br 0; end
            f64_const(0.0),
        ])]),
    ])
}

/// `fn quorix_eval() -> f64 { memory.grow(1024); 1.0 }`
fn memory_exhaustion_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64])]),
        function_section(&[0]),
        memory_section(1),
        export_section(vec![
            export_func("quorix_eval", 0),
            export_memory("memory", 0),
        ]),
        code_section(vec![ops(&[
            i32_const(1024),
            vec![0x40, 0x00], // memory.grow
            vec![DROP],
            f64_const(1.0),
        ])]),
    ])
}

/// Module with `call_count` calls to `log_event(1, 0, message_len)`.
fn log_event_module(message_len: i32, call_count: usize) -> Vec<u8> {
    let mut body = Vec::new();
    for _ in 0..call_count {
        body.extend(ops(&[
            i32_const(1),
            i32_const(0),
            i32_const(message_len),
            call(0),
            vec![DROP],
        ]));
    }
    body.extend(f64_const(0.0));
    wasm_bytes(vec![
        type_section(vec![
            functype(&[], &[F64]),
            functype(&[I32, I32, I32], &[I32]),
        ]),
        import_section(vec![import_func(QUORIX_WIT_HOST_INTERFACE, "log_event", 1)]),
        function_section(&[0]),
        memory_section(1),
        export_section(vec![
            export_func("quorix_eval", 1),
            export_memory("memory", 0),
        ]),
        code_section(vec![body]),
        data_section(vec![(0, b"x".to_vec())]),
    ])
}

/// Module calling `transform_doc(0, 1, 8, 8)` `call_count` times, allocating one handle per
/// call in the host `ResourceTable`.
fn transform_handle_module(call_count: usize) -> Vec<u8> {
    let mut body = Vec::new();
    for _ in 0..call_count {
        body.extend(ops(&[
            i32_const(0),
            i32_const(1),
            i32_const(8),
            i32_const(8),
            call(0),
            vec![DROP],
        ]));
    }
    body.extend(f64_const(0.0));
    wasm_bytes(vec![
        type_section(vec![
            functype(&[], &[F64]),
            functype(&[I32, I32, I32, I32], &[I32]),
        ]),
        import_section(vec![import_func(
            QUORIX_WIT_HOST_INTERFACE,
            "transform_doc",
            1,
        )]),
        function_section(&[0]),
        memory_section(1),
        export_section(vec![
            export_func("quorix_eval", 1),
            export_memory("memory", 0),
        ]),
        code_section(vec![body]),
        data_section(vec![(0, b"a".to_vec())]),
    ])
}

fn unreachable_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64])]),
        function_section(&[0]),
        export_section(vec![export_func("quorix_eval", 0)]),
        code_section(vec![vec![0x00]]),
    ])
}

fn div_zero_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64])]),
        function_section(&[0]),
        export_section(vec![export_func("quorix_eval", 0)]),
        code_section(vec![ops(&[
            i32_const(1),
            i32_const(0),
            vec![0x6D], // i32.div_s
            vec![DROP],
            f64_const(0.0),
        ])]),
    ])
}

fn wasi_import_module() -> Vec<u8> {
    wasm_bytes(vec![
        type_section(vec![functype(&[], &[F64]), functype(&[I32], &[I32])]),
        import_section(vec![import_func("wasi_snapshot_preview1", "fd_write", 1)]),
        function_section(&[0]),
        export_section(vec![export_func("quorix_eval", 1)]),
        code_section(vec![f64_const(0.0)]),
    ])
}

fn test_config() -> WasmHostConfig {
    WasmHostConfig {
        total_instances: 8,
        total_tables: 8,
        total_stacks: 8,
        wasm_cpu_pool_threads: 4,
        // Longest accepted deadline: a stalled thread must not turn a valid run into a timeout.
        epoch_tick_interval_ms: 1_000,
        execution_timeout_ms: 60_000,
        ..WasmHostConfig::default()
    }
}

fn request(doc: &[u8]) -> WasmExecutionRequest {
    WasmExecutionRequest {
        doc: doc.to_vec(),
        fields: BTreeMap::new(),
    }
}

// ---------------------------------------------------------------------------
// Configuration validation tests.
// ---------------------------------------------------------------------------

#[test]
fn default_config_is_bounded_and_validated() {
    let config = WasmHostConfig::default();
    config.validate().expect("default config valid");
    assert_eq!(config.slot_memory_bytes, 32 * 1024 * 1024);
    assert!((16 * 1024 * 1024..=64 * 1024 * 1024).contains(&config.slot_memory_bytes));
    assert_eq!(config.memory_guard_size_bytes, 64 * 1024);
    assert_eq!(config.max_memories_per_component, 1);
    assert_eq!(config.per_doc_fuel, 1_000_000);
    assert_eq!(config.epoch_tick_interval_ms, 10);
    assert_eq!(config.execution_timeout_ms, 500);
    assert_eq!(config.deadline_epochs(), 50);
    assert_eq!(config.wit_max_list_bytes, 4 * 1024 * 1024);
    assert_eq!(config.wit_max_list_elements, 65_536);
    assert_eq!(config.max_resource_handles, 256);
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let expected_instances = u32::try_from((cpus * 2).clamp(1, 128)).expect("fits u32");
    assert_eq!(config.total_instances, expected_instances);

    let wit = WitHostContext::new(&config, vec![b'a'; 4], BTreeMap::new()).expect("wit context");
    assert_eq!(wit.limits().max_list_bytes, config.wit_max_list_bytes);
    assert_eq!(wit.limits().max_list_elements, config.wit_max_list_elements);
    assert_eq!(
        wit.limits().max_resource_handles,
        config.max_resource_handles
    );
    assert_eq!(QUORIX_WIT_HOST_FUNCTIONS.len(), 4);
    assert!(QUORIX_WIT_CONTRACT.contains("log-event"));
    assert!(QUORIX_WIT_CONTRACT.contains("read-field"));
    assert!(QUORIX_WIT_CONTRACT.contains("emit-score"));
    assert!(QUORIX_WIT_CONTRACT.contains("transform-doc"));
}

#[test]
fn invalid_config_values_are_rejected() {
    let mut config = test_config();
    config.slot_memory_bytes = 8 * 1024 * 1024;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));

    let mut config = test_config();
    config.memory_guard_size_bytes = 16;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));

    let mut config = test_config();
    config.max_memories_per_component = 3;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));

    let mut config = test_config();
    config.max_resource_handles = 0;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));

    let mut config = test_config();
    config.execution_timeout_ms = 5;
    config.epoch_tick_interval_ms = 10;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));

    let mut config = test_config();
    config.store_max_memory_bytes = config.slot_memory_bytes + 65_536;
    assert!(matches!(
        config.validate(),
        Err(WasmHostError::InvalidConfig(_))
    ));
}

// ---------------------------------------------------------------------------
// Valid module compilation and execution tests.
// ---------------------------------------------------------------------------

#[test]
fn valid_wasm_plugins_execute_with_wit_capabilities() {
    let host = WasmHost::new(test_config()).expect("host");
    let summary = host
        .register_module("score", valid_score_module())
        .expect("register score");
    assert_eq!(summary.module_id, "score");
    assert!(summary.compiled_locally);
    assert_eq!(summary.wit_interface, QUORIX_WIT_HOST_INTERFACE);

    let modules = host.list_modules();
    assert_eq!(modules.len(), 1);
    assert_eq!(modules[0].module_id, "score");
    assert!(host.get_module("score").is_some());
    assert!(matches!(
        host.register_module("score", valid_score_module()),
        Err(WasmHostError::ModuleAlreadyExists(_))
    ));

    let out = host
        .execute_module("score", request(b""))
        .expect("execute score");
    assert_eq!(out.module_id, "score");
    assert!((out.score - 0.75).abs() < f64::EPSILON);
    assert!(out.fuel_consumed > 0);
    assert!(out.fuel_remaining < host.config().per_doc_fuel);
    assert_eq!(out.epoch_deadline, host.config().deadline_epochs());
    assert!(out.logs.is_empty());

    host.register_module("capabilities", valid_capability_module())
        .expect("register capabilities");
    let mut fields = BTreeMap::new();
    fields.insert("env".to_owned(), b"prod".to_vec());
    let out = host
        .execute_module(
            "capabilities",
            WasmExecutionRequest {
                doc: b"hello".to_vec(),
                fields,
            },
        )
        .expect("execute capabilities");
    assert!((out.score - 0.875).abs() < f64::EPSILON);
    assert_eq!(out.emitted_scores, vec![0.875]);
    assert_eq!(
        out.logs,
        vec![
            WasmHostLogEntry {
                level: 1,
                message: "hello".to_owned(),
            },
            WasmHostLogEntry {
                level: 2,
                message: "prod".to_owned(),
            },
        ]
    );
    assert_eq!(out.transformed_docs, vec![b"HELLO".to_vec()]);
    assert_eq!(out.resource_handles_used, 1);
    assert_eq!(out.doc_bytes, 5);

    let removed = host.remove_module("score").expect("remove score");
    assert_eq!(removed.module_id, "score");
    assert!(matches!(
        host.execute_module("score", request(b"")),
        Err(WasmHostError::ModuleNotFound(_))
    ));
}

// ---------------------------------------------------------------------------
// Adversarial tests.
// ---------------------------------------------------------------------------

#[test]
fn adversarial_infinite_loop_terminates_by_fuel_and_recovers() {
    let host = WasmHost::new(test_config()).expect("host");
    host.register_module("spin", infinite_loop_module())
        .expect("register spin");
    host.register_module("valid", valid_score_module())
        .expect("register valid");

    let err = host
        .execute_module("spin", request(b""))
        .expect_err("infinite loop must be terminated");
    assert!(
        matches!(
            err,
            WasmHostError::FuelExhausted | WasmHostError::EpochTimeout
        ),
        "unexpected infinite loop error: {err:?}"
    );

    let out = host
        .execute_module("valid", request(b""))
        .expect("valid module must still execute after fuel trap");
    assert!((out.score - 0.75).abs() < f64::EPSILON);
}

#[test]
fn adversarial_infinite_loop_terminates_by_epoch_ticker() {
    let mut config = test_config();
    // Largest fuel and the longest deadline: a second thread ticks the epoch until the
    // loop stops, so the result does not depend on how fast the built-in ticker runs.
    config.per_doc_fuel = 1_000_000_000;
    config.wasm_cpu_pool_threads = 2;
    config.total_instances = 2;
    config.total_tables = 2;
    config.total_stacks = 2;
    let host = Arc::new(WasmHost::new(config).expect("host"));
    host.register_module("spin", infinite_loop_module())
        .expect("register spin");

    let ticking = Arc::new(AtomicBool::new(true));
    let tick_host = Arc::clone(&host);
    let tick_flag = Arc::clone(&ticking);
    let tick_thread = std::thread::spawn(move || {
        while tick_flag.load(Ordering::Acquire) {
            tick_host.increment_epoch();
            std::thread::yield_now();
        }
    });
    let result = host.execute_module("spin", request(b""));
    ticking.store(false, Ordering::Release);
    tick_thread.join().expect("tick thread");
    let err = result.expect_err("epoch deadline must interrupt loop");
    assert!(
        matches!(err, WasmHostError::EpochTimeout),
        "expected epoch timeout, got {err:?}"
    );

    host.register_module("valid", valid_score_module())
        .expect("register valid");
    let out = host
        .execute_module("valid", request(b""))
        .expect("valid module still executes");
    assert!((out.score - 0.75).abs() < f64::EPSILON);
}

#[test]
fn adversarial_linear_memory_exhaustion_is_denied_cleanly() {
    let host = WasmHost::new(test_config()).expect("host");
    host.register_module("memgrow", memory_exhaustion_module())
        .expect("register memgrow");
    host.register_module("valid", valid_score_module())
        .expect("register valid");

    let err = host
        .execute_module("memgrow", request(b""))
        .expect_err("memory.grow past StoreLimits must be denied");
    assert!(
        matches!(err, WasmHostError::MemoryLimitExceeded { .. }),
        "expected memory limit error, got {err:?}"
    );

    let out = host
        .execute_module("valid", request(b""))
        .expect("host remains healthy after memory rejection");
    assert!((out.score - 0.75).abs() < f64::EPSILON);
}

#[test]
fn adversarial_wit_host_heap_limits_reject_dos() {
    // Byte cap: one call requesting a 100 MB WIT list.
    let host = WasmHost::new(test_config()).expect("host bytes");
    host.register_module("huge-log", log_event_module(100_000_000, 1))
        .expect("register huge-log");
    let err = host
        .execute_module("huge-log", request(b""))
        .expect_err("huge WIT list must be rejected");
    assert!(
        matches!(
            err,
            WasmHostError::WitListLimitExceeded {
                limit_name: "wit_max_list_bytes",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // Element cap: more log entries than wit_max_list_elements.
    let mut config = test_config();
    config.wit_max_list_elements = 4;
    let host = WasmHost::new(config).expect("host elements");
    host.register_module("many-logs", log_event_module(1, 8))
        .expect("register many-logs");
    let err = host
        .execute_module("many-logs", request(b""))
        .expect_err("log element cap must reject");
    assert_eq!(
        err,
        WasmHostError::WitListLimitExceeded {
            limit_name: "wit_max_list_elements",
            limit: 4,
            actual: 5,
        }
    );

    // Resource handle cap: more transform handles than max_resource_handles.
    let mut config = test_config();
    config.max_resource_handles = 4;
    let host = WasmHost::new(config).expect("host handles");
    host.register_module("many-handles", transform_handle_module(8))
        .expect("register many-handles");
    let err = host
        .execute_module("many-handles", request(b""))
        .expect_err("resource handle cap must reject");
    assert_eq!(err, WasmHostError::ResourceHandleLimitExceeded { limit: 4 });

    // Direct WIT host bridge limit checks.
    let config = WasmHostConfig::default();
    let mut fields = BTreeMap::new();
    fields.insert("k".to_owned(), b"value".to_vec());
    let mut wit = WitHostContext::new(&config, b"doc".to_vec(), fields).expect("context");
    assert_eq!(wit.read_field(b"k", &mut [0u8; 8]).expect("read"), Some(5));
    assert_eq!(
        wit.read_field(b"missing", &mut [0u8; 8]).expect("missing"),
        None
    );
    assert_eq!(
        wit.transform_doc(b"abc").expect("transform"),
        b"ABC".to_vec()
    );
    wit.emit_score(0.5).expect("score");
    wit.log_event(1, b"ok").expect("log");
    assert_eq!(wit.resource_handles_used(), 1);
}

#[test]
fn wasi_and_unknown_imports_are_never_exposed() {
    let host = WasmHost::new(test_config()).expect("host");
    host.register_module("wasi-write", wasi_import_module())
        .expect("register wasi module");
    let err = host
        .execute_module("wasi-write", request(b""))
        .expect_err("WASI import must not be linked");
    assert!(
        matches!(err, WasmHostError::UnsupportedImport(_)),
        "expected unsupported import error, got {err:?}"
    );
    assert!(err.to_string().contains("fd_write"));
}

#[test]
fn precompiled_cwasm_elf_macho_pe_and_non_wasm_are_rejected_before_wasmtime() {
    let host = WasmHost::new(test_config()).expect("host");
    let valid_wasm = valid_score_module();
    validate_raw_wasm_payload(&valid_wasm).expect("raw wasm accepted");

    let rejected_payloads: Vec<(&str, Vec<u8>)> = vec![
        ("elf", b"\x7fELF\x02\x01\x01\x00rest-of-elf".to_vec()),
        (
            "macho-be",
            vec![0xFE, 0xED, 0xFA, 0xCF, 0x00, 0x00, 0x00, 0x00],
        ),
        (
            "macho-le",
            vec![0xCF, 0xFA, 0xED, 0xFE, 0x00, 0x00, 0x00, 0x00],
        ),
        ("pe", b"MZ\x90\x00\x03\x00\x00\x00".to_vec()),
        ("garbage", b"not a wasm artifact".to_vec()),
        ("empty", Vec::new()),
    ];
    for (label, payload) in rejected_payloads {
        let err = validate_raw_wasm_payload(&payload).expect_err("must reject");
        assert!(
            matches!(err, WasmHostError::PrecompiledArtifactRejected { .. }),
            "{label}: expected precompiled rejection, got {err:?}"
        );
        let err = host
            .register_module(format!("bad-{label}"), payload)
            .expect_err("register must reject");
        assert!(
            matches!(err, WasmHostError::PrecompiledArtifactRejected { .. }),
            "{label}: expected precompiled rejection, got {err:?}"
        );
        assert!(host.get_module(&format!("bad-{label}")).is_none());
    }

    // Locally precompiled AOT bytes must never be accepted back as input.
    let local_aot = host
        .precompile_local_aot(&valid_wasm)
        .expect("local precompile");
    assert!(!local_aot.is_empty());
    let err = validate_raw_wasm_payload(&local_aot).expect_err("cwasm rejected");
    assert!(
        matches!(err, WasmHostError::PrecompiledArtifactRejected { .. }),
        "local AOT must be rejected, got {err:?}"
    );
    let err = host
        .register_module("aot-bytes", local_aot)
        .expect_err("cwasm registration rejected");
    assert!(
        matches!(err, WasmHostError::PrecompiledArtifactRejected { .. }),
        "unexpected AOT error: {err:?}"
    );

    // WASM magic with corrupt body still reaches validation and fails cleanly.
    let corrupt = b"\x00asm\x01\x00\x00\x00\xff\xff\xff".to_vec();
    validate_raw_wasm_payload(&corrupt).expect("magic accepted");
    let err = host
        .register_module("corrupt", corrupt)
        .expect_err("corrupt wasm rejected");
    assert!(
        matches!(err, WasmHostError::InvalidWasm(_)),
        "expected invalid wasm, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Router and authorization tests.
// ---------------------------------------------------------------------------

fn router_request(method: &str, path: &str, body: Vec<u8>) -> PluginRequest {
    PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body,
        ..PluginRequest::default()
    }
}

fn handle(
    router: &WasmHostPluginRouter,
    method: &str,
    path: &str,
    body: Vec<u8>,
    sec: &SecurityContext,
) -> PluginResponse {
    let req = router_request(method, path, body);
    block_on(router.handle(req, sec)).expect("router handle")
}

#[test]
fn wasm_router_enforces_security_and_lifecycle() {
    let host = Arc::new(WasmHost::new(test_config()).expect("host"));
    let router = WasmHostPluginRouter::with_host(Arc::clone(&host));
    let meta = router.metadata();
    assert_eq!(meta.component, "quorix-wasm-host");
    assert_eq!(meta.name, "wasm-host");
    assert!(meta.namespaces.contains(&"/_plugins/_wasm".to_owned()));
    let routes = router.routes();
    assert_eq!(routes.len(), WASM_HOST_API_OPERATIONS.len());

    let anonymous = SecurityContext::unrestricted();
    let valid_wasm = valid_score_module();

    let resp = handle(
        &router,
        "PUT",
        "/_plugins/_wasm/modules/mod-a",
        valid_wasm.clone(),
        &anonymous,
    );
    assert_eq!(resp.status, 201, "{}", String::from_utf8_lossy(&resp.body));
    assert!(String::from_utf8_lossy(&resp.body).contains("\"acknowledged\":true"));

    let resp = handle(
        &router,
        "GET",
        "/_plugins/_wasm/modules",
        Vec::new(),
        &anonymous,
    );
    assert_eq!(resp.status, 200);
    assert!(String::from_utf8_lossy(&resp.body).contains("mod-a"));

    let resp = handle(
        &router,
        "GET",
        "/_plugins/_wasm/modules/mod-a",
        Vec::new(),
        &anonymous,
    );
    assert_eq!(resp.status, 200);
    assert!(String::from_utf8_lossy(&resp.body).contains("\"raw_bytes\""));

    let resp = handle(
        &router,
        "POST",
        "/_plugins/_wasm/modules/mod-a/_execute",
        Vec::new(),
        &anonymous,
    );
    assert_eq!(resp.status, 200);
    let body = String::from_utf8_lossy(&resp.body).into_owned();
    assert!(body.contains("\"score\":0.75"), "{body}");

    // Duplicate registration conflicts.
    let resp = handle(
        &router,
        "PUT",
        "/_plugins/_wasm/modules/mod-a",
        valid_wasm.clone(),
        &anonymous,
    );
    assert_eq!(resp.status, 409);

    // Precompiled artifact is rejected with 400 security_exception.
    let cwasm = host
        .precompile_local_aot(&valid_wasm)
        .expect("local precompile");
    let resp = handle(
        &router,
        "PUT",
        "/_plugins/_wasm/modules/bad-cwasm",
        cwasm,
        &anonymous,
    );
    assert_eq!(resp.status, 400);
    let body = String::from_utf8_lossy(&resp.body).into_owned();
    assert!(body.contains("security_exception"), "{body}");
    assert!(host.get_module("bad-cwasm").is_none());

    // Unauthorized principal receives 403 on reads and writes.
    let nobody = SecurityContext::unrestricted()
        .with_principal(Principal::new("bob").with_roles(vec!["nobody".to_owned()]));
    let resp = handle(
        &router,
        "GET",
        "/_plugins/_wasm/modules",
        Vec::new(),
        &nobody,
    );
    assert_eq!(resp.status, 403);
    let resp = handle(
        &router,
        "PUT",
        "/_plugins/_wasm/modules/nope",
        valid_wasm.clone(),
        &nobody,
    );
    assert_eq!(resp.status, 403);
    assert!(host.get_module("nope").is_none());

    // Read-only role may list/get but cannot write.
    let reader = SecurityContext::unrestricted()
        .with_principal(Principal::new("reader").with_roles(vec!["read".to_owned()]));
    let resp = handle(
        &router,
        "GET",
        "/_plugins/_wasm/modules/mod-a",
        Vec::new(),
        &reader,
    );
    assert_eq!(resp.status, 200);
    let resp = handle(
        &router,
        "DELETE",
        "/_plugins/_wasm/modules/mod-a",
        Vec::new(),
        &reader,
    );
    assert_eq!(resp.status, 403);

    // Admin role may delete.
    let admin = SecurityContext::unrestricted()
        .with_principal(Principal::new("admin").with_roles(vec!["wasm_admin".to_owned()]));
    let resp = handle(
        &router,
        "DELETE",
        "/_plugins/_wasm/modules/mod-a",
        Vec::new(),
        &admin,
    );
    assert_eq!(resp.status, 200);
    let resp = handle(
        &router,
        "GET",
        "/_plugins/_wasm/modules/mod-a",
        Vec::new(),
        &admin,
    );
    assert_eq!(resp.status, 404);
}

#[test]
fn compiled_plugin_registry_exposes_real_wasm_host_router() {
    let registry = PluginRegistry::with_compiled_plugins();
    if cfg!(feature = "all-plugins") {
        assert!(
            registry
                .list_plugins()
                .iter()
                .any(|m| m.component == "quorix-wasm-host" && m.name == "wasm-host")
        );
        assert!(
            registry
                .list_routes()
                .iter()
                .any(|r| r.method == "GET" && r.path_pattern == "/_plugins/_wasm/modules")
        );
    }
    let sec = SecurityContext::unrestricted();
    let resp = block_on(async {
        registry
            .dispatch(
                PluginRequest {
                    method: "GET".to_owned(),
                    path: "/_plugins/_wasm/modules".to_owned(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("route matched")
            .expect("plugin response")
    });
    assert_eq!(resp.status, 200);
    assert_ne!(resp.status, 501);
    let body = String::from_utf8_lossy(&resp.body);
    assert!(body.contains("\"modules\""), "{body}");
}

// ---------------------------------------------------------------------------
// Concurrent trap / signal-safety stress test.
// ---------------------------------------------------------------------------

#[test]
fn concurrent_signals_based_traps_and_epoch_ticks_recover_cleanly() {
    let mut config = test_config();
    config.total_instances = 32;
    config.total_tables = 32;
    config.total_stacks = 32;
    config.wasm_cpu_pool_threads = 16;
    config.per_doc_fuel = 200_000;
    config.execution_timeout_ms = 60_000;
    config.epoch_tick_interval_ms = 5;
    let host = Arc::new(WasmHost::new(config).expect("stress host"));
    host.register_module("trap-unreachable", unreachable_module())
        .expect("register unreachable");
    host.register_module("trap-divzero", div_zero_module())
        .expect("register divzero");
    host.register_module("valid", valid_score_module())
        .expect("register valid");
    host.register_module("spin", infinite_loop_module())
        .expect("register spin");

    let sim_stop = Arc::new(AtomicBool::new(false));
    let sim_host = Arc::clone(&host);
    let sim_stop_thread = Arc::clone(&sim_stop);
    let sim_thread = std::thread::spawn(move || {
        while !sim_stop_thread.load(Ordering::Acquire) {
            sim_host.increment_epoch();
            std::thread::sleep(Duration::from_millis(2));
        }
    });

    let mut workers = Vec::new();
    for thread_idx in 0..16usize {
        let host = Arc::clone(&host);
        workers.push(std::thread::spawn(move || -> Result<(), String> {
            for iter in 0..25usize {
                let req = WasmExecutionRequest {
                    doc: vec![thread_idx as u8, iter as u8],
                    fields: BTreeMap::new(),
                };
                match (thread_idx + iter) % 4 {
                    0 => {
                        let err = host
                            .execute_module("trap-unreachable", req)
                            .expect_err("unreachable must trap");
                        if !matches!(err, WasmHostError::Trap(_)) {
                            return Err(format!("unexpected unreachable error: {err:?}"));
                        }
                    }
                    1 => {
                        let err = host
                            .execute_module("trap-divzero", req)
                            .expect_err("divide by zero must trap");
                        if !matches!(err, WasmHostError::Trap(_)) {
                            return Err(format!("unexpected divide error: {err:?}"));
                        }
                    }
                    2 => {
                        let out = host
                            .execute_module("valid", req)
                            .map_err(|err| format!("valid failed: {err:?}"))?;
                        if (out.score - 0.75).abs() > f64::EPSILON {
                            return Err(format!("unexpected score {}", out.score));
                        }
                    }
                    _ => {
                        let err = host
                            .execute_module("spin", req)
                            .expect_err("spin must stop");
                        if !matches!(
                            err,
                            WasmHostError::FuelExhausted | WasmHostError::EpochTimeout
                        ) {
                            return Err(format!("unexpected spin error: {err:?}"));
                        }
                    }
                }
            }
            Ok(())
        }));
    }

    for worker in workers {
        let result = worker.join().expect("worker thread must not panic");
        assert_eq!(result, Ok(()));
    }
    sim_stop.store(true, Ordering::Release);
    sim_thread.join().expect("epoch simulation thread");

    // Host remains fully healthy after concurrent trap/signal stress.
    let out = host
        .execute_module("valid", request(b"after-stress"))
        .expect("valid after stress");
    assert!((out.score - 0.75).abs() < f64::EPSILON);
}
