#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_http::sax::{DocArenaPool, parse_bulk_ndjson_stream, parse_document_dedup};

// Keep individual inputs bounded so libFuzzer spends cycles on structural edge cases
// rather than multi-megabyte allocation stalls.
const MAX_INPUT_LEN: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }

    let mut pool = DocArenaPool::new();
    let _ = parse_document_dedup(data, &mut pool);

    let mut bulk_pool = DocArenaPool::new();
    let _ = parse_bulk_ndjson_stream(data, &mut bulk_pool, |_meta, _doc| Ok(()));
});
