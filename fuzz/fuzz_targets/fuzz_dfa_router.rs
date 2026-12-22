#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_http::router::{HttpMethod, PriorityDfaRouter};

const MAX_INPUT_LEN: usize = 4 * 1024;
const METHODS: [HttpMethod; 6] = [
    HttpMethod::Get,
    HttpMethod::Post,
    HttpMethod::Put,
    HttpMethod::Delete,
    HttpMethod::Head,
    HttpMethod::Options,
];

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let method = METHODS[usize::from(data[0]) % METHODS.len()];
    let raw_path = &data[1..];
    let router = PriorityDfaRouter;
    let _ = router.match_route_bytes(method, raw_path);
});
