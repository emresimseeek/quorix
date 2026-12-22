#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_http::xcontent::{
    XContentType, decode_stream_to_ndjson, decode_to_json, encode_from_json,
};

const MAX_INPUT_LEN: usize = 32 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let selector = data[0];
    let payload = &data[1..];

    match selector % 6 {
        0 => {
            if let Ok(json) = decode_to_json(XContentType::Cbor, payload) {
                let _ = encode_from_json(XContentType::Cbor, &json);
            }
        }
        1 => {
            let _ = decode_stream_to_ndjson(XContentType::Cbor, payload);
        }
        2 => {
            if let Ok(json) = decode_to_json(XContentType::Smile, payload) {
                let _ = encode_from_json(XContentType::Smile, &json);
            }
        }
        3 => {
            let _ = decode_stream_to_ndjson(XContentType::Smile, payload);
        }
        4 => {
            if let Ok(json) = decode_to_json(XContentType::Yaml, payload) {
                let _ = encode_from_json(XContentType::Yaml, &json);
            }
        }
        _ => {
            let _ = decode_stream_to_ndjson(XContentType::Yaml, payload);
        }
    }
});
