#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_transport::proto_codec::{
    ControlRpcRequest, HelloRequest, TransportSearchRequest, W3cTraceProto, decode_message,
};
use quorix_transport::rkyv_codec::{
    BulkWalBatch, SearchHitBlock, SegmentChunkBlock, decode_rkyv_block,
};
use quorix_transport::tcp_mux::{decode_mux_frame, parse_mux_frame};
use quorix_transport::wire::{decode_frame, decode_frame_header};

const MAX_INPUT_LEN: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let selector = data[0];
    let payload = &data[1..];

    match selector % 10 {
        0 => {
            let _ = decode_frame_header(payload);
        }
        1 => {
            let _ = decode_frame(payload);
        }
        2 => {
            let _ = decode_rkyv_block::<BulkWalBatch>(payload);
        }
        3 => {
            let _ = decode_rkyv_block::<SearchHitBlock>(payload);
        }
        4 => {
            let _ = decode_rkyv_block::<SegmentChunkBlock>(payload);
        }
        5 => {
            let _ = decode_message::<W3cTraceProto>(payload);
        }
        6 => {
            let _ = decode_message::<HelloRequest>(payload);
        }
        7 => {
            let _ = decode_message::<ControlRpcRequest>(payload);
        }
        8 => {
            let _ = decode_message::<TransportSearchRequest>(payload);
        }
        _ => {
            let _ = decode_mux_frame(payload);
            let _ = parse_mux_frame(payload);
        }
    }
});
