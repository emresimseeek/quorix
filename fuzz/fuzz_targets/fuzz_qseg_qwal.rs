#![no_main]

use libfuzzer_sys::fuzz_target;
use quorix_index::qseg::format::{SegmentHeader, SegmentTrailer};
use quorix_index::qseg::proto::{decode_field_infos, decode_segment_footer};
use quorix_storage::wal::codec::{WalFrameContext, decode_frame, decode_records};

const MAX_INPUT_LEN: usize = 128 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let selector = data[0];
    let payload = &data[1..];

    match selector % 5 {
        0 => {
            let _ = SegmentHeader::decode_slice(payload);
        }
        1 => {
            let _ = SegmentTrailer::decode_slice(payload);
        }
        2 => {
            let _ = decode_segment_footer(payload);
        }
        3 => {
            let _ = decode_field_infos(payload);
        }
        _ => {
            let ctx = WalFrameContext {
                shard_uuid: [0xA5; 16],
                wal_gen: 1,
                frame_offset: 0,
            };
            let _ = decode_frame(payload, ctx, true);
            let _ = decode_records(payload, 16);
        }
    }
});
