use quorix_index::{
    DateCalendarGranularity, decode_doc_values_bytes, decode_norms_bytes, decode_positions_bytes,
};
use quorix_storage::crc32c;

fn forged_zstd_header(magic: &[u8; 4], version: u16, raw_len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(magic);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&raw_len.to_le_bytes());
    let crc = crc32c(&out[..12]);
    out.extend_from_slice(&crc.to_le_bytes());
    // Valid Zstd frame encoding an empty payload: mismatches `raw_len = u32::MAX`.
    let empty_frame = zstd::bulk::compress(&[], 1).expect("compress empty");
    out.extend_from_slice(&empty_frame);
    out
}

#[test]
fn forged_zstd_raw_len_returns_error_without_oom() {
    let qdv2 = forged_zstd_header(b"QDV2", 2, u32::MAX);
    assert!(decode_doc_values_bytes(&qdv2).is_err());

    let qnrz = forged_zstd_header(b"QNRZ", 1, u32::MAX);
    assert!(decode_norms_bytes(&qnrz).is_err());

    let qpoz = forged_zstd_header(b"QPOZ", 1, u32::MAX);
    assert!(decode_positions_bytes(&qpoz).is_err());
}

#[test]
fn star_tree_floor_epoch_ms_handles_extreme_timestamps_without_overflow() {
    let granularities = [
        DateCalendarGranularity::Minute,
        DateCalendarGranularity::Hour,
        DateCalendarGranularity::Day,
        DateCalendarGranularity::Month,
        DateCalendarGranularity::Quarter,
        DateCalendarGranularity::Year,
    ];
    for gran in granularities {
        let _ = gran.floor_epoch_ms(i64::MIN);
        let _ = gran.floor_epoch_ms(i64::MAX);
        assert_eq!(gran.floor_epoch_ms(0), 0);
    }
    assert_eq!(DateCalendarGranularity::Minute.floor_epoch_ms(-1), -60_000);
    assert_eq!(
        DateCalendarGranularity::Minute.floor_epoch_ms(61_000),
        60_000
    );
}
