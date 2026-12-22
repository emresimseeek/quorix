//! Pure safe Rust Castagnoli CRC32C (`RFC 3720`, polynomial `0x82F6_3B78`).

const CRC32C_POLY_REFLECTED: u32 = 0x82F6_3B78;

const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REFLECTED;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = build_crc32c_table();

/// Extends an existing Castagnoli CRC32C checksum with `data`.
///
/// Satisfies `crc32c_update(0, data) == crc32c(data)` and
/// `crc32c_update(crc32c(a), b) == crc32c([a, b].concat())`.
#[must_use]
pub fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    let mut state = !crc;
    for &byte in data {
        let idx = ((state ^ u32::from(byte)) & 0xFF) as usize;
        state = (state >> 8) ^ CRC32C_TABLE[idx];
    }
    !state
}

/// Computes the Castagnoli CRC32C checksum over `data`.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

#[cfg(test)]
mod tests {
    use super::{crc32c, crc32c_update};

    #[test]
    fn rfc3720_test_vectors() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);

        let ascending: Vec<u8> = (0u8..=0x1F).collect();
        assert_eq!(crc32c(&ascending), 0x46DD_794E);

        let descending: Vec<u8> = (0u8..=0x1F).rev().collect();
        assert_eq!(crc32c(&descending), 0x113F_DB5C);
    }

    #[test]
    fn incremental_update_matches_oneshot_across_splits() {
        let payload = b"quorix-wal-castagnoli-crc32c-incremental-check-0123456789";
        let expected = crc32c(payload);
        assert_eq!(crc32c_update(0, payload), expected);

        for split in 0..=payload.len() {
            let partial = crc32c(&payload[..split]);
            let combined = crc32c_update(partial, &payload[split..]);
            assert_eq!(combined, expected, "split mismatch at byte {split}");
        }

        let mut chunked = 0u32;
        for chunk in payload.chunks(3) {
            chunked = crc32c_update(chunked, chunk);
        }
        assert_eq!(chunked, expected);
    }
}
