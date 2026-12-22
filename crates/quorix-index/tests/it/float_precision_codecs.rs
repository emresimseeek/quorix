//! `half_float` quantization and `scaled_float` sort-value / cursor codecs.

#![deny(unsafe_code)]

use quorix_index::{decode_scaled_float, quantize_half_float, scaled_float_cursor_long};

#[test]
fn half_float_rounds_to_binary16_with_ties_to_even() {
    assert_eq!(quantize_half_float(1.1), 1.099_609_4);
    assert_eq!(quantize_half_float(1000.3), 1000.5);
    assert_eq!(quantize_half_float(0.1), 0.099_975_586);
    assert_eq!(quantize_half_float(-1.1), -1.099_609_4);
    assert_eq!(quantize_half_float(0.0), 0.0);
    // 2049 sits exactly between 2048 and 2050: ties to even keeps 2048.
    assert_eq!(quantize_half_float(2049.0), 2048.0);
    assert_eq!(quantize_half_float(2051.0), 2052.0);
    assert_eq!(quantize_half_float(65504.0), 65504.0);
    assert_eq!(quantize_half_float(65519.0), 65504.0);
    assert!(quantize_half_float(65520.0).is_infinite());
    // Smallest binary16 subnormal is 2^-24.
    assert_eq!(quantize_half_float(5.960_464_5e-8), 5.960_464_5e-8);
    assert_eq!(quantize_half_float(1.0e-9), 0.0);
    // Idempotent.
    let q = quantize_half_float(3.3);
    assert_eq!(quantize_half_float(q), q);
}

#[test]
fn scaled_float_cursor_round_trips_every_decoded_value() {
    for sf in [1.0, 10.0, 100.0, 1000.0, 3.0, 0.5] {
        for l in -3000_i64..3000 {
            let rendered = decode_scaled_float(l, sf);
            for desc in [false, true] {
                assert_eq!(
                    scaled_float_cursor_long(rendered, sf, desc),
                    Some(l),
                    "sf {sf} long {l} desc {desc}"
                );
            }
        }
    }
}

#[test]
fn scaled_float_cursor_between_stored_values_splits_strictly() {
    // 19.995 lies between 1999 (19.99) and 2000 (20.0) at scaling factor 100.
    assert_eq!(scaled_float_cursor_long(19.995, 100.0, false), Some(1999));
    assert_eq!(scaled_float_cursor_long(19.995, 100.0, true), Some(2000));
}
