//! Baseline Criterion benchmark for 128-doc SIMD-BP128 block decoding across representative bit-widths.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_index::postings::{BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES};

fn bench_simd_bp128_decode(c: &mut Criterion) {
    let codec = Bp128Codec::new();
    let bit_widths = [3u8, 8u8, 16u8];

    let encoded_blocks: Vec<(u8, Vec<u8>)> = bit_widths
        .into_iter()
        .map(|bw| {
            let mask = (1u32 << bw) - 1;
            let mut values = [0u32; BLOCK_LEN];
            for (i, slot) in values.iter_mut().enumerate() {
                *slot = ((i as u32).wrapping_mul(37).wrapping_add(11)) & mask;
            }
            let mut buf = vec![0u8; MAX_ENCODED_BYTES];
            let written = codec
                .pack_raw_with_width(&values, bw, &mut buf)
                .expect("pack bp128 block");
            buf.truncate(written);
            (bw, buf)
        })
        .collect();

    let mut out = [0u32; BLOCK_LEN];

    let mut group = c.benchmark_group("simd_bp128_decode");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(30);

    group.bench_function("decode_blocks_bw_3_8_16", |b| {
        b.iter(|| {
            let mut checksum = 0u32;
            for &(bw, ref bytes) in &encoded_blocks {
                let consumed = codec
                    .unpack_raw(black_box(bw), black_box(bytes), black_box(&mut out))
                    .expect("unpack bp128 block");
                checksum = checksum
                    .wrapping_add(out[0])
                    .wrapping_add(out[BLOCK_LEN - 1])
                    .wrapping_add(consumed as u32);
            }
            black_box(checksum)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_simd_bp128_decode);
criterion_main!(benches);
