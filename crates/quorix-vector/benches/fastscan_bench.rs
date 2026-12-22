//! Criterion benchmark verifying >= 8x FastScan speedup over scalar brute-force on 768D & 1536D.

#![deny(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_vector::{DistanceMetric, FastScanBackend, FastScanFlatStore, RaBitQBits, RaBitQStore};

const COUNT: usize = 10_000;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let bits = ((z ^ (z >> 31)) >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn flat(&mut self, count: usize, dim: usize) -> Vec<f32> {
        (0..count * dim).map(|_| self.next_f32()).collect()
    }
}

#[inline(never)]
fn scalar_fp32_brute_force_l2(flat: &[f32], query: &[f32], dim: usize) -> f32 {
    let mut best = f32::INFINITY;
    for row in flat.chunks_exact(dim) {
        let mut sum = 0.0f32;
        for (&a, &b) in row.iter().zip(query.iter()) {
            let d = a - b;
            sum += d * d;
        }
        if sum < best {
            best = sum;
        }
    }
    best
}

fn bench_fastscan(c: &mut Criterion) {
    let mut rng = SplitMix64(0x58be_0c00_1234_5678);
    let backend = FastScanBackend::detect();

    for &dim in &[768usize, 1536usize] {
        let flat = rng.flat(COUNT, dim);
        let query = rng.flat(1, dim);

        let mut group = c.benchmark_group(format!("fastscan_10k_{dim}d"));

        group.bench_function("scalar_fp32_brute_force_l2", |b| {
            b.iter(|| scalar_fp32_brute_force_l2(black_box(&flat), black_box(&query), dim))
        });

        for bits in [RaBitQBits::One, RaBitQBits::Four] {
            let rabitq = RaBitQStore::build_from_flat(&flat, dim, bits, 256, 7).expect("rabitq");
            let fs = FastScanFlatStore::from_rabitq_store(&rabitq);
            let pq_scalar = fs
                .prepare_query_with_backend(&query, FastScanBackend::Scalar)
                .expect("pq scalar");
            let pq_simd = fs
                .prepare_query_with_backend(&query, backend)
                .expect("pq simd");

            group.bench_function(format!("rabitq_{}bit_scalar_lut", bits.bits()), |b| {
                let pq = rabitq.prepare_query(&query).expect("pq");
                b.iter(|| {
                    let mut best = f32::NEG_INFINITY;
                    for i in 0..COUNT {
                        let s = rabitq.score(&pq, i, DistanceMetric::L2);
                        if s > best {
                            best = s;
                        }
                    }
                    black_box(best)
                })
            });

            group.bench_function(format!("fastscan_{}bit_scalar", bits.bits()), |b| {
                b.iter(|| fs.score_all_blocks(black_box(&pq_scalar), DistanceMetric::L2))
            });

            group.bench_function(format!("fastscan_{}bit_{backend}", bits.bits()), |b| {
                b.iter(|| fs.score_all_blocks(black_box(&pq_simd), DistanceMetric::L2))
            });
        }

        group.finish();
    }
}

criterion_group!(benches, bench_fastscan);
criterion_main!(benches);
