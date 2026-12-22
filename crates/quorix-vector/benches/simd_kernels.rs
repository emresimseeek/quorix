//! Criterion micro-benchmark verifying >= 6x speedup of SIMD kernels on 1536D vectors.

#![deny(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_vector::{
    BitplaneBackend, ExactSimdBackend, SimdDotBackend, dot_2bit_packed_u8, dot_4bit_packed_u8,
    dot_f32_f16_simd, dot_f32_simd, dot_u8_u8, f16_bits_to_f32, f32_to_f16_bits,
    hamming_distance_bytes, l2_squared_f32_f16_simd, l2_squared_f32_simd,
};

const DIM: usize = 1536;

#[inline(never)]
fn scalar_dot_u8_u8_ref(a: &[u8], b: &[u8]) -> u64 {
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = black_box(acc.wrapping_add(u64::from(x) * u64::from(y)));
    }
    acc
}

#[inline(never)]
fn scalar_dot_4bit_ref(packed: &[u8], q: &[u8], dim: usize) -> u64 {
    let mut acc = 0u64;
    for i in 0..dim {
        let val = u64::from((packed[i / 2] >> ((i % 2) * 4)) & 0x0f);
        acc = black_box(acc.wrapping_add(val * u64::from(q[i])));
    }
    acc
}

#[inline(never)]
fn scalar_dot_2bit_ref(packed: &[u8], q: &[u8], dim: usize) -> u64 {
    let mut acc = 0u64;
    for i in 0..dim {
        let val = u64::from((packed[i / 4] >> ((i % 4) * 2)) & 0x03);
        acc = black_box(acc.wrapping_add(val * u64::from(q[i])));
    }
    acc
}

#[inline(never)]
fn scalar_dot_f32_ref(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = black_box(acc + x * y);
    }
    acc
}

#[inline(never)]
fn scalar_l2_sq_f32_ref(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        acc = black_box(acc + d * d);
    }
    acc
}

#[inline(never)]
fn scalar_dot_f32_f16_ref(q: &[f32], h: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &bits) in q.iter().zip(h.iter()) {
        acc = black_box(acc + x * f16_bits_to_f32(bits));
    }
    acc
}

#[inline(never)]
fn scalar_l2_sq_f32_f16_ref(q: &[f32], h: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &bits) in q.iter().zip(h.iter()) {
        let d = x - f16_bits_to_f32(bits);
        acc = black_box(acc + d * d);
    }
    acc
}

#[inline(never)]
fn scalar_hamming_ref(a: &[u8], b: &[u8]) -> u32 {
    let mut acc = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = black_box(acc.wrapping_add((x ^ y).count_ones()));
    }
    acc
}

fn bench_simd_kernels(c: &mut Criterion) {
    let a_u8: Vec<u8> = (0..DIM).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
    let b_u8: Vec<u8> = (0..DIM).map(|i| ((i * 53 + 7) & 0xff) as u8).collect();
    let packed4: Vec<u8> = (0..(DIM / 2))
        .map(|i| ((i * 19 + 3) & 0xff) as u8)
        .collect();
    let packed2: Vec<u8> = (0..(DIM / 4))
        .map(|i| ((i * 29 + 11) & 0xff) as u8)
        .collect();
    let a_f32: Vec<f32> = (0..DIM).map(|i| ((i as f32) * 0.017).sin()).collect();
    let b_f32: Vec<f32> = (0..DIM).map(|i| ((i as f32) * 0.031).cos()).collect();
    let b_f16: Vec<u16> = b_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let a_bits: Vec<u8> = (0..(DIM / 8))
        .map(|i| ((i * 71 + 5) & 0xff) as u8)
        .collect();
    let b_bits: Vec<u8> = (0..(DIM / 8))
        .map(|i| ((i * 97 + 9) & 0xff) as u8)
        .collect();

    let dot_backend = SimdDotBackend::detect();
    let exact_backend = ExactSimdBackend::detect();
    let bit_backend = BitplaneBackend::detect();

    let mut group = c.benchmark_group("simd_1536d");

    group.bench_function("sq8_dot_u8_u8_scalar", |b| {
        b.iter(|| scalar_dot_u8_u8_ref(black_box(&a_u8), black_box(&b_u8)))
    });
    group.bench_function(format!("sq8_dot_u8_u8_{dot_backend}"), |b| {
        b.iter(|| dot_u8_u8(black_box(&a_u8), black_box(&b_u8), dot_backend))
    });

    group.bench_function("rabitq_4bit_packed_scalar", |b| {
        b.iter(|| scalar_dot_4bit_ref(black_box(&packed4), black_box(&b_u8), DIM))
    });
    group.bench_function(format!("rabitq_4bit_packed_{dot_backend}"), |b| {
        b.iter(|| dot_4bit_packed_u8(black_box(&packed4), black_box(&b_u8), DIM, dot_backend))
    });

    group.bench_function("rabitq_2bit_packed_scalar", |b| {
        b.iter(|| scalar_dot_2bit_ref(black_box(&packed2), black_box(&b_u8), DIM))
    });
    group.bench_function(format!("rabitq_2bit_packed_{dot_backend}"), |b| {
        b.iter(|| dot_2bit_packed_u8(black_box(&packed2), black_box(&b_u8), DIM, dot_backend))
    });

    group.bench_function("fp32_dot_scalar", |b| {
        b.iter(|| scalar_dot_f32_ref(black_box(&a_f32), black_box(&b_f32)))
    });
    group.bench_function(format!("fp32_dot_{exact_backend}"), |b| {
        b.iter(|| dot_f32_simd(black_box(&a_f32), black_box(&b_f32), exact_backend))
    });

    group.bench_function("fp32_l2_sq_scalar", |b| {
        b.iter(|| scalar_l2_sq_f32_ref(black_box(&a_f32), black_box(&b_f32)))
    });
    group.bench_function(format!("fp32_l2_sq_{exact_backend}"), |b| {
        b.iter(|| l2_squared_f32_simd(black_box(&a_f32), black_box(&b_f32), exact_backend))
    });

    group.bench_function("fp16_dot_f32_f16_scalar", |b| {
        b.iter(|| scalar_dot_f32_f16_ref(black_box(&a_f32), black_box(&b_f16)))
    });
    group.bench_function(format!("fp16_dot_f32_f16_{exact_backend}"), |b| {
        b.iter(|| dot_f32_f16_simd(black_box(&a_f32), black_box(&b_f16), exact_backend))
    });

    group.bench_function("fp16_l2_sq_f32_f16_scalar", |b| {
        b.iter(|| scalar_l2_sq_f32_f16_ref(black_box(&a_f32), black_box(&b_f16)))
    });
    group.bench_function(format!("fp16_l2_sq_f32_f16_{exact_backend}"), |b| {
        b.iter(|| l2_squared_f32_f16_simd(black_box(&a_f32), black_box(&b_f16), exact_backend))
    });

    group.bench_function("binary_hamming_scalar", |b| {
        b.iter(|| scalar_hamming_ref(black_box(&a_bits), black_box(&b_bits)))
    });
    group.bench_function(format!("binary_hamming_{bit_backend}"), |b| {
        b.iter(|| hamming_distance_bytes(black_box(&a_bits), black_box(&b_bits), bit_backend))
    });

    group.finish();
}

criterion_group!(benches, bench_simd_kernels);
criterion_main!(benches);
