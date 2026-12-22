//! Integration tests for zero-copy `in_memory` HNSW and async FP32 rescoring.

#![deny(unsafe_code)]

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_storage::{AlignedBuf, AlignedBufPool, RandomReadWrite, SyncMode};
use quorix_vector::{
    AsyncFp32Rescorer, DistanceMetric, HnswBuildLimiter, HnswConfig, HnswIndex, HnswQuantization,
    HnswSearchParams, VectorError,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn next_unit(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_signed()).collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        v
    }
}

fn generate_clustered(dim: usize, n: usize, clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64(seed);
    let bias = rng.next_unit(dim);
    let centers: Vec<Vec<f32>> = (0..clusters).map(|_| rng.next_unit(dim)).collect();
    let noise = 0.6f32 / ((dim as f32) / 3.0).sqrt();
    let mut flat = Vec::with_capacity(n * dim);
    for row in 0..n {
        let c = &centers[row % clusters];
        let mut v: Vec<f32> = (0..dim)
            .map(|i| c[i] + rng.next_signed() * noise + 0.35 * bias[i])
            .collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        flat.extend_from_slice(&v);
    }
    flat
}

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("MockFile completes synchronously"),
    }
}

struct CountingMockFile {
    data: Vec<u8>,
    read_batch_calls: Arc<AtomicUsize>,
    ops_requested: Arc<AtomicUsize>,
}

impl RandomReadWrite for CountingMockFile {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        mut buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        let start = offset as usize;
        if start >= self.data.len() {
            buf.clear();
            return (Ok(0), buf);
        }
        let n = len.min(buf.cap()).min(self.data.len() - start);
        buf.copy_from_slice(&self.data[start..start + n]);
        (Ok(n), buf)
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        self.read_batch_calls.fetch_add(1, Ordering::SeqCst);
        self.ops_requested.fetch_add(ops.len(), Ordering::SeqCst);
        let mut out = Vec::with_capacity(ops.len());
        for (offset, len, buf) in ops {
            out.push(self.read_at(offset, len, buf).await);
        }
        out
    }

    async fn write_at(
        &self,
        _offset: u64,
        buf: AlignedBuf,
        _sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        (Ok(buf.len()), buf)
    }

    async fn fsync(&self) -> QuorixResult<()> {
        Ok(())
    }

    async fn len(&self) -> QuorixResult<u64> {
        Ok(self.data.len() as u64)
    }
}

#[test]
fn hnsw_all_quantizations_metrics_and_deterministic_roundtrip() {
    let dim = if cfg!(miri) { 64 } else { 128 };
    let n = if cfg!(miri) { 10 } else { 80 };
    let m = if cfg!(miri) { 4 } else { 8 };
    let ef_construction = if cfg!(miri) { 12 } else { 32 };
    let k = if cfg!(miri) { 3 } else { 5 };
    let ef_search = if cfg!(miri) { 12 } else { 32 };
    let flat = generate_clustered(dim, n, 8, 0x6100_0001);
    let query = &flat[0..dim];

    let quants: &[HnswQuantization] = if cfg!(miri) {
        &[HnswQuantization::RaBitQ1, HnswQuantization::RaBitQ4]
    } else {
        &[
            HnswQuantization::RaBitQ1,
            HnswQuantization::RaBitQ2,
            HnswQuantization::RaBitQ4,
            HnswQuantization::Sq8,
            HnswQuantization::Fp16,
            HnswQuantization::Fp32,
        ]
    };

    let metrics: &[DistanceMetric] = if cfg!(miri) {
        &[DistanceMetric::L2]
    } else {
        &[
            DistanceMetric::L2,
            DistanceMetric::InnerProduct,
            DistanceMetric::Cosine,
        ]
    };

    for &quant in quants {
        for &metric in metrics {
            let cfg = HnswConfig {
                m,
                ef_construction,
                metric,
                quantization: quant,
                block_size: 64,
                seed: 42,
                num_threads: 1,
            };
            let idx_a = HnswIndex::build_from_flat(&flat, dim, cfg).expect("build a");
            let idx_b = HnswIndex::build_from_flat(&flat, dim, cfg).expect("build b");
            let bytes_a = idx_a.encode_bytes();
            let bytes_b = idx_b.encode_bytes();
            assert_eq!(
                bytes_a, bytes_b,
                "non-deterministic build {quant:?} {metric:?}"
            );

            let decoded = HnswIndex::decode_bytes(&bytes_a).expect("decode");
            assert_eq!(decoded.encode_bytes(), bytes_a, "roundtrip bytes drifted");

            let params = HnswSearchParams::new(k)
                .with_ef_search(ef_search)
                .with_oversample_factor(1.0);
            let res_a = idx_a.search(query, &params).expect("search a");
            let res_d = decoded.search(query, &params).expect("search d");
            assert_eq!(res_a.len(), k);
            let bits_a: Vec<(u32, u32)> = res_a.iter().map(|&(i, s)| (i, s.to_bits())).collect();
            let bits_d: Vec<(u32, u32)> = res_d.iter().map(|&(i, s)| (i, s.to_bits())).collect();
            assert_eq!(bits_a, bits_d, "score mismatch after roundtrip");
        }
    }
}

#[test]
fn hnsw_build_limiter_cancel_and_multithreaded_build() {
    let limiter = HnswBuildLimiter::new(1);
    let permit = limiter.try_acquire().expect("first permit");
    assert_eq!(limiter.active_builds(), 1);
    assert!(limiter.try_acquire().is_none());

    let dim = 64;
    let n = if cfg!(miri) { 8 } else { 20 };
    let flat = generate_clustered(dim, n, 4, 7);
    let cfg = HnswConfig {
        m: if cfg!(miri) { 4 } else { 8 },
        ef_construction: if cfg!(miri) { 10 } else { 24 },
        block_size: 64,
        num_threads: if cfg!(miri) { 1 } else { 4 },
        ..HnswConfig::default()
    };
    assert!(matches!(
        HnswIndex::build_with_limiter(&flat, dim, cfg, &limiter),
        Err(VectorError::BuildConcurrencyLimitReached { max_concurrent: 1 })
    ));
    drop(permit);
    assert_eq!(limiter.active_builds(), 0);

    let index = HnswIndex::build_with_limiter(&flat, dim, cfg, &limiter).expect("build ok");
    assert_eq!(index.len(), n);
    assert_eq!(limiter.active_builds(), 0);

    // Cooperative CancellationToken check.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let params = HnswSearchParams::new(5).with_cancel(cancel);
    assert!(matches!(
        index.search(&flat[0..dim], &params),
        Err(QuorixError::TaskCancelled { .. })
    ));
}

#[test]
fn async_fp32_rescorer_uses_single_read_batch_call() {
    let dim = 64;
    let n = if cfg!(miri) { 10 } else { 32 };
    let k = if cfg!(miri) { 3 } else { 5 };
    let m = if cfg!(miri) { 4 } else { 8 };
    let ef_construction = if cfg!(miri) { 10 } else { 32 };
    let ef_search = if cfg!(miri) { 10 } else { 24 };
    let flat = generate_clustered(dim, n, 4, 99);
    let base_offset = 4096u64;
    let mut data = vec![0u8; base_offset as usize];
    for &v in &flat {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let batch_calls = Arc::new(AtomicUsize::new(0));
    let ops_requested = Arc::new(AtomicUsize::new(0));
    let file = CountingMockFile {
        data,
        read_batch_calls: Arc::clone(&batch_calls),
        ops_requested: Arc::clone(&ops_requested),
    };
    let pool = AlignedBufPool::with_capacity(16);

    let cfg = HnswConfig {
        m,
        ef_construction,
        quantization: HnswQuantization::RaBitQ1,
        block_size: 64,
        ..HnswConfig::default()
    };
    let index = HnswIndex::build_from_flat(&flat, dim, cfg).expect("build");
    let query = &flat[3 * dim..4 * dim];
    let params = HnswSearchParams::new(k)
        .with_ef_search(ef_search)
        .with_oversample_factor(3.0);
    let stage1 = index.search(query, &params).expect("stage1");
    assert!(stage1.len() <= k * 3);

    let rescorer = AsyncFp32Rescorer::new(&file, &pool, base_offset, dim);
    let (rescored, stats) =
        block_on_ready(rescorer.rescore_candidates(query, &stage1, k, DistanceMetric::L2, None))
            .expect("rescore");

    assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ops_requested.load(Ordering::SeqCst), stage1.len());
    assert_eq!(stats.batch_calls, 1);
    assert_eq!(stats.vectors_fetched, stage1.len());
    assert_eq!(rescored.len(), k);
    assert_eq!(rescored[0].0, 3);
    assert!(rescored[0].1.abs() < 1.0e-5);
}
