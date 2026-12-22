//! IVF index backed by per-cluster 32-vector transposed 64B FastScan posting lists.

use crate::fastscan::FastScanFlatStore;
use crate::rabitq::{RaBitQBits, RaBitQStore};
use crate::rotation::CentroidRotator;
use crate::simd_exact::{ExactSimdBackend, l2_squared_f32_simd};
use crate::simd_fastscan::FastScanBackend;
use crate::{DistanceMetric, VectorError, validate_flat_len};

struct IvfCluster {
    centroid: Vec<f32>,
    doc_ids: Vec<u32>,
    posting: FastScanFlatStore,
}

/// Inverted-file index with contiguous 64B-aligned transposed FastScan cluster posting lists.
pub struct IvfFastScanIndex {
    dim: usize,
    bits: RaBitQBits,
    clusters: Vec<IvfCluster>,
}

impl IvfFastScanIndex {
    /// Trains `nlist` centroids via deterministic seeded Lloyd k-means (8 iterations) and builds
    /// one transposed [`FastScanFlatStore`] posting list per non-empty cluster.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        nlist: usize,
        bits: RaBitQBits,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let count = validate_flat_len(flat, dim)?;
        if count == 0 || nlist == 0 {
            return Ok(Self {
                dim,
                bits,
                clusters: Vec::new(),
            });
        }

        let k = nlist.min(count);
        let exact_backend = ExactSimdBackend::detect();
        let mut centroids: Vec<Vec<f32>> = (0..k)
            .map(|i| {
                let idx = (i * count) / k;
                flat[idx * dim..(idx + 1) * dim].to_vec()
            })
            .collect();

        let mut assignments = vec![0usize; count];
        let iters = if cfg!(miri) { 2 } else { 8 };
        for _ in 0..iters {
            let mut sums = vec![vec![0.0f64; dim]; k];
            let mut counts = vec![0usize; k];

            for (i, vec_slice) in flat.chunks_exact(dim).enumerate() {
                let mut best_c = 0usize;
                let mut best_d = f32::INFINITY;
                for (c, centroid) in centroids.iter().enumerate() {
                    let d = l2_squared_f32_simd(vec_slice, centroid, exact_backend);
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                assignments[i] = best_c;
                counts[best_c] += 1;
                for (dst, &v) in sums[best_c].iter_mut().zip(vec_slice.iter()) {
                    *dst += f64::from(v);
                }
            }

            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f64;
                    for (dst, &s) in centroids[c].iter_mut().zip(sums[c].iter()) {
                        *dst = (s * inv) as f32;
                    }
                }
            }
        }

        let mut member_ids = vec![Vec::new(); k];
        for (i, &c) in assignments.iter().enumerate() {
            member_ids[c].push(i as u32);
        }

        let mut clusters = Vec::with_capacity(k);
        for (c, ids) in member_ids.into_iter().enumerate() {
            if ids.is_empty() {
                continue;
            }
            let rotator = CentroidRotator::from_centroid(
                centroids[c].clone(),
                block_size,
                seed.wrapping_add(c as u64),
            )?;
            let mut rabitq = RaBitQStore::new(rotator, bits);
            for &doc_id in &ids {
                let row = &flat[(doc_id as usize) * dim..(doc_id as usize + 1) * dim];
                rabitq.encode(row)?;
            }
            let posting = FastScanFlatStore::from_rabitq_store(&rabitq);
            clusters.push(IvfCluster {
                centroid: centroids[c].clone(),
                doc_ids: ids,
                posting,
            });
        }

        Ok(Self {
            dim,
            bits,
            clusters,
        })
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Code bit width used inside cluster posting lists.
    #[must_use]
    pub fn bits(&self) -> RaBitQBits {
        self.bits
    }

    /// Number of non-empty cluster posting lists.
    #[must_use]
    pub fn num_clusters(&self) -> usize {
        self.clusters.len()
    }

    /// Searches the `nprobe` nearest cluster posting lists using FastScan and returns top `k`.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(u32, f32)>, VectorError> {
        self.search_with_backend(query, k, nprobe, metric, FastScanBackend::detect())
    }

    /// Searches the `nprobe` nearest cluster posting lists using an explicit FastScan backend.
    pub fn search_with_backend(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        metric: DistanceMetric,
        backend: FastScanBackend,
    ) -> Result<Vec<(u32, f32)>, VectorError> {
        if query.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        if k == 0 || nprobe == 0 || self.clusters.is_empty() {
            return Ok(Vec::new());
        }

        let exact_backend = ExactSimdBackend::detect();
        let mut cluster_dists: Vec<(usize, f32)> = self
            .clusters
            .iter()
            .enumerate()
            .map(|(idx, c)| (idx, l2_squared_f32_simd(query, &c.centroid, exact_backend)))
            .collect();
        cluster_dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        cluster_dists.truncate(nprobe.min(self.clusters.len()));

        let mut merged = Vec::new();
        for (cluster_idx, _) in cluster_dists {
            let cluster = &self.clusters[cluster_idx];
            let local_hits = cluster.posting.search_top_k_with_backend(
                query,
                k.min(cluster.posting.len()),
                metric,
                backend,
            )?;
            for (local_idx, score) in local_hits {
                merged.push((cluster.doc_ids[local_idx], score));
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(k);
        Ok(merged)
    }
}
