//! Centroid-centered randomized block Fast Hadamard Transform (Block-FHT).
//!
//! Vectors are centered around a shard-level centroid `c` (estimated from up to the first
//! [`CENTROID_SAMPLE_LIMIT`] vectors) and rotated by `P(x - c)`. `P` is an orthogonal linear map
//! composed of a deterministic seeded permutation, Rademacher sign flips, and block-wise
//! orthonormal Walsh-Hadamard transforms of size `64`, `128`, or `256`.
//!
//! Dimensions that are not a multiple of the configured block size are decomposed into full
//! blocks plus a minimal binary decomposition of the remainder. No power-of-two zero padding is
//! ever introduced (for example, `1536D` with `256`-wide blocks uses `6 x 256`, not `2048`).

use crate::VectorError;

/// Maximum number of initial shard vectors used to estimate the rotation centroid.
pub const CENTROID_SAMPLE_LIMIT: usize = 10_000;

/// Supported configured block widths for the block-wise Fast Hadamard Transform.
pub const SUPPORTED_BLOCK_SIZES: [usize; 3] = [64, 128, 256];

/// Deterministic `SplitMix64` PRNG used for permutation and Rademacher sign generation.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform integer in `[0, bound)` using rejection sampling to avoid modulo bias.
    fn below(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let bound_u64 = bound as u64;
        let zone = u64::MAX - (u64::MAX % bound_u64);
        loop {
            let value = self.next_u64();
            if value < zone {
                return (value % bound_u64) as usize;
            }
        }
    }
}

/// Decomposes `dim` into power-of-two blocks no larger than `block_size`.
fn decompose_blocks(dim: usize, block_size: usize) -> Vec<usize> {
    debug_assert!(block_size.is_power_of_two());
    let mut blocks = Vec::new();
    let mut remaining = dim;
    while remaining >= block_size {
        blocks.push(block_size);
        remaining -= block_size;
    }
    let mut candidate = block_size;
    while remaining > 0 {
        while candidate > remaining {
            candidate /= 2;
        }
        blocks.push(candidate);
        remaining -= candidate;
    }
    blocks
}

/// Applies an orthonormal in-place Fast Hadamard Transform to a power-of-two-length slice.
fn fht_in_place(data: &mut [f32]) {
    let n = data.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut half = 1usize;
    while half < n {
        let step = half * 2;
        for chunk_start in (0..n).step_by(step) {
            for offset in 0..half {
                let a = data[chunk_start + offset];
                let b = data[chunk_start + offset + half];
                data[chunk_start + offset] = a + b;
                data[chunk_start + offset + half] = a - b;
            }
        }
        half = step;
    }
    let inv_scale = 1.0f32 / (n as f32).sqrt();
    for value in data {
        *value *= inv_scale;
    }
}

/// Orthogonal centroid-centered randomized block Fast Hadamard rotator.
#[derive(Debug, Clone)]
pub struct CentroidRotator {
    dim: usize,
    configured_block_size: usize,
    blocks: Vec<usize>,
    seed: u64,
    centroid: Vec<f32>,
    centroid_rotated: Vec<f32>,
    sample_count: usize,
    /// Output position `i` receives signed coordinate `perm[i]`.
    perm: Vec<u32>,
    /// Rademacher sign flips (`+1.0` or `-1.0`) applied per output position.
    signs: Vec<f32>,
}

impl CentroidRotator {
    /// Creates a rotator with a zero centroid and deterministic seeded permutation/signs.
    ///
    /// `block_size` must be one of `64`, `128`, or `256`.
    pub fn new(dim: usize, block_size: usize, seed: u64) -> Result<Self, VectorError> {
        if dim == 0 {
            return Err(VectorError::ZeroDimension);
        }
        if !SUPPORTED_BLOCK_SIZES.contains(&block_size) {
            return Err(VectorError::InvalidBlockSize(block_size));
        }
        let blocks = decompose_blocks(dim, block_size);

        let mut rng = SplitMix64::new(seed);
        let mut perm: Vec<u32> = (0..dim as u32).collect();
        for i in (1..dim).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        let mut signs = Vec::with_capacity(dim);
        for _ in 0..dim {
            signs.push(if (rng.next_u64() & 1) == 0 {
                -1.0f32
            } else {
                1.0f32
            });
        }

        Ok(Self {
            dim,
            configured_block_size: block_size,
            blocks,
            seed,
            centroid: vec![0.0; dim],
            centroid_rotated: vec![0.0; dim],
            sample_count: 0,
            perm,
            signs,
        })
    }

    /// Creates a rotator and fits its centroid from up to the first
    /// [`CENTROID_SAMPLE_LIMIT`] vectors yielded by `vectors`.
    pub fn fit_from_iter<'a, I>(
        dim: usize,
        block_size: usize,
        seed: u64,
        vectors: I,
    ) -> Result<Self, VectorError>
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        let mut rotator = Self::new(dim, block_size, seed)?;
        rotator.fit_centroid(vectors)?;
        Ok(rotator)
    }

    /// Creates a rotator from an explicit pre-computed shard centroid vector.
    pub fn from_centroid(
        centroid: Vec<f32>,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let dim = centroid.len();
        let mut rotator = Self::new(dim, block_size, seed)?;
        rotator.centroid = centroid;
        let mut rotated = vec![0.0f32; dim];
        rotator.rotate_into(&rotator.centroid, &mut rotated)?;
        rotator.centroid_rotated = rotated;
        Ok(rotator)
    }

    /// Computes the centroid over up to the first [`CENTROID_SAMPLE_LIMIT`] vectors.
    ///
    /// Returns the number of vectors sampled. If no vectors are provided the centroid is all
    /// zeros. Vectors after the first `10_000` are not inspected, which keeps centroid fitting
    /// bounded on very large segments.
    pub fn fit_centroid<'a, I>(&mut self, vectors: I) -> Result<usize, VectorError>
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        self.fit_centroid_with_limit(vectors, CENTROID_SAMPLE_LIMIT)
    }

    fn fit_centroid_with_limit<'a, I>(
        &mut self,
        vectors: I,
        limit: usize,
    ) -> Result<usize, VectorError>
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        let mut sums = vec![0.0f64; self.dim];
        let mut count = 0usize;
        for vector in vectors {
            if count == limit {
                break;
            }
            if vector.len() != self.dim {
                return Err(VectorError::DimensionMismatch {
                    expected: self.dim,
                    actual: vector.len(),
                });
            }
            for (sum, &value) in sums.iter_mut().zip(vector.iter()) {
                *sum += f64::from(value);
            }
            count += 1;
        }
        if count == 0 {
            self.centroid.fill(0.0);
        } else {
            let inv = 1.0 / count as f64;
            for (dst, sum) in self.centroid.iter_mut().zip(sums.iter()) {
                *dst = (*sum * inv) as f32;
            }
        }
        self.sample_count = count;
        let mut rotated = vec![0.0f32; self.dim];
        self.rotate_into(&self.centroid, &mut rotated)?;
        self.centroid_rotated = rotated;
        Ok(count)
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured maximum block width (`64`, `128`, or `256`).
    #[must_use]
    pub fn configured_block_size(&self) -> usize {
        self.configured_block_size
    }

    /// Actual block lengths used for the FHT decomposition; their sum equals [`Self::dim`].
    #[must_use]
    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    /// Deterministic rotation seed.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of shard vectors used to fit the centroid (at most `10_000`).
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Shard centroid `c`.
    #[must_use]
    pub fn centroid(&self) -> &[f32] {
        &self.centroid
    }

    /// Rotated centroid `P(c)`.
    #[must_use]
    pub fn centroid_rotated(&self) -> &[f32] {
        &self.centroid_rotated
    }

    /// Decoded permutation mapping output position to source coordinate.
    #[must_use]
    pub fn permutation(&self) -> &[u32] {
        &self.perm
    }

    /// Rademacher signs applied after permutation.
    #[must_use]
    pub fn signs(&self) -> &[f32] {
        &self.signs
    }

    /// Computes `P(x)` without centering. `out` must have length [`Self::dim`].
    pub fn rotate_into(&self, input: &[f32], out: &mut [f32]) -> Result<(), VectorError> {
        if input.len() != self.dim || out.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: input.len().min(out.len()),
            });
        }
        for i in 0..self.dim {
            out[i] = self.signs[i] * input[self.perm[i] as usize];
        }
        self.apply_blocks_in_place(out);
        Ok(())
    }

    /// Computes `P(x - c)`. `out` must have length [`Self::dim`].
    pub fn rotate_centered_into(&self, input: &[f32], out: &mut [f32]) -> Result<(), VectorError> {
        if input.len() != self.dim || out.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: input.len().min(out.len()),
            });
        }
        for i in 0..self.dim {
            let source = self.perm[i] as usize;
            out[i] = self.signs[i] * (input[source] - self.centroid[source]);
        }
        self.apply_blocks_in_place(out);
        Ok(())
    }

    /// Allocates and returns `P(x)`.
    pub fn rotate(&self, input: &[f32]) -> Result<Vec<f32>, VectorError> {
        let mut out = vec![0.0f32; self.dim];
        self.rotate_into(input, &mut out)?;
        Ok(out)
    }

    /// Allocates and returns `P(x - c)`.
    pub fn rotate_centered(&self, input: &[f32]) -> Result<Vec<f32>, VectorError> {
        let mut out = vec![0.0f32; self.dim];
        self.rotate_centered_into(input, &mut out)?;
        Ok(out)
    }

    /// Applies the inverse orthogonal map `P^{-1} = P^T`.
    pub fn unrotate(&self, rotated: &[f32]) -> Result<Vec<f32>, VectorError> {
        if rotated.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: rotated.len(),
            });
        }
        let mut temp = rotated.to_vec();
        self.apply_blocks_in_place(&mut temp);
        let mut out = vec![0.0f32; self.dim];
        for (i, &signed) in temp.iter().enumerate() {
            let source = self.perm[i] as usize;
            out[source] = self.signs[i] * signed;
        }
        Ok(out)
    }

    fn apply_blocks_in_place(&self, data: &mut [f32]) {
        let mut start = 0usize;
        for &block_len in &self.blocks {
            let end = start + block_len;
            fht_in_place(&mut data[start..end]);
            start = end;
        }
        debug_assert_eq!(start, self.dim);
    }
}

#[cfg(test)]
mod tests {
    use super::{CENTROID_SAMPLE_LIMIT, CentroidRotator, decompose_blocks};

    fn pseudo_vector(dim: usize, seed: u64, offset: f32) -> Vec<f32> {
        let mut state = seed ^ 0x1234_5678_9abc_def0;
        let mut out = Vec::with_capacity(dim);
        for i in 0..dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 11) as f64 / (1u64 << 53) as f64) as f32;
            out.push((unit * 2.0 - 1.0) * (0.5 + i as f32 * 0.001) + offset);
        }
        out
    }

    fn norm(value: &[f32]) -> f32 {
        value.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn block_decomposition_has_no_padding_bloat() {
        assert_eq!(decompose_blocks(1536, 256), vec![256; 6]);
        assert_eq!(decompose_blocks(768, 256), vec![256; 3]);
        assert_eq!(decompose_blocks(1024, 256), vec![256; 4]);
        assert_eq!(decompose_blocks(384, 128), vec![128; 3]);
        assert_eq!(decompose_blocks(1000, 256).iter().sum::<usize>(), 1000);
        assert!(
            decompose_blocks(1000, 256)
                .iter()
                .all(|&b| b.is_power_of_two() && b <= 256)
        );
        assert_eq!(decompose_blocks(384, 64), vec![64; 6]);
        assert_eq!(decompose_blocks(384, 256), vec![256, 128]);
    }

    #[test]
    fn fht_rotation_is_orthogonal_and_invertible() {
        let dims: &[usize] = if cfg!(miri) {
            &[64, 100]
        } else {
            &[384, 768, 1024, 1536, 100, 1000]
        };
        let block_sizes: &[usize] = if cfg!(miri) { &[64] } else { &[64, 128, 256] };
        for &dim in dims {
            for &block_size in block_sizes {
                let rotator = CentroidRotator::new(dim, block_size, 0xfeed_beef)
                    .expect("valid rotator configuration");
                assert_eq!(rotator.blocks().iter().sum::<usize>(), dim);
                let input = pseudo_vector(dim, dim as u64 + block_size as u64, 0.25);
                let rotated = rotator.rotate(&input).expect("rotate");
                let input_norm = norm(&input);
                let rotated_norm = norm(&rotated);
                assert!(
                    (input_norm - rotated_norm).abs() <= 1.0e-4 * input_norm.max(1.0),
                    "norm drift for dim={dim} block={block_size}: {input_norm} vs {rotated_norm}"
                );
                let recovered = rotator.unrotate(&rotated).expect("unrotate");
                let max_err = input
                    .iter()
                    .zip(recovered.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1.0e-4, "inverse error {max_err}");
            }
        }
    }

    #[test]
    fn deterministic_seed_and_distinct_seeds() {
        let dim = 256;
        let a = CentroidRotator::new(dim, 64, 42).expect("rotator");
        let b = CentroidRotator::new(dim, 64, 42).expect("rotator");
        let c = CentroidRotator::new(dim, 64, 43).expect("rotator");
        assert_eq!(a.permutation(), b.permutation());
        assert_eq!(a.signs(), b.signs());
        assert_ne!(a.permutation(), c.permutation());
    }

    #[test]
    fn centroid_uses_only_first_ten_thousand_vectors() {
        let dim = 16;
        let limit = if cfg!(miri) {
            64
        } else {
            CENTROID_SAMPLE_LIMIT
        };
        let mut flat = Vec::with_capacity((limit + 8) * dim);
        for i in 0..limit {
            flat.extend_from_slice(&[(i % 7) as f32 * 0.25, 1.0, -0.5, 2.0]);
            flat.extend(std::iter::repeat_n(0.0f32, dim - 4));
        }
        // Outliers beyond the sample limit must not affect the centroid.
        for _ in 0..8 {
            flat.extend(std::iter::repeat_n(1.0e6f32, dim));
        }
        let mut rotator = CentroidRotator::new(dim, 64, 7).expect("rotator");
        let used = if cfg!(miri) {
            rotator
                .fit_centroid_with_limit(flat.chunks_exact(dim), limit)
                .expect("fit centroid")
        } else {
            rotator
                .fit_centroid(flat.chunks_exact(dim))
                .expect("fit centroid")
        };
        assert_eq!(used, limit);
        let expected_first = (0..limit)
            .map(|i| f64::from((i % 7) as f32 * 0.25))
            .sum::<f64>()
            / limit as f64;
        assert!((rotator.centroid()[0] as f64 - expected_first).abs() < 1.0e-4);
        assert!((rotator.centroid()[1] - 1.0).abs() < 1.0e-5);
        assert!((rotator.centroid()[2] + 0.5).abs() < 1.0e-5);
        // Centered rotation removes the centroid: rotating the centroid yields zero.
        let centered = rotator.rotate_centered(rotator.centroid()).expect("rotate");
        assert!(norm(&centered) < 1.0e-4);
    }

    #[test]
    fn centered_rotation_preserves_centered_norm() {
        let (dim, block_size, sample_count) = if cfg!(miri) {
            (64, 64, 8)
        } else {
            (384, 128, 32)
        };
        let vectors: Vec<Vec<f32>> = (0..sample_count)
            .map(|i| pseudo_vector(dim, i + 1, 0.75))
            .collect();
        let rotator =
            CentroidRotator::fit_from_iter(dim, block_size, 99, vectors.iter().map(Vec::as_slice))
                .expect("fit");
        let input = pseudo_vector(dim, 777, 0.75);
        let centered_input: Vec<f32> = input
            .iter()
            .zip(rotator.centroid().iter())
            .map(|(x, c)| x - c)
            .collect();
        let rotated = rotator.rotate_centered(&input).expect("rotate centered");
        let expected = norm(&centered_input);
        let actual = norm(&rotated);
        assert!((expected - actual).abs() <= 1.0e-4 * expected.max(1.0));
        let recovered = rotator.unrotate(&rotated).expect("unrotate");
        for (i, &value) in centered_input.iter().enumerate() {
            assert!((value - recovered[i]).abs() <= 1.0e-4);
        }
    }
}
