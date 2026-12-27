//! Unified zero-copy quantized vector storage backing `in_memory` HNSW.

use crate::bitplane::BitplaneQuery4;
use crate::fp16_store::{Fp16PreparedQuery, Fp16Store};
use crate::hnsw::config::{HnswConfig, HnswQuantization};
use crate::rabitq::{RaBitQBits, RaBitQFactors, RaBitQSimdQuery, RaBitQStore};
use crate::rotation::CentroidRotator;
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
};
use crate::sq8::{Sq8SimdQuery, Sq8Store};
use crate::{DistanceMetric, VectorError, validate_flat_len};

const STORE_MAGIC: [u8; 4] = *b"QHVS";
const STORE_FORMAT_VERSION: u16 = 1;
const STORE_HEADER_LEN: usize = 64;

/// Unified quantized vector storage storing each vector's code exactly once in memory.
#[derive(Debug, Clone)]
pub enum HnswVectorStore {
    /// 1-bit RaBitQ scored with 4-bitplane `VPOPCNTDQ`/AVX2/NEON `vcntq_u8`.
    RaBitQ1(RaBitQStore),
    /// 2-bit RaBitQ/OSQ scored with `VNNI`/AVX2/NEON `UDOT`.
    RaBitQ2(RaBitQStore),
    /// 4-bit RaBitQ/OSQ scored with `VNNI`/AVX2/NEON `UDOT`.
    RaBitQ4(RaBitQStore),
    /// 8-bit scalar quantization scored with `VNNI`/AVX2/NEON `UDOT`.
    Sq8(Sq8Store),
    /// IEEE 754 binary16 scored with `vcvt_f32_f16`/AVX-512/F16C.
    Fp16(Fp16Store),
    /// Full FP32 scored with `AVX-512F`/`AVX2+FMA`/`NEON`.
    Fp32 {
        /// Vector dimension.
        dim: usize,
        /// Flat row-major vectors (`len == count * dim`).
        vectors: Vec<f32>,
    },
}

/// Prepared query state matching the active [`HnswVectorStore`] variant.
#[derive(Debug, Clone)]
pub enum HnswPreparedQuery {
    /// Prepared 4-bitplane query for 1-bit RaBitQ.
    RaBitQ1(Box<BitplaneQuery4>),
    /// Prepared `u8` query for 2-bit/4-bit RaBitQ.
    RaBitQSimd(RaBitQSimdQuery),
    /// Prepared `u8` query for SQ8.
    Sq8(Sq8SimdQuery),
    /// Prepared rotated query for FP16.
    Fp16 {
        /// Prepared rotated query.
        prepared: Fp16PreparedQuery,
        /// Selected exact SIMD backend.
        backend: ExactSimdBackend,
    },
    /// Raw FP32 query vector.
    Fp32 {
        /// Query coordinates.
        query: Vec<f32>,
        /// Selected exact SIMD backend.
        backend: ExactSimdBackend,
    },
}

impl HnswPreparedQuery {
    /// Higher-is-better similarity/score for `store[idx]`.
    #[inline]
    #[must_use]
    pub fn score(&self, store: &HnswVectorStore, idx: usize, metric: DistanceMetric) -> f32 {
        match (self, store) {
            (Self::RaBitQ1(pq), HnswVectorStore::RaBitQ1(s)) => s.score_bitplane4(pq, idx, metric),
            (Self::RaBitQSimd(pq), HnswVectorStore::RaBitQ2(s))
            | (Self::RaBitQSimd(pq), HnswVectorStore::RaBitQ4(s)) => s.score_simd(pq, idx, metric),
            (Self::Sq8(pq), HnswVectorStore::Sq8(s)) => s.score_simd(pq, idx, metric),
            (Self::Fp16 { prepared, backend }, HnswVectorStore::Fp16(s)) => {
                s.score_simd(prepared, idx, metric, *backend)
            }
            (Self::Fp32 { query, backend }, HnswVectorStore::Fp32 { dim, vectors }) => {
                let row = &vectors[idx * dim..(idx + 1) * dim];
                match metric {
                    DistanceMetric::L2 => -l2_squared_f32_simd(query, row, *backend),
                    DistanceMetric::InnerProduct => dot_f32_simd(query, row, *backend),
                    DistanceMetric::Cosine => cosine_similarity_f32_simd(query, row, *backend),
                }
            }
            _ => unreachable!("prepared query variant always matches store variant"),
        }
    }

    /// Lower-is-better distance (`L2²`, `-IP`, or `1 - cosine`).
    #[inline]
    #[must_use]
    pub fn distance(&self, store: &HnswVectorStore, idx: usize, metric: DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::L2 | DistanceMetric::InnerProduct => -self.score(store, idx, metric),
            DistanceMetric::Cosine => 1.0 - self.score(store, idx, metric),
        }
    }
}

impl HnswVectorStore {
    /// Builds the configured quantized vector store from a flat row-major FP32 dataset.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
    ) -> Result<Self, VectorError> {
        let _ = validate_flat_len(flat, dim)?;
        match config.quantization {
            HnswQuantization::RaBitQ1 => Ok(Self::RaBitQ1(RaBitQStore::build_from_flat(
                flat,
                dim,
                RaBitQBits::One,
                config.block_size,
                config.seed,
            )?)),
            HnswQuantization::RaBitQ2 => Ok(Self::RaBitQ2(RaBitQStore::build_from_flat(
                flat,
                dim,
                RaBitQBits::Two,
                config.block_size,
                config.seed,
            )?)),
            HnswQuantization::RaBitQ4 => Ok(Self::RaBitQ4(RaBitQStore::build_from_flat(
                flat,
                dim,
                RaBitQBits::Four,
                config.block_size,
                config.seed,
            )?)),
            HnswQuantization::Sq8 => Ok(Self::Sq8(Sq8Store::build_from_flat(
                flat,
                dim,
                config.block_size,
                config.seed,
            )?)),
            HnswQuantization::Fp16 => Ok(Self::Fp16(Fp16Store::build_from_flat(
                flat,
                dim,
                config.block_size,
                config.seed,
            )?)),
            HnswQuantization::Fp32 => Ok(Self::Fp32 {
                dim,
                vectors: flat.to_vec(),
            }),
        }
    }

    /// Builds the configured quantized vector store using a pre-existing shard centroid and
    /// `config.seed` without re-fitting the centroid.
    pub fn build_from_flat_with_centroid(
        flat: &[f32],
        dim: usize,
        config: HnswConfig,
        centroid: &[f32],
    ) -> Result<Self, VectorError> {
        let count = validate_flat_len(flat, dim)?;
        if centroid.len() != dim {
            return Err(VectorError::DimensionMismatch {
                expected: dim,
                actual: centroid.len(),
            });
        }
        match config.quantization {
            HnswQuantization::RaBitQ1 => {
                let rotator = CentroidRotator::from_centroid(
                    centroid.to_vec(),
                    config.block_size,
                    config.seed,
                )?;
                let mut store = RaBitQStore::new(rotator, RaBitQBits::One);
                store.encode_batch(flat.chunks_exact(dim))?;
                Ok(Self::RaBitQ1(store))
            }
            HnswQuantization::RaBitQ2 => {
                let rotator = CentroidRotator::from_centroid(
                    centroid.to_vec(),
                    config.block_size,
                    config.seed,
                )?;
                let mut store = RaBitQStore::new(rotator, RaBitQBits::Two);
                store.encode_batch(flat.chunks_exact(dim))?;
                Ok(Self::RaBitQ2(store))
            }
            HnswQuantization::RaBitQ4 => {
                let rotator = CentroidRotator::from_centroid(
                    centroid.to_vec(),
                    config.block_size,
                    config.seed,
                )?;
                let mut store = RaBitQStore::new(rotator, RaBitQBits::Four);
                store.encode_batch(flat.chunks_exact(dim))?;
                Ok(Self::RaBitQ4(store))
            }
            HnswQuantization::Sq8 => {
                let rotator = CentroidRotator::from_centroid(
                    centroid.to_vec(),
                    config.block_size,
                    config.seed,
                )?;
                let mut store = Sq8Store::new(rotator);
                store.encode_batch(flat.chunks_exact(dim))?;
                Ok(Self::Sq8(store))
            }
            HnswQuantization::Fp16 => {
                let rotator = CentroidRotator::from_centroid(
                    centroid.to_vec(),
                    config.block_size,
                    config.seed,
                )?;
                let mut store = Fp16Store::new(rotator);
                store.encode_batch(flat.chunks_exact(dim))?;
                Ok(Self::Fp16(store))
            }
            HnswQuantization::Fp32 => {
                let _ = count;
                Ok(Self::Fp32 {
                    dim,
                    vectors: flat.to_vec(),
                })
            }
        }
    }

    /// Returns the underlying [`CentroidRotator`] for quantized stores (`None` for raw FP32).
    #[must_use]
    pub fn rotator(&self) -> Option<&CentroidRotator> {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => Some(s.rotator()),
            Self::Sq8(s) => Some(s.rotator()),
            Self::Fp16(s) => Some(s.rotator()),
            Self::Fp32 { .. } => None,
        }
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => s.dim(),
            Self::Sq8(s) => s.dim(),
            Self::Fp16(s) => s.dim(),
            Self::Fp32 { dim, .. } => *dim,
        }
    }

    /// Number of vectors stored.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => s.len(),
            Self::Sq8(s) => s.len(),
            Self::Fp16(s) => s.len(),
            Self::Fp32 { dim, vectors } => vectors.len() / dim,
        }
    }

    /// Returns whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Active quantization variant.
    #[must_use]
    pub const fn quantization(&self) -> HnswQuantization {
        match self {
            Self::RaBitQ1(_) => HnswQuantization::RaBitQ1,
            Self::RaBitQ2(_) => HnswQuantization::RaBitQ2,
            Self::RaBitQ4(_) => HnswQuantization::RaBitQ4,
            Self::Sq8(_) => HnswQuantization::Sq8,
            Self::Fp16(_) => HnswQuantization::Fp16,
            Self::Fp32 { .. } => HnswQuantization::Fp32,
        }
    }

    /// Heap footprint of quantized codes and parallel SoA factors in bytes.
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => s.memory_footprint_bytes(),
            Self::Sq8(s) => s.memory_footprint_bytes(),
            Self::Fp16(s) => s.memory_footprint_bytes(),
            Self::Fp32 { vectors, .. } => vectors.capacity() * 4,
        }
    }

    /// Prepares query state matching this store's quantization and host SIMD backend.
    pub fn prepare_query(&self, query: &[f32]) -> Result<HnswPreparedQuery, VectorError> {
        let dim = self.dim();
        if query.len() != dim {
            return Err(VectorError::DimensionMismatch {
                expected: dim,
                actual: query.len(),
            });
        }
        match self {
            Self::RaBitQ1(s) => Ok(HnswPreparedQuery::RaBitQ1(Box::new(
                s.prepare_query_bitplane4(query)?,
            ))),
            Self::RaBitQ2(s) | Self::RaBitQ4(s) => {
                Ok(HnswPreparedQuery::RaBitQSimd(s.prepare_query_simd(query)?))
            }
            Self::Sq8(s) => Ok(HnswPreparedQuery::Sq8(s.prepare_query_simd(query)?)),
            Self::Fp16(s) => Ok(HnswPreparedQuery::Fp16 {
                prepared: s.prepare_query(query)?,
                backend: ExactSimdBackend::detect(),
            }),
            Self::Fp32 { .. } => Ok(HnswPreparedQuery::Fp32 {
                query: query.to_vec(),
                backend: ExactSimdBackend::detect(),
            }),
        }
    }

    /// Serializes the vector store deterministically in Little-Endian with 64B-aligned codes.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; STORE_HEADER_LEN];
        buf[0..4].copy_from_slice(&STORE_MAGIC);
        buf[4..6].copy_from_slice(&STORE_FORMAT_VERSION.to_le_bytes());
        buf[6] = self.quantization() as u8;
        buf[8..12].copy_from_slice(&(self.dim() as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.len() as u32).to_le_bytes());

        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => {
                write_rotator_meta(&mut buf, s.rotator());
                let c_off = pad_append_f32(&mut buf, s.rotator().centroid());
                let codes_off = pad_append_bytes(&mut buf, s.codes());
                let fac_off = pad_append_factors(&mut buf, s.factors());
                write_offsets(
                    &mut buf,
                    c_off,
                    codes_off,
                    s.codes().len(),
                    fac_off,
                    s.factors().len(),
                );
            }
            Self::Sq8(s) => {
                write_rotator_meta(&mut buf, s.rotator());
                let c_off = pad_append_f32(&mut buf, s.rotator().centroid());
                let codes_off = pad_append_bytes(&mut buf, s.codes());
                let fac_off = pad_append_factors(&mut buf, s.factors());
                write_offsets(
                    &mut buf,
                    c_off,
                    codes_off,
                    s.codes().len(),
                    fac_off,
                    s.factors().len(),
                );
            }
            Self::Fp16(s) => {
                write_rotator_meta(&mut buf, s.rotator());
                let c_off = pad_append_f32(&mut buf, s.rotator().centroid());
                let mut raw_u16 = Vec::with_capacity(s.codes().len() * 2);
                for &v in s.codes() {
                    raw_u16.extend_from_slice(&v.to_le_bytes());
                }
                let codes_off = pad_append_bytes(&mut buf, &raw_u16);
                write_offsets(&mut buf, c_off, codes_off, raw_u16.len(), 0, 0);
            }
            Self::Fp32 { vectors, .. } => {
                let codes_off = pad_append_f32(&mut buf, vectors);
                write_offsets(&mut buf, 0, codes_off, vectors.len() * 4, 0, 0);
            }
        }
        buf
    }

    /// Computes the heap bytes that [`Self::decode_bytes`] will allocate, reading only the header.
    pub fn encoded_heap_bytes(bytes: &[u8]) -> Result<usize, VectorError> {
        if bytes.len() < STORE_HEADER_LEN || bytes[0..4] != STORE_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW vector store magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != STORE_FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW vector store version {version}"
            )));
        }
        let quant = HnswQuantization::from_tag(bytes[6])?;
        let dim = read_u32(bytes, 8)? as usize;
        let count = read_u32(bytes, 12)? as usize;
        let codes_len = read_u64(bytes, 48)? as usize;
        let centroid_bytes = if matches!(quant, HnswQuantization::Fp32) {
            0usize
        } else {
            dim.checked_mul(4).ok_or_else(|| {
                VectorError::InvalidHnswFormat("centroid byte length overflow".to_owned())
            })?
        };
        let factors_bytes = match quant {
            HnswQuantization::RaBitQ1
            | HnswQuantization::RaBitQ2
            | HnswQuantization::RaBitQ4
            | HnswQuantization::Sq8 => count
                .checked_mul(std::mem::size_of::<RaBitQFactors>())
                .ok_or_else(|| {
                    VectorError::InvalidHnswFormat("factors byte length overflow".to_owned())
                })?,
            HnswQuantization::Fp16 | HnswQuantization::Fp32 => 0usize,
        };
        codes_len
            .checked_add(centroid_bytes)
            .and_then(|v| v.checked_add(factors_bytes))
            .ok_or_else(|| VectorError::InvalidHnswFormat("store heap size overflow".to_owned()))
    }

    /// Decodes a vector store previously emitted by [`Self::encode_bytes`].
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, VectorError> {
        if bytes.len() < STORE_HEADER_LEN || bytes[0..4] != STORE_MAGIC {
            return Err(VectorError::InvalidHnswFormat(
                "invalid HNSW vector store magic or header".to_owned(),
            ));
        }
        let version = read_u16(bytes, 4)?;
        if version != STORE_FORMAT_VERSION {
            return Err(VectorError::InvalidHnswFormat(format!(
                "unsupported HNSW vector store version {version}"
            )));
        }
        let quant = HnswQuantization::from_tag(bytes[6])?;
        let dim = read_u32(bytes, 8)? as usize;
        let count = read_u32(bytes, 12)? as usize;
        let block_size = read_u16(bytes, 16)? as usize;
        let seed = read_u64(bytes, 24)?;
        let centroid_off = read_u64(bytes, 32)? as usize;
        let codes_off = read_u64(bytes, 40)? as usize;
        let codes_len = read_u64(bytes, 48)? as usize;
        let fac_off = read_u64(bytes, 56)? as usize;

        if dim == 0 {
            return Err(VectorError::ZeroDimension);
        }

        let decode_rotator = || -> Result<CentroidRotator, VectorError> {
            let slice = bytes
                .get(centroid_off..centroid_off.saturating_add(dim * 4))
                .ok_or_else(|| {
                    VectorError::InvalidHnswFormat("centroid slice out of bounds".to_owned())
                })?;
            let centroid = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            CentroidRotator::from_centroid(centroid, block_size, seed)
        };
        let decode_factors = || -> Result<Vec<RaBitQFactors>, VectorError> {
            let slice = bytes
                .get(fac_off..fac_off.saturating_add(count * 8))
                .ok_or_else(|| {
                    VectorError::InvalidHnswFormat("factors slice out of bounds".to_owned())
                })?;
            Ok(slice
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    RaBitQFactors::new(
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    )
                })
                .collect())
        };
        let code_slice = bytes
            .get(codes_off..codes_off.saturating_add(codes_len))
            .ok_or_else(|| {
                VectorError::InvalidHnswFormat("codes slice out of bounds".to_owned())
            })?;

        match quant {
            HnswQuantization::RaBitQ1 => Ok(Self::RaBitQ1(RaBitQStore::from_parts(
                decode_rotator()?,
                RaBitQBits::One,
                code_slice.to_vec(),
                decode_factors()?,
            )?)),
            HnswQuantization::RaBitQ2 => Ok(Self::RaBitQ2(RaBitQStore::from_parts(
                decode_rotator()?,
                RaBitQBits::Two,
                code_slice.to_vec(),
                decode_factors()?,
            )?)),
            HnswQuantization::RaBitQ4 => Ok(Self::RaBitQ4(RaBitQStore::from_parts(
                decode_rotator()?,
                RaBitQBits::Four,
                code_slice.to_vec(),
                decode_factors()?,
            )?)),
            HnswQuantization::Sq8 => Ok(Self::Sq8(Sq8Store::from_parts(
                decode_rotator()?,
                code_slice.to_vec(),
                decode_factors()?,
            )?)),
            HnswQuantization::Fp16 => {
                if !codes_len.is_multiple_of(2) {
                    return Err(VectorError::InvalidHnswFormat(
                        "FP16 byte length must be even".to_owned(),
                    ));
                }
                let codes = code_slice
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Ok(Self::Fp16(Fp16Store::from_parts(decode_rotator()?, codes)?))
            }
            HnswQuantization::Fp32 => {
                if codes_len != count * dim * 4 {
                    return Err(VectorError::InvalidHnswFormat(
                        "FP32 byte length does not match count * dim * 4".to_owned(),
                    ));
                }
                let vectors = code_slice
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Self::Fp32 { dim, vectors })
            }
        }
    }
}

fn write_rotator_meta(buf: &mut [u8], rotator: &CentroidRotator) {
    buf[16..18].copy_from_slice(&(rotator.configured_block_size() as u16).to_le_bytes());
    buf[24..32].copy_from_slice(&rotator.seed().to_le_bytes());
}

fn write_offsets(
    buf: &mut [u8],
    centroid_off: usize,
    codes_off: usize,
    codes_len: usize,
    fac_off: usize,
    _fac_count: usize,
) {
    buf[32..40].copy_from_slice(&(centroid_off as u64).to_le_bytes());
    buf[40..48].copy_from_slice(&(codes_off as u64).to_le_bytes());
    buf[48..56].copy_from_slice(&(codes_len as u64).to_le_bytes());
    buf[56..64].copy_from_slice(&(fac_off as u64).to_le_bytes());
}

fn pad64(buf: &mut Vec<u8>) -> usize {
    let rem = buf.len() % 64;
    if rem != 0 {
        buf.resize(buf.len() + (64 - rem), 0);
    }
    buf.len()
}

fn pad_append_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let off = pad64(buf);
    buf.extend_from_slice(bytes);
    off
}

fn pad_append_f32(buf: &mut Vec<u8>, vals: &[f32]) -> usize {
    let off = pad64(buf);
    buf.reserve(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    off
}

fn pad_append_factors(buf: &mut Vec<u8>, factors: &[RaBitQFactors]) -> usize {
    let off = pad64(buf);
    buf.reserve(factors.len() * 8);
    for f in factors {
        buf.extend_from_slice(&f.f_add.to_le_bytes());
        buf.extend_from_slice(&f.f_rescale.to_le_bytes());
    }
    off
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, VectorError> {
    let s = bytes
        .get(off..off + 2)
        .ok_or_else(|| VectorError::InvalidHnswFormat("truncated u16".to_owned()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, VectorError> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| VectorError::InvalidHnswFormat("truncated u32".to_owned()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, VectorError> {
    let s = bytes
        .get(off..off + 8)
        .ok_or_else(|| VectorError::InvalidHnswFormat("truncated u64".to_owned()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}
