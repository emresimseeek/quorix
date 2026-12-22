//! `O_DIRECT`-only `.qvec` writer emitting fixed 4KB sector-packed FP16/FP32 graphs.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};
use quorix_storage::{AlignedBufPool, OpenFlags, RandomReadWrite, StorageIo, SyncMode};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::DistanceMetric;
use crate::qvec::format::{
    QVEC_MAX_DOC_ID, QVEC_SECTOR_SIZE, QVEC_TRAILER_LEN, QVEC_TRAILER_MAGIC, QvecFieldMeta,
    QvecFooter, QvecFormatError, QvecHeader, QvecSectorLayout, QvecTrailer, QvecVectorEncoding,
    checked_sector_offset,
};
use crate::scoring::ScoreTransform;

/// Input specification for one vector field written to a `.qvec` file.
#[derive(Debug, Clone)]
pub struct QvecFieldInput {
    /// Stable field identifier.
    pub field_id: u32,
    /// Vector dimension.
    pub dim: usize,
    /// Fixed neighbor slot count per node.
    pub max_degree: usize,
    /// Element encoding (`Fp16` or `Fp32`).
    pub encoding: QvecVectorEncoding,
    /// Internal distance metric.
    pub metric: DistanceMetric,
    /// Optional OpenSearch 3.10.1 score transform.
    pub score_transform: Option<ScoreTransform>,
    /// Entry-point / medoid node ID (`0` when empty).
    pub medoid_node_id: u32,
    /// Compact `node_id -> doc_id` mapping (`len == node_count`).
    pub doc_ids: Vec<u32>,
    /// Contiguous row-major FP32 vectors (`len == node_count * dim`).
    pub vectors: Vec<f32>,
    /// Per-node neighbor lists (`len == node_count`, each inner slice `<= max_degree`).
    pub neighbors: Vec<Vec<u32>>,
}

impl QvecFieldInput {
    /// Validates dimensions, neighbor bounds, and `doc_id <= i32::MAX` before writing.
    pub fn validate(&self) -> Result<QvecSectorLayout, QvecFormatError> {
        let layout = QvecSectorLayout::compute(self.dim, self.max_degree, self.encoding)?;
        let node_count = self.doc_ids.len();
        let _ = u32::try_from(node_count).map_err(|_| {
            QvecFormatError::InvalidArgument("field node_count exceeds u32::MAX".to_owned())
        })?;
        let expected_vec_len = node_count.checked_mul(self.dim).ok_or_else(|| {
            QvecFormatError::InvalidArgument("field vectors length overflow".to_owned())
        })?;
        if self.vectors.len() != expected_vec_len {
            return Err(QvecFormatError::InvalidArgument(format!(
                "field {} vectors len {} != node_count * dim ({expected_vec_len})",
                self.field_id,
                self.vectors.len()
            )));
        }
        if self.neighbors.len() != node_count {
            return Err(QvecFormatError::InvalidArgument(format!(
                "field {} neighbors len {} != node_count ({node_count})",
                self.field_id,
                self.neighbors.len()
            )));
        }
        if node_count > 0 && self.medoid_node_id as usize >= node_count {
            return Err(QvecFormatError::InvalidArgument(format!(
                "field {} medoid_node_id {} out of range ({node_count})",
                self.field_id, self.medoid_node_id
            )));
        }
        for (idx, &doc_id) in self.doc_ids.iter().enumerate() {
            if doc_id > QVEC_MAX_DOC_ID {
                return Err(QvecFormatError::InvalidArgument(format!(
                    "field {} doc_id[{idx}]={doc_id} exceeds i32::MAX",
                    self.field_id
                )));
            }
        }
        for (node_idx, nbrs) in self.neighbors.iter().enumerate() {
            if nbrs.len() > self.max_degree {
                return Err(QvecFormatError::InvalidArgument(format!(
                    "field {} node {node_idx} neighbor count {} exceeds max_degree {}",
                    self.field_id,
                    nbrs.len(),
                    self.max_degree
                )));
            }
            for &nbr in nbrs {
                if nbr as usize >= node_count {
                    return Err(QvecFormatError::InvalidArgument(format!(
                        "field {} node {node_idx} neighbor {nbr} out of range ({node_count})",
                        self.field_id
                    )));
                }
            }
        }
        if let Some(transform) = self.score_transform {
            transform
                .validate()
                .map_err(|err| QvecFormatError::InvalidArgument(err.to_string()))?;
            if transform.internal_metric() != Some(self.metric) {
                return Err(QvecFormatError::InvalidArgument(format!(
                    "field {} score_transform space [{}] does not match metric [{:?}]",
                    self.field_id,
                    transform.space_type.as_str(),
                    self.metric
                )));
            }
        }
        Ok(layout)
    }
}

/// Summary returned after durably writing and fsyncing a `.qvec` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QvecWriteSummary {
    /// Total 4KB-aligned file size written on disk.
    pub file_size_bytes: u64,
    /// Full-file XXH3-128 checksum covering `0..EOF - 16`.
    pub file_xxh3_128: u128,
    /// Footer XXH3-64 checksum covering `footer_offset..footer_offset + footer_len`.
    pub footer_xxh3_64: u64,
    /// Per-field metadata persisted into the footer.
    pub fields: Vec<QvecFieldMeta>,
}

/// Builder that writes an `O_DIRECT`-only `.qvec` file using 4KB-aligned [`quorix_storage::AlignedBuf`] I/O.
#[derive(Debug, Default)]
pub struct QvecWriter {
    segment_ulid: [u8; 16],
    fields: Vec<QvecFieldInput>,
    seen_field_ids: HashSet<u32>,
}

impl QvecWriter {
    /// Creates a new `.qvec` writer for `segment_ulid`.
    #[must_use]
    pub fn new(segment_ulid: [u8; 16]) -> Self {
        Self {
            segment_ulid,
            fields: Vec::new(),
            seen_field_ids: HashSet::new(),
        }
    }

    /// Registers a field to be packed into fixed 4KB sectors inside the `.qvec` file.
    pub fn add_field(&mut self, field: QvecFieldInput) -> Result<(), QvecFormatError> {
        let _ = field.validate()?;
        if !self.seen_field_ids.insert(field.field_id) {
            return Err(QvecFormatError::InvalidArgument(format!(
                "duplicate .qvec field_id {}",
                field.field_id
            )));
        }
        self.fields.push(field);
        Ok(())
    }

    /// Writes, checksums, and fsyncs the `.qvec` file strictly via [`StorageIo::open_direct`].
    pub async fn write_to_path<S: StorageIo>(
        &self,
        io: &S,
        pool: &Arc<AlignedBufPool>,
        path: &Path,
    ) -> QuorixResult<QvecWriteSummary> {
        let field_count =
            u32::try_from(self.fields.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "field_count exceeds u32::MAX".to_owned(),
            })?;

        let file = io.open_direct(path, OpenFlags::create_truncate()).await?;
        let mut file_hasher = Xxh3::new();
        let mut write_buf = pool.acquire(QVEC_SECTOR_SIZE);

        // Sector 0: 64B header + zero padding to 4096 B.
        let header = QvecHeader::new(self.segment_ulid, field_count);
        let mut header_sector = [0u8; QVEC_SECTOR_SIZE];
        header_sector[..64].copy_from_slice(&header.encode());
        file_hasher.update(&header_sector);
        write_buf.copy_from_slice(&header_sector);
        let (res, returned) = file.write_at(0, write_buf, SyncMode::None).await;
        write_buf = returned;
        ensure_full_write(res?, QVEC_SECTOR_SIZE, 0)?;

        let mut next_sector: u64 = 1;
        let mut field_metas = Vec::with_capacity(self.fields.len());
        let mut footer_doc_ids = Vec::with_capacity(self.fields.len());

        // Data sectors: fixed-size 4KB sector packing with zero cross-sector splits for <=4KB nodes.
        for field in &self.fields {
            let layout = field.validate()?;
            let node_count = field.doc_ids.len();
            let data_start_sector = next_sector;
            let field_sector_count = layout.sector_count(node_count);
            let mut field_hasher = Xxh3::new();

            if layout.node_bytes <= QVEC_SECTOR_SIZE {
                let nps = layout.nodes_per_sector;
                let mut sector_bytes = [0u8; QVEC_SECTOR_SIZE];
                for sector_rel in 0..field_sector_count {
                    sector_bytes.fill(0);
                    let first_node = (sector_rel as usize) * nps;
                    let end_node = (first_node + nps).min(node_count);
                    for (slot, node_idx) in (first_node..end_node).enumerate() {
                        let vec_start = node_idx * field.dim;
                        let vec_slice = &field.vectors[vec_start..vec_start + field.dim];
                        let dst_off = slot * layout.node_bytes;
                        layout.encode_node_into(
                            vec_slice,
                            &field.neighbors[node_idx],
                            &mut sector_bytes[dst_off..dst_off + layout.node_bytes],
                        )?;
                    }
                    let offset = checked_sector_offset(data_start_sector + sector_rel)?;
                    field_hasher.update(&sector_bytes);
                    file_hasher.update(&sector_bytes);
                    write_buf.copy_from_slice(&sector_bytes);
                    let (res, returned) = file.write_at(offset, write_buf, SyncMode::None).await;
                    write_buf = returned;
                    ensure_full_write(res?, QVEC_SECTOR_SIZE, offset)?;
                }
            } else {
                // High-dim fallback: each node starts on its own 4KB sector boundary.
                let node_padded_bytes = layout.sectors_per_node * QVEC_SECTOR_SIZE;
                let mut node_buf = vec![0u8; node_padded_bytes];
                for node_idx in 0..node_count {
                    node_buf.fill(0);
                    let vec_start = node_idx * field.dim;
                    let vec_slice = &field.vectors[vec_start..vec_start + field.dim];
                    layout.encode_node_into(
                        vec_slice,
                        &field.neighbors[node_idx],
                        &mut node_buf[..layout.node_bytes],
                    )?;
                    let base_sector =
                        data_start_sector + (node_idx as u64) * (layout.sectors_per_node as u64);
                    for s in 0..layout.sectors_per_node {
                        let start = s * QVEC_SECTOR_SIZE;
                        let chunk = &node_buf[start..start + QVEC_SECTOR_SIZE];
                        let offset = checked_sector_offset(base_sector + s as u64)?;
                        field_hasher.update(chunk);
                        file_hasher.update(chunk);
                        write_buf.copy_from_slice(chunk);
                        let (res, returned) =
                            file.write_at(offset, write_buf, SyncMode::None).await;
                        write_buf = returned;
                        ensure_full_write(res?, QVEC_SECTOR_SIZE, offset)?;
                    }
                }
            }

            next_sector = data_start_sector
                .checked_add(field_sector_count)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: ".qvec sector count overflow".to_owned(),
                    caused_by: None,
                })?;

            field_metas.push(QvecFieldMeta {
                field_id: field.field_id,
                dim: field.dim as u32,
                max_degree: field.max_degree as u32,
                node_count: node_count as u32,
                medoid_node_id: field.medoid_node_id,
                encoding: field.encoding,
                metric: field.metric,
                score_transform: field.score_transform,
                data_start_sector,
                sector_count: field_sector_count,
                node_bytes: layout.node_bytes as u32,
                nodes_per_sector: layout.nodes_per_sector as u32,
                sectors_per_node: layout.sectors_per_node as u32,
                doc_id_table_offset: 0,
                doc_id_table_len: 0,
                field_data_xxh3_64: field_hasher.digest(),
            });
            footer_doc_ids.push(field.doc_ids.clone());
        }

        // Footer (4KB-aligned) + zero padding + 64B trailer at EOF - 64..EOF.
        let footer_offset = checked_sector_offset(next_sector)?;
        let mut footer = QvecFooter {
            fields: field_metas,
            doc_ids: footer_doc_ids,
        };
        let footer_bytes = footer.encode()?;
        let footer_xxh3_64 = xxh3_64(&footer_bytes);
        let footer_len =
            u32::try_from(footer_bytes.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: ".qvec footer exceeds u32::MAX".to_owned(),
            })?;

        let tail_unaligned = footer_bytes.len() + QVEC_TRAILER_LEN;
        let tail_aligned = tail_unaligned.next_multiple_of(QVEC_SECTOR_SIZE);
        let mut tail_buf = vec![0u8; tail_aligned];
        tail_buf[..footer_bytes.len()].copy_from_slice(&footer_bytes);

        let trailer_rel_off = tail_aligned - QVEC_TRAILER_LEN;
        let mut trailer = QvecTrailer {
            footer_offset,
            footer_len,
            magic_end: QVEC_TRAILER_MAGIC,
            footer_xxh3_64,
            file_xxh3_128: 0,
        };
        let pre_hash_trailer = trailer.encode();
        tail_buf[trailer_rel_off..tail_aligned].copy_from_slice(&pre_hash_trailer);

        // Full-file XXH3-128 covers strictly `0..EOF - 16`.
        file_hasher.update(&tail_buf[..tail_aligned - 16]);
        let file_xxh3_128 = file_hasher.digest128();
        trailer.file_xxh3_128 = file_xxh3_128;
        let final_trailer = trailer.encode();
        tail_buf[trailer_rel_off..tail_aligned].copy_from_slice(&final_trailer);

        // Write tail sectors sequentially in 4KB-aligned chunks via direct I/O.
        let tail_sectors = tail_aligned / QVEC_SECTOR_SIZE;
        for s in 0..tail_sectors {
            let start = s * QVEC_SECTOR_SIZE;
            let offset = footer_offset + start as u64;
            write_buf.copy_from_slice(&tail_buf[start..start + QVEC_SECTOR_SIZE]);
            let (res, returned) = file.write_at(offset, write_buf, SyncMode::None).await;
            write_buf = returned;
            ensure_full_write(res?, QVEC_SECTOR_SIZE, offset)?;
        }

        file.fsync().await?;
        Ok(QvecWriteSummary {
            file_size_bytes: footer_offset + tail_aligned as u64,
            file_xxh3_128,
            footer_xxh3_64,
            fields: footer.fields,
        })
    }
}

fn ensure_full_write(written: usize, expected: usize, offset: u64) -> QuorixResult<()> {
    if written != expected {
        return Err(QuorixError::Io {
            reason: format!(
                "short direct write to .qvec at offset {offset}: wrote {written}/{expected} bytes"
            ),
            caused_by: None,
        });
    }
    Ok(())
}
