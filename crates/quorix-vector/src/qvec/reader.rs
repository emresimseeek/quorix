//! `O_DIRECT`-only `.qvec` reader with shared-sector `read_batch` deduplication.
//!
//! Never calls `open_buffered` or `mmap_read_only`; all reads go strictly through
//! [`StorageIo::open_direct`], [`RandomReadWrite::read_at`], [`RandomReadWrite::read_batch`],
//! and 4KB-aligned [`quorix_storage::AlignedBuf`] buffers.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};
use quorix_storage::{AlignedBuf, AlignedBufPool, OpenFlags, RandomReadWrite, StorageIo};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::qvec::format::{
    QVEC_MIN_FILE_LEN, QVEC_SECTOR_SIZE, QVEC_TRAILER_LEN, QvecFieldMeta, QvecFooter,
    QvecFormatError, QvecHeader, QvecNodeRecord, QvecSectorLayout, QvecTrailer,
    checked_sector_offset,
};

const SCRUB_CHUNK_SECTORS: usize = 16;

/// Telemetry returned by [`QvecReader::read_nodes_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QvecReadBatchStats {
    /// Total node records requested.
    pub nodes_requested: usize,
    /// Number of unique 4KB sectors actually fetched via `read_batch`.
    pub unique_sectors_read: usize,
    /// Number of `RandomReadWrite::read_batch` invocations executed (`0` or `1`).
    pub batch_calls: usize,
    /// Total bytes requested across all unique sectors (`unique_sectors_read * 4096`).
    pub bytes_read: usize,
}

/// Verified `O_DIRECT`-only reader over an immutable `.qvec` file.
pub struct QvecReader<F: RandomReadWrite> {
    file: F,
    pool: Arc<AlignedBufPool>,
    file_len: u64,
    header: QvecHeader,
    trailer: QvecTrailer,
    footer: QvecFooter,
    layouts: Vec<QvecSectorLayout>,
}

impl<F: RandomReadWrite> QvecReader<F> {
    /// Opens a `.qvec` file strictly via [`StorageIo::open_direct`] and verifies header CRC32C,
    /// magic, format version, 4KB alignment, trailer magic, footer XXH3-64, and field/doc_id bounds.
    pub async fn open<S: StorageIo<File = F>>(
        io: &S,
        pool: Arc<AlignedBufPool>,
        path: &Path,
    ) -> QuorixResult<Self> {
        let file = io.open_direct(path, OpenFlags::read_only()).await?;
        Self::from_open_direct_file(file, pool).await
    }

    /// Wraps an already direct-opened `.qvec` file handle and runs header/footer/trailer checks.
    pub async fn from_open_direct_file(file: F, pool: Arc<AlignedBufPool>) -> QuorixResult<Self> {
        let file_len = file.len().await?;
        if file_len < QVEC_MIN_FILE_LEN || !file_len.is_multiple_of(QVEC_SECTOR_SIZE as u64) {
            return Err(QvecFormatError::InvalidFileSize(file_len).into());
        }

        // Read header sector (sector 0).
        let buf = pool.acquire(QVEC_SECTOR_SIZE);
        let (res, buf) = file.read_at(0, QVEC_SECTOR_SIZE, buf).await;
        ensure_full_read(res?, QVEC_SECTOR_SIZE, 0)?;
        let header = QvecHeader::decode(&buf.as_slice()[..QVEC_SECTOR_SIZE])?;

        // Read final sector containing the 64B trailer.
        let last_sector_offset = file_len - QVEC_SECTOR_SIZE as u64;
        let (res, buf) = file
            .read_at(last_sector_offset, QVEC_SECTOR_SIZE, buf)
            .await;
        ensure_full_read(res?, QVEC_SECTOR_SIZE, last_sector_offset)?;
        let trailer_start_in_sector = QVEC_SECTOR_SIZE - QVEC_TRAILER_LEN;
        let trailer = QvecTrailer::decode(&buf.as_slice()[trailer_start_in_sector..], file_len)?;

        // Read 4KB-aligned footer sectors and verify footer XXH3-64.
        let footer_end = trailer.footer_offset + u64::from(trailer.footer_len);
        let aligned_footer_len =
            (footer_end - trailer.footer_offset).next_multiple_of(QVEC_SECTOR_SIZE as u64) as usize;
        let mut footer_raw = Vec::with_capacity(aligned_footer_len);
        let mut read_buf = buf;
        let mut remaining = aligned_footer_len;
        let mut cur_off = trailer.footer_offset;
        while remaining > 0 {
            let take = QVEC_SECTOR_SIZE.min(remaining);
            let (r, returned) = file.read_at(cur_off, take, read_buf).await;
            read_buf = returned;
            ensure_full_read(r?, take, cur_off)?;
            footer_raw.extend_from_slice(&read_buf.as_slice()[..take]);
            cur_off += take as u64;
            remaining -= take;
        }
        let footer_slice = &footer_raw[..trailer.footer_len as usize];
        let actual_footer_xxh = xxh3_64(footer_slice);
        if actual_footer_xxh != trailer.footer_xxh3_64 {
            return Err(QvecFormatError::FooterChecksumMismatch {
                expected: trailer.footer_xxh3_64,
                actual: actual_footer_xxh,
            }
            .into());
        }

        let footer_start_sector = trailer.footer_offset / QVEC_SECTOR_SIZE as u64;
        let footer = QvecFooter::decode(footer_slice, header.field_count, footer_start_sector)?;
        let mut layouts = Vec::with_capacity(footer.fields.len());
        for meta in &footer.fields {
            layouts.push(meta.layout()?);
        }

        Ok(Self {
            file,
            pool,
            file_len,
            header,
            trailer,
            footer,
            layouts,
        })
    }

    /// Returns the validated `.qvec` header.
    #[must_use]
    pub const fn header(&self) -> &QvecHeader {
        &self.header
    }

    /// Returns the validated `.qvec` trailer.
    #[must_use]
    pub const fn trailer(&self) -> &QvecTrailer {
        &self.trailer
    }

    /// Returns all field metadata entries persisted in the footer.
    #[must_use]
    pub fn fields(&self) -> &[QvecFieldMeta] {
        &self.footer.fields
    }

    /// Looks up a field index and metadata by `field_id`.
    #[must_use]
    pub fn field_by_id(&self, field_id: u32) -> Option<(usize, &QvecFieldMeta)> {
        self.footer
            .fields
            .iter()
            .enumerate()
            .find(|(_, m)| m.field_id == field_id)
    }

    /// O(1) RAM lookup translating `(field_idx, node_id) -> doc_id` without touching disk.
    #[must_use]
    pub fn doc_id(&self, field_idx: usize, node_id: u32) -> Option<u32> {
        self.footer
            .doc_ids
            .get(field_idx)?
            .get(node_id as usize)
            .copied()
    }

    /// Returns the full compact `doc_ids` slice for `field_idx`.
    #[must_use]
    pub fn doc_ids(&self, field_idx: usize) -> Option<&[u32]> {
        self.footer.doc_ids.get(field_idx).map(Vec::as_slice)
    }

    /// Total byte length of the `.qvec` file.
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Expected full-file XXH3-128 checksum stored in the trailer.
    #[must_use]
    pub const fn file_xxh3_128(&self) -> u128 {
        self.trailer.file_xxh3_128
    }

    /// Reads and decodes a single node record via direct 4KB sector I/O.
    pub async fn read_node(&self, field_idx: usize, node_id: u32) -> QuorixResult<QvecNodeRecord> {
        let (mut records, _stats) = self.read_nodes_batch(field_idx, &[node_id]).await?;
        Ok(records.remove(0))
    }

    /// Reads and decodes a batch of node records for `field_idx`, deduplicating shared 4KB sectors
    /// into a single [`RandomReadWrite::read_batch`] call to minimize direct IOPS.
    pub async fn read_nodes_batch(
        &self,
        field_idx: usize,
        node_ids: &[u32],
    ) -> QuorixResult<(Vec<QvecNodeRecord>, QvecReadBatchStats)> {
        let meta =
            self.footer
                .fields
                .get(field_idx)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("invalid .qvec field_idx {field_idx}"),
                })?;
        let layout = self.layouts[field_idx];
        if node_ids.is_empty() {
            return Ok((Vec::new(), QvecReadBatchStats::default()));
        }

        // Validate node IDs and collect unique 4KB sector indices preserving deterministic order.
        let mut unique_sectors: Vec<u64> = Vec::with_capacity(node_ids.len());
        let mut sector_to_pos: HashMap<u64, usize> = HashMap::new();
        for &node_id in node_ids {
            if node_id >= meta.node_count {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        ".qvec node_id {node_id} out of range for field {} (node_count={})",
                        meta.field_id, meta.node_count
                    ),
                });
            }
            let (rel_sector, _off) = layout.node_location(node_id);
            let abs_start = meta.data_start_sector + rel_sector;
            for s in 0..layout.sectors_per_node as u64 {
                let sector = abs_start + s;
                if let std::collections::hash_map::Entry::Vacant(e) = sector_to_pos.entry(sector) {
                    e.insert(unique_sectors.len());
                    unique_sectors.push(sector);
                }
            }
        }

        let mut ops: Vec<(u64, usize, AlignedBuf)> = Vec::with_capacity(unique_sectors.len());
        for &sector in &unique_sectors {
            let offset = checked_sector_offset(sector)?;
            let buf = self.pool.acquire(QVEC_SECTOR_SIZE);
            ops.push((offset, QVEC_SECTOR_SIZE, buf));
        }

        let results = self.file.read_batch(ops).await;
        let mut sector_bufs: Vec<AlignedBuf> = Vec::with_capacity(results.len());
        for (idx, (res, buf)) in results.into_iter().enumerate() {
            let offset = checked_sector_offset(unique_sectors[idx])?;
            ensure_full_read(res?, QVEC_SECTOR_SIZE, offset)?;
            sector_bufs.push(buf);
        }

        let mut records = Vec::with_capacity(node_ids.len());
        if layout.sectors_per_node == 1 {
            for &node_id in node_ids {
                let (rel_sector, off_in_sector) = layout.node_location(node_id);
                let abs_sector = meta.data_start_sector + rel_sector;
                let pos = sector_to_pos[&abs_sector];
                let slice =
                    &sector_bufs[pos].as_slice()[off_in_sector..off_in_sector + layout.node_bytes];
                records.push(layout.decode_node(node_id, slice)?);
            }
        } else {
            let mut assembled = vec![0u8; layout.node_bytes];
            for &node_id in node_ids {
                let (rel_sector, _off) = layout.node_location(node_id);
                let abs_start = meta.data_start_sector + rel_sector;
                let mut copied = 0usize;
                for s in 0..layout.sectors_per_node as u64 {
                    let pos = sector_to_pos[&(abs_start + s)];
                    let take = QVEC_SECTOR_SIZE.min(layout.node_bytes - copied);
                    assembled[copied..copied + take]
                        .copy_from_slice(&sector_bufs[pos].as_slice()[..take]);
                    copied += take;
                }
                records.push(layout.decode_node(node_id, &assembled)?);
            }
        }

        let stats = QvecReadBatchStats {
            nodes_requested: node_ids.len(),
            unique_sectors_read: unique_sectors.len(),
            batch_calls: 1,
            bytes_read: unique_sectors.len() * QVEC_SECTOR_SIZE,
        };
        Ok((records, stats))
    }

    /// Streams the entire file via direct 4KB-aligned reads and verifies `file_xxh3_128` (`0..EOF-16`).
    pub async fn verify_full_file_xxh3_128(&self) -> QuorixResult<()> {
        let hash_end = self.file_len - 16;
        let total_sectors = self.file_len / QVEC_SECTOR_SIZE as u64;
        let chunk_bytes = SCRUB_CHUNK_SECTORS * QVEC_SECTOR_SIZE;
        let mut buf = self.pool.acquire(chunk_bytes);
        let mut hasher = Xxh3::new();
        let mut cur_sector = 0u64;

        while cur_sector < total_sectors {
            let remaining_sectors = (total_sectors - cur_sector) as usize;
            let take_sectors = remaining_sectors.min(SCRUB_CHUNK_SECTORS);
            let take_bytes = take_sectors * QVEC_SECTOR_SIZE;
            let offset = checked_sector_offset(cur_sector)?;
            let (res, returned) = self.file.read_at(offset, take_bytes, buf).await;
            buf = returned;
            ensure_full_read(res?, take_bytes, offset)?;

            let chunk_end = offset + take_bytes as u64;
            if chunk_end <= hash_end {
                hasher.update(&buf.as_slice()[..take_bytes]);
            } else {
                let keep = (hash_end - offset) as usize;
                hasher.update(&buf.as_slice()[..keep]);
            }
            cur_sector += take_sectors as u64;
        }

        let actual = hasher.digest128();
        if actual != self.trailer.file_xxh3_128 {
            return Err(QvecFormatError::FileChecksumMismatch {
                expected: self.trailer.file_xxh3_128,
                actual,
            }
            .into());
        }
        Ok(())
    }
}

fn ensure_full_read(read: usize, expected: usize, offset: u64) -> QuorixResult<()> {
    if read != expected {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "short direct read from .qvec at offset {offset}: read {read}/{expected} bytes"
            ),
            caused_by: None,
        });
    }
    Ok(())
}
