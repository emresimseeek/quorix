//! The `_seq_no` of a segment as a numeric doc values column.
//!
//! Segments keep the sequence number of each document in their `_id` index only. The column is
//! built in bounded passes the first time a search asks for it, and stored in a read-only mapped
//! `.seqno` sidecar beside disk-backed `.qseg` files so cold pages are reclaimed by the OS.

use std::fs::File;
use std::io::{self, BufWriter};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{BreakerKind, CircuitBreakerRegistry, FieldId, MemoryReservation, QuorixError};
use quorix_storage::MmapSlice;

use crate::doc_values::{
    ColumnBlockStream, ColumnKind, DOC_VALUES_BLOCK_DOCS, DocValuesSectionReader,
    DocValuesSectionWriter, FieldColumnDirEntry, NumericWindowBounds,
};
use crate::id_index::IdPrimaryIndexReader;
use crate::qseg::{FieldInfoEntry, QsegReader, TempFileGuard, temp_section_path};
use crate::sidecar::{self, SIDECAR_HEADER_LEN};

/// Field id a segment reader reports for `_seq_no`. Real field ids are small counters.
pub(super) const SEQ_NO_FIELD_ID: FieldId = FieldId::new(u32::MAX - 1);

/// Documents processed per pass (`1M * 8 B + 128 KiB bitmap = 8.125 MiB` bounded scratch).
/// Must remain a multiple of [`DOC_VALUES_BLOCK_DOCS`].
const SEQ_NO_PASS_DOCS: usize = 1024 * 1024;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

enum SeqNoBacking {
    Sidecar(MmapSlice),
    Heap {
        bytes: Vec<u8>,
        _reservation: Option<MemoryReservation>,
    },
}

impl SeqNoBacking {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Sidecar(mapped) => &mapped.as_slice()[SIDECAR_HEADER_LEN..],
            Self::Heap { bytes, .. } => bytes.as_slice(),
        }
    }
}

/// Section backing of the `_seq_no` column and the small directory arrays needed to open it.
pub(super) struct SeqNoColumn {
    backing: SeqNoBacking,
    pub(super) doc_count: u32,
    pub(super) entry: FieldColumnDirEntry,
    pub(super) block_offsets: Box<[u64]>,
    pub(super) window_bounds: Box<[NumericWindowBounds]>,
    _meta_reservation: Option<MemoryReservation>,
}

fn fill_seq_no_stream(
    ids: &IdPrimaryIndexReader<'_>,
    doc_count: u32,
    pass_docs: usize,
    writer: &mut DocValuesSectionWriter,
    stream: &mut ColumnBlockStream,
) -> Option<()> {
    let total = doc_count as usize;
    let pass_len = total.min(pass_docs.max(DOC_VALUES_BLOCK_DOCS));
    let mut values = vec![0i64; pass_len];
    let mut present = vec![0u64; pass_len.div_ceil(64)];
    let mut chunk = vec![None; total.min(DOC_VALUES_BLOCK_DOCS)];

    let mut base = 0usize;
    while base < total {
        let len = (total - base).min(pass_len);
        let words = len.div_ceil(64);
        present[..words].fill(0);
        let base_u32 = base as u32;
        let end_u32 = (base + len) as u32;

        for item in ids.iter() {
            let (_, entry) = item.ok()?;
            if entry.doc_id >= base_u32 && entry.doc_id < end_u32 {
                let rel = (entry.doc_id - base_u32) as usize;
                let w = rel >> 6;
                let bit = 1u64 << (rel & 63);
                if present[w] & bit == 0 {
                    present[w] |= bit;
                    values[rel] = entry.seq_no.as_i64();
                }
            }
        }

        let mut offset = 0usize;
        while offset < len {
            let take = (len - offset).min(DOC_VALUES_BLOCK_DOCS);
            for (i, slot) in chunk.iter_mut().enumerate().take(take) {
                let rel = offset + i;
                let is_set = present[rel >> 6] & (1u64 << (rel & 63)) != 0;
                *slot = is_set.then_some(values[rel]);
            }
            writer.push_i64_block(stream, &chunk[..take]).ok()?;
            if writer.is_spilled() {
                writer.spill_stream_blocks(stream).ok()?;
            }
            offset += take;
        }
        base += len;
    }
    Some(())
}

impl SeqNoColumn {
    #[inline]
    pub(super) fn bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    /// Builds or maps the column from `qseg` and `ids`, bounding temporary scratch to one pass
    /// and accounting heap memory in `breakers`.
    pub(super) fn build_from_qseg(
        qseg: &QsegReader,
        ids: &IdPrimaryIndexReader<'_>,
        doc_count: u32,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Option<Self> {
        Self::build_with_pass_docs(qseg, ids, doc_count, SEQ_NO_PASS_DOCS, breakers)
    }

    fn build_with_pass_docs(
        qseg: &QsegReader,
        ids: &IdPrimaryIndexReader<'_>,
        doc_count: u32,
        pass_docs: usize,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Option<Self> {
        let scratch_len = (doc_count as usize).min(pass_docs.max(DOC_VALUES_BLOCK_DOCS));
        let scratch_bytes = (scratch_len as u64)
            .saturating_mul(std::mem::size_of::<i64>() as u64)
            .saturating_add(scratch_len.div_ceil(64) as u64 * 8);
        let _scratch_guard = match breakers {
            Some(reg) => Some(reg.reserve(BreakerKind::Request, scratch_bytes).ok()?),
            None => None,
        };

        let estimated_bytes = (doc_count as u64).saturating_mul(8);
        if qseg.source_path().is_some()
            && let Ok(Some(mapped)) = sidecar::load_seq_no_sidecar(
                qseg,
                estimated_bytes,
                |dir: &Path,
                 out: &mut BufWriter<File>|
                 -> Result<Result<u64, QuorixError>, io::Error> {
                    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                    let guard = TempFileGuard::new(temp_section_path(
                        dir,
                        qseg.segment_ulid(),
                        &format!("seqno_dv_{seq}"),
                    ));
                    let mut writer =
                        match DocValuesSectionWriter::with_spill_file(doc_count, 1, guard) {
                            Ok(w) => w,
                            Err(err) => {
                                return Ok(Err(QuorixError::StorageCorruption {
                                    reason: err.to_string(),
                                    caused_by: None,
                                }));
                            }
                        };
                    if writer.begin_spilled_numeric_column().is_err() {
                        return Ok(Err(QuorixError::StorageCorruption {
                            reason: "failed to begin spilled _seq_no column".to_owned(),
                            caused_by: None,
                        }));
                    }
                    let mut stream = ColumnBlockStream::new();
                    if fill_seq_no_stream(ids, doc_count, pass_docs, &mut writer, &mut stream)
                        .is_none()
                    {
                        return Ok(Err(QuorixError::StorageCorruption {
                            reason: "failed to read _id index while building _seq_no sidecar"
                                .to_owned(),
                            caused_by: None,
                        }));
                    }
                    if let Err(err) = writer.finish_spilled_numeric_column(
                        SEQ_NO_FIELD_ID,
                        ColumnKind::NumericI64,
                        false,
                        stream,
                    ) {
                        return Ok(Err(QuorixError::StorageCorruption {
                            reason: err.to_string(),
                            caused_by: None,
                        }));
                    }
                    let (sec_file, _) = match writer.finish_to_section_file() {
                        Ok(pair) => pair,
                        Err(err) => {
                            return Ok(Err(QuorixError::StorageCorruption {
                                reason: err.to_string(),
                                caused_by: None,
                            }));
                        }
                    };
                    let mut reader = File::open(sec_file.path())?;
                    let written = io::copy(&mut reader, out)?;
                    Ok(Ok(written))
                },
            )
            && let Some(col) =
                Self::open_backing(SeqNoBacking::Sidecar(mapped), doc_count, breakers)
        {
            return Some(col);
        }

        let mut writer = DocValuesSectionWriter::new(doc_count).ok()?;
        let mut stream =
            ColumnBlockStream::with_capacity((doc_count as usize).div_ceil(DOC_VALUES_BLOCK_DOCS));
        fill_seq_no_stream(ids, doc_count, pass_docs, &mut writer, &mut stream)?;
        writer
            .add_streamed_column(SEQ_NO_FIELD_ID, ColumnKind::NumericI64, false, stream)
            .ok()?;
        let (bytes, _) = writer.finish().ok()?;
        let col_reservation = match breakers {
            Some(reg) => Some(
                reg.reserve(BreakerKind::Fielddata, bytes.len() as u64)
                    .ok()?,
            ),
            None => None,
        };
        Self::open_backing(
            SeqNoBacking::Heap {
                bytes,
                _reservation: col_reservation,
            },
            doc_count,
            breakers,
        )
    }

    fn open_backing(
        backing: SeqNoBacking,
        doc_count: u32,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Option<Self> {
        let bytes = backing.as_bytes();
        let section = DocValuesSectionReader::open(bytes).ok()?;
        let entry = *section.directory().first()?;
        let block_offsets = section.parse_numeric_block_offsets(&entry).ok()?;
        let window_bounds = section
            .parse_numeric_window_bounds(&entry, ColumnKind::NumericI64, &block_offsets)
            .ok()?;
        let meta_bytes = ((block_offsets.len() * std::mem::size_of::<u64>()) as u64)
            .saturating_add(
                (window_bounds.len() * std::mem::size_of::<NumericWindowBounds>()) as u64,
            );
        let meta_reservation = match breakers {
            Some(reg) => Some(reg.reserve(BreakerKind::Fielddata, meta_bytes).ok()?),
            None => None,
        };
        Some(Self {
            backing,
            doc_count,
            entry,
            block_offsets,
            window_bounds,
            _meta_reservation: meta_reservation,
        })
    }
}

/// Field information of the `_seq_no` column.
pub(super) fn seq_no_field_info() -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: SEQ_NO_FIELD_ID.as_u32(),
        name: "_seq_no".to_owned(),
        field_type: "long".to_owned(),
        multi_valued: false,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id_index::{IdEntry, IdPrimaryIndexWriter};
    use crate::qseg::{QsegWriter, SectionKind};
    use quorix_common::{BreakerLimits, PrimaryTerm, SegmentUlid, SeqNo};

    #[test]
    fn seq_no_sidecar_maps_without_column_heap_and_matches_multipass_heap() {
        let dir = std::env::temp_dir().join(format!("quorix-seqno-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());

        let ulid = SegmentUlid::from_bytes([0x55; 16]);
        let doc_count = 5000u32;
        let mut idw = IdPrimaryIndexWriter::with_capacity(doc_count as usize);
        for d in 0..doc_count {
            if d == 123 || d == 4096 {
                continue;
            }
            idw.add(
                format!("doc-{d}"),
                IdEntry::new(
                    d,
                    1,
                    SeqNo::new((d * 3 + 7) as u64).unwrap(),
                    PrimaryTerm::new(1),
                )
                .unwrap(),
            )
            .unwrap();
        }
        let mut qw = QsegWriter::new(ulid, doc_count).unwrap();
        idw.write_to_qseg(&mut qw).unwrap();
        let (bundle, _) = qw.into_bytes().unwrap();
        let qseg_path = dir.join(format!("seg_{ulid}.qseg"));
        std::fs::write(&qseg_path, &bundle).unwrap();

        let disk_qseg = QsegReader::open_path_mmap(&qseg_path).unwrap();
        let mem_qseg = QsegReader::open_bytes(bundle).unwrap();
        let disk_ids = IdPrimaryIndexReader::from_qseg(&disk_qseg).unwrap();
        let mem_ids = IdPrimaryIndexReader::from_qseg(&mem_qseg).unwrap();

        let cap = 16 * 1024 * 1024u64;
        let limits = BreakerLimits {
            parent: cap * 2,
            request: cap,
            in_flight_requests: cap,
            fielddata: cap,
            knn: cap,
            script: cap,
        };
        let disk_reg = CircuitBreakerRegistry::with_batch_size(limits, 0);
        let mem_reg = CircuitBreakerRegistry::with_batch_size(limits, 0);

        let disk_col = SeqNoColumn::build_with_pass_docs(
            &disk_qseg,
            &disk_ids,
            doc_count,
            4096,
            Some(&disk_reg),
        )
        .unwrap();
        assert!(matches!(disk_col.backing, SeqNoBacking::Sidecar(_)));
        assert!(dir.join(format!("seg_{ulid}.qseg.seqno")).exists());

        let mem_col =
            SeqNoColumn::build_with_pass_docs(&mem_qseg, &mem_ids, doc_count, 4096, Some(&mem_reg))
                .unwrap();
        assert!(matches!(mem_col.backing, SeqNoBacking::Heap { .. }));
        assert!(
            disk_reg.estimated_bytes(BreakerKind::Fielddata)
                < mem_reg.estimated_bytes(BreakerKind::Fielddata),
            "mapped .seqno must hold less heap than in-memory column"
        );
        assert_eq!(disk_col.bytes(), mem_col.bytes());

        let disk_num = DocValuesSectionReader::open_numeric_column_cached(
            disk_col.bytes(),
            disk_col.doc_count,
            &disk_col.entry,
            ColumnKind::NumericI64,
            &disk_col.block_offsets,
            &disk_col.window_bounds,
        );
        for d in [0u32, 122, 123, 124, 4095, 4096, 4097, 4999] {
            let got = disk_num.iter_doc_values_i64(d).unwrap().next();
            let expected = if d == 123 || d == 4096 {
                None
            } else {
                Some((d * 3 + 7) as i64)
            };
            assert_eq!(got, expected, "doc {d}");
        }
        let _ = SectionKind::IdPrimaryIndex;
    }
}
