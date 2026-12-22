//! Integration tests for `.qseg` v1.2 bundle writer/reader, exhaustive bit-flip detection,
//! dual `MmapSlice` parity, and `quorix-storage` atomic commit / recovery compatibility.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use quorix_common::{QuorixError, QuorixResult, SegmentUlid};
use quorix_index::{
    CODEC_FLAG_LZ4, CODEC_FLAG_SORTED, CODEC_FLAG_ZSTD, FieldBm25Stats, FieldInfoEntry,
    FieldInfosProto, FieldMinMaxStats, IndexSortField, MAX_QSEG_DOC_COUNT, QSEG_FOOTER_ALIGN,
    QSEG_FORMAT_VERSION, QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_MIN_BUNDLE_LEN, QSEG_SECTION_ALIGN,
    QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC, QsegError, QsegReader, QsegWriter, SectionEntry,
    SectionKind, SegmentFooterProto, SegmentHeader, SegmentTrailer, encode_segment_footer,
    qseg_filename, verify_file_xxh3_128_streaming,
};
use quorix_storage::{
    AlignedBuf, AlignedBufPool, MmapSlice, OpenFlags, RandomReadWrite, StorageIo, SyncMode, crc32c,
};
use xxhash_rust::xxh3::xxh3_64;

fn sample_ulid(seed: u8) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    for (idx, slot) in bytes.iter_mut().enumerate() {
        *slot = seed.wrapping_add((idx as u8).wrapping_mul(7));
    }
    SegmentUlid::from_bytes(bytes)
}

fn sample_field_infos() -> FieldInfosProto {
    FieldInfosProto {
        schema_version: 2,
        fields: vec![
            FieldInfoEntry {
                field_id: 0,
                name: "title".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: true,
                norms: true,
                has_positions: true,
                has_offsets: true,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 1,
                name: "tags".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: true,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    }
}

fn sample_sort_spec() -> Vec<IndexSortField> {
    vec![
        IndexSortField {
            field_name: "@timestamp".to_owned(),
            descending: true,
            missing_last: true,
        },
        IndexSortField {
            field_name: "tenant_id".to_owned(),
            descending: false,
            missing_last: false,
        },
    ]
}

fn sample_bm25_stats() -> Vec<FieldBm25Stats> {
    vec![FieldBm25Stats {
        field_id: 0,
        doc_count: 1_000,
        sum_total_term_freq: 14_250,
        sum_doc_freq: 8_910,
    }]
}

fn sample_min_max_stats() -> Vec<FieldMinMaxStats> {
    vec![FieldMinMaxStats {
        field_id: 1,
        min_i64: Some(-100),
        max_i64: Some(25_000),
        min_u64: Some(1),
        max_u64: Some(u64::MAX - 1),
        min_f64: Some(-3.25),
        max_f64: Some(42.5),
        min_bytes: Some(b"alpha".to_vec()),
        max_bytes: Some(b"zeta".to_vec()),
        doc_count: 980,
    }]
}

fn deterministic_payload(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8).wrapping_mul(3))
        .collect()
}

fn rewrite_footer_and_hashes(bytes: &mut Vec<u8>, footer: &SegmentFooterProto, doc_count: u32) {
    let hdr = SegmentHeader::decode_slice(&bytes[..QSEG_HEADER_LEN]).expect("decode header");
    let footer_offset = QSEG_SECTION_ALIGN as u64;
    let footer_bytes = encode_segment_footer(footer);
    let footer_len = footer_bytes.len() as u32;
    let footer_hash = xxh3_64(&footer_bytes);

    let min_end = footer_offset + u64::from(footer_len) + QSEG_TRAILER_LEN as u64;
    let new_file_len = min_end.next_multiple_of(QSEG_SECTION_ALIGN as u64);
    let old_file_len = bytes.len() as u64;
    let target_len = old_file_len.max(new_file_len);
    bytes.resize(target_len as usize, 0);

    // Clear old footer/trailer area only when rewriting at the end of a fresh page after sections.
    let trailer_offset = bytes.len() - QSEG_TRAILER_LEN;
    let real_footer_offset = (trailer_offset as u64 - u64::from(footer_len))
        .div_euclid(QSEG_FOOTER_ALIGN as u64)
        * QSEG_FOOTER_ALIGN as u64;
    let fs = real_footer_offset as usize;
    bytes[fs..trailer_offset].fill(0);
    bytes[fs..fs + footer_bytes.len()].copy_from_slice(&footer_bytes);

    let updated_hdr = SegmentHeader::new(
        hdr.ulid(),
        doc_count,
        footer.sections.len() as u16,
        hdr.codec_flags,
    )
    .expect("updated header");
    bytes[..QSEG_HEADER_LEN].copy_from_slice(&updated_hdr.to_le_bytes());

    let prefix = SegmentTrailer::prefix_le_bytes(real_footer_offset, footer_len, footer_hash);
    bytes[trailer_offset..trailer_offset + 48].copy_from_slice(&prefix);
    let total_len = bytes.len();
    let file_hash = xxhash_rust::xxh3::xxh3_128(&bytes[..total_len - 16]);
    bytes[total_len - 16..].copy_from_slice(&file_hash.to_le_bytes());
}

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("MemStorageIo futures always complete immediately"),
    }
}

#[derive(Clone, Default)]
struct MemFile {
    data: Arc<Mutex<Vec<u8>>>,
    max_write_chunk: Option<usize>,
    max_read_chunk: Option<usize>,
    fsync_count: Arc<Mutex<usize>>,
}

impl RandomReadWrite for MemFile {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        mut buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        let guard = self.data.lock().expect("mem file lock");
        let start = offset as usize;
        if start >= guard.len() {
            buf.clear();
            return (Ok(0), buf);
        }
        let limit = self.max_read_chunk.unwrap_or(len).min(len).min(buf.cap());
        let n = limit.min(guard.len() - start);
        buf.copy_from_slice(&guard[start..start + n]);
        (Ok(n), buf)
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        let mut out = Vec::with_capacity(ops.len());
        for (offset, len, buf) in ops {
            out.push(self.read_at(offset, len, buf).await);
        }
        out
    }

    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        _sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        let limit = self.max_write_chunk.unwrap_or(buf.len()).min(buf.len());
        let mut guard = self.data.lock().expect("mem file lock");
        let start = offset as usize;
        let end = start + limit;
        if end > guard.len() {
            guard.resize(end, 0);
        }
        guard[start..end].copy_from_slice(&buf.as_slice()[..limit]);
        (Ok(limit), buf)
    }

    async fn fsync(&self) -> QuorixResult<()> {
        *self.fsync_count.lock().expect("fsync count lock") += 1;
        Ok(())
    }

    async fn len(&self) -> QuorixResult<u64> {
        Ok(self.data.lock().expect("mem file lock").len() as u64)
    }
}

#[derive(Default)]
struct MemStorageIo {
    files: Mutex<BTreeMap<PathBuf, MemFile>>,
    max_write_chunk: Option<usize>,
    max_read_chunk: Option<usize>,
}

impl MemStorageIo {
    fn with_chunk_limits(max_write_chunk: usize, max_read_chunk: usize) -> Self {
        Self {
            files: Mutex::new(BTreeMap::new()),
            max_write_chunk: Some(max_write_chunk),
            max_read_chunk: Some(max_read_chunk),
        }
    }

    fn file_bytes(&self, path: &Path) -> Vec<u8> {
        let files = self.files.lock().expect("files lock");
        files
            .get(path)
            .expect("file exists")
            .data
            .lock()
            .expect("data lock")
            .clone()
    }

    fn fsync_count(&self, path: &Path) -> usize {
        let files = self.files.lock().expect("files lock");
        *files
            .get(path)
            .expect("file exists")
            .fsync_count
            .lock()
            .expect("fsync count lock")
    }

    fn overwrite_file(&self, path: &Path, bytes: Vec<u8>) {
        let files = self.files.lock().expect("files lock");
        *files
            .get(path)
            .expect("file exists")
            .data
            .lock()
            .expect("data lock") = bytes;
    }

    fn open_inner(&self, path: &Path, flags: OpenFlags) -> QuorixResult<MemFile> {
        let mut files = self.files.lock().expect("files lock");
        if let Some(existing) = files.get(path) {
            if flags.truncate && flags.write {
                existing.data.lock().expect("data lock").clear();
            }
            return Ok(existing.clone());
        }
        if flags.create || flags.create_new {
            let file = MemFile {
                data: Arc::new(Mutex::new(Vec::new())),
                max_write_chunk: self.max_write_chunk,
                max_read_chunk: self.max_read_chunk,
                fsync_count: Arc::new(Mutex::new(0)),
            };
            files.insert(path.to_path_buf(), file.clone());
            return Ok(file);
        }
        Err(QuorixError::Io {
            reason: format!("file not found: {}", path.display()),
            caused_by: None,
        })
    }
}

impl StorageIo for MemStorageIo {
    type File = MemFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.open_inner(path, flags)
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.open_inner(path, flags)
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        let files = self.files.lock().expect("files lock");
        let file = files.get(path).ok_or_else(|| QuorixError::Io {
            reason: format!("file not found: {}", path.display()),
            caused_by: None,
        })?;
        let bytes = file.data.lock().expect("data lock").clone();
        Ok(MmapSlice::from_bytes(bytes))
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        let mut guard = file.data.lock().expect("data lock");
        let target = len as usize;
        if guard.len() < target {
            guard.resize(target, 0);
        }
        Ok(())
    }

    async fn fsync_dir(&self, _dir: &Path) -> QuorixResult<()> {
        Ok(())
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        let mut files = self.files.lock().expect("files lock");
        let file = files.remove(from).ok_or_else(|| QuorixError::Io {
            reason: format!("missing rename source: {}", from.display()),
            caused_by: None,
        })?;
        files.insert(to.to_path_buf(), file);
        Ok(())
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        let files = self.files.lock().expect("files lock");
        Ok(files
            .keys()
            .filter(|p| p.parent() == Some(dir))
            .cloned()
            .collect())
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        let mut files = self.files.lock().expect("files lock");
        files.remove(path);
        Ok(())
    }
}

#[test]
fn round_trip_empty_single_and_all_twelve_sections() {
    let ulid = sample_ulid(0x21);

    // 1. Empty-section bundle (minimum 8192B).
    let (empty_bytes, empty_summary) = QsegWriter::new(ulid, 0)
        .expect("empty writer")
        .into_bytes()
        .expect("serialize empty");
    assert_eq!(empty_bytes.len() as u64, QSEG_MIN_BUNDLE_LEN);
    assert_eq!(empty_summary.file_len, QSEG_MIN_BUNDLE_LEN);
    assert_eq!(empty_summary.section_count, 0);
    assert_eq!(empty_summary.footer_offset, QSEG_SECTION_ALIGN as u64);
    assert_eq!(empty_bytes.len() % QSEG_SECTION_ALIGN, 0);
    let empty_trailer_off = empty_bytes.len() - QSEG_TRAILER_LEN;
    assert_eq!(empty_trailer_off % QSEG_FOOTER_ALIGN, 0);
    empty_summary
        .to_segment_file_ref()
        .validate()
        .expect("valid SegmentFileRef");

    let empty_reader =
        QsegReader::open_slice(MmapSlice::from_bytes(empty_bytes)).expect("open empty");
    assert_eq!(empty_reader.header().magic, QSEG_MAGIC);
    assert_eq!(empty_reader.header().format_version, QSEG_FORMAT_VERSION);
    assert_eq!(empty_reader.trailer().magic_end, QSEG_TRAILER_MAGIC);
    assert_eq!(empty_reader.footer().sections.len(), 0);
    assert_eq!(empty_reader.read_field_infos().expect("field infos"), None);
    assert_eq!(
        empty_reader.verify_full_file_xxh3_128().expect("file hash"),
        empty_summary.file_xxh3_128
    );

    // 2. Single-section bundle with FIELD_INFOS and rich footer metadata.
    let field_infos = sample_field_infos();
    let sort_spec = sample_sort_spec();
    let bm25_stats = sample_bm25_stats();
    let min_max_stats = sample_min_max_stats();

    let mut single_writer = QsegWriter::new(ulid, 1_000)
        .expect("single writer")
        .with_codec_flags(CODEC_FLAG_LZ4 | CODEC_FLAG_SORTED);
    single_writer
        .add_field_infos(&field_infos)
        .expect("add field infos");
    single_writer
        .set_index_sort_spec(sort_spec.clone())
        .set_field_stats(bm25_stats.clone())
        .set_min_max_stats(min_max_stats.clone());
    let (single_bytes, single_summary) = single_writer.into_bytes().expect("serialize single");
    assert_eq!(single_bytes.len() % QSEG_SECTION_ALIGN, 0);
    assert_eq!(single_summary.section_count, 1);

    let single_reader =
        QsegReader::open_slice(MmapSlice::from_bytes(single_bytes)).expect("open single");
    assert!(single_reader.header().has_lz4());
    assert!(!single_reader.header().has_zstd());
    assert!(single_reader.header().is_sorted());
    assert_eq!(
        single_reader
            .read_field_infos()
            .expect("decode field infos"),
        Some(field_infos.clone())
    );
    assert_eq!(single_reader.footer().index_sort_spec, sort_spec);
    assert_eq!(single_reader.footer().field_stats, bm25_stats);
    assert_eq!(single_reader.footer().min_max_stats, min_max_stats);
    assert_eq!(
        single_reader
            .verify_full_file_xxh3_128()
            .expect("file hash"),
        single_summary.file_xxh3_128
    );

    // 3. All 12 sections covering boundary payload sizes (0, 1, 63, 4095, 4096, 4097, 8192).
    let sizes = [0, 1, 63, 4095, 4096, 4097, 8192, 128, 37, 4096, 512, 19];
    let mut all_writer = QsegWriter::new(ulid, MAX_QSEG_DOC_COUNT)
        .expect("all writer")
        .with_codec_flags(CODEC_FLAG_ZSTD);

    let mut expected_payloads: Vec<(SectionKind, Vec<u8>)> = Vec::new();
    for (idx, &kind) in SectionKind::ALL.iter().enumerate() {
        let payload = if kind == SectionKind::FieldInfos {
            field_infos.encode_section_payload()
        } else {
            deterministic_payload((idx as u8) + 1, sizes[idx])
        };
        all_writer
            .add_section(kind, payload.clone())
            .expect("add section");
        expected_payloads.push((kind, payload));
    }
    all_writer
        .set_index_sort_spec(sort_spec.clone())
        .set_field_stats(bm25_stats.clone())
        .set_min_max_stats(min_max_stats.clone());

    let (all_bytes, all_summary) = all_writer.into_bytes().expect("serialize all 12");
    assert_eq!(all_bytes.len() % QSEG_SECTION_ALIGN, 0);
    assert_eq!(all_summary.footer_offset % QSEG_FOOTER_ALIGN as u64, 0);
    assert_eq!((all_bytes.len() - QSEG_TRAILER_LEN) % QSEG_FOOTER_ALIGN, 0);
    assert_eq!(all_summary.section_count, SectionKind::COUNT as u16);

    let all_reader = QsegReader::open_slice(MmapSlice::from_bytes(all_bytes)).expect("open all 12");
    assert_eq!(all_reader.doc_count(), MAX_QSEG_DOC_COUNT);
    assert_eq!(all_reader.footer().sections.len(), SectionKind::COUNT);

    for (kind, expected) in &expected_payloads {
        let entry = all_reader.section_entry(*kind).expect("section entry");
        assert_eq!(entry.offset % QSEG_SECTION_ALIGN as u64, 0);
        assert_eq!(entry.len, expected.len() as u64);
        assert_eq!(
            all_reader.section_bytes(*kind).expect("zero-copy slice"),
            expected.as_slice()
        );
        assert_eq!(
            all_reader.verify_section(*kind).expect("verified section"),
            expected.as_slice()
        );
    }

    assert_eq!(
        all_reader.read_field_infos().expect("field infos"),
        Some(field_infos)
    );
    assert_eq!(all_reader.footer().index_sort_spec, sort_spec);
    assert_eq!(all_reader.footer().field_stats, bm25_stats);
    assert_eq!(all_reader.footer().min_max_stats, min_max_stats);
    assert_eq!(
        all_reader.verify_full_file_xxh3_128().expect("file hash"),
        all_summary.file_xxh3_128
    );
    all_summary
        .to_segment_file_ref()
        .validate()
        .expect("valid SegmentFileRef");
}

#[test]
fn exhaustive_bit_flip_detection_across_header_footer_trailer_sections_and_padding() {
    let ulid = sample_ulid(0x88);
    let mut writer = QsegWriter::new(ulid, 7).expect("writer");
    let fi_payload = sample_field_infos().encode_section_payload();
    let postings_payload = deterministic_payload(0x33, 300);
    writer
        .add_section(SectionKind::FieldInfos, fi_payload)
        .expect("add field infos");
    writer
        .add_section(SectionKind::Postings, postings_payload)
        .expect("add postings");
    let (base, summary) = writer.into_bytes().expect("serialize base");
    let footer_start = summary.footer_offset as usize;
    let footer_end = footer_start + summary.footer_len as usize;
    let trailer_start = base.len() - QSEG_TRAILER_LEN;

    // 1. Header bit flips (magic, version, payload fields, CRC).
    {
        let mut flipped = base.clone();
        flipped[0] ^= 0x01;
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
            Err(QsegError::BadHeaderMagic { .. })
        ));

        let mut flipped = base.clone();
        flipped[12] ^= 0x02;
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
            Err(QsegError::UnsupportedFormatVersion { .. })
        ));

        for idx in [14usize, 16, 32, 36, 40, 60, 63] {
            let mut flipped = base.clone();
            flipped[idx] ^= 0x80;
            assert!(
                matches!(
                    QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
                    Err(QsegError::HeaderCrcMismatch { .. })
                ),
                "expected HeaderCrcMismatch at byte {idx}"
            );
        }

        // Recomputed CRC with non-zero reserved byte.
        let mut flipped = base.clone();
        flipped[50] = 0x01;
        let crc = crc32c(&flipped[..60]);
        flipped[60..64].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)).expect_err("reserved"),
            QsegError::NonZeroHeaderReserved
        );

        // Recomputed CRC with doc_count > i32::MAX.
        let mut flipped = base.clone();
        let bad_docs = MAX_QSEG_DOC_COUNT + 1;
        flipped[32..36].copy_from_slice(&bad_docs.to_le_bytes());
        let crc = crc32c(&flipped[..60]);
        flipped[60..64].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)).expect_err("doc_count"),
            QsegError::CorruptHeaderDocCount {
                doc_count: bad_docs
            }
        );
    }

    // 2. FooterMeta bit flips (start, middle, end) caught immediately on open.
    for idx in [
        footer_start,
        (footer_start + footer_end) / 2,
        footer_end - 1,
    ] {
        let mut flipped = base.clone();
        flipped[idx] ^= 0x04;
        assert!(
            matches!(
                QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
                Err(QsegError::FooterChecksumMismatch { .. })
            ),
            "expected FooterChecksumMismatch at footer byte {idx}"
        );
    }

    // 3. SegmentTrailer bit flips (footer_offset, footer_len, magic_end, footer_xxh3_64, reserved, file_xxh3_128).
    {
        let mut flipped = base.clone();
        flipped[trailer_start + 12] ^= 0x01;
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
            Err(QsegError::BadTrailerMagic { .. })
        ));

        let mut flipped = base.clone();
        flipped[trailer_start] ^= 0x40; // still 64B-aligned or invalid -> bounds or checksum
        assert!(QsegReader::open_slice(MmapSlice::from_bytes(flipped)).is_err());

        let mut flipped = base.clone();
        flipped[trailer_start] ^= 0x01; // unaligned footer_offset
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
            Err(QsegError::InvalidFooterBounds { .. })
        ));

        let mut flipped = base.clone();
        flipped[trailer_start + 8] ^= 0x01; // footer_len mismatch -> footer checksum mismatch
        assert!(QsegReader::open_slice(MmapSlice::from_bytes(flipped)).is_err());

        let mut flipped = base.clone();
        flipped[trailer_start + 16] ^= 0x01; // footer_xxh3_64
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)),
            Err(QsegError::FooterChecksumMismatch { .. })
        ));

        let mut flipped = base.clone();
        flipped[trailer_start + 24] ^= 0x01; // reserved
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(flipped)).expect_err("trailer reserved"),
            QsegError::NonZeroTrailerReserved
        );

        let mut flipped = base.clone();
        flipped[base.len() - 1] ^= 0x01; // file_xxh3_128 (open succeeds O(1), scrub fails!)
        let reader = QsegReader::open_slice(MmapSlice::from_bytes(flipped))
            .expect("open ignores file_xxh3_128");
        assert!(matches!(
            reader.verify_full_file_xxh3_128(),
            Err(QsegError::FileChecksumMismatch { .. })
        ));
    }

    // 4. Section payload bit flip: open succeeds O(1), verify_section AND verify_full_file_xxh3_128 fail.
    {
        let mut flipped = base.clone();
        let postings_off = QSEG_SECTION_ALIGN * 2;
        flipped[postings_off + 17] ^= 0x20;
        let reader = QsegReader::open_slice(MmapSlice::from_bytes(flipped)).expect("open is O(1)");
        assert!(matches!(
            reader.verify_section(SectionKind::Postings),
            Err(QsegError::SectionChecksumMismatch {
                kind: SectionKind::Postings,
                ..
            })
        ));
        assert!(matches!(
            reader.verify_full_file_xxh3_128(),
            Err(QsegError::FileChecksumMismatch { .. })
        ));
        // Unmodified section still verifies cleanly.
        assert!(reader.verify_section(SectionKind::FieldInfos).is_ok());
    }

    // 5. Header and section zero-padding bit flips: open & verify_section pass, full-file scrub fails.
    for pad_off in [200usize, QSEG_SECTION_ALIGN * 2 + 350] {
        let mut flipped = base.clone();
        flipped[pad_off] ^= 0x01;
        let reader = QsegReader::open_slice(MmapSlice::from_bytes(flipped))
            .expect("open ignores padding bytes");
        assert!(reader.verify_section(SectionKind::FieldInfos).is_ok());
        assert!(reader.verify_section(SectionKind::Postings).is_ok());
        assert!(matches!(
            reader.verify_full_file_xxh3_128(),
            Err(QsegError::FileChecksumMismatch { .. })
        ));
    }
}

#[test]
fn reader_rejects_malformed_sizes_and_invalid_footer_directories() {
    let ulid = sample_ulid(0x13);
    let mut writer = QsegWriter::new(ulid, 5).expect("writer");
    writer
        .add_section(SectionKind::FieldInfos, deterministic_payload(1, 200))
        .expect("s0");
    writer
        .add_section(SectionKind::Postings, deterministic_payload(2, 200))
        .expect("s2");
    let (base, _) = writer.into_bytes().expect("serialize");

    // Truncated / misaligned file sizes.
    assert!(matches!(
        QsegReader::open_slice(MmapSlice::from_bytes(vec![0u8; 4096])),
        Err(QsegError::InvalidFileSize { actual_len: 4096 })
    ));
    assert!(matches!(
        QsegReader::open_slice(MmapSlice::from_bytes(vec![0u8; 8193])),
        Err(QsegError::InvalidFileSize { actual_len: 8193 })
    ));

    // Header/footer section_count mismatch.
    {
        let mut mutated = base.clone();
        let hdr = SegmentHeader::new(ulid, 5, 3, 0).expect("hdr");
        mutated[..QSEG_HEADER_LEN].copy_from_slice(&hdr.to_le_bytes());
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)).expect_err("count mismatch"),
            QsegError::SectionCountMismatch {
                header_count: 3,
                footer_count: 2
            }
        );
    }

    // Header/footer ULID mismatch.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.segment_ulid = vec![0xFF; 16];
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)).expect_err("ulid mismatch"),
            QsegError::HeaderFooterMetadataMismatch {
                field: "segment_ulid"
            }
        );
    }

    // Header/footer doc_count mismatch.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.doc_count = 99;
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)).expect_err("doc mismatch"),
            QsegError::HeaderFooterMetadataMismatch { field: "doc_count" }
        );
    }

    // Unknown section kind.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.sections[1].kind = 42;
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)).expect_err("unknown kind"),
            QsegError::UnknownSectionKind { raw: 42 }
        );
    }

    // Duplicate section kind in footer.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.sections[1].kind = SectionKind::FieldInfos.as_u32();
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert_eq!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)).expect_err("dup kind"),
            QsegError::DuplicateFooterSection {
                kind: SectionKind::FieldInfos
            }
        );
    }

    // Unaligned section offset.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.sections[0].offset = 4096 + 64;
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)),
            Err(QsegError::InvalidSectionBounds { .. })
        ));
    }

    // Out-of-bounds section extending past footer_offset.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.sections[1].len = 100_000;
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)),
            Err(QsegError::InvalidSectionBounds { .. })
        ));
    }

    // Overlapping sections.
    {
        let mut mutated = base.clone();
        let base_reader = QsegReader::open_slice(MmapSlice::from_bytes(base.clone())).expect("ok");
        let mut footer = base_reader.footer().clone();
        footer.sections[0] = SectionEntry {
            kind: SectionKind::FieldInfos.as_u32(),
            offset: 4096,
            len: 5000, // overlaps section at 8192!
            xxh3_64: 0,
        };
        footer.sections[1] = SectionEntry {
            kind: SectionKind::Postings.as_u32(),
            offset: 8192,
            len: 200,
            xxh3_64: 0,
        };
        rewrite_footer_and_hashes(&mut mutated, &footer, 5);
        assert!(matches!(
            QsegReader::open_slice(MmapSlice::from_bytes(mutated)),
            Err(QsegError::OverlappingSections {
                prev_kind: SectionKind::FieldInfos,
                prev_end: 9096,
                next_kind: SectionKind::Postings,
                next_offset: 8192,
            })
        ));
    }
}

#[test]
fn streaming_storage_io_multi_chunk_parity_and_short_transfers_miri_safe() {
    let ulid = sample_ulid(0x77);
    let big_postings = deterministic_payload(0x19, 130_000); // > 2 x 64 KiB chunks
    let mut writer = QsegWriter::new(ulid, 500).expect("writer");
    writer
        .add_field_infos(&sample_field_infos())
        .expect("field infos");
    writer
        .add_section(SectionKind::Postings, big_postings.clone())
        .expect("big postings");
    writer.set_field_stats(sample_bm25_stats());

    let (mem_bytes, mem_summary) = writer.to_bytes().expect("in-memory serialize");

    // Cap writes to 13_333B and reads to 17_777B to stress partial-write/short-read handling.
    let io = MemStorageIo::with_chunk_limits(13_333, 17_777);
    let buf_pool = AlignedBufPool::with_capacity(4);
    let path = PathBuf::from(format!("/shard/{}", qseg_filename(ulid)));

    let storage_summary =
        block_on_ready(writer.write_to_storage(&io, &buf_pool, &path)).expect("write_to_storage");
    assert_eq!(storage_summary.file_len, mem_summary.file_len);
    assert_eq!(storage_summary.segment_ulid, mem_summary.segment_ulid);
    assert_eq!(storage_summary.doc_count, mem_summary.doc_count);
    assert_eq!(storage_summary.section_count, mem_summary.section_count);
    assert_eq!(storage_summary.file_xxh3_128, mem_summary.file_xxh3_128);
    assert_eq!(storage_summary.footer_offset, mem_summary.footer_offset);
    assert_eq!(storage_summary.footer_len, mem_summary.footer_len);
    assert_eq!(io.fsync_count(&path), 1);

    let stored_bytes = io.file_bytes(&path);
    assert_eq!(stored_bytes, mem_bytes);

    let reader = block_on_ready(QsegReader::open_from_storage(&io, &path)).expect("open storage");
    assert!(!reader.is_mmap());
    assert_eq!(
        reader
            .verify_section(SectionKind::Postings)
            .expect("verify"),
        big_postings.as_slice()
    );
    assert_eq!(
        reader.verify_full_file_xxh3_128().expect("full hash"),
        storage_summary.file_xxh3_128
    );

    let ro_file = block_on_ready(io.open_buffered(&path, OpenFlags::read_only())).expect("open ro");
    assert_eq!(
        block_on_ready(verify_file_xxh3_128_streaming(&ro_file, &buf_pool)).expect("stream scrub"),
        storage_summary.file_xxh3_128
    );

    // Flip a byte inside the big payload and confirm streaming scrub detects corruption.
    let mut corrupted = stored_bytes;
    corrupted[QSEG_SECTION_ALIGN * 2 + 70_000] ^= 0x40;
    io.overwrite_file(&path, corrupted);
    assert!(matches!(
        block_on_ready(verify_file_xxh3_128_streaming(&ro_file, &buf_pool)),
        Err(QsegError::FileChecksumMismatch { .. })
    ));

    assert_eq!(buf_pool.stats().checked_out, 0);
}

#[cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]
mod real_disk_tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use quorix_common::{PrimaryTerm, SeqNo};
    use quorix_storage::{
        CommitMeta, NativeStorageIo, NoPinnedSegments, QsegHeaderTrailerVerifier, ReactorConfig,
        SegmentCorruption, ShardCommitManager, ShardRecoveryError, WalReplayOptions, recover_shard,
    };

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos();
            let pid = std::process::id();
            let path =
                std::env::temp_dir().join(format!("quorix_qseg_bundle_{name}_{pid}_{seq}_{nanos}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_native_io() -> Arc<NativeStorageIo> {
        Arc::new(
            NativeStorageIo::new(
                ReactorConfig::default()
                    .with_worker_count(2)
                    .with_max_inflight_per_reactor(256),
            )
            .expect("init NativeStorageIo"),
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dual_mmap_slice_parity_and_storage_commit_recovery_compat() {
        let dir = TempDir::new("compat");
        let wal_dir = dir.path.join("wal");
        std::fs::create_dir_all(&wal_dir).expect("create wal dir");

        let io = make_native_io();
        let buf_pool = AlignedBufPool::with_capacity(8);
        let shard_uuid = [0xC7; 16];
        let ulid = sample_ulid(0x55);
        let seg_filename = qseg_filename(ulid);
        let qseg_path = dir.path.join(&seg_filename);

        let field_infos = sample_field_infos();
        let postings = deterministic_payload(0x44, 70_000);
        let mut writer = QsegWriter::new(ulid, 250)
            .expect("writer")
            .with_codec_flags(CODEC_FLAG_LZ4 | CODEC_FLAG_SORTED);
        writer
            .add_field_infos(&field_infos)
            .expect("add field infos");
        writer
            .add_section(SectionKind::Postings, postings.clone())
            .expect("add postings");
        writer
            .set_index_sort_spec(sample_sort_spec())
            .set_field_stats(sample_bm25_stats())
            .set_min_max_stats(sample_min_max_stats());

        let (mem_bytes, mem_summary) = writer.to_bytes().expect("in-memory build");
        let disk_summary = writer
            .write_to_storage(io.as_ref(), &buf_pool, &qseg_path)
            .await
            .expect("disk write");
        assert_eq!(disk_summary.file_len, mem_summary.file_len);
        assert_eq!(disk_summary.file_xxh3_128, mem_summary.file_xxh3_128);
        assert_eq!(disk_summary.footer_offset, mem_summary.footer_offset);
        assert_eq!(disk_summary.footer_len, mem_summary.footer_len);

        // Dual MmapSlice parity: memory vs OS mmap.
        let mem_reader =
            QsegReader::open_slice(MmapSlice::from_bytes(mem_bytes.clone())).expect("mem reader");
        let disk_reader = QsegReader::open_from_storage(io.as_ref(), &qseg_path)
            .await
            .expect("disk mmap reader");
        assert!(!mem_reader.is_mmap());
        assert!(disk_reader.is_mmap());
        assert_eq!(disk_reader.header(), mem_reader.header());
        assert_eq!(disk_reader.trailer(), mem_reader.trailer());
        assert_eq!(disk_reader.footer(), mem_reader.footer());
        assert_eq!(
            disk_reader.read_field_infos().expect("disk field infos"),
            mem_reader.read_field_infos().expect("mem field infos")
        );
        assert_eq!(
            disk_reader
                .verify_section(SectionKind::Postings)
                .expect("disk postings"),
            postings.as_slice()
        );
        assert_eq!(
            disk_reader
                .verify_full_file_xxh3_128()
                .expect("disk full hash"),
            mem_summary.file_xxh3_128
        );

        let disk_ro = io
            .open_buffered(&qseg_path, OpenFlags::read_only())
            .await
            .expect("open disk ro");
        assert_eq!(
            verify_file_xxh3_128_streaming(&disk_ro, &buf_pool)
                .await
                .expect("disk streaming scrub"),
            disk_summary.file_xxh3_128
        );

        // Compatibility with quorix_storage::QsegHeaderTrailerVerifier, ShardCommitManager, recover_shard.
        let seg_ref = disk_summary.to_segment_file_ref();
        assert_eq!(seg_ref.qseg_filename, seg_filename);
        seg_ref.validate().expect("valid SegmentFileRef");

        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
        quorix_storage::SegmentIntegrityVerifier::verify_segment(
            &verifier,
            io.as_ref(),
            &dir.path,
            &seg_ref,
        )
        .await
        .expect("QsegHeaderTrailerVerifier accepts writer output");

        let mgr = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            shard_uuid,
            None,
        );
        let meta = CommitMeta::new(
            1,
            shard_uuid,
            PrimaryTerm::new(1),
            SeqNo::new(249).expect("seq"),
            SeqNo::new(249).expect("max_seq"),
            0,
            vec![seg_ref],
        );
        mgr.commit_next(
            &meta,
            std::slice::from_ref(&qseg_path),
            None,
            &NoPinnedSegments,
        )
        .await
        .expect("commit_next");

        let recovered = recover_shard(
            io.as_ref(),
            &buf_pool,
            &dir.path,
            &wal_dir,
            shard_uuid,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect("recover_shard succeeds");
        assert!(!recovered.is_fresh_shard);
        assert_eq!(recovered.commit_meta, Some(meta));

        // Header corruption triggers QuarantineRequired(HeaderCrcMismatch).
        let mut bad_hdr = mem_bytes.clone();
        bad_hdr[32] ^= 0x01;
        std::fs::write(&qseg_path, &bad_hdr).expect("write bad hdr");
        let err = recover_shard(
            io.as_ref(),
            &buf_pool,
            &dir.path,
            &wal_dir,
            shard_uuid,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect_err("bad header must quarantine");
        assert!(matches!(
            err,
            ShardRecoveryError::QuarantineRequired {
                ref corrupted_segments,
                ..
            } if matches!(
                corrupted_segments.as_slice(),
                [SegmentCorruption::HeaderCrcMismatch { .. }]
            )
        ));

        // Footer corruption triggers QuarantineRequired(FooterChecksumMismatch).
        let mut bad_ftr = mem_bytes;
        bad_ftr[disk_summary.footer_offset as usize] ^= 0x01;
        std::fs::write(&qseg_path, &bad_ftr).expect("write bad footer");
        let err = recover_shard(
            io.as_ref(),
            &buf_pool,
            &dir.path,
            &wal_dir,
            shard_uuid,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect_err("bad footer must quarantine");
        assert!(matches!(
            err,
            ShardRecoveryError::QuarantineRequired {
                ref corrupted_segments,
                ..
            } if matches!(
                corrupted_segments.as_slice(),
                [SegmentCorruption::FooterChecksumMismatch { .. }]
            )
        ));

        assert_eq!(buf_pool.stats().checked_out, 0);
    }
}

/// Builds a writer with an empty section, a section that is not a page multiple and one that
/// spans several write chunks.
fn mixed_section_writer() -> QsegWriter {
    let mut writer = QsegWriter::new(sample_ulid(0x5a), 321)
        .expect("writer")
        .with_codec_flags(CODEC_FLAG_LZ4);
    writer
        .add_field_infos(&sample_field_infos())
        .expect("field infos");
    writer
        .add_section(SectionKind::Norms, Vec::new())
        .expect("empty norms");
    writer
        .add_section(
            SectionKind::StoredFields,
            deterministic_payload(0x21, 4_097),
        )
        .expect("stored fields");
    writer
        .add_section(SectionKind::Postings, deterministic_payload(0x33, 200_000))
        .expect("postings");
    writer
        .set_field_stats(sample_bm25_stats())
        .set_min_max_stats(sample_min_max_stats());
    writer
}

#[test]
fn write_to_writer_matches_to_bytes_and_into_bytes() {
    let (expected, expected_summary) = mixed_section_writer().to_bytes().expect("to_bytes");

    let mut streamed = Vec::new();
    let summary = mixed_section_writer()
        .write_to_writer(&mut streamed)
        .expect("write_to_writer");
    assert_eq!(streamed, expected);
    assert_eq!(summary, expected_summary);
    assert_eq!(summary.file_len, streamed.len() as u64);

    let (owned, owned_summary) = mixed_section_writer().into_bytes().expect("into_bytes");
    assert_eq!(owned, expected);
    assert_eq!(owned_summary, expected_summary);
    assert_eq!(owned.capacity(), owned.len());

    let reader = QsegReader::open_owned(owned).expect("open owned");
    assert!(!reader.is_mmap());
    assert_eq!(reader.doc_count(), 321);
    assert_eq!(
        reader.verify_full_file_xxh3_128().expect("full hash"),
        owned_summary.file_xxh3_128
    );
}

#[test]
fn write_to_writer_surfaces_io_errors() {
    struct FailAfter(usize);
    impl std::io::Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.0 < buf.len() {
                return Err(std::io::Error::other("disk full"));
            }
            self.0 -= buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let err = mixed_section_writer()
        .write_to_writer(&mut FailAfter(10_000))
        .expect_err("write must fail");
    assert!(matches!(err, QsegError::Io { ref reason } if reason.contains("disk full")));
}

#[cfg(not(miri))]
#[test]
fn write_to_writer_file_opens_through_path_mmap() {
    let dir = std::env::temp_dir().join(format!(
        "quorix-qseg-path-mmap-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("create dir");
    let path = dir.join("seg.qseg");
    let (expected, _) = mixed_section_writer().to_bytes().expect("to_bytes");
    {
        let mut file = std::fs::File::create(&path).expect("create file");
        mixed_section_writer()
            .write_to_writer(&mut file)
            .expect("write file");
        file.sync_data().expect("sync");
    }
    let reader = QsegReader::open_path_mmap(&path).expect("open mmap");
    assert!(reader.is_mmap());
    assert_eq!(reader.file_len(), expected.len() as u64);
    assert_eq!(std::fs::read(&path).expect("read back"), expected);
    drop(reader);
    let _ = std::fs::remove_dir_all(&dir);
}
